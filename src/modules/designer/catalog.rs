//! PW 1.4.2 (`elements.data` v27) records used by the character designer.
//!
//! The parser deliberately walks all 131 sections and requires exact end-of-file
//! consumption. A record layout from another client version must never shift the
//! face, equipment, or preset tables into silently plausible garbage.

use super::elements_config;
use super::elements_layout::{self, FieldValue, ParsedTables, Record};
use crate::ecmodel;
use std::collections::HashMap;

pub const ELEMENTS_V27: u32 = 0x3000_001b;

/// Why this file cannot be read as the v27 layout, phrased with the version it
/// actually carries: `elements.data` reports `(family << 16) | version`, so a
/// RUS 1.4.2 client's v29 file reads as v29 rather than as an unknown hex word.
pub fn unsupported_layout(version: u32) -> String {
    let number = version & 0xffff;
    let family = version >> 16;
    if version == ELEMENTS_V27 {
        return "elements.data v27 is a supported Walker layout".into();
    }
    if family != 0x3000 {
        return format!(
            "elements.data 0x{version:08x} is not an elements file this build knows \
             (family 0x{family:04x}, version {number}); Walker elements readers expect family 0x3000"
        );
    }
    format!(
        "elements.data is v{number}, with no bundled Walker schema for this revision; \
         bundled layouts cover selected revisions from v6 through v190 plus validated \
         later revisions v268, v402 and v585, and unknown face/equipment layouts are never guessed"
    )
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub enum Gender {
    Male = 0,
    Female = 1,
}
impl Gender {
    pub const ALL: [Self; 2] = [Self::Male, Self::Female];
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Male => "Male",
            Self::Female => "Female",
        }
    }
    pub fn folder(self) -> &'static str {
        match self {
            Self::Male => "男",
            Self::Female => "女",
        }
    }
    pub fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Male),
            1 => Some(Self::Female),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Race {
    Human,
    WingedElf,
    Untamed,
    Tideborn,
    Earthguard,
    Nightshade,
}
impl Race {
    pub const ALL: [Self; 6] = [
        Self::Human,
        Self::WingedElf,
        Self::Untamed,
        Self::Tideborn,
        Self::Earthguard,
        Self::Nightshade,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Human => "Human",
            Self::WingedElf => "Winged Elf",
            Self::Untamed => "Untamed",
            Self::Tideborn => "Tideborn",
            Self::Earthguard => "Earthguard",
            Self::Nightshade => "Nightshade",
        }
    }
}

/// Which client model tree the Walker assembles. Later clients ship the
/// classic 41-joint rigs in `models.pck` and a higher-detail rig set in
/// `models2.pck` under `形象/通用高模`; the switch selects between them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ModelDetail {
    #[default]
    Sd,
    Hd,
}
impl ModelDetail {
    pub const ALL: [Self; 2] = [Self::Sd, Self::Hd];
    pub fn name(self) -> &'static str {
        match self {
            Self::Sd => "SD",
            Self::Hd => "HD",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Sd => "Classic models.pck rigs",
            Self::Hd => "High-detail models2.pck rigs (通用高模)",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(usize)]
pub enum Class {
    Blademaster = 0,
    Wizard = 1,
    Psychic = 2,
    Venomancer = 3,
    Barbarian = 4,
    Assassin = 5,
    Archer = 6,
    Cleric = 7,
    Seeker = 8,
    Mystic = 9,
    Duskblade = 10,
    Stormbringer = 11,
    Technician = 12,
    Edgerunner = 13,
    Wildwalker = 14,
    Bard = 15,
    BloodSpirit = 16,
}
impl Class {
    pub const ALL: [Self; 17] = [
        Self::Blademaster,
        Self::Wizard,
        Self::Psychic,
        Self::Venomancer,
        Self::Barbarian,
        Self::Assassin,
        Self::Archer,
        Self::Cleric,
        Self::Seeker,
        Self::Mystic,
        Self::Duskblade,
        Self::Stormbringer,
        Self::Technician,
        Self::Edgerunner,
        Self::Wildwalker,
        Self::Bard,
        Self::BloodSpirit,
    ];
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn bit(self) -> u32 {
        1 << self.index()
    }
    pub fn race(self) -> Race {
        class_race_for_id(self.index() as u32).expect("every Walker class has a race")
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Blademaster => "Blademaster",
            Self::Wizard => "Wizard",
            Self::Psychic => "Psychic",
            Self::Venomancer => "Venomancer",
            Self::Barbarian => "Barbarian",
            Self::Assassin => "Assassin",
            Self::Archer => "Archer",
            Self::Cleric => "Cleric",
            Self::Seeker => "Seeker",
            Self::Mystic => "Mystic",
            Self::Duskblade => "Duskblade",
            Self::Stormbringer => "Stormbringer",
            Self::Technician => "Technician",
            Self::Edgerunner => "Edgerunner",
            Self::Wildwalker => "Wildwalker",
            Self::Bard => "Bard",
            Self::BloodSpirit => "Blood Spirit / Reaper",
        }
    }
    pub fn allows(self, gender: Gender) -> bool {
        match self {
            Self::Venomancer | Self::Technician => gender == Gender::Female,
            Self::Barbarian | Self::Edgerunner | Self::Wildwalker => gender == Gender::Male,
            _ => true,
        }
    }
    pub fn default_gender(self) -> Gender {
        if self == Self::Venomancer || self == Self::Technician {
            Gender::Female
        } else {
            Gender::Male
        }
    }
    /// `CECPlayer::_body_skin` / `_head_skin` body/head folders. These are
    /// profession-specific even though `CECFace::_face_skin` shares the two
    /// human face rigs below. A class that does not allow the requested gender
    /// uses its native gender, so a mis-paired call cannot panic.
    pub fn body_folder(self, gender: Gender) -> &'static str {
        let gender = if self.allows(gender) {
            gender
        } else {
            self.default_gender()
        };
        match (self, gender) {
            (Self::Blademaster, Gender::Male) => "武侠男",
            (Self::Blademaster, Gender::Female) => "武侠女",
            (Self::Wizard, Gender::Male) => "法师男",
            (Self::Wizard, Gender::Female) => "法师女",
            (Self::Psychic, Gender::Male) => "巫师男",
            (Self::Psychic, Gender::Female) => "巫师女",
            (Self::Venomancer, Gender::Female) => "妖精",
            (Self::Barbarian, Gender::Male) => "妖兽男",
            (Self::Assassin, Gender::Male) => "刺客男",
            (Self::Assassin, Gender::Female) => "刺客女",
            (Self::Archer, Gender::Male) => "羽芒男",
            (Self::Archer, Gender::Female) => "羽芒女",
            (Self::Cleric, Gender::Male) => "羽灵男",
            (Self::Cleric, Gender::Female) => "羽灵女",
            (Self::Seeker, Gender::Male) => "剑灵男",
            (Self::Seeker, Gender::Female) => "剑灵女",
            (Self::Mystic, Gender::Male) => "魅灵男",
            (Self::Mystic, Gender::Female) => "魅灵女",
            (Self::Duskblade, Gender::Male) => "夜影男",
            (Self::Duskblade, Gender::Female) => "夜影女",
            (Self::Stormbringer, Gender::Male) => "月仙男",
            (Self::Stormbringer, Gender::Female) => "月仙女",
            (Self::Technician, Gender::Female) => "神机女",
            (Self::Edgerunner, Gender::Male) => "羽锋男",
            (Self::Wildwalker, Gender::Male) => "妖猴男",
            (Self::Bard, Gender::Male) => "琴剑男",
            (Self::Bard, Gender::Female) => "琴剑女",
            (Self::BloodSpirit, Gender::Male) => "血灵男",
            (Self::BloodSpirit, Gender::Female) => "血灵女",
            _ => unreachable!("invalid class/gender combination"),
        }
    }
    /// Body ECM file name inside the body folder. The Bard client ships its
    /// loadable body as `<folder>ex.ecm`; every other class uses the folder
    /// name itself.
    fn body_ecm_stem(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        if self == Self::Bard {
            format!("{folder}ex")
        } else {
            folder.to_owned()
        }
    }
    /// `CECFace::_face_skin` stems. Face sharing is independent of the
    /// profession-specific body/head folders above.
    pub fn face_stem(self, gender: Gender) -> &'static str {
        let gender = if self.allows(gender) {
            gender
        } else {
            self.default_gender()
        };
        match (self, gender) {
            (Self::Blademaster | Self::Wizard, Gender::Male) => "武侠男标准脸",
            (Self::Blademaster | Self::Wizard, Gender::Female) => "法师女标准脸",
            (Self::Psychic, Gender::Male) => "巫师男标准脸",
            (Self::Psychic, Gender::Female) => "巫师女标准脸",
            (Self::Venomancer, Gender::Female) => "妖精标准脸",
            (Self::Barbarian, Gender::Male) => "妖兽男标准脸",
            (Self::Assassin, Gender::Male) => "刺客男标准脸",
            (Self::Assassin, Gender::Female) => "刺客女标准脸",
            (Self::Archer, Gender::Male) => "羽芒男标准脸",
            (Self::Archer, Gender::Female) => "羽芒女标准脸",
            (Self::Cleric, Gender::Male) => "羽灵男标准脸",
            (Self::Cleric, Gender::Female) => "羽灵女标准脸",
            (Self::Seeker, Gender::Male) => "剑灵男标准脸",
            (Self::Seeker, Gender::Female) => "剑灵女标准脸",
            (Self::Mystic, Gender::Male) => "魅灵男标准脸",
            (Self::Mystic, Gender::Female) => "魅灵女标准脸",
            (Self::Duskblade, Gender::Male) => "夜影男标准脸",
            (Self::Duskblade, Gender::Female) => "夜影女标准脸",
            (Self::Stormbringer, Gender::Male) => "月仙男标准脸",
            (Self::Stormbringer, Gender::Female) => "月仙女标准脸",
            (Self::Technician, Gender::Female) => "神机女标准脸",
            (Self::Edgerunner, Gender::Male) => "羽锋男标准脸",
            (Self::Wildwalker, Gender::Male) => "妖猴男标准脸",
            (Self::Bard, Gender::Male) => "琴剑男标准脸",
            (Self::Bard, Gender::Female) => "琴剑女标准脸",
            (Self::BloodSpirit, Gender::Male) => "血灵男标准脸",
            (Self::BloodSpirit, Gender::Female) => "血灵女标准脸",
            _ => unreachable!("invalid class/gender combination"),
        }
    }
    pub fn numbered_body(self) -> bool {
        matches!(
            self,
            Self::Psychic
                | Self::Venomancer
                | Self::Barbarian
                | Self::Assassin
                | Self::Wildwalker
                | Self::Bard
        )
    }
    /// Head SKI files are numbered separately from the body for the Bard and
    /// Blood Spirit rigs: their bodies ship a single base SKI while the heads
    /// ship `头1` through `头5`.
    pub fn numbered_head(self) -> bool {
        self.numbered_body()
            || matches!(
                self,
                Self::Seeker
                    | Self::Mystic
                    | Self::Duskblade
                    | Self::Stormbringer
                    | Self::Bard
                    | Self::BloodSpirit
            )
    }
    fn generic_equipment_prefix(self, gender: Gender) -> &'static str {
        match self {
            Self::Venomancer => "妖精",
            Self::Barbarian => "妖兽",
            _ => match gender {
                Gender::Male => "男通用",
                Gender::Female => "女通用",
            },
        }
    }
    fn default_equipment_prefix(self, gender: Gender) -> &'static str {
        match self {
            Self::Venomancer => "妖精",
            Self::Barbarian => "妖兽",
            _ => self.body_folder(gender),
        }
    }
    pub fn default_ini(self, gender: Gender) -> String {
        format!(
            "userdata/character/character{}{}.ini",
            self.index(),
            gender.index()
        )
    }
    pub fn body_model(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        let stem = self.body_ecm_stem(gender);
        format!("models/players/形象/{folder}/躯干/{stem}.ecm")
    }
    pub fn body_skin(self, gender: Gender, body_id: u16) -> String {
        let folder = self.body_folder(gender);
        let suffix = if self.numbered_body() {
            (body_id + 1).to_string()
        } else {
            String::new()
        };
        format!("models/players/形象/{folder}/躯干/{folder}{suffix}.ski")
    }
    /// Extended classic body rig shipped beside older bodies in later clients.
    /// It keeps the base joint order as a prefix and adds extra joints for
    /// newer fashion and action clips.
    pub fn extended_body_model(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        format!("models/players/形象/{folder}/躯干/{folder}ex.ecm")
    }
    pub fn extended_body_skin(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        format!("models/players/形象/{folder}/躯干/{folder}ex.ski")
    }
    pub fn head_skin(self, gender: Gender, body_id: u16) -> String {
        let folder = self.body_folder(gender);
        let suffix = if self.numbered_head() {
            (body_id + 1).to_string()
        } else {
            String::new()
        };
        format!("models/players/形象/{folder}/头/{folder}头{suffix}.ski")
    }
    /// High-detail rig shipped by later clients in their supplemental
    /// `models2.pck`. The tree repeats the classic class folder and `躯干`
    /// layout under `形象/通用高模`; the rig and its body skin sit together.
    pub fn hd_body_model(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        let stem = self.body_ecm_stem(gender);
        format!("models2/players/形象/通用高模/{folder}/躯干/{stem}.ecm")
    }
    pub fn hd_body_skin(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        format!("models2/players/形象/通用高模/{folder}/躯干/{folder}.ski")
    }
    /// Real HD body geometry. The unsuffixed `<folder>.ski` next to the HD rig
    /// is an empty placeholder in every inspected client; the body mesh and its
    /// shoes are authored in `<folder>简化.ski`. Clients that ship only one of
    /// the two still work, because the caller takes the first candidate it has.
    pub fn hd_body_skin_candidates(self, gender: Gender) -> Vec<String> {
        let folder = self.body_folder(gender);
        [
            format!("models2/players/形象/通用高模/{folder}/躯干/{folder}简化.ski"),
            self.hd_body_skin(gender),
        ]
        .into_iter()
        .map(|path| ecmodel::normalize(&path))
        .collect()
    }
    /// The HD head is shared per class folder and is not numbered.
    pub fn hd_head_skin(self, gender: Gender) -> String {
        let folder = self.body_folder(gender);
        format!("models2/players/形象/通用高模/{folder}/头简化/头简化.ski")
    }
    /// HD equipment SKI candidates in preference order: the explicit high-model
    /// set, then the per-gender set, then the newest-class set. The caller uses
    /// the first one the client actually ships.
    pub fn hd_equipment_skin_candidates(
        self,
        gender: Gender,
        realname: &str,
        lod: i32,
    ) -> Vec<String> {
        let level = match lod {
            0 => "一级",
            1 => "二级",
            2 => "三级",
            _ => "",
        };
        let prefix = self.generic_equipment_prefix(gender);
        let gender_folder = gender.folder();
        let newest = match gender_folder {
            "男" => "新男",
            _ => "新女",
        };
        [
            format!(
                "models2/players/装备/通用高模/{gender_folder}/{realname}/{prefix}{realname}{level}.ski"
            ),
            format!(
                "models2/players/装备/{gender_folder}/{realname}/{prefix}{realname}{level}.ski"
            ),
            format!(
                "models2/players/装备/{newest}/{realname}/{prefix}{realname}{level}.ski"
            ),
        ]
        .into_iter()
        .chain(
            // Class-specific HD names such as `武侠男默认上衣一级.ski` live in
            // the same realname folders as the shared `男通用` files. Try them
            // after the shared names so existing choices never change.
            self.hd_class_equipment_skin_candidates(gender, realname, &level)
                .into_iter()
                .map(|name| {
                    format!("models2/players/装备/{gender_folder}/{realname}/{name}")
                }),
        )
        .map(|path| ecmodel::normalize(&path))
        .collect()
    }
    /// Class-prefixed HD file names for one realname, e.g. `武侠男默认上衣一级.ski`.
    fn hd_class_equipment_skin_candidates(
        self,
        gender: Gender,
        realname: &str,
        level: &str,
    ) -> Vec<String> {
        let prefix = self.default_equipment_prefix(gender);
        let generic = self.generic_equipment_prefix(gender);
        if prefix == generic {
            return Vec::new();
        }
        vec![format!("{prefix}{realname}{level}.ski")]
    }
    /// HD default starter armor candidates. The class folder prefix comes
    /// first, then the shared `男通用`/`女通用` prefix, as the client ships both
    /// class-specific and shared default sets.
    pub fn hd_default_armor_skin_candidates(self, gender: Gender, slot: ArmorSlot) -> Vec<String> {
        let name = match slot {
            ArmorSlot::Upper => "默认上衣",
            ArmorSlot::Lower => "默认裤子",
            ArmorSlot::Wrist => "默认护腕",
            ArmorSlot::Foot => "默认靴子",
            ArmorSlot::Head => return Vec::new(),
        };
        let prefixes = [
            self.default_equipment_prefix(gender),
            self.generic_equipment_prefix(gender),
        ];
        let gender_folder = gender.folder();
        let newest = if gender_folder == "男" {
            "新男"
        } else {
            "新女"
        };
        let folder = self.body_folder(gender);
        let short = folder.strip_suffix(gender_folder).unwrap_or(folder);
        let mut paths = vec![format!(
            "models2/players/装备/通用高模/{gender_folder}/{name}_{short}/{gender_folder}通用{name}一级.ski"
        )];
        for root in [
            format!("models2/players/装备/{gender_folder}"),
            format!("models2/players/装备/{newest}"),
            format!("models2/players/装备/通用高模/{gender_folder}"),
        ] {
            for prefix in prefixes {
                if !paths
                    .iter()
                    .any(|path| path == &format!("{root}/{name}/{prefix}{name}一级.ski"))
                {
                    paths.push(format!("{root}/{name}/{prefix}{name}一级.ski"));
                }
            }
        }
        paths
            .into_iter()
            .map(|path| ecmodel::normalize(&path))
            .collect()
    }
    pub fn face_asset(self, gender: Gender, body_id: u16, extension: &str) -> String {
        let stem = self.face_stem(gender);
        let suffix = if self.numbered_body() {
            (body_id + 1).to_string()
        } else {
            String::new()
        };
        format!("models/face/{stem}/{stem}{suffix}.{extension}")
    }
    /// Equipment LOD path. `LoadPlayerSkin` appends 一级/二级/三级 by LOD;
    /// the essence's item level is unrelated to this suffix.
    pub fn equipment_skin(self, gender: Gender, realname: &str, lod: i32) -> String {
        let level = match lod {
            0 => "一级",
            1 => "二级",
            2 => "三级",
            _ => "",
        };
        let prefix = self.generic_equipment_prefix(gender);
        let gender = gender.folder();
        ecmodel::normalize(&format!(
            "models/players/装备/{gender}/{realname}/{prefix}{realname}{level}.ski"
        ))
    }
    pub fn default_armor_skin(self, gender: Gender, slot: ArmorSlot) -> Option<String> {
        let name = match slot {
            ArmorSlot::Upper => "默认上衣",
            ArmorSlot::Lower => "默认裤子",
            ArmorSlot::Wrist => "默认护腕",
            ArmorSlot::Foot => "默认靴子",
            ArmorSlot::Head => return None,
        };
        let prefix = self.default_equipment_prefix(gender);
        let gender = gender.folder();
        Some(ecmodel::normalize(&format!(
            "models/players/装备/{gender}/{name}/{prefix}{name}一级.ski"
        )))
    }
    pub fn default_fashion_skin(self, gender: Gender, slot: ArmorSlot) -> Option<String> {
        let name = match (slot, gender) {
            (ArmorSlot::Upper, Gender::Female) => "时装默认上衣",
            (ArmorSlot::Lower, _) => "时装默认裤子",
            (ArmorSlot::Foot, Gender::Female) => "时装默认鞋子",
            _ => return None,
        };
        let prefix = self.generic_equipment_prefix(gender);
        let gender_folder = gender.folder();
        Some(ecmodel::normalize(&format!(
            "models/players/装备/{gender_folder}/{name}/{prefix}{name}一级.ski"
        )))
    }
}

/// Known client class IDs. IDs 0-11 have legacy Walker rig definitions;
/// later IDs are catalogued so the UI can report what the selected client adds.
pub fn class_name_for_id(id: u32) -> Option<&'static str> {
    Some(match id {
        0 => "Blademaster",
        1 => "Wizard",
        2 => "Psychic",
        3 => "Venomancer",
        4 => "Barbarian",
        5 => "Assassin",
        6 => "Archer",
        7 => "Cleric",
        8 => "Seeker",
        9 => "Mystic",
        10 => "Duskblade",
        11 => "Stormbringer",
        12 => "Technician",
        13 => "Edgerunner",
        14 => "Wildwalker",
        15 => "Bard",
        16 => "Blood Spirit / Reaper",
        17 => "Azure Dragon",
        _ => return None,
    })
}
pub fn class_race_for_id(id: u32) -> Option<Race> {
    Some(match id {
        0 | 1 | 12 => Race::Human,
        2 | 5 | 15 => Race::Tideborn,
        3 | 4 | 14 => Race::Untamed,
        6 | 7 | 13 => Race::WingedElf,
        8 | 9 | 16 => Race::Earthguard,
        10 | 11 | 17 => Race::Nightshade,
        _ => return None,
    })
}
pub fn class_gender_label_for_id(id: u32) -> Option<&'static str> {
    match id {
        3 | 12 => Some("Female only"),
        4 | 13 | 14 => Some("Male only"),
        0..=17 => Some("Male and female"),
        _ => None,
    }
}
pub fn class_allows_gender_id(id: u32, gender: Gender) -> bool {
    match class_gender_label_for_id(id) {
        Some("Female only") => gender == Gender::Female,
        Some("Male only") => gender == Gender::Male,
        Some("Male and female") => true,
        _ => false,
    }
}
/// Essence class-compatibility values are bit masks indexed by numeric client class ID.
pub fn class_mask_allows_id(mask: u32, class_id: u32) -> bool {
    class_id < u32::BITS && mask & (1u32 << class_id) != 0
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ArmorSlot {
    Head,
    Upper,
    Wrist,
    Lower,
    Foot,
}
impl ArmorSlot {
    pub const ALL: [Self; 5] = [
        Self::Head,
        Self::Upper,
        Self::Wrist,
        Self::Lower,
        Self::Foot,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Head => "Head",
            Self::Upper => "Upper body",
            Self::Wrist => "Wrist",
            Self::Lower => "Lower body",
            Self::Foot => "Feet",
        }
    }
    pub fn skin_index(self) -> Option<usize> {
        match self {
            Self::Head => None,
            Self::Upper => Some(1),
            Self::Wrist => Some(2),
            Self::Lower => Some(3),
            Self::Foot => Some(4),
        }
    }
    pub fn from_location(location: i32) -> Option<Self> {
        match location {
            0 | 9 => Some(Self::Head),
            1 | 5 | 6 | 8 => Some(Self::Upper),
            2 => Some(Self::Wrist),
            3 | 7 => Some(Self::Lower),
            4 => Some(Self::Foot),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WeaponItem {
    pub id: u32,
    pub major_type: u32,
    pub subtype: u32,
    pub name: String,
    pub right_model: String,
    pub left_model: String,
    pub class_mask: u32,
    pub required_level: i32,
    pub item_level: i32,
    pub action_type: i32,
}
#[derive(Clone, Debug)]
pub struct ArmorItem {
    pub id: u32,
    pub subtype: u32,
    pub name: String,
    pub realname: String,
    pub slot: ArmorSlot,
    pub equip_location: i32,
    pub class_mask: u32,
    pub required_level: i32,
    pub item_level: i32,
    pub id_hair: u32,
    pub id_hair_texture: u32,
}
#[derive(Clone, Debug)]
pub struct FashionItem {
    pub id: u32,
    pub subtype: u32,
    pub name: String,
    pub realname: String,
    pub slot: ArmorSlot,
    pub equip_location: i32,
    pub required_level: i32,
    pub item_level: i32,
    pub dye_count: i32,
    pub gender: u32,
    pub id_hair: u32,
    pub id_hair_texture: u32,
}
#[derive(Clone, Debug)]
pub struct FaceTexture {
    pub id: u32,
    pub name: String,
    pub base: String,
    pub high: String,
    pub part: u32,
    pub class_mask: u32,
    pub gender: u32,
    pub visualize: u32,
    pub user_data: u32,
    pub facepill_only: u32,
}
#[derive(Clone, Debug)]
pub struct FaceShape {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub part: u32,
    pub class_mask: u32,
    pub gender: u32,
    pub visualize: u32,
    pub user_data: u32,
    pub facepill_only: u32,
}
#[derive(Clone, Debug)]
pub struct HairItem {
    pub id: u32,
    pub name: String,
    pub skin: String,
    pub model: String,
    pub class_mask: u32,
    pub gender: u32,
    pub visualize: u32,
    pub facepill_only: u32,
}
#[derive(Clone, Debug)]
pub struct ExtraSkin {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub class_mask: u32,
    pub gender: u32,
    pub visualize: u32,
    pub facepill_only: u32,
}
#[derive(Clone, Debug)]
pub struct Preset {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub class_mask: u32,
    pub gender: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlightMode {
    FlySword,
    Wing,
    DoubleWheel,
}
impl FlightMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::FlySword => "Fly-sword",
            Self::Wing => "Wing",
            Self::DoubleWheel => "Double-wheel",
        }
    }
}

/// Race-specific flight family shown in the Designer. The `fly_mode` field
/// groups several races under mode 0, so the race decides whether that mode is
/// a Human fly-sword, an Earthguard kite or an Untamed flying mount.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlightKind {
    FlySword,
    Wing,
    Kite,
    FlyingMount,
    DoubleWheel,
}
impl FlightKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::FlySword => "Fly-sword",
            Self::Wing => "Wing",
            Self::Kite => "Kite",
            Self::FlyingMount => "Flying mount",
            Self::DoubleWheel => "Double-wheel",
        }
    }
}

/// A section-23 flight device or the section-24 Winged-Elf wing. Speeds are
/// bonuses over the class's native flight speed, not final velocities.
#[derive(Clone, Debug)]
pub struct FlightItem {
    pub id: u32,
    pub name: String,
    pub model: String,
    pub secondary_model: String,
    pub mode: FlightMode,
    pub required_level: i32,
    /// `None` means the record has no class-mask field (the Winged-Elf wing).
    pub class_mask: Option<u32>,
    pub normal_speed: (f32, f32),
    /// Section 24 has no rush-flight fields and therefore no invented range.
    pub rush_speed: Option<(f32, f32)>,
    pub flight_time: Option<(f32, f32)>,
    pub time_per_element: f32,
    pub mp_launch: i32,
    pub mp_per_second: i32,
}
impl FlightItem {
    pub fn allows(&self, class: Class) -> bool {
        self.allows_class_id(class.index() as u32)
    }
    pub fn allows_class_id(&self, class_id: u32) -> bool {
        self.class_mask
            .map_or(true, |mask| class_mask_allows_id(mask, class_id))
    }
    /// Flight family for the selected race. Mode 0 combines Human fly-swords,
    /// Earthguard kites and Untamed flying mounts; mode 1 is a wing for both
    /// Winged Elves and Tideborn; mode 2 is the Nightshade double-wheel.
    pub fn kind_for(&self, class: Class) -> FlightKind {
        match self.mode {
            FlightMode::Wing => FlightKind::Wing,
            FlightMode::DoubleWheel => FlightKind::DoubleWheel,
            FlightMode::FlySword => match class.race() {
                Race::Earthguard => FlightKind::Kite,
                Race::Untamed => FlightKind::FlyingMount,
                _ => FlightKind::FlySword,
            },
        }
    }
    /// Item name with a model-stem fallback for records whose Name field is
    /// empty in newer clients.
    pub fn display_name(&self) -> &str {
        let name = self.name.trim();
        if !name.is_empty() {
            return name;
        }
        self.model
            .rsplit('/')
            .next()
            .and_then(|file| file.rsplit_once('.').map(|(stem, _)| stem))
            .unwrap_or("")
    }
}

/// `NPC_ESSENCE` (section 58, 852-byte records). The Populator add-on spawns
/// these from the client's own `data/task_npc.data` placement table.
#[derive(Clone, Debug)]
pub struct NpcItem {
    pub id: u32,
    pub name: String,
    /// Authored `.ecm` rig, normalized to the archive's forward slashes.
    pub model: String,
    /// Authored greeting (`0x68a150` argument window), never invented text.
    pub greeting: String,
}
impl NpcItem {
    /// Native records can carry an `N/A` placeholder or an empty rig; those are
    /// not spawnable models. A nameless record is still a real placed object
    /// (the shipped table places 282 of them, all with valid rigs, e.g. the
    /// `宫灯` palace lanterns), so the name is not part of the test.
    pub fn is_spawnable(&self) -> bool {
        self.id != 0
            && !self.model.is_empty()
            && self.model != "0"
            && !self.model.eq_ignore_ascii_case("n/a")
    }
}

/// `MONSTER_ESSENCE` (section 39, 1528-byte records). Placement for these
/// lives in the server's `npcgen.data`, so the table is loaded and selectable
/// but stays unspawned until a real placement source exists.
#[derive(Clone, Debug)]
pub struct MonsterItem {
    pub id: u32,
    pub monster_type: u32,
    pub name: String,
    /// Authored elemental trait line, e.g. `+WT-ER`.
    pub short_desc: String,
    pub model: String,
    pub level: u32,
    pub hp: u32,
}
impl MonsterItem {
    pub fn is_spawnable(&self) -> bool {
        self.id != 0
            && !self.name.trim().is_empty()
            && !self.name.starts_with("N/A")
            && !self.model.is_empty()
            && self.model != "0"
    }
}

#[derive(Clone, Debug)]
pub struct MountItem {
    pub id: u32,
    pub name: String,
    pub model: String,
    pub class_mask: u32,
    pub max_level: i32,
    pub required_level: i32,
    /// Native riding uses level 1 in this preview, hence `speed_a` directly.
    pub speed_a: f32,
    /// Retained native per-level coefficient; no unrecovered formula is applied.
    pub speed_b: f32,
    /// Native PET_ESSENCE::pet_snd_type, selecting the mounted movement loop.
    pub sound_type: u32,
}
impl MountItem {
    pub fn has_loadable_model(&self) -> bool {
        !self.model.is_empty() && self.model != "0"
    }
    pub fn allows_class_id(&self, class_id: u32) -> bool {
        class_mask_allows_id(self.class_mask, class_id)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClassSpeeds {
    pub walk: f32,
    pub run: f32,
    pub swim: f32,
    pub fly: f32,
}

#[derive(Default)]
pub struct Catalog {
    pub weapons: Vec<WeaponItem>,
    pub armor: Vec<ArmorItem>,
    pub fashion: Vec<FashionItem>,
    pub face_textures: Vec<FaceTexture>,
    pub face_shapes: Vec<FaceShape>,
    pub hair: Vec<HairItem>,
    pub moustache: Vec<ExtraSkin>,
    pub faling: Vec<ExtraSkin>,
    pub presets: Vec<Preset>,
    pub flights: Vec<FlightItem>,
    pub mounts: Vec<MountItem>,
    pub npcs: Vec<NpcItem>,
    pub monsters: Vec<MonsterItem>,
    pub class_speeds: HashMap<Class, ClassSpeeds>,
    /// Raw client class IDs, including classes this Walker build cannot yet assemble.
    pub class_speeds_by_id: HashMap<u32, ClassSpeeds>,
    pub weapon_actions: HashMap<u32, i32>,
    pub armor_equip_masks: HashMap<u32, u32>,
    pub fashion_equip_masks: HashMap<u32, u32>,
}
impl Catalog {
    pub fn parse_v27(bytes: &[u8]) -> Result<Self, String> {
        let mut cursor = Cursor { bytes, pos: 0 };
        let version = cursor.u32()?;
        if version >> 16 != 0x3000 {
            return Err(unsupported_layout(version));
        }
        if version != ELEMENTS_V27 {
            return Err(format!(
                "elements.data is v{}, not the v27 layout",
                version & 0xffff
            ));
        }
        let _timestamp = cursor.u32()?;
        let mut catalog = Self::default();
        for (section, size) in SECTION_SIZES.iter().copied().enumerate() {
            match size {
                Size::Fixed(record_size) => {
                    let count = cursor.count(record_size)?;
                    if parses_section(section) {
                        for _ in 0..count {
                            let record = cursor.bytes(record_size)?;
                            parse_record(section, record, &mut catalog)?;
                        }
                    } else {
                        cursor.skip(count.checked_mul(record_size).ok_or("table overflow")?)?;
                    }
                }
                Size::ControlTimestamp => {
                    let _tag = cursor.u32()?;
                    let length = cursor.u32()? as usize;
                    cursor.skip(length)?;
                    let _timestamp = cursor.u32()?;
                }
                Size::ControlPlain => {
                    let _tag = cursor.u32()?;
                    let length = cursor.u32()? as usize;
                    cursor.skip(length)?;
                }
                Size::Talk => {
                    let count = cursor.count(1)?;
                    for _ in 0..count {
                        skip_talk(&mut cursor)?;
                    }
                }
            }
        }
        if cursor.pos != bytes.len() {
            return Err(format!(
                "elements.data has {} unread trailing bytes",
                bytes.len() - cursor.pos
            ));
        }
        Ok(catalog)
    }
    /// Dispatch only to layouts with verified table definitions. Unknown revisions
    /// remain unavailable rather than being interpreted with a nearby version's offsets.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let raw_version = bytes
            .get(..4)
            .ok_or_else(|| "elements.data is shorter than its version header".to_string())?;
        let raw_version = u32::from_le_bytes(raw_version.try_into().unwrap());
        if raw_version >> 16 != 0x3000 {
            return Err(unsupported_layout(raw_version));
        }
        let version = raw_version & 0xffff;

        let known_layout = match raw_version {
            ELEMENTS_V27 => Some(Self::parse_v27(bytes)),
            0x3000_0007 => Some(Self::parse_versioned(bytes, 7)),
            0x3000_009c => Some(Self::parse_versioned(bytes, 156)),
            0x3000_009f => Some(Self::parse_versioned(bytes, 159)),
            _ => None,
        };
        match known_layout {
            Some(Ok(catalog)) => Ok(catalog),
            Some(Err(primary)) => elements_config::parse_tables(bytes, version)
                .and_then(Self::from_parsed_tables)
                .map_err(|fallback| format!("{primary}; configured-layout fallback: {fallback}")),
            None => match elements_config::parse_tables(bytes, version)
                .and_then(Self::from_parsed_tables)
            {
                Ok(catalog) => Ok(catalog),
                Err(error) if elements_config::has_bundled_layout(version) => Err(format!(
                    "elements.data v{version} has bundled schema metadata, but none of its layouts matched this file: {error}"
                )),
                Err(error) => {
                    let structural = if matches!(version, 340 | 531) {
                        format!("; {}", elements_config::structural_probe(bytes, version))
                    } else {
                        String::new()
                    };
                    Err(format!(
                        "{}; {error}{structural}",
                        unsupported_layout(raw_version)
                    ))
                },
            },
        }
    }

    fn parse_versioned(bytes: &[u8], version: u32) -> Result<Self, String> {
        let tables = elements_layout::parse_tables(bytes, version)?;
        Self::from_parsed_tables(tables)
    }

    fn from_parsed_tables(tables: ParsedTables) -> Result<Self, String> {
        let mut catalog = Self::default();

        for record in tables.get("WEAPON_SUB_TYPE") {
            catalog.weapon_actions.insert(
                record_u32(record, "ID")?,
                record_i32(record, "action_type")?,
            );
        }
        for record in tables.get("WEAPON_ESSENCE") {
            let id = record_u32(record, "ID")?;
            let subtype = record_u32(record, "id_sub_type")?;
            catalog.weapons.push(WeaponItem {
                id,
                major_type: record_u32_or(record, "id_major_type", 0),
                subtype,
                name: record_text(record, "Name")?,
                right_model: record_path(record, "file_model_right")?,
                left_model: record_path(record, "file_model_left")?,
                class_mask: record_u32(record, "character_combo_id")?,
                required_level: record_i32(record, "require_level")?,
                item_level: record_i32(record, "level")?,
                action_type: catalog.weapon_actions.get(&subtype).copied().unwrap_or(-1),
            });
        }
        for record in tables.get("ARMOR_SUB_TYPE") {
            catalog
                .armor_equip_masks
                .insert(record_u32(record, "ID")?, record_u32(record, "equip_mask")?);
        }
        for record in tables.get("ARMOR_ESSENCE") {
            let id = record_u32(record, "ID")?;
            let location = record_i32(record, "equip_location")?;
            let Some(slot) = ArmorSlot::from_location(location) else {
                continue;
            };
            catalog.armor.push(ArmorItem {
                id,
                subtype: record_u32(record, "id_sub_type")?,
                name: record_text(record, "Name")?,
                realname: record_text(record, "realname")?,
                slot,
                equip_location: location,
                class_mask: record_u32(record, "character_combo_id")?,
                required_level: record_i32(record, "require_level")?,
                item_level: record_i32(record, "level")?,
                id_hair: record_u32_or(record, "id_hair", 0),
                id_hair_texture: record_u32_or(record, "id_hair_texture", 0),
            });
        }
        for record in tables.get("FLYSWORD_ESSENCE") {
            let id = record_u32(record, "ID")?;
            let mode = match record_u32(record, "fly_mode")? {
                0 => FlightMode::FlySword,
                1 => FlightMode::Wing,
                2 => FlightMode::DoubleWheel,
                value => return Err(format!("flight item {id} has invalid fly mode {value}")),
            };
            catalog.flights.push(FlightItem {
                id,
                name: record_text(record, "Name")?,
                model: record_path(record, "file_model")?,
                secondary_model: record_path_or(record, "file_model2", ""),
                mode,
                required_level: record_i32(record, "require_player_level_min")?,
                class_mask: Some(record_u32(record, "character_combo_id")?),
                normal_speed: (
                    record_f32(record, "speed_increase_min")?,
                    record_f32(record, "speed_increase_max")?,
                ),
                rush_speed: Some((
                    record_f32(record, "speed_rush_increase_min")?,
                    record_f32(record, "speed_rush_increase_max")?,
                )),
                flight_time: Some((
                    record_f32(record, "time_max_min")?,
                    record_f32(record, "time_max_max")?,
                )),
                time_per_element: record_f32(record, "time_increase_per_element")?,
                mp_launch: 0,
                mp_per_second: 0,
            });
        }
        for record in tables.get("WINGMANWING_ESSENCE") {
            let speed = record_f32(record, "speed_increase")?;
            catalog.flights.push(FlightItem {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                model: record_path(record, "file_model")?,
                secondary_model: String::new(),
                mode: FlightMode::Wing,
                required_level: record_i32(record, "require_player_level_min")?,
                class_mask: None,
                normal_speed: (speed, speed),
                rush_speed: None,
                flight_time: None,
                time_per_element: 0.0,
                mp_launch: record_i32(record, "mp_launch")?,
                mp_per_second: record_i32(record, "mp_per_second")?,
            });
        }
        for record in tables.get("MONSTER_ESSENCE") {
            catalog.monsters.push(MonsterItem {
                id: record_u32(record, "ID")?,
                monster_type: record_u32(record, "id_type")?,
                name: record_text(record, "Name")?.trim().to_string(),
                short_desc: record_text(record, "desc")?.trim().to_string(),
                model: record_path(record, "file_model")?,
                level: record_u32(record, "level")?,
                hp: record_u32(record, "life")?,
            });
        }
        for record in tables.get("NPC_ESSENCE") {
            catalog.npcs.push(NpcItem {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?.trim().to_string(),
                model: record_path(record, "file_model")?,
                greeting: record_text(record, "hello_msg")?.trim().to_string(),
            });
        }
        for record in tables.get("FACE_TEXTURE_ESSENCE") {
            catalog.face_textures.push(FaceTexture {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                base: record_path(record, "file_base_tex")?,
                high: record_path(record, "file_high_tex")?,
                part: record_u32(record, "tex_part_id")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
                visualize: record_u32(record, "visualize_id")?,
                user_data: record_u32(record, "user_data")?,
                facepill_only: record_u32(record, "facepill_only")?,
            });
        }
        for record in tables.get("FACE_SHAPE_ESSENCE") {
            catalog.face_shapes.push(FaceShape {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                path: record_path(record, "file_shape")?,
                part: record_u32(record, "shape_part_id")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
                visualize: record_u32(record, "visualize_id")?,
                user_data: record_u32(record, "user_data")?,
                facepill_only: record_u32(record, "facepill_only")?,
            });
        }
        for record in tables.get("FACE_HAIR_ESSENCE") {
            catalog.hair.push(HairItem {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                skin: record_path(record, "file_hair_skin")?,
                model: record_path(record, "file_hair_model")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
                visualize: record_u32(record, "visualize_id")?,
                facepill_only: record_u32(record, "facepill_only")?,
            });
        }
        for record in tables.get("FACE_MOUSTACHE_ESSENCE") {
            catalog.moustache.push(ExtraSkin {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                path: record_path(record, "file_moustache_skin")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
                visualize: record_u32(record, "visualize_id")?,
                facepill_only: record_u32(record, "facepill_only")?,
            });
        }
        for record in tables.get("FACE_FALING_ESSENCE") {
            catalog.faling.push(ExtraSkin {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                path: record_path(record, "file_faling_skin")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
                visualize: record_u32(record, "visualize_id")?,
                facepill_only: record_u32(record, "facepill_only")?,
            });
        }
        for record in tables.get("CUSTOMIZEDATA_ESSENCE") {
            catalog.presets.push(Preset {
                id: record_u32(record, "ID")?,
                name: record_text(record, "Name")?,
                path: record_path(record, "file_data")?,
                class_mask: record_u32(record, "character_combo_id")?,
                gender: record_u32(record, "gender_id")?,
            });
        }
        for record in tables.get("CHARRACTER_CLASS_CONFIG") {
            let class_id = record_u32(record, "character_class_id")?;
            let speeds = ClassSpeeds {
                walk: record_f32(record, "walk_speed")?,
                run: record_f32(record, "run_speed")?,
                swim: record_f32(record, "swim_speed")?,
                fly: record_f32(record, "fly_speed")?,
            };
            catalog.class_speeds_by_id.insert(class_id, speeds);
            if class_id < Class::ALL.len() as u32 {
                catalog
                    .class_speeds
                    .insert(Class::ALL[class_id as usize], speeds);
            }
        }
        for record in tables.get("FASHION_SUB_TYPE") {
            catalog.fashion_equip_masks.insert(
                record_u32(record, "ID")?,
                record_u32(record, "equip_fashion_mask")?,
            );
        }
        for record in tables.get("FASHION_ESSENCE") {
            let location = record_i32(record, "equip_location")?;
            let Some(slot) = ArmorSlot::from_location(location) else {
                continue;
            };
            catalog.fashion.push(FashionItem {
                id: record_u32(record, "ID")?,
                subtype: record_u32(record, "id_sub_type")?,
                name: record_text(record, "Name")?,
                realname: record_text(record, "realname")?,
                slot,
                equip_location: location,
                required_level: record_i32(record, "require_level")?,
                item_level: record_i32(record, "level")?,
                dye_count: record_i32_or(record, "require_dye_count", 0),
                gender: record_u32(record, "gender")?,
                id_hair: record_u32_or(record, "id_hair", 0),
                id_hair_texture: record_u32_or(record, "id_hair_texture", 0),
            });
        }
        for record in tables.get("PET_ESSENCE") {
            if record_u32(record, "id_type")? == 8781 {
                catalog.mounts.push(MountItem {
                    id: record_u32(record, "ID")?,
                    name: record_text(record, "Name")?,
                    model: record_path(record, "file_model")?,
                    class_mask: record_u32(record, "character_combo_id")?,
                    max_level: record_i32(record, "level_max")?,
                    required_level: record_i32(record, "level_require")?,
                    speed_a: record_f32(record, "speed_a")?,
                    speed_b: record_f32(record, "speed_b")?,
                    sound_type: record_u32_or(record, "pet_snd_type", 0),
                });
            }
        }
        Ok(catalog)
    }

    pub fn weapon(&self, id: u32) -> Option<&WeaponItem> {
        self.weapons.iter().find(|item| item.id == id)
    }
    pub fn armor_item(&self, id: u32) -> Option<&ArmorItem> {
        self.armor.iter().find(|item| item.id == id)
    }

    /// Compatible first-level weapons in deterministic ID order. Walker checks
    /// each candidate's model file and continues when a catalogue entry is stale.
    pub fn starter_weapons_for_class(&self, class: Class) -> impl Iterator<Item = &WeaponItem> {
        self.weapons.iter().filter(move |item| {
            item.id != 0
                && item.required_level == 1
                && item.item_level == 0
                && class_mask_allows_id(item.class_mask, class.index() as u32)
                && !item.right_model.is_empty()
                && item.right_model != "0"
        })
    }

    pub fn starter_weapon_for_class(&self, class: Class) -> Option<&WeaponItem> {
        self.starter_weapons_for_class(class)
            .min_by_key(|item| item.id)
    }

    /// Compatible first-level armor in deterministic ID order for one body slot.
    pub fn starter_armors_for_class(
        &self,
        class: Class,
        slot: ArmorSlot,
    ) -> impl Iterator<Item = &ArmorItem> {
        self.armor.iter().filter(move |item| {
            item.id != 0
                && item.slot == slot
                && item.required_level == 1
                && item.item_level == 0
                && class_mask_allows_id(item.class_mask, class.index() as u32)
                && !item.realname.is_empty()
                && item.realname != "0"
        })
    }

    pub fn starter_armor_for_class(&self, class: Class, slot: ArmorSlot) -> Option<&ArmorItem> {
        self.starter_armors_for_class(class, slot)
            .min_by_key(|item| item.id)
    }
    pub fn fashion_item(&self, id: u32) -> Option<&FashionItem> {
        self.fashion.iter().find(|item| item.id == id)
    }
    pub fn face_texture(&self, id: u32) -> Option<&FaceTexture> {
        self.face_textures.iter().find(|item| item.id == id)
    }
    pub fn face_shape(&self, id: u32) -> Option<&FaceShape> {
        self.face_shapes.iter().find(|item| item.id == id)
    }
    pub fn hair_item(&self, id: u32) -> Option<&HairItem> {
        self.hair.iter().find(|item| item.id == id)
    }
    pub fn moustache_item(&self, id: u32) -> Option<&ExtraSkin> {
        self.moustache.iter().find(|item| item.id == id)
    }
    pub fn faling_item(&self, id: u32) -> Option<&ExtraSkin> {
        self.faling.iter().find(|item| item.id == id)
    }
    pub fn flight(&self, id: u32) -> Option<&FlightItem> {
        self.flights.iter().find(|item| item.id == id)
    }
    pub fn mount(&self, id: u32) -> Option<&MountItem> {
        self.mounts.iter().find(|item| item.id == id)
    }
    pub fn npc(&self, id: u32) -> Option<&NpcItem> {
        self.npcs.iter().find(|item| item.id == id)
    }
    pub fn monster(&self, id: u32) -> Option<&MonsterItem> {
        self.monsters.iter().find(|item| item.id == id)
    }
    /// Sorted IDs actually present in the loaded client's class table.
    pub fn class_ids(&self) -> Vec<u32> {
        let mut ids: Vec<_> = self.class_speeds_by_id.keys().copied().collect();
        ids.sort_unstable();
        ids
    }
    /// An empty table means this revision did not expose a readable class list.
    pub fn supports_class_id(&self, class_id: u32) -> bool {
        self.class_speeds_by_id.is_empty() || self.class_speeds_by_id.contains_key(&class_id)
    }
    pub fn additional_class_ids(&self) -> Vec<u32> {
        self.class_ids()
            .into_iter()
            .filter(|id| *id >= Class::ALL.len() as u32)
            .collect()
    }
    pub fn speeds_for_id(&self, class_id: u32) -> Option<ClassSpeeds> {
        self.class_speeds_by_id.get(&class_id).copied()
    }
    pub fn speeds(&self, class: Class) -> Option<ClassSpeeds> {
        Some(
            self.speeds_for_id(class.index() as u32)
                .or_else(|| self.class_speeds.get(&class).copied())
                .unwrap_or(ClassSpeeds {
                    // ponytail: clients without a decoded speed table use conservative
                    // common movement defaults until their native table is understood.
                    walk: 1.5,
                    run: 5.5,
                    swim: 3.0,
                    fly: 5.0,
                }),
        )
    }
    pub fn flight_options(&self, class: Class) -> Vec<&FlightItem> {
        let mut items: Vec<_> = self
            .flights
            .iter()
            .filter(|item| item.allows(class) && !item.model.is_empty() && item.model != "0")
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
    pub fn mount_options(&self, class: Class) -> Vec<&MountItem> {
        let mut items: Vec<_> = self
            .mounts
            .iter()
            .filter(|item| item.allows_class_id(class.index() as u32) && item.has_loadable_model())
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
    pub fn texture_options(&self, class: Class, gender: Gender, part: u32) -> Vec<&FaceTexture> {
        let mut items: Vec<_> = self
            .face_textures
            .iter()
            .filter(|item| {
                item.part == part
                    && item.gender == gender as u32
                    && class_mask_allows_id(item.class_mask, class.index() as u32)
                    && item.facepill_only == 0
            })
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
    pub fn shape_options(&self, class: Class, gender: Gender, part: u32) -> Vec<&FaceShape> {
        let mut items: Vec<_> = self
            .face_shapes
            .iter()
            .filter(|item| {
                item.part == part
                    && item.gender == gender as u32
                    && class_mask_allows_id(item.class_mask, class.index() as u32)
                    && item.facepill_only == 0
            })
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
    pub fn hair_options(&self, class: Class, gender: Gender) -> Vec<&HairItem> {
        let mut items: Vec<_> = self
            .hair
            .iter()
            .filter(|item| {
                item.gender == gender as u32
                    && class_mask_allows_id(item.class_mask, class.index() as u32)
                    && item.facepill_only == 0
            })
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
    pub fn preset_options(&self, class: Class, gender: Gender) -> Vec<&Preset> {
        let mut items: Vec<_> = self
            .presets
            .iter()
            .filter(|item| {
                class_mask_allows_id(item.class_mask, class.index() as u32)
                    && item.gender == gender as u32
            })
            .collect();
        items.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        items
    }
}

fn record_i32(record: &Record, field: &str) -> Result<i32, String> {
    match record.get(field) {
        Some(FieldValue::Int(value)) => i32::try_from(*value)
            .map_err(|_| format!("elements.data field {field} is outside the i32 range")),
        Some(_) => Err(format!("elements.data field {field} is not an integer")),
        None => Err(format!("elements.data record is missing field {field}")),
    }
}
fn record_u32(record: &Record, field: &str) -> Result<u32, String> {
    match record.get(field) {
        Some(FieldValue::Int(value)) => Ok(*value as u32),
        Some(_) => Err(format!("elements.data field {field} is not an integer")),
        None => Err(format!("elements.data record is missing field {field}")),
    }
}
fn record_f32(record: &Record, field: &str) -> Result<f32, String> {
    match record.get(field) {
        Some(FieldValue::Float(value)) if value.is_finite() => Ok(*value as f32),
        Some(FieldValue::Float(_)) => Err(format!("elements.data field {field} is not finite")),
        Some(_) => Err(format!("elements.data field {field} is not a float")),
        None => Err(format!("elements.data record is missing field {field}")),
    }
}
fn record_text(record: &Record, field: &str) -> Result<String, String> {
    match record.get(field) {
        Some(FieldValue::Text(value)) => Ok(value.clone()),
        Some(_) => Err(format!("elements.data field {field} is not text")),
        None => Err(format!("elements.data record is missing field {field}")),
    }
}
fn record_i32_or(record: &Record, field: &str, default: i32) -> i32 {
    match record.get(field) {
        Some(FieldValue::Int(value)) => *value as i32,
        _ => default,
    }
}
fn record_u32_or(record: &Record, field: &str, default: u32) -> u32 {
    record
        .get(field)
        .and_then(|value| match value {
            FieldValue::Int(value) => Some(*value as u32),
            _ => None,
        })
        .unwrap_or(default)
}
fn record_path(record: &Record, field: &str) -> Result<String, String> {
    Ok(ecmodel::normalize(&record_text(record, field)?))
}
fn record_path_or(record: &Record, field: &str, default: &str) -> String {
    record
        .get(field)
        .and_then(|value| match value {
            FieldValue::Text(value) => Some(value.as_str()),
            _ => None,
        })
        .map(ecmodel::normalize)
        .unwrap_or_else(|| default.to_string())
}

fn parses_section(section: usize) -> bool {
    matches!(
        section,
        2 | 3 | 5 | 6 | 23 | 24 | 39 | 58 | 60 | 61 | 64 | 65 | 67 | 72 | 77 | 83 | 84 | 95
    )
}
fn parse_record(section: usize, record: &[u8], catalog: &mut Catalog) -> Result<(), String> {
    let id = u32_at(record, 0)?;
    match section {
        2 => {
            catalog.weapon_actions.insert(id, i32_at(record, 352)?);
        }
        3 => {
            let subtype = u32_at(record, 4)?;
            catalog.weapons.push(WeaponItem {
                id,
                major_type: 0,
                subtype,
                name: wide(record, 12, 64),
                right_model: path(record, 80, 128),
                left_model: path(record, 208, 128),
                class_mask: u32_at(record, 608)?,
                required_level: i32_at(record, 612)?,
                item_level: i32_at(record, 616)?,
                action_type: catalog.weapon_actions.get(&subtype).copied().unwrap_or(-1),
            });
        }
        5 => {
            catalog.armor_equip_masks.insert(id, u32_at(record, 68)?);
        }
        6 => {
            let location = i32_at(record, 364)?;
            let Some(slot) = ArmorSlot::from_location(location) else {
                return Ok(());
            };
            catalog.armor.push(ArmorItem {
                id,
                subtype: u32_at(record, 4)?,
                name: wide(record, 12, 64),
                realname: string(record, 76, 32),
                slot,
                equip_location: location,
                class_mask: u32_at(record, 388)?,
                required_level: i32_at(record, 392)?,
                item_level: i32_at(record, 368)?,
                id_hair: u32_at(record, 1100)?,
                id_hair_texture: u32_at(record, 1104)?,
            });
        }
        23 => {
            let mode = match u32_at(record, 496)? {
                0 => FlightMode::FlySword,
                1 => FlightMode::Wing,
                2 => FlightMode::DoubleWheel,
                mode => return Err(format!("flight item {id} has invalid fly mode {mode}")),
            };
            catalog.flights.push(FlightItem {
                id,
                name: wide(record, 4, 64),
                model: path(record, 68, 128),
                secondary_model: path(record, 196, 128),
                mode,
                required_level: i32_at(record, 464)?,
                class_mask: Some(u32_at(record, 500)?),
                normal_speed: (f32_at(record, 468)?, f32_at(record, 472)?),
                rush_speed: Some((f32_at(record, 476)?, f32_at(record, 480)?)),
                flight_time: Some((f32_at(record, 484)?, f32_at(record, 488)?)),
                time_per_element: f32_at(record, 492)?,
                mp_launch: 0,
                mp_per_second: 0,
            });
        }
        24 => {
            let speed = f32_at(record, 464)?;
            catalog.flights.push(FlightItem {
                id,
                name: wide(record, 4, 64),
                model: path(record, 68, 128),
                secondary_model: String::new(),
                mode: FlightMode::Wing,
                required_level: i32_at(record, 460)?,
                class_mask: None,
                normal_speed: (speed, speed),
                rush_speed: None,
                flight_time: None,
                time_per_element: 0.0,
                mp_launch: i32_at(record, 468)?,
                mp_per_second: i32_at(record, 472)?,
            });
        }
        39 => {
            // `MONSTER_ESSENCE`, 1528 B: `monster_type @+4`,
            // `name @+8..72`, `short_desc @+104..136`, `.ecm @+144..272`,
            // `level @+544`, `hp @+552` (measured against the shipped file).
            catalog.monsters.push(MonsterItem {
                id,
                monster_type: u32_at(record, 4)?,
                name: wide(record, 8, 64).trim().to_string(),
                short_desc: wide(record, 104, 32).trim().to_string(),
                model: path(record, 144, 128),
                level: u32_at(record, 544)?,
                hp: u32_at(record, 552)?,
            });
        }
        58 => {
            // `NPC_ESSENCE`, 852 B: `name @+4..68`, `.ecm @+80..208`,
            // `greeting @+216..728` (measured against the shipped file).
            catalog.npcs.push(NpcItem {
                id,
                name: wide(record, 4, 64).trim().to_string(),
                model: path(record, 80, 128),
                greeting: wide(record, 216, 512).trim().to_string(),
            });
        }
        60 => catalog.face_textures.push(FaceTexture {
            id,
            name: wide(record, 4, 64),
            base: path(record, 68, 128),
            high: path(record, 196, 128),
            part: u32_at(record, 452)?,
            class_mask: u32_at(record, 456)?,
            gender: u32_at(record, 460)?,
            visualize: u32_at(record, 464)?,
            user_data: u32_at(record, 468)?,
            facepill_only: u32_at(record, 472)?,
        }),
        61 => catalog.face_shapes.push(FaceShape {
            id,
            name: wide(record, 4, 64),
            path: path(record, 68, 128),
            part: u32_at(record, 324)?,
            class_mask: u32_at(record, 328)?,
            gender: u32_at(record, 332)?,
            visualize: u32_at(record, 336)?,
            user_data: u32_at(record, 340)?,
            facepill_only: u32_at(record, 344)?,
        }),
        64 => catalog.hair.push(HairItem {
            id,
            name: wide(record, 4, 64),
            skin: path(record, 68, 128),
            model: path(record, 196, 128),
            class_mask: u32_at(record, 452)?,
            gender: u32_at(record, 456)?,
            visualize: u32_at(record, 460)?,
            facepill_only: u32_at(record, 464)?,
        }),
        65 => catalog.moustache.push(ExtraSkin {
            id,
            name: wide(record, 4, 64),
            path: path(record, 68, 128),
            class_mask: u32_at(record, 324)?,
            gender: u32_at(record, 328)?,
            visualize: u32_at(record, 332)?,
            facepill_only: u32_at(record, 336)?,
        }),
        67 => catalog.presets.push(Preset {
            id,
            name: wide(record, 4, 64),
            path: path(record, 68, 128),
            class_mask: u32_at(record, 196)?,
            gender: u32_at(record, 200)?,
        }),
        72 => {
            let class_id = u32_at(record, 68)?;
            let speeds = ClassSpeeds {
                walk: f32_at(record, 96)?,
                run: f32_at(record, 100)?,
                swim: f32_at(record, 104)?,
                fly: f32_at(record, 108)?,
            };
            catalog.class_speeds_by_id.insert(class_id, speeds);
            if class_id < Class::ALL.len() as u32 {
                catalog
                    .class_speeds
                    .insert(Class::ALL[class_id as usize], speeds);
            }
        }
        77 => catalog.faling.push(ExtraSkin {
            id,
            name: wide(record, 4, 64),
            path: path(record, 68, 128),
            class_mask: u32_at(record, 324)?,
            gender: u32_at(record, 328)?,
            visualize: u32_at(record, 332)?,
            facepill_only: u32_at(record, 336)?,
        }),
        83 => {
            catalog.fashion_equip_masks.insert(id, u32_at(record, 68)?);
        }
        84 => {
            let location = i32_at(record, 364)?;
            let Some(slot) = ArmorSlot::from_location(location) else {
                return Ok(());
            };
            catalog.fashion.push(FashionItem {
                id,
                subtype: u32_at(record, 4)?,
                name: wide(record, 12, 64),
                realname: string(record, 76, 32),
                slot,
                equip_location: location,
                required_level: i32_at(record, 372)?,
                item_level: i32_at(record, 368)?,
                dye_count: i32_at(record, 376)?,
                gender: u32_at(record, 388)?,
                id_hair: u32_at(record, 392)?,
                id_hair_texture: u32_at(record, 396)?,
            });
        }
        95 => {
            // Pet type 8781 is Ride. Battle (8782) and Synthesize (8783)
            // pets share this section but are not mount choices.
            if u32_at(record, 4)? == 8781 {
                catalog.mounts.push(MountItem {
                    id,
                    name: wide(record, 8, 64),
                    model: path(record, 72, 128),
                    class_mask: u32_at(record, 328)?,
                    max_level: i32_at(record, 332)?,
                    required_level: i32_at(record, 336)?,
                    speed_a: f32_at(record, 384)?,
                    speed_b: f32_at(record, 388)?,
                    sound_type: u32_at(record, 340)?,
                });
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let raw = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("truncated v27 field at {offset}"))?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}
fn i32_at(bytes: &[u8], offset: usize) -> Result<i32, String> {
    Ok(u32_at(bytes, offset)? as i32)
}
fn f32_at(bytes: &[u8], offset: usize) -> Result<f32, String> {
    let value = f32::from_bits(u32_at(bytes, offset)?);
    if !value.is_finite() {
        return Err(format!("non-finite v27 float at {offset}"));
    }
    Ok(value)
}
fn nul(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]
}
fn string(bytes: &[u8], offset: usize, length: usize) -> String {
    let Some(raw) = bytes.get(offset..offset + length) else {
        return String::new();
    };
    encoding_rs::GBK.decode(nul(raw)).0.into_owned()
}
fn wide(bytes: &[u8], offset: usize, length: usize) -> String {
    let Some(raw) = bytes.get(offset..offset + length) else {
        return String::new();
    };
    let units: Vec<u16> = raw
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}
fn path(bytes: &[u8], offset: usize, length: usize) -> String {
    ecmodel::normalize(&string(bytes, offset, length))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl Cursor<'_> {
    fn bytes(&mut self, length: usize) -> Result<&[u8], String> {
        let end = self
            .pos
            .checked_add(length)
            .ok_or("elements.data overflow")?;
        let result = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated elements.data at {}", self.pos))?;
        self.pos = end;
        Ok(result)
    }
    fn skip(&mut self, length: usize) -> Result<(), String> {
        self.bytes(length).map(|_| ())
    }
    fn u32(&mut self) -> Result<u32, String> {
        u32_at(self.bytes(4)?, 0)
    }
    fn count(&mut self, record_size: usize) -> Result<usize, String> {
        let count = self.u32()? as usize;
        let remaining = self.bytes.len() - self.pos;
        if record_size != 0 && count > remaining / record_size {
            return Err(format!("impossible elements.data record count {count}"));
        }
        Ok(count)
    }
}
fn skip_talk(cursor: &mut Cursor<'_>) -> Result<(), String> {
    let _id = cursor.u32()?;
    cursor.skip(128)?;
    let windows = cursor.count(1)?;
    for _ in 0..windows {
        let _id = cursor.u32()?;
        let _parent = cursor.u32()?;
        let talk_len = cursor.u32()? as usize;
        cursor.skip(talk_len.checked_mul(2).ok_or("talk text overflow")?)?;
        let options = cursor.count(136)?;
        cursor.skip(options.checked_mul(136).ok_or("talk options overflow")?)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Size {
    Fixed(usize),
    ControlTimestamp,
    ControlPlain,
    Talk,
}
use Size::{ControlPlain as Plain, ControlTimestamp as Timestamp, Fixed as F, Talk as T};
const SECTION_SIZES: [Size; 131] = [
    F(84),
    F(68),
    F(356),
    F(1412),
    F(68),
    F(72),
    F(1120),
    F(68),
    F(72),
    F(1164),
    F(68),
    F(68),
    F(376),
    F(68),
    F(68),
    F(368),
    F(68),
    F(364),
    F(68),
    F(624),
    Timestamp,
    F(68),
    F(348),
    F(524),
    F(488),
    F(348),
    F(348),
    F(352),
    F(348),
    F(208),
    F(888),
    F(68),
    F(892),
    F(68),
    F(340),
    F(68),
    F(436),
    F(84),
    F(196),
    F(1528),
    F(72),
    F(1224),
    F(72),
    F(72),
    F(200),
    F(200),
    F(1092),
    F(1092),
    F(644),
    F(584),
    F(72),
    F(460),
    F(328),
    F(72),
    F(68),
    F(1228),
    F(72),
    F(68),
    F(852),
    T,
    F(476),
    F(348),
    F(196),
    F(336),
    F(468),
    F(340),
    F(208),
    F(204),
    F(68),
    F(68),
    F(416),
    F(196),
    F(160),
    F(612),
    F(552),
    F(404),
    F(344),
    F(340),
    F(668),
    F(68),
    F(452),
    F(72),
    F(68),
    F(72),
    F(412),
    F(68),
    F(68),
    F(488),
    F(68),
    F(68),
    F(2412),
    F(292),
    F(68),
    F(344),
    F(68),
    F(480),
    F(628),
    F(360),
    F(344),
    F(480),
    F(344),
    Plain,
    F(148),
    F(1092),
    F(368),
    F(76),
    F(584),
    F(76),
    F(356),
    F(436),
    F(344),
    F(76),
    F(76),
    F(76),
    F(392),
    F(348),
    F(356),
    F(356),
    F(348),
    F(344),
    F(368),
    F(1356),
    F(68),
    F(392),
    F(352),
    F(360),
    F(384),
    F(344),
    F(644),
    F(2116),
    F(1092),
];

#[cfg(test)]
mod tests {
    use super::super::elements_config::{self, TestValue};
    use super::*;

    #[test]
    fn another_elements_revision_is_named_by_its_own_version() {
        // v29 is the RUS 1.4.2 revision; the reader must say so plainly
        // instead of printing a hex word or trying the v27 tables anyway.
        let error = match Catalog::parse_v27(&0x3000_001du32.to_le_bytes()) {
            Ok(_) => panic!("a v29 file must not parse as v27"),
            Err(error) => error,
        };
        assert!(error.contains("v29"), "{error}");
        assert!(error.contains("not the v27 layout"), "{error}");
        assert!(
            !error.contains("0x3000"),
            "family marker is not part of the version: {error}"
        );
        // A file that is not an elements file at all is distinguished from a
        // different revision of one.
        let error = match Catalog::parse_v27(&0x2000_001bu32.to_le_bytes()) {
            Ok(_) => panic!("a foreign family word must not parse as v27"),
            Err(error) => error,
        };
        assert!(error.contains("not an elements file"), "{error}");
        assert!(unsupported_layout(ELEMENTS_V27).contains("supported"));
    }

    #[test]
    fn hd_body_prefers_the_simplified_skin_over_the_empty_placeholder() {
        // The unsuffixed HD body SKI is an empty placeholder in the client; the
        // body geometry is in the simplified file, so it must come first.
        assert_eq!(
            Class::Blademaster.hd_body_skin_candidates(Gender::Male),
            vec![
                "models2/players/形象/通用高模/武侠男/躯干/武侠男简化.ski".to_owned(),
                "models2/players/形象/通用高模/武侠男/躯干/武侠男.ski".to_owned(),
            ]
        );
    }

    #[test]
    fn hd_equipment_can_fall_back_to_a_class_prefixed_file() {
        let candidates =
            Class::Blademaster.hd_equipment_skin_candidates(Gender::Male, "默认上衣", 0);
        assert!(candidates
            .contains(&"models2/players/装备/男/默认上衣/武侠男默认上衣一级.ski".to_owned()));
        assert!(candidates
            .iter()
            .any(|path| path.contains("男通用默认上衣一级.ski")));
    }

    #[test]
    fn newer_classes_use_their_numbered_head_skins() {
        // Ships 剑灵男头1.ski ... 剑灵男头5.ski, not 剑灵男头.ski.
        for (class, gender, path) in [
            (
                Class::Seeker,
                Gender::Male,
                "models/players/形象/剑灵男/头/剑灵男头1.ski",
            ),
            (
                Class::Mystic,
                Gender::Female,
                "models/players/形象/魅灵女/头/魅灵女头1.ski",
            ),
            (
                Class::Duskblade,
                Gender::Male,
                "models/players/形象/夜影男/头/夜影男头1.ski",
            ),
            (
                Class::Stormbringer,
                Gender::Female,
                "models/players/形象/月仙女/头/月仙女头1.ski",
            ),
            (
                Class::Bard,
                Gender::Male,
                "models/players/形象/琴剑男/头/琴剑男头1.ski",
            ),
        ] {
            assert_eq!(class.head_skin(gender, 0), path);
        }
        // Edgerunner and Technician keep one unnumbered head file.
        assert_eq!(
            Class::Edgerunner.head_skin(Gender::Male, 0),
            "models/players/形象/羽锋男/头/羽锋男头.ski"
        );
        assert_eq!(
            Class::Technician.head_skin(Gender::Female, 0),
            "models/players/形象/神机女/头/神机女头.ski"
        );
        // Bard bodies are numbered like their heads: bodyID 2 uses 琴剑男3.ski
        // and 琴剑男头3.ski. Blood Spirit keeps its single unnumbered body.
        assert!(Class::Bard.numbered_body());
        assert_eq!(
            Class::Bard.body_skin(Gender::Male, 2),
            "models/players/形象/琴剑男/躯干/琴剑男3.ski"
        );
        assert_eq!(
            Class::Bard.body_model(Gender::Male),
            "models/players/形象/琴剑男/躯干/琴剑男ex.ecm"
        );
        assert!(!Class::BloodSpirit.numbered_body());
        assert_eq!(
            Class::BloodSpirit.body_skin(Gender::Male, 1),
            "models/players/形象/血灵男/躯干/血灵男.ski"
        );
    }

    #[test]
    fn a_gender_the_class_does_not_allow_uses_its_native_folder() {
        // A mis-paired call must name the class's own folder, not panic.
        assert_eq!(Class::Venomancer.body_folder(Gender::Male), "妖精");
        assert_eq!(Class::Edgerunner.body_folder(Gender::Female), "羽锋男");
        assert_eq!(
            Class::Edgerunner.hd_body_model(Gender::Female),
            "models2/players/形象/通用高模/羽锋男/躯干/羽锋男.ecm"
        );
    }

    #[test]
    fn authentic_paths_keep_class_specific_and_shared_assets_distinct() {
        assert_eq!(
            Class::Blademaster.body_skin(Gender::Female, 0),
            "models/players/形象/武侠女/躯干/武侠女.ski"
        );
        assert_eq!(
            Class::Wizard.body_model(Gender::Male),
            "models/players/形象/法师男/躯干/法师男.ecm"
        );
        assert_eq!(
            Class::Blademaster.head_skin(Gender::Male, 0),
            "models/players/形象/武侠男/头/武侠男头.ski"
        );
        assert_eq!(
            Class::Psychic.head_skin(Gender::Male, 3),
            "models/players/形象/巫师男/头/巫师男头4.ski"
        );
        assert_eq!(
            Class::Barbarian
                .default_armor_skin(Gender::Male, ArmorSlot::Upper)
                .unwrap(),
            "models/players/装备/男/默认上衣/妖兽默认上衣一级.ski"
        );
        assert_eq!(
            Class::Cleric.face_asset(Gender::Female, 0, "bon"),
            "models/face/羽灵女标准脸/羽灵女标准脸.bon"
        );
        for (class, index, folder) in [
            (Class::Seeker, 8, "剑灵男"),
            (Class::Mystic, 9, "魅灵男"),
            (Class::Duskblade, 10, "夜影男"),
            (Class::Stormbringer, 11, "月仙男"),
        ] {
            assert_eq!(class.index(), index);
            assert_eq!(
                class.default_ini(Gender::Male),
                format!("userdata/character/character{index}0.ini")
            );
            assert_eq!(
                class.body_model(Gender::Male),
                format!("models/players/形象/{folder}/躯干/{folder}.ecm")
            );
            assert_eq!(
                class.face_asset(Gender::Male, 0, "ski"),
                format!("models/face/{folder}标准脸/{folder}标准脸.ski")
            );
        }
    }
    #[test]
    fn parses_authentic_v27_to_the_exact_last_byte() {
        let path = std::path::Path::new("google_drive/pw142/element/data/elements.data");
        if !path.exists() {
            crate::pck::corpus_file_absent(&path);
            return;
        }
        let bytes = std::fs::read(path).unwrap();
        let catalog = Catalog::parse_v27(&bytes).unwrap();
        assert_eq!(catalog.weapons.len(), 2020);
        assert_eq!(catalog.armor.len(), 1649);
        assert_eq!(catalog.face_textures.len(), 184);
        assert_eq!(catalog.face_shapes.len(), 78);
        assert_eq!(catalog.hair.len(), 185);
        assert_eq!(catalog.fashion.len(), 724);
        assert_eq!(catalog.presets.len(), 180);
        assert_eq!(catalog.flights.len(), 363);
        assert_eq!(
            catalog
                .flights
                .iter()
                .filter(|item| item.mode == FlightMode::FlySword)
                .count(),
            190
        );
        assert_eq!(
            catalog
                .flights
                .iter()
                .filter(|item| item.mode == FlightMode::Wing)
                .count(),
            173
        );
        assert_eq!(catalog.mounts.len(), 64);
        assert_eq!(catalog.class_speeds.len(), 8);
        // Population templates: `NPC_ESSENCE` (§58) and `MONSTER_ESSENCE` (§39).
        assert_eq!(catalog.npcs.len(), 2_838);
        assert_eq!(catalog.monsters.len(), 4_208);
        let apothecary = catalog.npc(2109).unwrap();
        assert_eq!(apothecary.name, "Apothecary Cheng");
        assert_eq!(apothecary.model, "models/npcs/npc/男npc4/男npc4.ecm");
        assert!(apothecary.greeting.starts_with("The apothecary's approach"));
        let tauroc = catalog.monster(986).unwrap();
        assert_eq!(tauroc.name, "Tauroc Valorian");
        assert_eq!(tauroc.short_desc, "+WT-ER");
        assert_eq!(tauroc.level, 48);
        assert_eq!(tauroc.hp, 11_983);
        assert!(tauroc.model.ends_with("暴牙牛士兵.ecm"));
        let flight = catalog.flight(2093).unwrap();
        assert_eq!(flight.mode, FlightMode::FlySword);
        assert_eq!(flight.normal_speed, (1.2, 1.5));
        assert_eq!(flight.rush_speed, Some((4.0, 4.5)));
        let wing = catalog.flight(2096).unwrap();
        assert_eq!(wing.mode, FlightMode::Wing);
        assert_eq!(wing.rush_speed, None);
        let mount = catalog.mount(9061).unwrap();
        assert_eq!(mount.required_level, 40);
        assert_eq!(mount.speed_a, 8.0);
        assert!(mount.has_loadable_model());
        assert!(!catalog.mount(8784).unwrap().has_loadable_model());
        assert!(!catalog
            .mount_options(Class::Blademaster)
            .iter()
            .any(|item| item.id == 8784));
        for class in Class::ALL {
            assert_eq!(catalog.speeds(class).unwrap().fly, 5.0);
        }
        let preset = catalog.presets.iter().find(|item| item.id == 769).unwrap();
        assert_eq!(preset.name, "Exotic");
        assert!(preset.path.ends_with("羽灵女异域1.ini"));
        assert!(catalog.face_shape(117).is_none());
        assert!(catalog.face_shape(126).is_none());
        assert!(catalog.face_texture(106).is_none());
        assert!(catalog.face_texture(15776).is_none());
        assert!(catalog.face_texture(100).is_some());
    }
    fn put_i32(record: &mut [u8], offset: usize, value: i32) {
        record[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_f32(record: &mut [u8], offset: usize, value: f32) {
        record[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_wide(record: &mut [u8], offset: usize, size: usize, value: &str) {
        for (index, unit) in value.encode_utf16().take(size / 2).enumerate() {
            let start = offset + index * 2;
            record[start..start + 2].copy_from_slice(&unit.to_le_bytes());
        }
    }

    fn put_gbk(record: &mut [u8], offset: usize, size: usize, value: &str) {
        let bytes = value.as_bytes();
        let count = bytes.len().min(size);
        record[offset..offset + count].copy_from_slice(&bytes[..count]);
    }

    fn versioned_mount_and_flight(version: u32) -> Catalog {
        let (
            pet_size,
            pet_speed,
            flight_size,
            flight_model2,
            flight_level,
            flight_speed,
            class_size,
        ) = if version == 7 {
            (476, 380, 516, None, 464, 468, 160)
        } else {
            (684, 384, 776, Some(196), 592, 596, 208)
        };

        let mut pet = vec![0; pet_size];
        put_i32(&mut pet, 0, 500);
        put_i32(&mut pet, 4, 8781);
        put_wide(&mut pet, 8, 64, "Test mount");
        put_gbk(&mut pet, 72, 128, "models/test_mount.ecm");
        put_i32(&mut pet, 328, Class::Blademaster.bit() as i32);
        put_i32(&mut pet, 332, 50);
        put_i32(&mut pet, 336, 1);
        if version != 7 {
            put_i32(&mut pet, 340, 2);
        }
        put_f32(&mut pet, pet_speed, 8.0);
        put_f32(&mut pet, pet_speed + 4, 0.25);

        let mut flight = vec![0; flight_size];
        put_i32(&mut flight, 0, 600);
        put_wide(&mut flight, 4, 64, "Test flight");
        put_gbk(&mut flight, 68, 128, "models/test_flight.ecm");
        if let Some(offset) = flight_model2 {
            put_gbk(&mut flight, offset, 128, "models/test_flight_alt.ecm");
        }
        put_i32(&mut flight, flight_level, 1);
        put_f32(&mut flight, flight_speed, 1.0);
        put_f32(&mut flight, flight_speed + 4, 1.5);
        put_f32(&mut flight, flight_speed + 8, 2.0);
        put_f32(&mut flight, flight_speed + 12, 2.5);
        put_f32(&mut flight, flight_speed + 16, 30.0);
        put_f32(&mut flight, flight_speed + 20, 40.0);
        put_f32(&mut flight, flight_speed + 24, 0.5);
        put_i32(&mut flight, flight_speed + 28, 0);
        put_i32(
            &mut flight,
            flight_speed + 32,
            Class::Blademaster.bit() as i32,
        );

        let mut class = vec![0; class_size];
        put_i32(&mut class, 68, Class::Blademaster.index() as i32);
        put_f32(&mut class, 96, 1.25);
        put_f32(&mut class, 100, 5.25);
        put_f32(&mut class, 104, 3.0);
        put_f32(&mut class, 108, 5.0);

        let bytes = elements_layout::synthetic_file(
            version,
            &[
                ("PET_ESSENCE", vec![pet]),
                ("FLYSWORD_ESSENCE", vec![flight]),
                ("CHARRACTER_CLASS_CONFIG", vec![class]),
            ],
        );
        Catalog::parse(&bytes).expect("synthetic versioned catalog")
    }

    #[test]
    fn parses_old_v7_mounts_flights_and_class_speeds() {
        let catalog = versioned_mount_and_flight(7);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].name, "Test mount");
        assert_eq!(catalog.mounts[0].sound_type, 0);
        assert_eq!(catalog.mounts[0].speed_a, 8.0);
        assert_eq!(catalog.flight_options(Class::Blademaster).len(), 1);
        assert_eq!(catalog.flights[0].normal_speed, (1.0, 1.5));
        assert_eq!(catalog.flights[0].rush_speed, Some((2.0, 2.5)));
        assert_eq!(catalog.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn parses_v156_mounts_flights_and_class_speeds() {
        let catalog = versioned_mount_and_flight(156);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].sound_type, 2);
        assert_eq!(catalog.mounts[0].model, "models/test_mount.ecm");
        assert_eq!(catalog.flight_options(Class::Blademaster).len(), 1);
        assert_eq!(
            catalog.flights[0].secondary_model,
            "models/test_flight_alt.ecm"
        );
        assert_eq!(catalog.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn dispatches_all_known_layout_versions() {
        for version in [7, 156, 159] {
            let bytes = elements_layout::synthetic_file(version, &[]);
            assert!(Catalog::parse(&bytes).is_ok(), "v{version}");
        }
    }

    fn configured_mount_and_flight(version: u32, variant: &str, old_fields: bool) -> Catalog {
        let mut pet_values = vec![
            ("ID", TestValue::Int(500)),
            ("id_type", TestValue::Int(8781)),
            ("Name", TestValue::Text("Test mount")),
            ("file_model", TestValue::Text("models/test_mount.ecm")),
            (
                "character_combo_id",
                TestValue::Int(i64::from(Class::Blademaster.bit())),
            ),
            ("level_max", TestValue::Int(50)),
            ("level_require", TestValue::Int(1)),
            ("speed_a", TestValue::Float(8.0)),
            ("speed_b", TestValue::Float(0.25)),
        ];
        if !old_fields {
            pet_values.push(("pet_snd_type", TestValue::Int(2)));
        }
        let pet = elements_config::synthetic_record(version, variant, "PET_ESSENCE", &pet_values)
            .unwrap();

        let mut flight_values = vec![
            ("ID", TestValue::Int(600)),
            ("Name", TestValue::Text("Test flight")),
            ("file_model", TestValue::Text("models/test_flight.ecm")),
            ("require_player_level_min", TestValue::Int(1)),
            ("speed_increase_min", TestValue::Float(1.0)),
            ("speed_increase_max", TestValue::Float(1.5)),
            ("speed_rush_increase_min", TestValue::Float(2.0)),
            ("speed_rush_increase_max", TestValue::Float(2.5)),
            ("time_max_min", TestValue::Float(30.0)),
            ("time_max_max", TestValue::Float(40.0)),
            ("time_increase_per_element", TestValue::Float(0.5)),
            ("fly_mode", TestValue::Int(0)),
            (
                "character_combo_id",
                TestValue::Int(i64::from(Class::Blademaster.bit())),
            ),
        ];
        if matches!(version, 127 | 190) {
            flight_values.push(("file_model2", TestValue::Text("models/test_flight_alt.ecm")));
        }
        let flight =
            elements_config::synthetic_record(version, variant, "FLYSWORD_ESSENCE", &flight_values)
                .unwrap();

        let class = elements_config::synthetic_record(
            version,
            variant,
            "CHARRACTER_CLASS_CONFIG",
            &[
                (
                    "character_class_id",
                    TestValue::Int(Class::Blademaster.index() as i64),
                ),
                ("walk_speed", TestValue::Float(1.25)),
                ("run_speed", TestValue::Float(5.25)),
                ("swim_speed", TestValue::Float(3.0)),
                ("fly_speed", TestValue::Float(5.0)),
            ],
        )
        .unwrap();

        let bytes = elements_config::synthetic_file(
            version,
            variant,
            &[
                ("PET_ESSENCE", vec![pet]),
                ("FLYSWORD_ESSENCE", vec![flight]),
                ("CHARRACTER_CLASS_CONFIG", vec![class]),
            ],
        )
        .unwrap();
        Catalog::parse(&bytes).expect("configured synthetic catalog")
    }

    #[test]
    fn parses_v70_mounts_flights_and_class_speeds_from_client_schema() {
        let catalog = configured_mount_and_flight(70, "PW_1.4.6_v70", false);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].name, "Test mount");
        assert_eq!(catalog.mounts[0].sound_type, 2);
        assert_eq!(catalog.mounts[0].speed_a, 8.0);
        assert_eq!(catalog.flight_options(Class::Blademaster).len(), 1);
        assert_eq!(catalog.flights[0].normal_speed, (1.0, 1.5));
        assert_eq!(catalog.flights[0].rush_speed, Some((2.0, 2.5)));
        assert!(catalog.flights[0].secondary_model.is_empty());
        assert_eq!(catalog.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn parses_v10_1_3_1_catalogue_records_from_its_bundled_schema() {
        let catalog = configured_mount_and_flight(10, "PW_1.3.1_v10", false);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].name, "Test mount");
        assert_eq!(catalog.mounts[0].sound_type, 2);
        assert_eq!(catalog.flights.len(), 1);
        assert_eq!(catalog.flight_options(Class::Blademaster).len(), 1);
        assert_eq!(catalog.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn parses_v6_catalog_when_optional_newer_fields_are_absent() {
        let catalog = configured_mount_and_flight(6, "PW_1.2.4_v6", true);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].sound_type, 0);
        assert_eq!(catalog.flights.len(), 1);
        assert!(catalog.flights[0].secondary_model.is_empty());

        let fashion = elements_config::synthetic_record(
            6,
            "PW_1.2.4_v6",
            "FASHION_ESSENCE",
            &[
                ("ID", TestValue::Int(501)),
                ("id_sub_type", TestValue::Int(1)),
                ("Name", TestValue::Text("Legacy fashion")),
                ("realname", TestValue::Text("Legacy fashion")),
                ("equip_location", TestValue::Int(1)),
                ("level", TestValue::Int(1)),
                ("require_level", TestValue::Int(1)),
                ("gender", TestValue::Int(0)),
            ],
        )
        .unwrap();
        let bytes = elements_config::synthetic_file(
            6,
            "PW_1.2.4_v6",
            &[("FASHION_ESSENCE", vec![fashion])],
        )
        .unwrap();
        let catalog = Catalog::parse(&bytes).unwrap();
        assert_eq!(catalog.fashion.len(), 1);
        assert_eq!(catalog.fashion[0].dye_count, 0);
    }

    #[test]
    fn parses_regional_v29_and_v127_client_catalogs() {
        let rus = configured_mount_and_flight(29, "PW_1.4.2_v29", false);
        assert_eq!(rus.mounts[0].name, "Test mount");
        assert_eq!(rus.flights[0].normal_speed, (1.0, 1.5));
        assert!(rus.flights[0].secondary_model.is_empty());

        let later = configured_mount_and_flight(127, "PW_1.5.2_v127", false);
        assert_eq!(later.mounts[0].sound_type, 2);
        assert_eq!(
            later.flights[0].secondary_model,
            "models/test_flight_alt.ecm"
        );
        assert_eq!(later.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn parses_latest_bundled_v190_catalogue_records() {
        let catalog = configured_mount_and_flight(190, "PW_1.5.6_v190", false);
        assert_eq!(catalog.mounts.len(), 1);
        assert_eq!(catalog.mounts[0].sound_type, 2);
        assert_eq!(catalog.flights.len(), 1);
        assert_eq!(
            catalog.flights[0].secondary_model,
            "models/test_flight_alt.ecm"
        );
        assert_eq!(catalog.speeds(Class::Blademaster).unwrap().run, 5.25);
    }

    #[test]
    fn keeps_future_class_ids_from_schema_catalogues() {
        let class = elements_config::synthetic_record(
            190,
            "PW_1.5.6_v190",
            "CHARRACTER_CLASS_CONFIG",
            &[
                ("character_class_id", TestValue::Int(17)),
                ("walk_speed", TestValue::Float(1.75)),
                ("run_speed", TestValue::Float(6.25)),
                ("swim_speed", TestValue::Float(3.5)),
                ("fly_speed", TestValue::Float(5.75)),
            ],
        )
        .unwrap();
        let bytes = elements_config::synthetic_file(
            190,
            "PW_1.5.6_v190",
            &[("CHARRACTER_CLASS_CONFIG", vec![class])],
        )
        .unwrap();
        let catalog = Catalog::parse(&bytes).unwrap();
        assert_eq!(catalog.class_ids(), vec![17]);
        assert_eq!(catalog.additional_class_ids(), vec![17]);
        assert!(catalog.supports_class_id(17));
        assert!(!catalog.supports_class_id(18));
        assert_eq!(catalog.speeds_for_id(17).unwrap().run, 6.25);
        assert_eq!(catalog.class_speeds.len(), 0);
    }

    #[test]
    fn preserves_unknown_v27_class_speed_records_instead_of_rejecting_catalogue() {
        let mut record = vec![0; 160];
        put_i32(&mut record, 68, 17);
        put_f32(&mut record, 96, 1.75);
        put_f32(&mut record, 100, 6.25);
        put_f32(&mut record, 104, 3.5);
        put_f32(&mut record, 108, 5.75);
        let mut catalog = Catalog::default();
        parse_record(72, &record, &mut catalog).unwrap();
        assert_eq!(catalog.speeds_for_id(17).unwrap().run, 6.25);
        assert!(catalog.class_ids().contains(&17));
        assert_eq!(catalog.class_speeds.len(), 0);
    }

    #[test]
    fn starter_item_selection_uses_the_loaded_classes_masks_and_levels() {
        let mut catalog = Catalog::default();
        catalog.weapons = vec![
            WeaponItem {
                id: 900,
                major_type: 1,
                subtype: 1,
                name: "Seeker starter".into(),
                right_model: "models/weapon_seeker.ecm".into(),
                left_model: "0".into(),
                class_mask: Class::Seeker.bit(),
                required_level: 1,
                item_level: 0,
                action_type: 1,
            },
            WeaponItem {
                id: 100,
                major_type: 1,
                subtype: 1,
                name: "Too high level".into(),
                right_model: "models/weapon_bad.ecm".into(),
                left_model: "0".into(),
                class_mask: Class::Seeker.bit(),
                required_level: 10,
                item_level: 0,
                action_type: 1,
            },
            WeaponItem {
                id: 101,
                major_type: 1,
                subtype: 1,
                name: "Wrong class".into(),
                right_model: "models/weapon_wrong.ecm".into(),
                left_model: "0".into(),
                class_mask: Class::Wizard.bit(),
                required_level: 1,
                item_level: 0,
                action_type: 1,
            },
        ];
        catalog.armor.push(ArmorItem {
            id: 901,
            subtype: 1,
            name: "Seeker starter coat".into(),
            realname: "SeekerStarter".into(),
            slot: ArmorSlot::Upper,
            equip_location: 1,
            class_mask: Class::Seeker.bit(),
            required_level: 1,
            item_level: 0,
            id_hair: 0,
            id_hair_texture: 0,
        });
        catalog.armor.push(ArmorItem {
            id: 902,
            subtype: 1,
            name: "Wrong-level coat".into(),
            realname: "WrongLevel".into(),
            slot: ArmorSlot::Upper,
            equip_location: 1,
            class_mask: Class::Seeker.bit(),
            required_level: 10,
            item_level: 0,
            id_hair: 0,
            id_hair_texture: 0,
        });

        assert_eq!(
            catalog.starter_weapon_for_class(Class::Seeker).unwrap().id,
            900
        );
        assert_eq!(
            catalog
                .starter_armor_for_class(Class::Seeker, ArmorSlot::Upper)
                .unwrap()
                .id,
            901
        );
        assert!(catalog
            .starter_armor_for_class(Class::Seeker, ArmorSlot::Foot)
            .is_none());
    }

    #[test]
    fn class_identity_and_masks_cover_known_later_ids_without_fabricating_rigs() {
        assert_eq!(Class::Blademaster.race(), Race::Human);
        assert_eq!(Class::Psychic.race(), Race::Tideborn);
        assert_eq!(class_name_for_id(12), Some("Technician"));
        assert_eq!(class_race_for_id(13), Some(Race::WingedElf));
        assert_eq!(class_name_for_id(16), Some("Blood Spirit / Reaper"));
        assert_eq!(class_name_for_id(17), Some("Azure Dragon"));
        assert_eq!(class_gender_label_for_id(14), Some("Male only"));
        assert!(class_allows_gender_id(12, Gender::Female));
        assert!(!class_allows_gender_id(12, Gender::Male));
        assert!(class_allows_gender_id(13, Gender::Male));
        assert!(!class_allows_gender_id(13, Gender::Female));
        // IDs 0-11 are the compatibility-mask range validated against the
        // bundled item catalogues. Newer 1.8.9 item masks need their own
        // client-specific remapping and are not assumed to be direct shifts.
        assert!(class_mask_allows_id(1 << 11, 11));
        assert!(!class_mask_allows_id(1 << 11, 10));
        assert!(!class_mask_allows_id(u32::MAX, 32));
    }
}
