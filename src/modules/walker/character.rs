//! Real player ECM/SMD/BON/SKI assembly and direct base-action playback.

use super::{
    audio::{
        asset_key, SoundCommand, SoundCue, BODY_CHANNEL, FLIGHT_CHANNEL, MOUNT_CHANNEL,
        WEAPON_CHANNEL,
    },
    gfx::CharacterGfx,
    physics::Body,
};
use crate::{
    ecmodel,
    model_asset::{ModelAsset, PosedMesh},
    modules::designer::{
        assembly::{
            Character as Assembly, CharacterMeshes, CharacterPose, TravelAnimation, TravelState,
        },
        assets::Assets,
        catalog::{class_mask_allows_id, ArmorSlot, Class, FlightMode, Gender},
        customize::CharacterDesign,
    },
};
use glam::{Mat4, Vec3};

const HEAD_EYE_OFFSET: f32 = 0.075;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Motion {
    Stand,
    Run,
    Swim,
    WaterIdle,
    JumpStart,
    JumpLoop,
    Land,
    RideStand,
    RideRun,
    RideJumpStart,
    RideJumpLoop,
    RideLand,
    FlyTakeoff,
    FlyHover,
    FlyForward,
    FlyDescendHigh,
    FlyDescendLow,
    FlyLand,
}

fn hides_soulsphere(motion: Motion) -> bool {
    matches!(motion, Motion::JumpStart | Motion::JumpLoop | Motion::Land)
}

#[derive(Default)]
struct FlightActionSet {
    takeoff: Option<usize>,
    hover: Option<usize>,
    forward: Option<usize>,
    descend_high: Option<usize>,
    descend_low: Option<usize>,
    land: Option<usize>,
}

fn flight_model_stem(model_path: &str) -> &str {
    match std::path::Path::new(model_path)
        .file_stem()
        .and_then(|name| name.to_str())
    {
        Some(stem) => stem,
        None => {
            eprintln!(
                "[Walker] flight model path {model_path:?} has no usable file stem; trying generic action names"
            );
            ""
        }
    }
}

impl FlightActionSet {
    fn body(
        combined: &[ecmodel::CombinedAction],
        actions: &[ecmodel::Action],
        mode: FlightMode,
    ) -> Self {
        let prefix = match mode {
            FlightMode::Wing => "翅膀",
            FlightMode::FlySword | FlightMode::DoubleWheel => "飞剑",
        };
        let named = |name: &str| resolve_action_first_base(combined, actions, name);
        let pick = |suffixes: &[&str], generic: &[&str]| {
            suffixes
                .iter()
                .find_map(|suffix| named(&format!("{prefix}{suffix}")))
                .or_else(|| generic.iter().find_map(|suffix| named(suffix)))
        };
        Self {
            takeoff: pick(&["起飞_通用", "起飞"], &["起飞_通用", "起飞"]),
            hover: pick(&["悬停_通用", "悬停"], &["悬停_通用", "悬停"]),
            forward: pick(&["前进_通用", "前进"], &["前进_通用", "前进"]),
            descend_high: pick(
                &["高空下降_通用", "高空下降"],
                &["高空下降_通用", "高空下降"],
            ),
            descend_low: pick(
                &["低空下降_通用", "低空下降"],
                &["低空下降_通用", "低空下降"],
            ),
            land: pick(&["落地_通用", "落地"], &["落地_通用", "落地"]),
        }
    }

    fn child(
        combined: &[ecmodel::CombinedAction],
        actions: &[ecmodel::Action],
        mode: FlightMode,
        model_path: &str,
    ) -> Self {
        let no_combined = &[];
        match mode {
            FlightMode::Wing => {
                let stem = flight_model_stem(model_path);
                let prefixes = &[stem, ""];
                Self {
                    takeoff: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &["_起飞", "起飞", "展开"],
                    ),
                    hover: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &["_飞行悬停", "飞行悬停", "_悬停", "悬停"],
                    ),
                    forward: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &["_飞行前进", "飞行前进", "_前进", "前进"],
                    ),
                    descend_high: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &["_高空下降", "高空下降"],
                    ),
                    descend_low: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &[
                            "_地空下降",
                            "地空下降",
                            "_飞行下降",
                            "飞行下降",
                            "_低空下降",
                            "低空下降",
                        ],
                    ),
                    land: find_prefixed(
                        no_combined,
                        actions,
                        prefixes,
                        &["_飞行落地", "飞行落地", "_落地", "落地"],
                    ),
                }
            }
            FlightMode::DoubleWheel => {
                // Double-wheel feet rename their base clips per foot
                // (右脚飞行 / 左脚悬停) and expose the shared combined names
                // 飞行/悬停/起飞/降落 in the ECM action namespace.
                let stem = flight_model_stem(model_path);
                let base_fly = format!("{stem}飞行");
                let base_hover = format!("{stem}悬停");
                Self {
                    takeoff: find_action(
                        combined,
                        actions,
                        &["起飞", &base_fly, "飞剑静止", "飞剑悬停"],
                    ),
                    hover: find_action(combined, actions, &["悬停", &base_hover, "飞剑悬停"]),
                    forward: find_action(combined, actions, &["飞行", &base_fly, "飞剑前进"]),
                    descend_high: find_action(combined, actions, &["高空下降", "飞剑高空下降"]),
                    descend_low: find_action(
                        combined,
                        actions,
                        &["低空下降", "地空下降", "飞剑低空下降"],
                    ),
                    land: find_action(combined, actions, &["降落", "落地", "飞剑静止", "飞剑悬停"]),
                }
            }
            FlightMode::FlySword => Self {
                takeoff: find_action(no_combined, actions, &["飞剑静止", "飞剑悬停"]),
                hover: find_action(no_combined, actions, &["飞剑悬停"]),
                forward: find_action(no_combined, actions, &["飞剑前进"]),
                descend_high: find_action(no_combined, actions, &["飞剑高空下降"]),
                descend_low: find_action(no_combined, actions, &["飞剑低空下降"]),
                land: find_action(no_combined, actions, &["飞剑静止", "飞剑悬停"]),
            },
        }
    }

    fn get(&self, motion: Motion) -> Option<usize> {
        match motion {
            Motion::FlyTakeoff => self.takeoff,
            Motion::FlyHover => self.hover,
            Motion::FlyForward => self.forward,
            Motion::FlyDescendHigh => self.descend_high,
            Motion::FlyDescendLow => self.descend_low,
            Motion::FlyLand => self.land,
            _ => None,
        }
    }

    fn warnings(&self, label: &str) -> Vec<String> {
        let mut warnings = Vec::new();
        for (name, present) in [
            ("takeoff", self.takeoff),
            ("hover", self.hover),
            ("forward", self.forward),
            ("high descent", self.descend_high),
            ("low descent", self.descend_low),
            ("landing", self.land),
        ] {
            if present.is_none() {
                warnings.push(format!(
                    "No authored {label} {name} action was found; that state uses the bind pose."
                ));
            }
        }
        warnings
    }
}

#[derive(Default)]
struct MountActionSet {
    stand: Option<usize>,
    run: Option<usize>,
    jump_start: Option<usize>,
    jump_loop: Option<usize>,
    land: Option<usize>,
}

impl MountActionSet {
    fn new(combined: &[ecmodel::CombinedAction], actions: &[ecmodel::Action]) -> Self {
        // CECNPC's base run/walk names are resolved by CECModel through the
        // combined-action namespace first. Several Ride pets only have
        // 快速移动 there, with a direct base clip named 奔跑. Keep the existing
        // single-base restriction, then fall back to the literal direct clip
        // for multi-base standing variations rather than dropping animation.
        let resolve = |name| {
            find_action(combined, actions, &[name]).or_else(|| find_action(&[], actions, &[name]))
        };
        let stand = resolve("站立");
        let run = resolve("快速移动");
        let jump_start = resolve("跳跃起").or(stand).or(run);
        let jump_loop = resolve("跳跃循环").or(run).or(stand);
        let land = resolve("跳跃落").or(stand).or(run);
        Self {
            stand,
            run,
            jump_start,
            jump_loop,
            land,
        }
    }
}

fn find_action_index(actions: &[ecmodel::Action], name: &str) -> Option<usize> {
    actions
        .iter()
        .position(|action| action.name == name)
        .or_else(|| {
            let prefixed = format!("ex_{name}");
            actions.iter().position(|action| action.name == prefixed)
        })
}

fn resolve_action(
    combined: &[ecmodel::CombinedAction],
    actions: &[ecmodel::Action],
    wanted: &str,
) -> Option<usize> {
    if let Some(combined) = combined.iter().find(|action| action.name == wanted) {
        // These locomotion states are single-base native actions. Do not
        // flatten a multi-stage action or substitute a broken binding variant.
        let [base] = combined.bases.as_slice() else {
            return None;
        };
        return find_action_index(actions, &base.name);
    }
    find_action_index(actions, wanted)
}

/// Flight loops can layer a second base clip (for example a leg-kick overlay)
/// onto the main loop. The first base is the looping body clip; play that
/// instead of rejecting the whole flight action and falling back to bind pose.
fn resolve_action_first_base(
    combined: &[ecmodel::CombinedAction],
    actions: &[ecmodel::Action],
    wanted: &str,
) -> Option<usize> {
    if let Some(combined) = combined.iter().find(|action| action.name == wanted) {
        let base = combined.bases.first()?;
        return find_action_index(actions, &base.name);
    }
    find_action_index(actions, wanted)
}

fn find_action(
    combined: &[ecmodel::CombinedAction],
    actions: &[ecmodel::Action],
    names: &[&str],
) -> Option<usize> {
    names
        .iter()
        .find_map(|wanted| resolve_action(combined, actions, wanted))
}

fn find_prefixed(
    combined: &[ecmodel::CombinedAction],
    actions: &[ecmodel::Action],
    prefixes: &[&str],
    suffixes: &[&str],
) -> Option<usize> {
    for suffix in suffixes {
        for prefix in prefixes {
            let name = format!("{prefix}{suffix}");
            if let Some(action) = resolve_action(combined, actions, &name) {
                return Some(action);
            }
        }
    }
    None
}

struct ActionSet {
    stand: Option<usize>,
    run: Option<usize>,
    swim: Option<usize>,
    water_idle: Option<usize>,
    jump_start: Option<usize>,
    jump_loop: Option<usize>,
    land: Option<usize>,
    ride_stand: Option<usize>,
    ride_run: Option<usize>,
    ride_jump_start: Option<usize>,
    ride_jump_loop: Option<usize>,
    ride_land: Option<usize>,
    wing: FlightActionSet,
    sword: FlightActionSet,
}

impl ActionSet {
    fn new(
        combined: &[ecmodel::CombinedAction],
        actions: &[ecmodel::Action],
    ) -> (Self, Vec<String>) {
        let mut set = Self {
            stand: find_action(
                combined,
                actions,
                &["站立_通用", "站立_空手", "站立_徒手", "站立_法宝", "站立"],
            ),
            run: find_action(
                combined,
                actions,
                &[
                    "奔跑_通用",
                    "跑步_通用",
                    "奔跑_空手",
                    "跑步_空手",
                    "跑_空手",
                    "奔跑_法宝",
                    "奔跑",
                    "跑步",
                ],
            ),
            swim: find_action(combined, actions, &["游动_通用"]),
            water_idle: find_action(combined, actions, &["水中漂浮_通用"]),
            jump_start: find_action(
                combined,
                actions,
                &["起跳_通用", "起跳_空手", "跳跃开始", "起跳"],
            ),
            jump_loop: find_action(
                combined,
                actions,
                &[
                    "跳跃空中循环_通用",
                    "跳跃_空手",
                    "空中_空手",
                    "跳跃",
                    "空中",
                ],
            ),
            land: find_action(
                combined,
                actions,
                &["跳跃落地_通用", "落地_空手", "跳跃结束", "落地"],
            ),
            ride_stand: find_action(combined, actions, &["站立_骑乘_通用"]),
            ride_run: find_action(combined, actions, &["奔跑_骑乘_通用"]),
            ride_jump_start: find_action(combined, actions, &["起跳_骑乘_通用"]),
            ride_jump_loop: find_action(combined, actions, &["跳跃空中循环_骑乘_通用"]),
            ride_land: find_action(combined, actions, &["跳跃落地_骑乘_通用"]),
            wing: FlightActionSet::body(combined, actions, FlightMode::Wing),
            sword: FlightActionSet::body(combined, actions, FlightMode::FlySword),
        };
        // Nightshade and several newer rigs omit the dedicated `*_骑乘` jump
        // clips. Fall back to their authored unarmed jump clips instead of
        // forcing the bind pose (T-pose) while jumping on a mount.
        set.ride_jump_start = set.ride_jump_start.or(set.jump_start);
        set.ride_jump_loop = set.ride_jump_loop.or(set.jump_loop);
        set.ride_land = set.ride_land.or(set.land);
        let mut warnings = Vec::new();
        for (name, present) in [
            ("stand", set.stand),
            ("run", set.run),
            ("jump start", set.jump_start),
            ("jump loop", set.jump_loop),
            ("landing", set.land),
        ] {
            if present.is_none() {
                warnings.push(format!(
                    "No authored unarmed {name} base action was found; that state uses the bind pose."
                ));
            }
        }
        (set, warnings)
    }

    fn get(&self, motion: Motion) -> Option<usize> {
        match motion {
            Motion::Stand => self.stand,
            Motion::Run => self.run,
            Motion::Swim => self.swim,
            Motion::WaterIdle => self.water_idle,
            Motion::JumpStart => self.jump_start,
            Motion::JumpLoop => self.jump_loop,
            Motion::Land => self.land,
            Motion::RideStand => self.ride_stand,
            Motion::RideRun => self.ride_run,
            Motion::RideJumpStart => self.ride_jump_start,
            Motion::RideJumpLoop => self.ride_jump_loop,
            Motion::RideLand => self.ride_land,
            _ => None,
        }
    }

    fn flight(&self, mode: FlightMode) -> &FlightActionSet {
        match mode {
            FlightMode::Wing => &self.wing,
            FlightMode::FlySword | FlightMode::DoubleWheel => &self.sword,
        }
    }
}

struct SoulsphereActionSet {
    stand: Option<usize>,
    run: Option<usize>,
    wing: FlightActionSet,
}

impl SoulsphereActionSet {
    fn new(
        combined: &[ecmodel::CombinedAction],
        actions: &[ecmodel::Action],
        gender: Gender,
    ) -> Self {
        let suffix = match gender {
            Gender::Male => "_男",
            Gender::Female => "_女",
        };
        let action = |stem: &str| {
            let name = format!("{stem}{suffix}");
            resolve_action(combined, actions, &name)
        };
        Self {
            stand: action("站立"),
            run: action("奔跑"),
            wing: FlightActionSet {
                takeoff: action("翅膀起飞"),
                hover: action("翅膀悬停"),
                forward: action("翅膀前进"),
                descend_high: action("翅膀高空下降"),
                descend_low: action("翅膀低空下降"),
                land: action("翅膀落地"),
            },
        }
    }
}

struct FlightPlayback {
    actions: FlightActionSet,
    player: ClipPlayer,
}

#[derive(Clone, Debug)]
struct ActionSound {
    start: u32,
    end: Option<u32>,
    once: bool,
    fired: bool,
    expired: bool,
    cue: SoundCue,
}

fn event_field<'a>(event: &'a ecmodel::EcmEvent, key: &str) -> Option<&'a str> {
    event
        .fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
}

fn event_number<T: std::str::FromStr>(event: &ecmodel::EcmEvent, key: &str, default: T) -> T {
    event_field(event, key)
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Resolve SFX belonging to the exact single-base combined action selected for
/// a direct clip. Ambiguous multi-binding clips stay silent rather than playing
/// another action's sounds. Event timestamps are translated from the combined
/// timeline into the SMD clip's absolute millisecond clock.
fn action_sounds(
    descriptor: &ecmodel::EcModel,
    actions: &[ecmodel::Action],
    action: Option<usize>,
    clip_start: u32,
    clip_end: u32,
    channel: u8,
) -> Vec<ActionSound> {
    let Some(action) = action else {
        return Vec::new();
    };
    let Some(clip) = actions.get(action) else {
        return Vec::new();
    };
    let bindings = descriptor
        .actions
        .iter()
        .filter(|combined| {
            let [base] = combined.bases.as_slice() else {
                return false;
            };
            base.name == clip.name
        })
        .collect::<Vec<_>>();
    if bindings.len() > 1 {
        return Vec::new();
    }
    let binding = bindings.first().copied();
    if binding.is_none()
        && descriptor
            .actions
            .iter()
            .any(|combined| combined.name == clip.name)
    {
        return Vec::new();
    }
    let binding_name = binding.map_or(clip.name.as_str(), |combined| combined.name.as_str());
    let base_start = binding
        .and_then(|combined| combined.bases[0].start_ms)
        .unwrap_or(0);
    let mut sounds = Vec::new();
    for (event_index, event) in descriptor.events.iter().enumerate() {
        if event.kind != 101 || event.action.as_deref() != Some(binding_name) {
            continue;
        }
        let start = event_number::<i64>(event, "StartTime", 0) - base_start as i64;
        if start < 0 || start > (clip_end - clip_start) as i64 {
            continue;
        }
        let start = clip_start + start as u32;
        let span = event_number::<i64>(event, "TimeSpan", -1);
        let end = (span >= 0).then(|| start.saturating_add(span.min(u32::MAX as i64) as u32));
        let paths = event
            .fields
            .iter()
            .filter(|(name, _)| name == "FxFilePath")
            .filter_map(|(_, path)| asset_key(path))
            .collect::<Vec<_>>();
        if paths.is_empty() {
            continue;
        }
        let legacy_volume = event_number::<u32>(event, "Volume", 100);
        let volume_min = event_number::<u32>(event, "VolMin", legacy_volume).min(100);
        let volume_max = event_number::<u32>(event, "VolMax", legacy_volume).min(100);
        let (volume_min, volume_max) = if volume_min <= volume_max {
            (volume_min, volume_max)
        } else {
            (volume_max, volume_min)
        };
        let pitch_min = event_number::<f32>(event, "PitchMin", 0.);
        let pitch_max = event_number::<f32>(event, "PitchMax", 0.);
        if !pitch_min.is_finite() || !pitch_max.is_finite() {
            continue;
        }
        let percent = event_number::<f32>(event, "PercentStart", 1.);
        if !percent.is_finite() {
            continue;
        }
        sounds.push(ActionSound {
            start,
            end,
            once: event_number::<i32>(event, "Once", 0) != 0,
            fired: false,
            expired: false,
            cue: SoundCue {
                channel,
                event: (action as u64) << 32 | event_index as u64,
                paths,
                volume_min,
                volume_max,
                pitch_min: pitch_min.min(pitch_max).clamp(-12.0, 12.0),
                pitch_max: pitch_min.max(pitch_max).clamp(-12.0, 12.0),
                percent: percent.clamp(0., 1.),
                looping: event_number::<i32>(event, "IsLoop", 0) != 0,
            },
        });
    }
    sounds.sort_by_key(|sound| sound.start);
    sounds
}

/// Direct SMD action clock with the same truncated millisecond endpoints and
/// per-tick speed truncation as the recovered ordinary model playback path.
struct ClipPlayer {
    motion: Motion,
    action: Option<usize>,
    start: u32,
    end: u32,
    current: u32,
    looping: bool,
    speed: f32,
    channel: u8,
    sounds: Vec<ActionSound>,
    pending: Vec<SoundCommand>,
}

impl ClipPlayer {
    fn new(
        asset: &ModelAsset,
        motion: Motion,
        action: Option<usize>,
        channel: u8,
    ) -> Result<Self, String> {
        let speed = asset.descriptor.render_settings().default_speed;
        if !speed.is_finite() || speed < 0. {
            return Err("invalid character action speed".into());
        }
        let (start, end) = match action {
            Some(index) => {
                let clip = asset
                    .model
                    .actions
                    .get(index)
                    .ok_or("character action index out of range")?;
                let fps = clip
                    .fps
                    .filter(|fps| *fps > 0)
                    .unwrap_or(asset.skeleton.fps);
                if fps <= 0
                    || !clip.start.is_finite()
                    || !clip.end.is_finite()
                    || clip.start < 0.
                    || clip.end < clip.start
                {
                    return Err("invalid character action range/frame rate".into());
                }
                let start = (clip.start * 1000. / fps as f32).trunc();
                let end = (clip.end * 1000. / fps as f32).trunc();
                if end >= u32::MAX as f32 {
                    return Err("character action millisecond range overflow".into());
                }
                (start as u32, end as u32)
            }
            None => (0, 0),
        };
        let sounds = action_sounds(
            &asset.descriptor,
            &asset.model.actions,
            action,
            start,
            end,
            channel,
        );
        Ok(Self {
            motion,
            action,
            start,
            end,
            current: start,
            looping: matches!(
                motion,
                Motion::Stand
                    | Motion::Run
                    | Motion::Swim
                    | Motion::WaterIdle
                    | Motion::JumpLoop
                    | Motion::RideStand
                    | Motion::RideRun
                    | Motion::RideJumpLoop
                    | Motion::FlyHover
                    | Motion::FlyForward
                    | Motion::FlyDescendHigh
                    | Motion::FlyDescendLow
            ),
            speed,
            channel,
            sounds,
            pending: Vec::new(),
        })
    }

    fn set(
        &mut self,
        asset: &ModelAsset,
        motion: Motion,
        action: Option<usize>,
        force: bool,
    ) -> Result<(), String> {
        if force || self.motion != motion || self.action != action {
            let channel = self.channel;
            *self = Self::new(asset, motion, action, channel)?;
            self.pending.push(SoundCommand::StopChannel(channel));
        }
        Ok(())
    }

    fn emit_sound_range(&mut self, lower: u32, upper: u32) {
        let channel = self.channel;
        for sound in &mut self.sounds {
            if !sound.fired && sound.start >= lower && sound.start <= upper {
                sound.fired = true;
                self.pending.push(SoundCommand::Play(sound.cue.clone()));
            }
            if sound.fired
                && !sound.expired
                && sound.end.is_some_and(|end| end >= lower && end <= upper)
            {
                sound.expired = true;
                self.pending.push(SoundCommand::Stop {
                    channel,
                    event: sound.cue.event,
                });
            }
        }
    }

    fn tick(&mut self, delta_ms: u32) {
        if self.action.is_none() {
            return;
        }
        let scaled = delta_ms as f32 * self.speed;
        if !scaled.is_finite() || scaled >= u32::MAX as f32 {
            return;
        }
        let advance = scaled as u32;
        let previous = self.current;
        let absolute = previous as u64 + advance as u64;
        if absolute <= self.end as u64 {
            self.current = absolute as u32;
            self.emit_sound_range(previous, self.current);
        } else if self.looping {
            self.emit_sound_range(previous, self.end);
            let duration = (self.end - self.start) as u64 + 1;
            let wraps = (absolute - self.start as u64) / duration;
            self.current = (absolute - wraps * duration) as u32;
            // Intermediate loops inside one unusually long frame are history,
            // not a backlog of sounds to play at once. Fire the first loop's
            // events above, then only the final loop's current interval.
            for sound in &mut self.sounds {
                if !sound.once {
                    sound.fired = false;
                    sound.expired = false;
                }
            }
            self.emit_sound_range(self.start, self.current);
        } else {
            self.current = self.end;
            self.emit_sound_range(previous, self.end);
        }
    }

    fn drain_sounds(&mut self) -> Vec<SoundCommand> {
        std::mem::take(&mut self.pending)
    }

    fn finished(&self) -> bool {
        self.action
            .map_or(true, |_| !self.looping && self.current >= self.end)
    }

    fn sample(&self) -> Option<(usize, f32)> {
        self.action
            .map(|action| (action, self.current as f32 * 0.001))
    }
}

pub struct Posed {
    pub pose: CharacterPose,
    pub meshes: CharacterMeshes,
}

fn starter_loadout(class: Class) -> (u32, [u32; 4]) {
    use Class::*;
    let weapon = match class {
        Blademaster => 2097,                  // Wooden Sword
        Barbarian => 2258,                    // Splintered Club
        Archer => 2250,                       // Wooden Bow
        Assassin => 26331,                    // Bonerazor (Assassin-only record)
        Psychic => 26332,                     // Lesser Soulsphere (Psychic-only record)
        Wizard | Venomancer | Cleric => 2251, // Wand
        // Classes added after 1.5.2 have no verified PW142 starter record, so
        // the client's own catalogue supplies the lowest compatible item.
        Seeker | Mystic | Duskblade | Stormbringer | Technician | Edgerunner | Wildwalker
        | Bard | BloodSpirit => 0,
    };
    // Heavy, light, and arcane armor respectively: upper, wrist, lower, foot.
    let armor = match class {
        Blademaster | Barbarian => [8451, 8535, 8456, 8459],
        Archer | Assassin => [8453, 8536, 8457, 8460],
        Wizard | Psychic | Venomancer | Cleric => [8455, 8537, 8458, 8461],
        Seeker | Mystic | Duskblade | Stormbringer | Technician | Edgerunner | Wildwalker
        | Bard | BloodSpirit => [0; 4],
    };
    (weapon, armor)
}

/// Deterministic Walker preview equipment selected from authentic item-level-0
/// weapons and level-1 armor in `elements.data`. This is an Explorer loadout,
/// not a claim to have recovered the server's new-character grant table.
/// Deterministic Walker preview equipment selected from authentic first-level
/// weapons and armor in the loaded client's own `elements.data` catalogue.
/// Preferred IDs preserve the inspected PW142 loadout; other supported classes
/// and client revisions fall back to the lowest-ID compatible native records.
/// This is an Explorer loadout, not the server's new-character grant table.
pub(super) fn starter_design(
    assets: &mut Assets,
    class: Class,
    gender: Gender,
) -> Result<CharacterDesign, String> {
    let mut design = assets.default_design(class, gender)?;
    let (preferred_weapon, preferred_armor) = starter_loadout(class);

    // Item level 0 is the preferred starter set, but a client can ship its only
    // level-0 class weapon with a stale model, so item level 1 is the fallback.
    let meets_weapon_rules = |item: &crate::modules::designer::catalog::WeaponItem| {
        item.id != 0
            && item.required_level == 1
            && item.item_level <= 1
            && class_mask_allows_id(item.class_mask, class.index() as u32)
            && !item.right_model.is_empty()
            && item.right_model != "0"
    };
    let mut weapon_candidates = Vec::new();
    if let Some(item) = assets.catalog.weapon(preferred_weapon) {
        if meets_weapon_rules(item) {
            weapon_candidates.push(item.id);
        }
    }
    let mut catalogue_weapons = assets
        .catalog
        .weapons
        .iter()
        .filter(|item| {
            item.required_level == 1
                && item.item_level <= 1
                && class_mask_allows_id(item.class_mask, class.index() as u32)
                && !item.right_model.is_empty()
                && item.right_model != "0"
        })
        .map(|item| (item.item_level, item.id))
        .collect::<Vec<_>>();
    catalogue_weapons.sort_unstable();
    catalogue_weapons.dedup();
    weapon_candidates.extend(catalogue_weapons.into_iter().map(|(_, id)| id));
    // A catalogue record can point at an ECM whose SMD action is stale; keep
    // testing candidates until one fully loads, as the Walker otherwise spawns
    // a character the assembler cannot build.
    let mut validated_weapons = std::collections::HashSet::new();
    let mut weapon_id = 0;
    for id in weapon_candidates {
        if !validated_weapons.insert(id) {
            continue;
        }
        let Some(item) = assets.catalog.weapon(id).cloned() else {
            continue;
        };
        if !meets_weapon_rules(&item) || !assets.contains(&item.right_model) {
            continue;
        }
        if crate::model_asset::ModelAsset::load_tolerant_with(&item.right_model, |path| {
            assets.read(path)
        })
        .is_ok()
        {
            weapon_id = id;
            break;
        }
    }
    design.equipment.weapon = weapon_id;
    design.equipment.fashion_mode = false;

    for (index, slot) in [
        ArmorSlot::Upper,
        ArmorSlot::Wrist,
        ArmorSlot::Lower,
        ArmorSlot::Foot,
    ]
    .into_iter()
    .enumerate()
    {
        // Every class ships its own default outfit. Prefer that class-specific
        // set over the shared catalogue starter items, which otherwise give
        // many classes the same neutral armour.
        let default_path = if assets.rig_is_hd(class, gender) {
            assets.hd_default_armor_skin(class, gender, slot)
        } else {
            assets.default_armor_skin_path(class, gender, slot)
        };
        if default_path.as_ref().is_some_and(|path| {
            assets
                .read(path)
                .ok()
                .and_then(|bytes| crate::skin::Skin::parse(&bytes).ok())
                .is_some()
        }) {
            design.equipment.set_armor(slot, 0);
            design.equipment.set_native_default_armor(slot, true);
            continue;
        }
        let preferred_id = preferred_armor[index];
        let mut candidates = Vec::new();
        if preferred_id != 0 {
            candidates.push(preferred_id);
        }
        let mut catalogue_armor = assets
            .catalog
            .starter_armors_for_class(class, slot)
            .map(|item| item.id)
            .collect::<Vec<_>>();
        catalogue_armor.sort_unstable();
        catalogue_armor.dedup();
        candidates.extend(catalogue_armor);
        let mut skin_paths = std::collections::HashSet::new();
        let mut chosen = None;
        for id in candidates {
            let Some(item) = assets.catalog.armor_item(id).cloned() else {
                continue;
            };
            if item.slot != slot
                || item.required_level != 1
                || item.item_level != 0
                || !class_mask_allows_id(item.class_mask, class.index() as u32)
                || item.realname.is_empty()
                || item.realname == "0"
            {
                continue;
            }
            let path = if assets.rig_is_hd(class, gender) {
                assets.hd_equipment_skin(class, gender, &item.realname, 0)
            } else {
                assets.equipment_skin_path(class, gender, &item.realname, 0)
            };
            let Some(path) = path else {
                continue;
            };
            if !skin_paths.insert(path.clone()) {
                continue;
            }
            if assets
                .read(&path)
                .ok()
                .and_then(|bytes| crate::skin::Skin::parse(&bytes).ok())
                .is_some()
            {
                chosen = Some(id);
                break;
            }
        }
        if let Some(id) = chosen {
            design.equipment.set_armor(slot, id);
            design.equipment.set_native_default_armor(slot, false);
        } else {
            design.equipment.set_armor(slot, 0);
            design.equipment.set_native_default_armor(slot, true);
        }
    }

    Ok(design)
}

pub struct Character {
    pub assembly: Assembly,
    pub posed: Posed,
    /// Bind-pose flight meshes are uploaded once with the character so entering
    /// flight changes only the existing buffers, never the GPU draw topology.
    pub(super) flight_bind_meshes: Vec<Vec<PosedMesh>>,
    pub eye: Vec3,
    pub warnings: Vec<String>,
    pub gfx: CharacterGfx,
    actions: ActionSet,
    player: ClipPlayer,
    flight_playbacks: Vec<FlightPlayback>,
    mount_actions: MountActionSet,
    mount_player: Option<ClipPlayer>,
    soulsphere_actions: Option<SoulsphereActionSet>,
    soulsphere_player: Option<ClipPlayer>,
    travel: TravelState,
    /// Eye anchor in body-model space, measured from the bind/reference head.
    camera_anchor: Vec3,
    /// Index of the animated head bone, used by the Real Camera mode.
    head_bone: Option<usize>,
    last_jump: u64,
    last_landing: u64,
    sound_commands: Vec<SoundCommand>,
}

impl Character {
    pub fn load(assets: &mut Assets, design: CharacterDesign, world: Mat4) -> Result<Self, String> {
        let assembly = Assembly::assemble(design, assets)?;
        let gfx = CharacterGfx::load(&assembly, assets);
        let (actions, action_warnings) = ActionSet::new(
            &assembly.body.descriptor.actions,
            &assembly.body.model.actions,
        );
        let player = ClipPlayer::new(&assembly.body, Motion::Stand, actions.stand, BODY_CHANNEL)?;
        let head_bone = assembly
            .body
            .skeleton
            .bones
            .iter()
            .position(|bone| bone.name.eq_ignore_ascii_case("Bip01 Head"))
            .or_else(|| {
                assembly.body.skeleton.bones.iter().position(|bone| {
                    let name = bone.name.to_ascii_lowercase();
                    name.contains("head") && !name.contains("nub")
                })
            });
        let mut travel_warnings = Vec::new();
        let mut flight_playbacks = Vec::new();
        if let Some(model) = &assembly.flight {
            for part in &model.parts {
                let actions = FlightActionSet::child(
                    &part.asset.descriptor.actions,
                    &part.asset.model.actions,
                    model.mode,
                    &part.model_path,
                );
                travel_warnings.extend(actions.warnings("flight child"));
                let player =
                    ClipPlayer::new(&part.asset, Motion::FlyHover, actions.hover, FLIGHT_CHANNEL)?;
                flight_playbacks.push(FlightPlayback { actions, player });
            }
        }
        let (mount_actions, mount_player) = if let Some(model) = &assembly.mount {
            let actions =
                MountActionSet::new(&model.asset.descriptor.actions, &model.asset.model.actions);
            if actions.stand.is_none() || actions.run.is_none() {
                travel_warnings.push(
                    "Ride pet is missing 站立 or 快速移动; the missing state uses its bind pose."
                        .into(),
                );
            }
            let player = ClipPlayer::new(
                &model.asset,
                Motion::RideStand,
                actions.stand,
                MOUNT_CHANNEL,
            )?;
            (actions, Some(player))
        } else {
            (MountActionSet::default(), None)
        };
        let (soulsphere_actions, soulsphere_player) = if let Some(model) =
            assembly.weapons.iter().find(|weapon| weapon.state_actions)
        {
            let actions = SoulsphereActionSet::new(
                &model.asset.descriptor.actions,
                &model.asset.model.actions,
                assembly.design.gender,
            );
            if actions.stand.is_none() || actions.run.is_none() {
                travel_warnings.push(
                    "Soulsphere is missing its gendered 站立 or 奔跑 action; an unavailable state keeps the previous clip."
                        .into(),
                );
            }
            let player =
                ClipPlayer::new(&model.asset, Motion::Stand, actions.stand, WEAPON_CHANNEL)?;
            (Some(actions), Some(player))
        } else {
            (None, None)
        };
        // Precompute the inactive flight parts' bind meshes. The renderer keeps
        // their draw objects alive while grounded and swaps only posed vertices
        // when flight starts, avoiding a synchronous GPU rebuild on the toggle.
        let flight_bind_meshes = if let Some(model) = &assembly.flight {
            let result = (|| -> Result<Vec<Vec<PosedMesh>>, String> {
                let mut meshes = Vec::with_capacity(model.parts.len());
                for part in &model.parts {
                    let mut bind_pose = crate::skeleton_pose::Pose::default();
                    super::pose::evaluate_into(
                        &part.asset.skeleton,
                        &[],
                        0.0,
                        Mat4::IDENTITY,
                        &mut bind_pose,
                    )?;
                    let mut posed = Vec::new();
                    part.asset.meshes_from_pose_into(&bind_pose, &mut posed)?;
                    meshes.push(posed);
                }
                Ok(meshes)
            })();
            match result {
                Ok(meshes) => meshes,
                Err(error) => {
                    travel_warnings.push(format!(
                        "Flight draw prewarm unavailable ({error}); changing flight mode will rebuild GPU resources."
                    ));
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        // Animation must not feed back into the camera anchor. Keep the
        // reference head's local eye position and transform it by the final
        // body/mount placement, which still follows travel attachment height.
        let reference = evaluate(&assembly, None, Mat4::IDENTITY)?;
        let camera_anchor = eye_position(&reference, head_bone)?;
        let animation = TravelAnimation {
            weapon: soulsphere_player.as_ref().and_then(ClipPlayer::sample),
            ..TravelAnimation::default()
        };
        let posed = evaluate_travel(&assembly, player.sample(), world, animation)?;
        let eye = posed.pose.body.model.transform_point3(camera_anchor);
        let mut warnings = assembly.warnings.clone();
        warnings.extend(action_warnings);
        warnings.extend(travel_warnings);
        warnings.extend(gfx.warnings.iter().cloned());
        Ok(Self {
            assembly,
            posed,
            flight_bind_meshes,
            eye,
            warnings,
            gfx,
            actions,
            player,
            flight_playbacks,
            mount_actions,
            mount_player,
            soulsphere_actions,
            soulsphere_player,
            travel: TravelState::Ground,
            camera_anchor,
            head_bone,
            last_jump: 0,
            last_landing: 0,
            sound_commands: Vec::new(),
        })
    }

    /// Whether every flight part has a CPU bind-pose mesh ready for GPU
    /// preloading. When true, Ground <-> Flying keeps the same draw topology.
    pub(super) fn flight_draw_cache_ready(&self) -> bool {
        self.assembly.flight.as_ref().is_some_and(|flight| {
            !flight.parts.is_empty()
                && self.flight_bind_meshes.len() == flight.parts.len()
                && self
                    .flight_bind_meshes
                    .iter()
                    .all(|meshes| !meshes.is_empty())
        })
    }

    /// Reapply only the six native body-proportion sliders. All models,
    /// textures, equipment and GPU resources remain intact; only the CPU pose
    /// and existing vertex buffers are refreshed.
    pub(super) fn apply_body_scale_design(
        &mut self,
        design: CharacterDesign,
        world: Mat4,
    ) -> Result<bool, String> {
        let previous = self.assembly.design.clone();
        if design == previous {
            return Ok(false);
        }

        let mut normalized = design.clone();
        normalized.customize.head_scale = previous.customize.head_scale;
        normalized.customize.up_scale = previous.customize.up_scale;
        normalized.customize.waist_scale = previous.customize.waist_scale;
        normalized.customize.arm_width = previous.customize.arm_width;
        normalized.customize.leg_width = previous.customize.leg_width;
        normalized.customize.breast_scale = previous.customize.breast_scale;
        if normalized != previous {
            return Ok(false);
        }

        let previous_anchor = self.camera_anchor;
        self.assembly.apply_body_scale_design(design);
        let refresh = (|| -> Result<(), String> {
            if let Some(head_bone) = self.head_bone {
                let reference =
                    self.assembly
                        .sampled_pose(None, Mat4::IDENTITY, TravelAnimation::default())?;
                let head = reference
                    .body
                    .absolute
                    .get(head_bone)
                    .ok_or("character head bone is outside the customized reference pose")?;
                let anchor = head.transform_point3(Vec3::ZERO) + Vec3::Y * HEAD_EYE_OFFSET;
                if !anchor.is_finite() {
                    return Err("non-finite customized camera anchor".into());
                }
                self.camera_anchor = anchor;
            }
            self.refresh_pose(world)
        })();

        if let Err(error) = refresh {
            self.assembly.apply_body_scale_design(previous);
            self.camera_anchor = previous_anchor;
            let _ = self.refresh_pose(world);
            return Err(error);
        }
        Ok(true)
    }

    fn current_travel_animation(&self) -> TravelAnimation {
        TravelAnimation {
            state: self.travel,
            mount: if self.travel == TravelState::Mounted {
                self.mount_player.as_ref().and_then(ClipPlayer::sample)
            } else {
                None
            },
            flight: if self.travel == TravelState::Flying {
                self.flight_playbacks
                    .iter()
                    .map(|playback| playback.player.sample())
                    .collect()
            } else {
                Vec::new()
            },
            weapon: if self.travel == TravelState::Mounted {
                None
            } else {
                self.soulsphere_player.as_ref().and_then(ClipPlayer::sample)
            },
        }
    }

    fn refresh_pose(&mut self, world: Mat4) -> Result<(), String> {
        self.assembly.sampled_pose_into(
            self.player.sample(),
            world,
            self.current_travel_animation(),
            &mut self.posed.pose,
        )?;
        self.assembly
            .meshes_from_pose_into(&self.posed.pose, &mut self.posed.meshes)?;
        self.eye = self
            .posed
            .pose
            .body
            .model
            .transform_point3(self.camera_anchor);
        Ok(())
    }

    pub fn update(
        &mut self,
        delta: f32,
        body: &Body,
        facing: Vec3,
        travel: TravelState,
        rushing: bool,
        vertical: f32,
    ) -> Result<(), String> {
        let previous = self.travel;
        self.travel = travel;
        let jumped = self.last_jump != body.jump_generation;
        let landed = self.last_landing != body.landed_generation;
        self.last_jump = body.jump_generation;
        self.last_landing = body.landed_generation;

        match travel {
            TravelState::Mounted => {
                if jumped {
                    self.player.set(
                        &self.assembly.body,
                        Motion::RideJumpStart,
                        self.actions.ride_jump_start,
                        true,
                    )?;
                } else if landed {
                    self.player.set(
                        &self.assembly.body,
                        Motion::RideLand,
                        self.actions.ride_land,
                        true,
                    )?;
                }
                let motion = if !body.grounded {
                    if self.player.motion == Motion::RideJumpStart && !self.player.finished() {
                        Motion::RideJumpStart
                    } else {
                        Motion::RideJumpLoop
                    }
                } else if self.player.motion == Motion::RideLand && !self.player.finished() {
                    Motion::RideLand
                } else if body.moving {
                    Motion::RideRun
                } else {
                    Motion::RideStand
                };
                self.player
                    .set(&self.assembly.body, motion, self.actions.get(motion), false)?;
                if let Some(model) = &self.assembly.mount {
                    let action = match motion {
                        Motion::RideRun => self.mount_actions.run,
                        Motion::RideJumpStart => self.mount_actions.jump_start,
                        Motion::RideJumpLoop => self.mount_actions.jump_loop,
                        Motion::RideLand => self.mount_actions.land,
                        _ => self.mount_actions.stand,
                    };
                    if let Some(player) = &mut self.mount_player {
                        player.set(&model.asset, motion, action, false)?;
                    }
                }
            }
            TravelState::Flying => {
                let mode = self
                    .assembly
                    .flight
                    .as_ref()
                    .ok_or("flight activated without a flight model")?
                    .mode;
                let entering = previous != TravelState::Flying;
                if entering {
                    let action = self.actions.flight(mode).get(Motion::FlyTakeoff);
                    self.player
                        .set(&self.assembly.body, Motion::FlyTakeoff, action, true)?;
                } else if self.player.motion == Motion::FlyTakeoff && !self.player.finished() {
                    // Let the authored takeoff finish before hovering or moving.
                } else {
                    let motion = if vertical < -0.1 {
                        if rushing {
                            Motion::FlyDescendHigh
                        } else {
                            Motion::FlyDescendLow
                        }
                    } else if body.moving {
                        Motion::FlyForward
                    } else {
                        Motion::FlyHover
                    };
                    let action = self.actions.flight(mode).get(motion);
                    self.player
                        .set(&self.assembly.body, motion, action, false)?;
                }
                if let Some(model) = &self.assembly.flight {
                    let motion = self.player.motion;
                    for (part, playback) in model.parts.iter().zip(&mut self.flight_playbacks) {
                        let action = playback.actions.get(motion);
                        playback.player.set(&part.asset, motion, action, entering)?;
                    }
                }
            }
            TravelState::Ground => {
                if previous == TravelState::Flying {
                    if let Some(model) = &self.assembly.flight {
                        let action = self.actions.flight(model.mode).get(Motion::FlyLand);
                        self.player
                            .set(&self.assembly.body, Motion::FlyLand, action, true)?;
                    }
                }
                if self.player.motion == Motion::FlyLand && !self.player.finished() {
                    // Preserve the native wing/fly-sword landing action.
                } else if body.swimming && !body.water_jumping {
                    let motion = if body.moving {
                        Motion::Swim
                    } else {
                        Motion::WaterIdle
                    };
                    self.player.set(
                        &self.assembly.body,
                        motion,
                        self.actions.get(motion),
                        false,
                    )?;
                } else if jumped {
                    self.player.set(
                        &self.assembly.body,
                        Motion::JumpStart,
                        self.actions.jump_start,
                        true,
                    )?;
                } else if landed && self.actions.land.is_some() {
                    self.player
                        .set(&self.assembly.body, Motion::Land, self.actions.land, true)?;
                }

                if self.player.motion == Motion::FlyLand && !self.player.finished() {
                    // Still landing from flight.
                } else if body.swimming && !body.water_jumping {
                    // The authored swim/hang action was selected above.
                } else if !body.grounded {
                    if self.player.motion != Motion::JumpStart || self.player.finished() {
                        self.player.set(
                            &self.assembly.body,
                            Motion::JumpLoop,
                            self.actions.jump_loop,
                            false,
                        )?;
                    }
                } else if self.player.motion == Motion::Land && !self.player.finished() {
                    // Let the authored landing action finish before standing/running.
                } else {
                    let motion = if body.moving {
                        Motion::Run
                    } else {
                        Motion::Stand
                    };
                    self.player.set(
                        &self.assembly.body,
                        motion,
                        self.actions.get(motion),
                        false,
                    )?;
                }
            }
        }

        let body_motion = self.player.motion;
        if let (Some(actions), Some(player)) =
            (&self.soulsphere_actions, &mut self.soulsphere_player)
        {
            let model = self
                .assembly
                .weapons
                .iter()
                .find(|weapon| weapon.state_actions)
                .ok_or("soulsphere action player has no assembled weapon")?;
            let action = match travel {
                TravelState::Ground => match body_motion {
                    Motion::Stand => actions.stand,
                    Motion::Run => actions.run,
                    Motion::FlyLand => actions.wing.land,
                    _ => None,
                },
                TravelState::Flying => actions.wing.get(body_motion),
                TravelState::Mounted => None,
            };
            if let Some(action) = action {
                // An unavailable gendered action is a failed native lookup,
                // not permission to replace the current clip with time zero.
                player.set(&model.asset, body_motion, Some(action), false)?;
            }
        }

        let delta_ms = (delta.max(0.) * 1000.) as u32;
        self.player.tick(delta_ms);
        if travel == TravelState::Mounted {
            if let Some(player) = &mut self.mount_player {
                player.tick(delta_ms);
            }
        }
        if travel == TravelState::Flying {
            for playback in &mut self.flight_playbacks {
                playback.player.tick(delta_ms);
            }
        }
        if travel != TravelState::Mounted {
            if let Some(player) = &mut self.soulsphere_player {
                player.tick(delta_ms);
            }
        }
        self.sound_commands.extend(self.player.drain_sounds());
        if travel == TravelState::Mounted {
            if let Some(player) = &mut self.mount_player {
                self.sound_commands.extend(player.drain_sounds());
            }
        } else if previous == TravelState::Mounted {
            self.sound_commands
                .push(SoundCommand::StopChannel(MOUNT_CHANNEL));
        }
        if travel == TravelState::Flying {
            for playback in &mut self.flight_playbacks {
                self.sound_commands.extend(playback.player.drain_sounds());
            }
        } else if previous == TravelState::Flying {
            self.sound_commands
                .push(SoundCommand::StopChannel(FLIGHT_CHANNEL));
        }
        if travel != TravelState::Mounted {
            if let Some(player) = &mut self.soulsphere_player {
                self.sound_commands.extend(player.drain_sounds());
            }
        } else if previous != TravelState::Mounted {
            self.sound_commands
                .push(SoundCommand::StopChannel(WEAPON_CHANNEL));
        }
        let world = character_transform(body.position, facing);
        self.refresh_pose(world)?;
        Ok(())
    }

    /// Eye at the current animated head. The stable [`Self::eye`] is a
    /// bind-pose anchor that deliberately ignores clip bob; this one follows
    /// the head bone's translation and rotation, so walking, jumping, landing,
    /// flying and riding all move the camera the way the skeleton does.
    /// `None` means the rig cannot supply a usable animated head, in which
    /// case the caller keeps the stable anchor.
    pub(super) fn real_camera_eye(&self) -> Option<Vec3> {
        animated_eye_position(&self.posed, self.head_bone).ok()
    }

    pub(super) fn soulsphere_hidden(&self) -> bool {
        // Keep the mesh/draw arrays stable. Walker skips only submission, just
        // as CECPlayer::ShowMagicWeapon changes visibility without resetting
        // the weapon's current action.
        self.soulsphere_player.is_some()
            && self.travel == TravelState::Ground
            && hides_soulsphere(self.player.motion)
    }

    pub(super) fn take_sound_commands(&mut self) -> Vec<SoundCommand> {
        std::mem::take(&mut self.sound_commands)
    }
}

pub fn character_transform(position: Vec3, facing: Vec3) -> Mat4 {
    let direction = Vec3::new(facing.x, 0., facing.z).normalize_or_zero();
    let direction = if direction == Vec3::ZERO {
        Vec3::NEG_Z
    } else {
        direction
    };
    let right = Vec3::Y.cross(direction).normalize_or_zero();
    Mat4::from_cols(
        right.extend(0.),
        Vec3::Y.extend(0.),
        direction.extend(0.),
        position.extend(1.),
    )
}

fn evaluate(
    assembly: &Assembly,
    sample: Option<(usize, f32)>,
    world: Mat4,
) -> Result<Posed, String> {
    evaluate_travel(assembly, sample, world, TravelAnimation::default())
}

fn evaluate_travel(
    assembly: &Assembly,
    sample: Option<(usize, f32)>,
    world: Mat4,
    travel: TravelAnimation,
) -> Result<Posed, String> {
    let pose = assembly.sampled_pose(sample, world, travel)?;
    let meshes = assembly.meshes_from_pose(&pose)?;
    Ok(Posed { pose, meshes })
}

/// `Pose.absolute` is the model/world-transformed bone matrix. `Pose.skin`
/// additionally contains inverse bind and is intentionally not used here.
fn eye_position(posed: &Posed, head_bone: Option<usize>) -> Result<Vec3, String> {
    if let Some(index) = head_bone {
        let matrix = posed
            .pose
            .body
            .absolute
            .get(index)
            .ok_or("character head bone is outside the pose")?;
        return Ok(matrix.transform_point3(Vec3::ZERO) + Vec3::Y * HEAD_EYE_OFFSET);
    }
    // Unusual rigs without a head bone still use measured geometry, never a
    // race-specific guessed height.
    let top = posed
        .meshes
        .body
        .iter()
        .flat_map(|mesh| &mesh.vertices)
        .filter_map(|vertex| {
            let y = vertex.position[1];
            y.is_finite().then_some(y)
        })
        .fold(f32::NEG_INFINITY, f32::max);
    if !top.is_finite() {
        return Err("character has neither a head bone nor measurable geometry".into());
    }
    let origin = posed.pose.body.model.transform_point3(Vec3::ZERO);
    Ok(Vec3::new(origin.x, top - 0.12, origin.z))
}

/// Real Camera eye: the head bone's world position plus the eye offset along
/// the head's own up axis. Offsetting along the local axis (instead of world Y)
/// means nodding and rolling the head tilt the eye too, while translation
/// supplies the bob/sway. `absolute` already contains the character's world
/// transform, so no extra model multiplication is needed here.
fn animated_eye_position(posed: &Posed, head_bone: Option<usize>) -> Result<Vec3, String> {
    let Some(index) = head_bone else {
        // Rigs with no head bone use the measured top of the posed body mesh,
        // which still follows the current animation's vertex positions.
        return eye_position(posed, None);
    };
    let matrix = posed
        .pose
        .body
        .absolute
        .get(index)
        .ok_or("character head bone is outside the pose")?;
    if !matrix.is_finite() {
        return Err("non-finite animated head transform".into());
    }
    let up = matrix.y_axis.truncate().normalize_or_zero();
    let up = if up.length_squared() > 0.5 {
        up
    } else {
        Vec3::Y
    };
    let eye = matrix.transform_point3(Vec3::ZERO) + up * HEAD_EYE_OFFSET;
    if !eye.is_finite() {
        return Err("non-finite real camera eye".into());
    }
    Ok(eye)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton_pose;
    use glam::Quat;

    fn posed_with_head(head: Mat4) -> Posed {
        let identity = || {
            let mut pose = skeleton_pose::Pose::default();
            pose.absolute = vec![Mat4::IDENTITY];
            pose.skin = vec![Mat4::IDENTITY];
            pose
        };
        let mut body = skeleton_pose::Pose::default();
        body.absolute = vec![head];
        body.skin = vec![Mat4::IDENTITY];
        Posed {
            pose: CharacterPose {
                body,
                face: Some(identity()),
                weapons: Vec::new(),
                flight: Vec::new(),
                mount: None,
                travel: TravelState::Ground,
            },
            meshes: CharacterMeshes {
                body: Vec::new(),
                face: Vec::new(),
                weapons: Vec::new(),
                flight: Vec::new(),
                mount: Vec::new(),
            },
        }
    }

    fn action(name: &str) -> ecmodel::Action {
        ecmodel::Action {
            name: name.into(),
            start: 0.,
            end: 1.,
            fps: Some(30),
            track_file: String::new(),
            joints: vec![],
        }
    }

    #[test]
    fn action_selection_uses_authored_exact_names_not_substrings() {
        let actions = vec![
            action("站立_空手"),
            action("奔跑_空手"),
            action("起跳"),
            action("跳跃"),
            action("落地"),
        ];
        let (set, warnings) = ActionSet::new(&[], &actions);
        assert_eq!(set.stand, Some(0));
        assert_eq!(set.run, Some(1));
        assert_eq!(set.jump_start, Some(2));
        assert_eq!(set.jump_loop, Some(3));
        assert_eq!(set.land, Some(4));
        assert!(warnings.is_empty());
        let (missing, _) = ActionSet::new(&[], &[action("not 站立_空手")]);
        assert_eq!(missing.stand, None);
    }

    #[test]
    fn soulsphere_actions_use_exact_gendered_native_names() {
        let actions = vec![
            action("站立_男"),
            action("奔跑_男"),
            action("站立_女"),
            action("奔跑_女"),
            action("翅膀悬停_女"),
        ];
        let male = SoulsphereActionSet::new(&[], &actions, Gender::Male);
        assert_eq!(male.stand, Some(0));
        assert_eq!(male.run, Some(1));
        let female = SoulsphereActionSet::new(&[], &actions, Gender::Female);
        assert_eq!(female.stand, Some(2));
        assert_eq!(female.run, Some(3));
        assert_eq!(female.wing.hover, Some(4));
        assert_eq!(female.wing.forward, None);
    }

    #[test]
    fn ordinary_jump_states_hide_the_soulsphere_without_hiding_normal_actions() {
        for motion in [Motion::JumpStart, Motion::JumpLoop, Motion::Land] {
            assert!(hides_soulsphere(motion));
        }
        for motion in [Motion::Stand, Motion::Run, Motion::Swim, Motion::FlyLand] {
            assert!(!hides_soulsphere(motion));
        }
    }

    #[test]
    fn native_combined_actions_resolve_to_real_direct_clips() {
        fn combined(name: &str, base: &str) -> ecmodel::CombinedAction {
            ecmodel::CombinedAction {
                name: name.into(),
                bases: vec![ecmodel::BaseAction {
                    name: base.into(),
                    ..Default::default()
                }],
                ..Default::default()
            }
        }
        let actions = vec![
            action("妖兽男_站立_通用"),
            action("妖兽男_奔跑_通用"),
            action("跳跃双手短_起"),
            action("跳跃双手短_循环"),
            action("跳跃双手短_落"),
        ];
        let combined = vec![
            combined("站立_通用", "妖兽男_站立_通用"),
            combined("奔跑_通用", "妖兽男_奔跑_通用"),
            combined("起跳_通用", "跳跃双手短_起"),
            combined("跳跃空中循环_通用", "跳跃双手短_循环"),
            combined("跳跃落地_通用", "跳跃双手短_落"),
            // This stale Psychic binding reference must not be needed by
            // ordinary Walker locomotion or make the whole model unloadable.
            combined("跳跃落地_绑定_通用", "落地_绑定"),
        ];
        let (set, warnings) = ActionSet::new(&combined, &actions);
        assert_eq!(set.stand, Some(0));
        assert_eq!(set.run, Some(1));
        assert_eq!(set.jump_start, Some(2));
        assert_eq!(set.jump_loop, Some(3));
        assert_eq!(set.land, Some(4));
        assert!(warnings.is_empty());
    }

    #[test]
    fn native_swim_and_mounted_jump_actions_resolve_exact_names() {
        let actions = vec![
            action("游动_通用"),
            action("水中漂浮_通用"),
            action("起跳_骑乘_通用"),
            action("跳跃空中循环_骑乘_通用"),
            action("跳跃落地_骑乘_通用"),
        ];
        let (set, _) = ActionSet::new(&[], &actions);
        assert_eq!(set.swim, Some(0));
        assert_eq!(set.water_idle, Some(1));
        assert_eq!(set.ride_jump_start, Some(2));
        assert_eq!(set.ride_jump_loop, Some(3));
        assert_eq!(set.ride_land, Some(4));

        let mount = MountActionSet::new(
            &[],
            &[action("跳跃起"), action("跳跃循环"), action("跳跃落")],
        );
        assert_eq!(mount.jump_start, Some(0));
        assert_eq!(mount.jump_loop, Some(1));
        assert_eq!(mount.land, Some(2));

        // Nightshade has no dedicated *_骑乘 jump clips: fall back to the
        // authored unarmed jump clips instead of forcing the bind pose.
        let (fallback, _) = ActionSet::new(
            &[],
            &[
                action("起跳_通用"),
                action("跳跃空中循环_通用"),
                action("跳跃落地_通用"),
            ],
        );
        assert_eq!(fallback.ride_jump_start, Some(0));
        assert_eq!(fallback.ride_jump_loop, Some(1));
        assert_eq!(fallback.ride_land, Some(2));
        let pet = MountActionSet::new(&[], &[action("站立")]);
        assert_eq!(pet.jump_start, Some(0));
        assert_eq!(pet.jump_loop, Some(0));
        assert_eq!(pet.land, Some(0));
    }

    #[test]
    fn starter_loadout_is_nonzero_and_uses_class_specific_authentic_records() {
        for class in Class::ALL.into_iter().take(8) {
            let (weapon, armor) = starter_loadout(class);
            assert_ne!(weapon, 0, "{} weapon", class.name());
            assert!(armor.iter().all(|id| *id != 0), "{} armor", class.name());
        }
        for class in [
            Class::Seeker,
            Class::Mystic,
            Class::Duskblade,
            Class::Stormbringer,
        ] {
            assert_eq!(starter_loadout(class), (0, [0; 4]));
        }
        assert_eq!(starter_loadout(Class::Assassin).0, 26331);
        assert_eq!(starter_loadout(Class::Psychic).0, 26332);
        assert_eq!(starter_loadout(Class::Blademaster).0, 2097);
        assert_eq!(starter_loadout(Class::Archer).0, 2250);
    }

    #[test]
    fn authentic_starter_designs_cover_every_native_class_and_gender() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("configs.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("configs.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut count = 0;
        for class in Class::ALL.into_iter().take(8) {
            for gender in Gender::ALL {
                if !class.allows(gender) {
                    continue;
                }
                let design = starter_design(&mut assets, class, gender).unwrap();
                assert!(!design.equipment.fashion_mode);
                let weapon = assets.catalog.weapon(design.equipment.weapon).unwrap();
                assert_eq!(weapon.item_level, 0);
                assert_eq!(weapon.required_level, 1);
                assert_ne!(weapon.class_mask & class.bit(), 0);
                for slot in [
                    ArmorSlot::Upper,
                    ArmorSlot::Wrist,
                    ArmorSlot::Lower,
                    ArmorSlot::Foot,
                ] {
                    let id = design.equipment.armor(slot);
                    if id == 0 {
                        assert!(design.equipment.native_default_armor(slot));
                        assert!(assets
                            .default_armor_skin_path(class, gender, slot)
                            .is_some());
                    } else {
                        assert!(!design.equipment.native_default_armor(slot));
                        let item = assets.catalog.armor_item(id).unwrap();
                        assert_eq!(item.slot, slot);
                        assert_eq!(item.required_level, 1);
                        assert_eq!(item.item_level, 0);
                        assert_ne!(item.class_mask & class.bit(), 0);
                    }
                }
                count += 1;
            }
        }
        assert_eq!(count, 14);
    }

    #[test]
    fn clearing_one_starter_slot_only_removes_that_armor_piece() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut design = starter_design(&mut assets, Class::Blademaster, Gender::Male).unwrap();
        design.equipment.set_armor(ArmorSlot::Upper, 0);
        assert!(!design.equipment.native_default_armor(ArmorSlot::Upper));
        for slot in [ArmorSlot::Wrist, ArmorSlot::Lower, ArmorSlot::Foot] {
            assert!(
                design.equipment.armor(slot) != 0 || design.equipment.native_default_armor(slot)
            );
        }
        let character = Assembly::assemble(design, &mut assets).unwrap();
        assert_eq!(character.equipment.len(), 3);
        assert!(character
            .equipment
            .iter()
            .all(|part| part.target != ArmorSlot::Upper));
        assert!(character
            .equipment
            .iter()
            .any(|part| part.target == ArmorSlot::Wrist));
    }

    #[test]
    fn authentic_walkers_load_tideborn_with_starter_armor_and_animation() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut evaluated = 0;
        for (class, gender) in [
            (Class::Blademaster, Gender::Male),
            (Class::Barbarian, Gender::Male),
            (Class::Cleric, Gender::Male),
            (Class::Psychic, Gender::Male),
        ] {
            let design = starter_design(&mut assets, class, gender).unwrap();
            assert!(!design.equipment.fashion_mode);
            let mut character = Character::load(&mut assets, design, Mat4::IDENTITY)
                .unwrap_or_else(|error| panic!("{} Walker: {error}", class.name()));
            assert_eq!(character.assembly.equipment.len(), 4);
            assert!(
                character.assembly.equipment.iter().all(|part| part.visible),
                "{} starter armor is not visible",
                class.name()
            );
            assert!(character.assembly.body.skins.len() > 2);
            assert!(!character.posed.meshes.body.is_empty());
            assert!(!character.posed.meshes.face.is_empty());
            let camera_eye = character.eye;
            character
                .update(
                    0.05,
                    &Body::new(Vec3::ZERO),
                    Vec3::Z,
                    TravelState::Ground,
                    false,
                    0.0,
                )
                .unwrap();
            assert!(
                (character.eye - camera_eye).length() < 1e-6,
                "{} idle head animation moved the first-person camera anchor",
                class.name()
            );
            assert!(
                [
                    character.actions.stand,
                    character.actions.run,
                    character.actions.jump_start,
                    character.actions.jump_loop,
                    character.actions.land,
                ]
                .iter()
                .all(Option::is_some),
                "{} is missing native locomotion actions: {:?}",
                class.name(),
                character.warnings
            );
            character.player.tick(34);
            let posed = evaluate(
                &character.assembly,
                character.player.sample(),
                Mat4::IDENTITY,
            )
            .unwrap_or_else(|error| panic!("{} animated pose: {error}", class.name()));
            for vertex in posed
                .meshes
                .body
                .iter()
                .chain(&posed.meshes.face)
                .flat_map(|mesh| &mesh.vertices)
            {
                assert!(vertex.position.iter().all(|value| value.is_finite()));
            }
            evaluated += 1;
        }
        assert_eq!(evaluated, 4);
    }

    #[test]
    fn authentic_mount_animates_rider_and_pet_with_independent_native_clips() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut design = starter_design(&mut assets, Class::Blademaster, Gender::Male).unwrap();
        design.equipment.weapon = 6;
        design.equipment.mount = 9061;
        let mut character = Character::load(&mut assets, design, Mat4::IDENTITY).unwrap();
        let mut body = Body::new(Vec3::ZERO);
        character
            .update(
                1.0 / 60.0,
                &body,
                Vec3::NEG_Z,
                TravelState::Mounted,
                false,
                0.0,
            )
            .unwrap();
        assert_eq!(character.player.motion, Motion::RideStand);
        assert!(!character.posed.meshes.mount.is_empty());
        assert!(character.posed.meshes.weapons.is_empty());

        body.moving = true;
        character
            .update(
                1.0 / 60.0,
                &body,
                Vec3::NEG_Z,
                TravelState::Mounted,
                false,
                0.0,
            )
            .unwrap();
        assert_eq!(character.player.motion, Motion::RideRun);
        assert_eq!(
            character.mount_player.as_ref().unwrap().motion,
            Motion::RideRun
        );
        assert_eq!(
            character.mount_player.as_ref().unwrap().action,
            character.mount_actions.run
        );
        let before = character
            .posed
            .meshes
            .mount
            .iter()
            .flat_map(|mesh| &mesh.vertices)
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        for _ in 0..6 {
            character
                .update(
                    1.0 / 60.0,
                    &body,
                    Vec3::NEG_Z,
                    TravelState::Mounted,
                    false,
                    0.0,
                )
                .unwrap();
        }
        let after = character
            .posed
            .meshes
            .mount
            .iter()
            .flat_map(|mesh| &mesh.vertices)
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        assert_eq!(before.len(), after.len());
        assert!(
            before
                .iter()
                .zip(&after)
                .any(|(before, after)| before != after),
            "the selected mount run clip did not deform any vertex"
        );
    }

    #[test]
    fn ancient_boa_resolves_combined_run_and_uses_native_pet_shader() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut design = starter_design(&mut assets, Class::Blademaster, Gender::Male).unwrap();
        design.equipment.mount = 18304;
        let mut character = Character::load(&mut assets, design, Mat4::IDENTITY).unwrap();
        let mount = character.assembly.mount.as_ref().unwrap();
        assert_eq!(
            mount.asset.skins[0].path,
            "models/npcs/宠物/骑宠/坐骑蛇/坐骑蛇.ski"
        );
        for mesh in 0..mount.asset.skins[0].data.meshes.len() {
            assert!(mount.asset.diffuse_alpha_meshes.contains(&(0, mesh)));
        }
        let run = character
            .mount_actions
            .run
            .expect("Ancient Boa combined run");
        assert_eq!(mount.asset.model.actions[run].name, "奔跑");

        let mut body = Body::new(Vec3::ZERO);
        body.moving = true;
        character
            .update(
                1.0 / 60.0,
                &body,
                Vec3::NEG_Z,
                TravelState::Mounted,
                false,
                0.0,
            )
            .unwrap();
        let before = character
            .posed
            .meshes
            .mount
            .iter()
            .flat_map(|mesh| &mesh.vertices)
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        for _ in 0..6 {
            character
                .update(
                    1.0 / 60.0,
                    &body,
                    Vec3::NEG_Z,
                    TravelState::Mounted,
                    false,
                    0.0,
                )
                .unwrap();
        }
        let after = character
            .posed
            .meshes
            .mount
            .iter()
            .flat_map(|mesh| &mesh.vertices)
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        assert!(
            before.iter().zip(&after).any(|(a, b)| a != b),
            "Ancient Boa's combined 快速移动 -> 奔跑 clip did not deform vertices"
        );
    }

    #[test]
    fn every_authentic_ride_model_has_native_skin_and_locomotion() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mounts = assets.catalog.mounts.clone();
        let mut seen = std::collections::HashSet::new();
        let mut checked = 0;
        let mut lobster_checked = false;
        let mut failures = Vec::new();
        for item in mounts {
            if !item.has_loadable_model() || !seen.insert(item.model.clone()) {
                continue;
            }
            let mut design = starter_design(&mut assets, Class::Blademaster, Gender::Male).unwrap();
            design.equipment.mount = item.id;
            match Character::load(&mut assets, design, Mat4::IDENTITY) {
                Ok(character) => {
                    let mount = character.assembly.mount.as_ref().unwrap();
                    let expected = ecmodel::normalize(&item.model)
                        .rsplit_once('.')
                        .map(|(stem, _)| format!("{stem}.ski"))
                        .unwrap();
                    if mount.asset.skins.len() != 1 || mount.asset.skins[0].path != expected {
                        failures.push(format!("{}: wrong native pet skin", item.id));
                    }
                    if character.mount_actions.run.is_none() {
                        failures.push(format!("{}: unresolved combined run", item.id));
                    }
                    for (skin_index, skin) in mount.asset.skins.iter().enumerate() {
                        for mesh in 0..skin.data.meshes.len() {
                            if !mount
                                .asset
                                .diffuse_alpha_meshes
                                .contains(&(skin_index, mesh))
                            {
                                failures.push(format!("{}: ordinary alpha on pet mesh", item.id));
                            }
                        }
                    }
                    if item.id == 24767 {
                        // Grand Lobster has three authentic NaN weights on
                        // mesh-0 vertex 738. They must remain visible in the
                        // source record; recovery is triangle submission only.
                        lobster_checked = true;
                        let source = &mount.asset.skins[0].data.meshes[0];
                        let weights = source.vertices[738].weights;
                        if weights[..3].iter().filter(|v| v.is_nan()).count() != 3
                            || !weights[3].is_nan()
                        {
                            failures.push(format!("{}: unexpected Lobster weight record", item.id));
                        }
                        if crate::model_asset::nonfinite_weight_triangle_count(source) == 0 {
                            failures
                                .push(format!("{}: Lobster fault removes no triangle", item.id));
                        }
                        if !character.assembly.warnings.iter().any(|warning| {
                            warning.contains("24767") && warning.contains("source weights")
                        }) {
                            failures.push(format!("{}: missing Lobster recovery warning", item.id));
                        }
                        let posed = mount.asset.pose_bind(Mat4::IDENTITY).unwrap();
                        let posed = &posed[0].vertices[738];
                        if posed.position != [0.0; 3] || posed.normal != [0.0; 3] {
                            failures.push(format!("{}: Lobster tombstone changed", item.id));
                        }
                    }
                    checked += 1;
                }
                Err(error) => failures.push(format!("{} ({}): {error}", item.id, item.name)),
            }
        }
        assert!(checked >= 25, "only {checked} distinct Ride models checked");
        assert!(lobster_checked, "Grand Lobster 24767 was not audited");
        assert!(
            failures.is_empty(),
            "Ride-pet audit:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn authentic_flight_animates_body_and_child_after_takeoff() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        for (class, gender, item) in [
            (Class::Cleric, Gender::Male, 2092),
            (Class::Cleric, Gender::Male, 2767),
            (Class::Blademaster, Gender::Male, 27210),
        ] {
            let mut design = starter_design(&mut assets, class, gender).unwrap();
            design.equipment.flight = item;
            let mut character = Character::load(&mut assets, design, Mat4::IDENTITY)
                .unwrap_or_else(|error| panic!("flight {item}: {error}"));
            let mut body = Body::new(Vec3::new(0.0, 10.0, 0.0));
            body.grounded = false;
            character
                .update(
                    1.0 / 60.0,
                    &body,
                    Vec3::NEG_Z,
                    TravelState::Flying,
                    false,
                    0.0,
                )
                .unwrap_or_else(|error| panic!("flight {item} animation: {error}"));
            for _ in 0..40 {
                character
                    .update(0.25, &body, Vec3::NEG_Z, TravelState::Flying, false, 0.0)
                    .unwrap_or_else(|error| panic!("flight {item} animation: {error}"));
                if character.player.motion == Motion::FlyHover {
                    break;
                }
            }
            assert_eq!(
                character.player.motion,
                Motion::FlyHover,
                "flight {item}: current {} end {} speed {}",
                character.player.current,
                character.player.end,
                character.player.speed
            );
            assert!(character
                .flight_playbacks
                .iter()
                .all(|playback| playback.player.motion == Motion::FlyHover));
            assert_eq!(character.posed.pose.travel, TravelState::Flying);
            assert!(!character.posed.meshes.flight.is_empty());
        }
    }

    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn nightshade_extended_rig_plays_double_wheel_without_body_warnings() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        let mut checked = false;
        for client in clients {
            let element = client.join("element");
            if !element.join("models.pck").is_file() {
                continue;
            }
            let mut assets = Assets::open(&element).unwrap();
            if assets.catalog.flight(45971).is_none()
                || assets
                    .body_variants(Class::Duskblade, Gender::Male)
                    .is_empty()
                || !assets.contains(&Class::Duskblade.extended_body_model(Gender::Male))
            {
                continue;
            }
            let mut design = starter_design(&mut assets, Class::Duskblade, Gender::Male).unwrap();
            design.equipment.flight = 45971;
            let mut character = Character::load(&mut assets, design, Mat4::IDENTITY)
                .unwrap_or_else(|error| panic!("{}: Nightshade flight: {error}", client.display()));
            assert!(
                character.assembly.body.skeleton.bones.len() >= 132,
                "{}: Nightshade did not use its extended body rig",
                client.display()
            );
            assert!(
                !character
                    .assembly
                    .warnings
                    .iter()
                    .any(|warning| warning.contains("body animation unavailable")),
                "{}: Nightshade body warnings: {:?}",
                client.display(),
                character.assembly.warnings
            );
            let flight = character.assembly.flight.as_ref().unwrap();
            assert_eq!(
                flight.kind,
                crate::modules::designer::catalog::FlightKind::DoubleWheel
            );
            assert_eq!(flight.parts.len(), 2, "right and left wheel models");
            assert_eq!(
                flight.parts[0].parent_hook,
                "HH_左脚",
                "native first wheel attaches to the left foot"
            );
            assert_eq!(
                flight.parts[1].parent_hook,
                "HH_右脚",
                "native second wheel attaches to the right foot"
            );
            assert!(flight
                .parts
                .iter()
                .all(|part| part.child_hook == "CC_feijian"));
            let mut body = Body::new(Vec3::new(0.0, 10.0, 0.0));
            body.grounded = false;
            character
                .update(
                    1.0 / 60.0,
                    &body,
                    Vec3::NEG_Z,
                    TravelState::Flying,
                    false,
                    0.0,
                )
                .unwrap();
            for _ in 0..40 {
                character
                    .update(0.25, &body, Vec3::NEG_Z, TravelState::Flying, false, 0.0)
                    .unwrap();
                if character.player.motion == Motion::FlyHover {
                    break;
                }
            }
            assert_eq!(character.player.motion, Motion::FlyHover);
            assert_eq!(character.flight_playbacks.len(), 2);
            assert!(character.flight_playbacks.iter().all(|playback| playback
                .actions
                .hover
                .is_some()
                && playback.player.motion == Motion::FlyHover));
            assert_eq!(character.posed.meshes.flight.len(), 2);
            assert!(character
                .posed
                .meshes
                .flight
                .iter()
                .all(|part| !part.is_empty()));
            for (part, part_pose) in character
                .assembly
                .flight
                .as_ref()
                .unwrap()
                .parts
                .iter()
                .zip(&character.posed.pose.flight)
            {
                let body_hanger = crate::model_asset::hook_matrix(
                    &character.assembly.body.skeleton,
                    &character.posed.pose.body,
                    part.parent_hook,
                )
                .unwrap();
                let wheel_pivot = crate::model_asset::hook_matrix(
                    &part.asset.skeleton,
                    part_pose,
                    part.child_hook,
                )
                .unwrap();
                let hanger_point = body_hanger.transform_point3(Vec3::ZERO);
                let wheel_point = wheel_pivot.transform_point3(Vec3::ZERO);
                assert!(
                    (hanger_point - wheel_point).length() < 1.0e-3,
                    "Nightshade double-wheel {} pivot is not seated on {}: body {:?}, wheel {:?}",
                    part.model_path,
                    part.parent_hook,
                    hanger_point,
                    wheel_point
                );
            }
            body.moving = true;
            character
                .update(0.1, &body, Vec3::NEG_Z, TravelState::Flying, false, 0.0)
                .unwrap();
            assert_eq!(character.player.motion, Motion::FlyForward);
            assert!(
                character.player.action.is_some(),
                "Nightshade flight forward clip"
            );
            checked = true;
            break;
        }
        assert!(
            checked,
            "no client with Nightshade flight 45971 was found under the corpus"
        );
    }

    fn test_sound(start: u32, end: Option<u32>, once: bool, event: u64) -> ActionSound {
        ActionSound {
            start,
            end,
            once,
            fired: false,
            expired: false,
            cue: SoundCue {
                channel: BODY_CHANNEL,
                event,
                paths: vec!["sfx/test/step.wav".into()],
                volume_min: 100,
                volume_max: 100,
                pitch_min: 0.0,
                pitch_max: 0.0,
                percent: 1.0,
                looping: false,
            },
        }
    }

    fn test_player(sounds: Vec<ActionSound>) -> ClipPlayer {
        ClipPlayer {
            motion: Motion::Run,
            action: Some(0),
            start: 0,
            end: 100,
            current: 0,
            looping: true,
            speed: 1.0,
            channel: BODY_CHANNEL,
            sounds,
            pending: Vec::new(),
        }
    }

    #[test]
    fn action_sfx_repeats_on_later_loops_and_emits_finite_stop() {
        let mut player = test_player(vec![test_sound(50, Some(80), false, 7)]);
        player.tick(40);
        assert!(player.drain_sounds().is_empty());
        player.tick(20);
        assert!(matches!(
            player.drain_sounds().as_slice(),
            [SoundCommand::Play(cue)] if cue.event == 7
        ));
        player.tick(30);
        assert!(matches!(
            player.drain_sounds().as_slice(),
            [SoundCommand::Stop {
                channel: BODY_CHANNEL,
                event: 7
            }]
        ));
        player.tick(20);
        assert!(player.drain_sounds().is_empty());
        player.tick(41);
        assert!(matches!(
            player.drain_sounds().as_slice(),
            [SoundCommand::Play(cue)] if cue.event == 7
        ));
    }

    #[test]
    fn action_sfx_once_does_not_retrigger_after_wrap() {
        let mut player = test_player(vec![test_sound(20, None, true, 9)]);
        player.tick(20);
        assert_eq!(player.drain_sounds().len(), 1);
        player.tick(100);
        assert!(player.drain_sounds().is_empty());
        player.tick(1);
        assert!(player.drain_sounds().is_empty());
        player.tick(101);
        assert!(player.drain_sounds().is_empty());
    }

    #[test]
    fn action_sfx_long_frame_drops_intermediate_loop_backlog() {
        let mut player = test_player(vec![test_sound(10, None, false, 11)]);
        player.tick(10);
        assert_eq!(player.drain_sounds().len(), 1);
        // Three complete loops pass; only the final loop's interval may emit.
        player.tick(350);
        let commands = player.drain_sounds();
        assert_eq!(
            commands
                .iter()
                .filter(|command| matches!(command, SoundCommand::Play(_)))
                .count(),
            1,
            "unexpected backlog: {commands:?}"
        );
    }

    #[test]
    fn transform_keeps_feet_at_body_position_and_faces_movement() {
        let matrix = character_transform(Vec3::new(3., 8., -2.), Vec3::X);
        assert_eq!(matrix.transform_point3(Vec3::ZERO), Vec3::new(3., 8., -2.));
        assert_eq!(matrix.transform_vector3(Vec3::Z), Vec3::X);
    }

    #[test]
    fn real_camera_eye_follows_head_translation_and_rotation() {
        // A translated head moves the eye by exactly the same amount: this is
        // the bob/sway the stable bind anchor deliberately discarded.
        let posed = posed_with_head(Mat4::from_translation(Vec3::new(2., 3., 4.)));
        assert_eq!(
            animated_eye_position(&posed, Some(0)).unwrap(),
            Vec3::new(2., 3. + HEAD_EYE_OFFSET, 4.)
        );

        // A head rolled 90 degrees about Z has its up axis along -X, so the
        // eye offset tilts with the head instead of staying vertical.
        let tilted = Mat4::from_rotation_translation(
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(2., 3., 4.),
        );
        let eye = animated_eye_position(&posed_with_head(tilted), Some(0)).unwrap();
        assert!(
            (eye - Vec3::new(2. - HEAD_EYE_OFFSET, 3., 4.)).length() < 1e-5,
            "{eye:?}"
        );
    }

    #[test]
    fn real_camera_eye_rejects_a_broken_head_bone() {
        let posed = posed_with_head(Mat4::IDENTITY);
        assert!(animated_eye_position(&posed, Some(7)).is_err());
        let degenerate = Mat4::from_cols_array(&[f32::NAN; 16]);
        assert!(animated_eye_position(&posed_with_head(degenerate), Some(0)).is_err());
    }
}
