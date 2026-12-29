//! One-time importer for server-authored Perfect World population data.
//!
//! Server release labels are deliberately separate from the npcgen binary
//! version. The user supplies the release label (for example "1.4.2"); this
//! parser independently validates npcgen.data versions 4 through 11.
use crate::ecmodel;
use crate::modules::designer::catalog::Catalog;
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

const MAX_AREAS: usize = 2_000_000;
const MAX_GENERATORS_PER_AREA: usize = 100_000;
const MAX_OUTPUT_SPAWNS: usize = 2_000_000;
const DATA_MAGIC: &[u8; 8] = b"PWEPOP02";

#[derive(Clone, Debug)]
pub struct ImportedSpawn {
    pub template_id: u32,
    /// Which elements.data template table this id names: true for the server
    /// NPC table, false for the monster table.
    pub is_npc: bool,
    /// Fingerprint of the server release's own template model path. Zero means
    /// the server elements.data did not contain this template.
    pub model_fingerprint: u64,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub area_center: [f32; 3],
    pub area_extents: [f32; 3],
    pub area_type: i32,
    pub group_type: i32,
    pub area_index: u32,
    pub generator_index: u32,
    pub respawn_seconds: i32,
    pub dead_seconds: i32,
    pub aggressive: u32,
    pub path_id: i32,
    pub path_loop: i32,
    pub path_runs: bool,
    pub ground_offset: f32,
    pub water_offset: f32,
    pub respawn_lower: i32,
}

#[derive(Clone, Debug, Default)]
pub struct MapImport {
    pub map_id: String,
    pub npcgen_version: u32,
    pub elements_version: u32,
    pub areas: usize,
    pub generators: usize,
    pub inactive_areas: usize,
    pub spawns: Vec<ImportedSpawn>,
    pub missing_paths: Vec<i32>,
    pub routes: HashMap<i32, Vec<[f32; 3]>>,
}

#[derive(Clone, Debug)]
pub struct ImportReport {
    pub release_label: String,
    pub config_root: PathBuf,
    pub maps: Vec<MapImport>,
    pub output_dir: PathBuf,
}

#[derive(Debug)]
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("npcgen offset overflow")?;
        let value = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated binary data at byte {}", self.pos))?;
        self.pos = end;
        Ok(value)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn vec3(&mut self) -> Result<[f32; 3], String> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
    fn skip(&mut self, n: usize) -> Result<(), String> {
        self.take(n).map(|_| ())
    }
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

#[derive(Clone)]
struct PendingGenerator {
    template_id: u32,
    count: u32,
    refresh: i32,
    aggressive: u32,
    water_offset: f32,
    ground_offset: f32,
    path_id: i32,
    loop_type: i32,
    speed_flag: i32,
    dead_time: i32,
    refresh_lower: i32,
}
struct PendingArea {
    area_type: i32,
    position: [f32; 3],
    direction: [f32; 3],
    extents: [f32; 3],
    npc_type: i32,
    group_type: i32,
    init: bool,
    controller: i32,
    generators: Vec<PendingGenerator>,
}

fn checked_count(value: i32, what: &str, limit: usize) -> Result<usize, String> {
    if value < 0 || value as usize > limit {
        return Err(format!("invalid {what} count {value}"));
    }
    Ok(value as usize)
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn position_in_area(center: [f32; 3], ext: [f32; 3], instance_id: u32, index: u32) -> [f32; 3] {
    if ext.iter().all(|v| v.abs() < 1e-3) {
        return center;
    }
    let seed = ((instance_id as u64) << 20) | index as u64;
    let unit = |value: u64| ((mix(value) >> 40) as f32) / 16_777_216.0;
    let x = unit(seed);
    let z = unit(seed ^ 0xA5A5_A5A5_A5A5_A5A5);
    let y = unit(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    [
        center[0] + (x - 0.5) * ext[0],
        center[1] + (y - 0.5) * ext[1],
        center[2] + (z - 0.5) * ext[2],
    ]
}

/// Parse the complete file, including resources, dynamic objects and
/// controllers, before publishing any placements. This avoids interpreting
/// later sections at the wrong offsets when an older format omits fields.
pub fn parse_npcgen(bytes: &[u8], map_id: &str) -> Result<MapImport, String> {
    let mut r = Reader::new(bytes);
    let version = r.u32()?;
    if !(4..=11).contains(&version) {
        return Err(format!(
            "unsupported npcgen.data format version {version} (supported: 4–11)"
        ));
    }
    let ai_count = checked_count(r.i32()?, "AI area", MAX_AREAS)?;
    let resource_count = checked_count(r.i32()?, "resource area", MAX_AREAS)?;
    let dynamic_count = if version >= 6 {
        checked_count(r.i32()?, "dynamic object", MAX_AREAS)?
    } else {
        0
    };
    let controller_count = if version >= 7 {
        checked_count(r.i32()?, "controller", MAX_AREAS)?
    } else {
        0
    };
    let area_stride = if version >= 7 { 71 } else { 59 };
    if ai_count
        .checked_mul(area_stride)
        .is_none_or(|needed| needed > r.remaining())
    {
        return Err("npcgen.data has a truncated AI area section".into());
    }

    let mut areas = Vec::with_capacity(ai_count);
    let mut total_generators = 0usize;
    for area_index in 0..ai_count {
        let area_type = r.i32()?;
        let count = checked_count(r.i32()?, "generator in area", MAX_GENERATORS_PER_AREA)?;
        total_generators = total_generators
            .checked_add(count)
            .ok_or("generator count overflow")?;
        let position = r.vec3()?;
        let direction = r.vec3()?;
        let extents = r.vec3()?;
        let npc_type = r.i32()?;
        let group_type = r.i32()?;
        let init = r.u8()? != 0;
        let _auto_revive = r.u8()? != 0;
        let _valid_once = r.u8()? != 0;
        let _generator_id = r.u32()?;
        let controller = if version >= 7 {
            let id = r.i32()?;
            let _life_time = r.i32()?;
            let _max_num = r.i32()?;
            id
        } else {
            0
        };

        let generator_stride = if version >= 11 { 64 } else { 60 };
        if count
            .checked_mul(generator_stride)
            .is_none_or(|needed| needed > r.remaining())
        {
            return Err(format!(
                "AI area {area_index} has a truncated generator list"
            ));
        }
        let mut generators = Vec::with_capacity(count);
        for _ in 0..count {
            let template_id = r.u32()?;
            let count = r.u32()?;
            let refresh = r.i32()?;
            let _died_times = r.u32()?;
            let aggressive = r.u32()?;
            let water_offset = r.f32()?;
            let ground_offset = r.f32()?;
            r.skip(16)?; // faction ids and faction booleans
            let path_id = r.i32()?;
            let loop_type = r.i32()?;
            let speed_flag = r.i32()?;
            let dead_time = r.i32()?;
            let refresh_lower = if version >= 11 { r.i32()? } else { 0 };
            if template_id != 0 {
                generators.push(PendingGenerator {
                    template_id,
                    count,
                    refresh,
                    aggressive,
                    water_offset,
                    ground_offset,
                    path_id,
                    loop_type,
                    speed_flag,
                    dead_time,
                    refresh_lower,
                });
            }
        }
        if !matches!(area_type, 0 | 1) {
            return Err(format!(
                "AI area {area_index} uses unsupported area type {area_type}"
            ));
        }
        if !position
            .iter()
            .chain(direction.iter())
            .chain(extents.iter())
            .all(|v| v.is_finite())
        {
            return Err(format!(
                "AI area {area_index} contains non-finite coordinates"
            ));
        }
        areas.push(PendingArea {
            area_type,
            position,
            direction,
            extents,
            npc_type,
            group_type,
            init,
            controller,
            generators,
        });
    }

    // Resource areas are parsed and consumed even though Populator currently
    // renders NPC/monster templates only. Their format differs at v6 and v7.
    let resource_stride = if version >= 7 {
        42
    } else if version >= 6 {
        34
    } else {
        31
    };
    if resource_count
        .checked_mul(resource_stride)
        .is_none_or(|needed| needed > r.remaining())
    {
        return Err("npcgen.data has a truncated resource area section".into());
    }
    for area_index in 0..resource_count {
        r.skip(20)?; // position and X/Z extents
        let count = checked_count(r.i32()?, "resource generator", MAX_GENERATORS_PER_AREA)?;
        r.skip(7)?; // init, auto-revive, valid-once, generator id
        if version >= 6 {
            r.skip(3)?; // compressed direction and radius
        }
        if version >= 7 {
            r.skip(8)?; // controller id and maximum count
        }
        let generator_bytes = count
            .checked_mul(20)
            .ok_or("resource generator size overflow")?;
        if generator_bytes > r.remaining() {
            return Err(format!(
                "resource area {area_index} has a truncated generator list"
            ));
        }
        r.skip(generator_bytes)?;
    }

    // Dynamic object record: v5 has no section; v6-8: 19 B, v9: 23 B,
    // v10-11: 24 B. The compressed direction is deliberately not decoded as
    // a yaw; treating its bytes as an angle would create incorrect rotation.
    let dyn_stride = if version >= 10 {
        24
    } else if version >= 9 {
        23
    } else {
        19
    };
    let dynamic_bytes = dynamic_count
        .checked_mul(dyn_stride)
        .ok_or("dynamic object size overflow")?;
    if dynamic_bytes > r.remaining() {
        return Err("npcgen.data has a truncated dynamic object section".into());
    }
    r.skip(dynamic_bytes)?;

    let controller_stride = if version >= 8 { 199 } else { 195 };
    if controller_count
        .checked_mul(controller_stride)
        .is_none_or(|needed| needed > r.remaining())
    {
        return Err("npcgen.data has a truncated controller section".into());
    }
    let mut controller_active = HashMap::with_capacity(controller_count);
    for _ in 0..controller_count {
        let id = r.u32()?;
        let _controller_id = r.i32()?;
        r.skip(128)?;
        let active = r.u8()? != 0;
        let stride = if version >= 8 { 199 } else { 195 };
        let already = 4 + 4 + 128 + 1;
        r.skip(stride - already)?;
        if controller_active.insert(id, active).is_some() {
            return Err(format!(
                "npcgen.data v{version} contains duplicate controller id {id}"
            ));
        }
    }
    if r.remaining() != 0 {
        return Err(format!(
            "npcgen.data v{version} has {} unexplained trailing bytes",
            r.remaining()
        ));
    }

    let mut output = MapImport {
        map_id: map_id.to_string(),
        npcgen_version: version,
        areas: ai_count,
        generators: total_generators,
        ..Default::default()
    };
    let mut instance_counter: u32 = 1000;
    for (area_index, area) in areas.into_iter().enumerate() {
        let active = area.controller == 0
            || controller_active
                .get(&(area.controller as u32))
                .copied()
                .unwrap_or(true);
        if !area.init || !active {
            if !active {
                output.inactive_areas += 1;
            }
            continue;
        }
        for (generator_index, generator) in area.generators.into_iter().enumerate() {
            let count = if matches!(area.group_type, 1 | 2) && generator_index == 0 {
                generator.count.min(1)
            } else {
                generator.count
            };
            let new_len = output
                .spawns
                .len()
                .checked_add(count as usize)
                .ok_or("spawn count overflow")?;
            if new_len > MAX_OUTPUT_SPAWNS {
                return Err(format!(
                    "map {map_id} exceeds the safe {MAX_OUTPUT_SPAWNS} spawn import limit"
                ));
            }
            for instance in 0..count {
                instance_counter = instance_counter.wrapping_add(1);
                let instance_id = 0x8000_0000u32 | (instance_counter & 0x3fff_ffff);
                let position = position_in_area(area.position, area.extents, instance_id, instance);
                output.spawns.push(ImportedSpawn {
                    template_id: generator.template_id,
                    is_npc: area.npc_type == 1,
                    model_fingerprint: 0,
                    position,
                    direction: area.direction,
                    area_center: area.position,
                    area_extents: area.extents,
                    area_type: area.area_type,
                    group_type: area.group_type,
                    area_index: area_index as u32,
                    generator_index: generator_index as u32,
                    respawn_seconds: generator.refresh,
                    dead_seconds: generator.dead_time,
                    aggressive: generator.aggressive,
                    path_id: generator.path_id,
                    path_loop: generator.loop_type,
                    path_runs: generator.speed_flag == 1,
                    ground_offset: generator.ground_offset,
                    water_offset: generator.water_offset,
                    respawn_lower: generator.refresh_lower,
                });
            }
        }
    }
    Ok(output)
}

#[derive(Clone)]
struct Curve {
    id: i32,
    global: i32,
    next_global: i32,
    points: Vec<[f32; 3]>,
    segments: Vec<Segment>,
}
#[derive(Clone, Copy)]
struct Segment {
    control_a: [f32; 3],
    control_b: [f32; 3],
    start: usize,
    end: usize,
    length: f32,
}
impl Segment {
    fn bezier(&self, points: &[[f32; 3]], t: f32) -> [f32; 3] {
        let (p0, p1, p2, p3) = (
            points[self.start],
            self.control_a,
            self.control_b,
            points[self.end],
        );
        let mut out = [0.0; 3];
        for axis in 0..3 {
            let c = 3.0 * (p1[axis] - p0[axis]);
            let b = 3.0 * (p2[axis] - p1[axis]) - c;
            let a = p3[axis] - p0[axis] - c - b;
            out[axis] = a * t * t * t + b * t * t + c * t + p0[axis];
        }
        out
    }
}
fn sample_curve(curve: &Curve, out: &mut Vec<[f32; 3]>) {
    const SPEED: f32 = 8.0;
    if curve.segments.is_empty() || curve.points.is_empty() {
        return;
    }
    let durations: Vec<f32> = curve
        .segments
        .iter()
        .map(|segment| (segment.length * (1000.0 / SPEED)).max(0.0))
        .collect();
    let total: f32 = durations.iter().sum();
    let eval = |milliseconds: f32| -> [f32; 3] {
        if total <= 0.0 {
            return curve.segments[curve.segments.len() - 1].bezier(&curve.points, 1.0);
        }
        let mut elapsed = milliseconds.clamp(0.0, total);
        for (index, duration) in durations.iter().enumerate() {
            if elapsed <= *duration || index + 1 == durations.len() {
                let t = if *duration > 0.0 {
                    (elapsed / *duration).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                return curve.segments[index].bezier(&curve.points, t);
            }
            elapsed -= *duration;
        }
        curve.segments[curve.segments.len() - 1].bezier(&curve.points, 1.0)
    };
    let start = out.len();
    let mut elapsed = 0.0f32;
    while elapsed < total {
        out.push(eval(elapsed));
        elapsed += 1000.0;
        if out.len() - start > 1_000_000 {
            break;
        }
    }
    out.push(eval(total));
}

/// Parse path.sev's Bezier records and produce the same 1-second, 8-unit/s
/// sampled point routes the server path manager walks. Curves chained through
/// global IDs are concatenated; cyclic chains are stopped safely.
pub fn parse_paths(bytes: &[u8]) -> Result<HashMap<i32, Vec<[f32; 3]>>, String> {
    if bytes.is_empty() {
        return Ok(HashMap::new());
    }
    let mut r = Reader::new(bytes);
    let version = r.i32()?;
    if !(0..=1).contains(&version) {
        return Err(format!("unsupported path.sev version {version}"));
    }
    let count = checked_count(r.i32()?, "path curve", MAX_AREAS)?;
    let mut curves = Vec::with_capacity(count);
    let mut ids = HashSet::with_capacity(count);
    for _ in 0..count {
        let curve_version = r.u32()?;
        let id = r.i32()?;
        let (global, next_global) = if curve_version >= 2 {
            (r.i32()?, r.i32()?)
        } else {
            (-1, -1)
        };
        if !ids.insert(id) {
            return Err(format!("path.sev contains duplicate curve id {id}"));
        }
        let point_count = checked_count(r.i32()?, "path point", MAX_OUTPUT_SPAWNS)?;
        if point_count
            .checked_mul(24)
            .is_none_or(|needed| needed > r.remaining())
        {
            return Err(format!("path.sev curve {id} has a truncated point table"));
        }
        let mut points = Vec::with_capacity(point_count);
        for _ in 0..point_count {
            let point = r.vec3()?;
            if !point.iter().all(|v| v.is_finite()) {
                return Err(format!("path.sev curve {id} has a non-finite point"));
            }
            points.push(point);
            r.skip(12)?; // tangent direction stored alongside each point
        }
        let segment_count = checked_count(r.i32()?, "path segment", MAX_OUTPUT_SPAWNS)?;
        if segment_count
            .checked_mul(36)
            .is_none_or(|needed| needed > r.remaining())
        {
            return Err(format!("path.sev curve {id} has a truncated segment table"));
        }
        let mut segments = Vec::with_capacity(segment_count);
        for _ in 0..segment_count {
            let mut control_a = r.vec3()?;
            let mut control_b = r.vec3()?;
            let start = checked_count(
                r.i32()?,
                "path segment start index",
                point_count.saturating_sub(1).max(1),
            )?;
            let end = checked_count(
                r.i32()?,
                "path segment end index",
                point_count.saturating_sub(1).max(1),
            )?;
            let mut length = r.f32()?;
            if start >= point_count || end >= point_count {
                return Err(format!("path.sev curve {id} has an invalid segment"));
            }
            // Some shipped path.sev files contain degenerate segments with
            // NaN/Inf Bezier controls or lengths. Keep the route walkable by
            // rebuilding those segments as straight lines between their own
            // endpoints instead of rejecting the whole map.
            let p0 = points[start];
            let p3 = points[end];
            let chord =
                ((p3[0] - p0[0]).powi(2) + (p3[1] - p0[1]).powi(2) + (p3[2] - p0[2]).powi(2))
                    .sqrt();
            if !control_a.iter().all(|v| v.is_finite()) {
                control_a = [
                    p0[0] + (p3[0] - p0[0]) / 3.0,
                    p0[1] + (p3[1] - p0[1]) / 3.0,
                    p0[2] + (p3[2] - p0[2]) / 3.0,
                ];
            }
            if !control_b.iter().all(|v| v.is_finite()) {
                control_b = [
                    p0[0] + (p3[0] - p0[0]) * (2.0 / 3.0),
                    p0[1] + (p3[1] - p0[1]) * (2.0 / 3.0),
                    p0[2] + (p3[2] - p0[2]) * (2.0 / 3.0),
                ];
            }
            if !length.is_finite() || length < 0.0 {
                length = chord;
            }
            if !length.is_finite() {
                length = 0.0;
            }
            segments.push(Segment {
                control_a,
                control_b,
                start,
                end,
                length,
            });
        }
        curves.push(Curve {
            id,
            global,
            next_global,
            points,
            segments,
        });
    }
    if r.remaining() != 0 {
        return Err(format!("path.sev has {} trailing bytes", r.remaining()));
    }
    let mut global_ids = HashSet::new();
    for curve in &curves {
        if curve.global > 0 && !global_ids.insert(curve.global) {
            return Err(format!(
                "path.sev contains duplicate global curve id {}",
                curve.global
            ));
        }
    }
    let by_global: HashMap<i32, usize> = curves
        .iter()
        .enumerate()
        .filter(|(_, curve)| curve.global > 0)
        .map(|(index, curve)| (curve.global, index))
        .collect();
    let mut routes = HashMap::new();
    let mut total_route_points = 0usize;
    for curve in &curves {
        let mut points = Vec::new();
        let mut current = Some(curve);
        let mut visited = HashSet::new();
        while let Some(part) = current {
            if !visited.insert(part.id) {
                return Err(format!(
                    "path.sev contains a cyclic curve chain starting at {}",
                    curve.id
                ));
            }
            sample_curve(part, &mut points);
            current = if part.next_global < 0 {
                None
            } else {
                let next = by_global.get(&part.next_global).ok_or_else(|| {
                    format!(
                        "path.sev curve {} references missing next global id {}",
                        part.id, part.next_global
                    )
                })?;
                Some(&curves[*next])
            };
        }
        total_route_points = total_route_points
            .checked_add(points.len())
            .ok_or("route point count overflow")?;
        if total_route_points > MAX_OUTPUT_SPAWNS {
            return Err(format!(
                "path.sev expands beyond the safe {MAX_OUTPUT_SPAWNS} sampled route-point limit"
            ));
        }
        routes.insert(curve.id, points);
    }
    Ok(routes)
}

pub const ELEMENTS_V7_SIZES: [usize; 58] = [
    84, 68, 356, 1404, 68, 72, 1104, 68, 72, 1156, 68, 68, 376, 68, 68, 368, 68, 364, 68, 624, 68,
    348, 516, 488, 348, 348, 352, 348, 208, 888, 68, 892, 68, 340, 68, 436, 84, 196, 1500, 72,
    1224, 72, 72, 200, 200, 196, 196, 644, 584, 72, 460, 328, 72, 68, 1224, 72, 68, 848,
];
const ELEMENTS_V80_SIZES: [usize; 58] = [
    84, 68, 356, 1420, 68, 72, 1128, 68, 72, 1168, 68, 68, 376, 68, 68, 368, 68, 364, 68, 624, 68,
    348, 524, 488, 348, 348, 352, 348, 208, 888, 68, 892, 68, 340, 68, 436, 84, 196, 1560, 72,
    3368, 72, 72, 200, 200, 1092, 1120, 644, 584, 72, 460, 328, 72, 68, 1228, 72, 68, 872,
];
const ELEMENTS_V101_SIZES: [usize; 58] = [
    84, 68, 356, 1420, 68, 72, 1128, 68, 72, 1168, 68, 68, 376, 68, 68, 368, 68, 364, 68, 624, 68,
    348, 524, 488, 348, 348, 352, 348, 208, 888, 68, 892, 68, 340, 68, 436, 84, 196, 1616, 72,
    3368, 72, 72, 200, 200, 1092, 1120, 644, 584, 72, 460, 328, 72, 68, 1228, 72, 68, 872,
];
const ELEMENTS_V145_SIZES: [usize; 58] = [
    84, 68, 356, 1424, 68, 72, 1132, 68, 72, 1172, 68, 68, 376, 68, 68, 368, 68, 364, 68, 624, 68,
    348, 776, 488, 348, 348, 352, 348, 208, 888, 68, 892, 68, 340, 68, 476, 84, 196, 1664, 72,
    4392, 72, 72, 200, 200, 1092, 1124, 644, 1096, 72, 460, 328, 72, 68, 1228, 72, 68, 880,
];
const ELEMENTS_V156_SIZES: [usize; 58] = [
    84, 68, 356, 1556, 68, 72, 1132, 68, 72, 1172, 68, 68, 376, 68, 68, 368, 68, 364, 68, 624, 68,
    348, 776, 488, 348, 348, 352, 348, 208, 888, 68, 892, 68, 340, 68, 476, 84, 196, 1664, 72,
    4392, 72, 72, 200, 200, 1092, 1124, 644, 1096, 72, 460, 328, 72, 68, 1228, 72, 68, 880,
];

fn read_u32_at(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset.checked_add(4).ok_or("elements offset overflow")?)
        .ok_or_else(|| format!("elements.data is truncated at byte {offset}"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn insert_server_template(
    output: &mut HashMap<u32, (bool, u64)>,
    id: u32,
    is_npc: bool,
    model: &str,
) -> Result<(), String> {
    if id == 0 {
        return Ok(());
    }
    let fingerprint = if model.trim().is_empty() {
        0
    } else {
        model_fingerprint(model)
    };
    if let Some(previous) = output.insert(id, (is_npc, fingerprint)) {
        if previous != (is_npc, fingerprint) {
            return Err(format!(
                "server elements.data contains conflicting template definitions for template {id}"
            ));
        }
    }
    Ok(())
}

/// Read only the two fixed-size tables needed to validate NPC/monster visual
/// identities. Layout sizes are pinned to the measured v7, v10, v80, v85,
/// v101, v145, v156 and v159 catalogs; v27 uses the application's existing
/// complete parser.
fn parse_server_template_models(bytes: &[u8]) -> Result<(u32, HashMap<u32, (bool, u64)>), String> {
    let raw_version = read_u32_at(bytes, 0)?;
    if raw_version >> 16 != 0x3000 {
        return Err(format!(
            "unrecognized elements.data header 0x{raw_version:08x}"
        ));
    }
    let version = raw_version & 0xffff;
    if version == 27 {
        let catalog = Catalog::parse_v27(bytes).map_err(|e| format!("elements.data v27: {e}"))?;
        let mut models = HashMap::new();
        for item in &catalog.monsters {
            insert_server_template(&mut models, item.id, false, &item.model)?;
        }
        for item in &catalog.npcs {
            insert_server_template(&mut models, item.id, true, &item.model)?;
        }
        return Ok((version, models));
    }
    let (header_size, sizes): (usize, &[usize]) = match version {
        7 => (4, &ELEMENTS_V7_SIZES),
        10 => (8, &ELEMENTS_V7_SIZES),
        80 | 85 => (8, &ELEMENTS_V80_SIZES),
        101 => (8, &ELEMENTS_V101_SIZES),
        145 => (8, &ELEMENTS_V145_SIZES),
        156 | 159 => (8, &ELEMENTS_V156_SIZES),
        other => return Err(format!(
            "unsupported server elements.data version {other}; supported template layouts: 7, 10, 27, 80, 85, 101, 145, 156 and 159"
        )),
    };
    if bytes.len() < header_size {
        return Err("elements.data header is truncated".into());
    }
    let mut offset = header_size;
    let mut models = HashMap::new();
    for (table_index, record_size) in sizes.iter().copied().enumerate() {
        let count = read_u32_at(bytes, offset)? as usize;
        offset = offset.checked_add(4).ok_or("elements offset overflow")?;
        let table_bytes = count
            .checked_mul(record_size)
            .ok_or("elements table size overflow")?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or("elements table end overflow")?;
        let records = bytes
            .get(offset..end)
            .ok_or_else(|| format!("elements.data table {table_index} is truncated"))?;
        if table_index == 38 || table_index == 57 {
            let model_offset = if table_index == 38 { 144 } else { 80 };
            let is_npc = table_index == 57;
            for record in records.chunks_exact(record_size) {
                let id = u32::from_le_bytes(record[..4].try_into().unwrap());
                let raw_model = &record[model_offset..model_offset + 128];
                let end = raw_model
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(raw_model.len());
                let decoded = encoding_rs::GBK.decode(&raw_model[..end]).0;
                let model = ecmodel::normalize(decoded.trim());
                insert_server_template(&mut models, id, is_npc, &model)?;
            }
        }
        offset = end;
        // Every timestamped server layout (v10 and newer, except v27) carries a
        // tagged exporter block immediately after table 19.
        if header_size == 8 && table_index == 19 {
            let tag = read_u32_at(bytes, offset)?;
            if tag != 0xab76_89dd {
                return Err(format!("elements.data v{version}: expected exporter tag 0xab7689dd after table 19, got 0x{tag:08x}"));
            }
            let len = read_u32_at(bytes, offset + 4)? as usize;
            offset = offset
                .checked_add(8)
                .and_then(|v| v.checked_add(len))
                .and_then(|v| v.checked_add(4))
                .ok_or("elements exporter block size overflow")?;
            if offset > bytes.len() {
                return Err("elements.data exporter block is truncated".into());
            }
        }
    }
    Ok((version, models))
}

pub fn model_fingerprint(model: &str) -> u64 {
    let normalized = model.trim().replace('\\', "/").to_ascii_lowercase();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in normalized.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
fn find_elements_file(root: &Path) -> Result<Option<PathBuf>, String> {
    for candidate in [
        "elements.data",
        "data/elements.data",
        "element/data/elements.data",
        "config/elements.data",
    ] {
        let path = root.join(candidate);
        if path.is_file() {
            return Ok(Some(path));
        }
    }
    let entries = fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", root.display()))?;
        let kind = entry
            .file_type()
            .map_err(|e| format!("{}: {e}", entry.path().display()))?;
        if !kind.is_dir() {
            continue;
        }
        for candidate in ["config/elements.data", "elements.data"] {
            let path = entry.path().join(candidate);
            if path.is_file() {
                return Ok(Some(path));
            }
        }
    }
    Ok(None)
}

fn safe_label(label: &str) -> Result<String, String> {
    let label = label.trim();
    if label.is_empty()
        || label.len() > 40
        || !label.chars().any(|c| c.is_ascii_alphanumeric())
        || !label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ' '))
    {
        return Err(
            "release label must be 1–40 characters using letters, digits, spaces, '.', '-' or '_'"
                .into(),
        );
    }
    Ok(label.to_string())
}
fn slug(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}
fn user_populator_root() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")));
    let fallback = match std::env::current_exe() {
        Ok(executable) => executable
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| match std::env::current_dir() {
                Ok(path) => path,
                Err(error) => {
                    eprintln!("[Populator] unable to resolve current directory: {error}");
                    PathBuf::from(".")
                }
            }),
        Err(error) => {
            eprintln!("[Populator] unable to resolve executable directory: {error}");
            match std::env::current_dir() {
                Ok(path) => path,
                Err(error) => {
                    eprintln!("[Populator] unable to resolve current directory: {error}");
                    PathBuf::from(".")
                }
            }
        }
    };
    base.unwrap_or(fallback)
        .join("PerfectWorldExplorer/Populator")
}

fn directory_is_writable(path: &Path) -> bool {
    if let Err(error) = fs::create_dir_all(path) {
        eprintln!(
            "[Populator] cannot create placement directory {}: {error}",
            path.display()
        );
        return false;
    }
    let probe = path.join(format!(".pwe-write-test-{}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(file) => {
            drop(file);
            if let Err(error) = fs::remove_file(&probe) {
                eprintln!(
                    "[Populator] cannot remove write-test file {}: {error}",
                    probe.display()
                );
            }
            true
        }
        Err(error) => {
            eprintln!(
                "[Populator] placement directory {} is not writable: {error}",
                path.display()
            );
            false
        }
    }
}

/// Prefer the repository/portable data directory when writable so imported
/// datasets can be committed and shipped. Fall back to per-user storage when
/// the application is installed in a read-only directory.
pub fn placement_store_root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        let bundled = bundled_placement_store_root();
        if directory_is_writable(&bundled) {
            bundled
        } else {
            user_populator_root().join("placements")
        }
    })
    .clone()
}

/// Read-only datasets shipped alongside the application (or in the repository
/// data directory when running from a development checkout).
pub fn bundled_placement_store_root() -> PathBuf {
    let current_dir = match std::env::current_dir() {
        Ok(path) => path,
        Err(error) => {
            eprintln!("[Populator] unable to resolve current directory for bundled data: {error}");
            PathBuf::from(".")
        }
    };
    let current = current_dir.join("data/populator/placements");
    if current.join("README.md").is_file() {
        return current;
    }
    let executable_dir = match std::env::current_exe() {
        Ok(path) => path.parent().map(Path::to_path_buf),
        Err(error) => {
            eprintln!("[Populator] unable to resolve executable for bundled data: {error}");
            None
        }
    };
    if let Some(dir) = executable_dir
        .as_ref()
        .filter(|dir| dir.join("data/populator/placements").is_dir())
    {
        return dir.join("data/populator/placements");
    }
    current
}

pub fn find_release_dir(label: &str) -> Option<PathBuf> {
    let slug = match release_slug(label) {
        Ok(slug) => slug,
        Err(error) => {
            eprintln!("[Populator] invalid selected placement release {label:?}: {error}");
            return None;
        }
    };
    let mut roots = vec![placement_store_root()];
    let user_root = user_populator_root().join("placements");
    let bundled_root = bundled_placement_store_root();
    if !roots.contains(&user_root) {
        roots.push(user_root);
    }
    if !roots.contains(&bundled_root) {
        roots.push(bundled_root);
    }
    for root in roots {
        let candidate = root.join(&slug);
        let marker_path = candidate.join("release.txt");
        let marker = match fs::read_to_string(&marker_path) {
            Ok(marker) => marker,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                eprintln!("[Populator] cannot read {}: {error}", marker_path.display());
                continue;
            }
        };
        if marker.lines().any(|line| {
            line.strip_prefix("release=")
                .is_some_and(|value| value.trim() == label)
        }) {
            return Some(candidate);
        }
    }
    None
}

pub fn load_selected_release(_output_root: &Path) -> String {
    let path = user_populator_root().join("selected_release.txt");
    match fs::read_to_string(&path) {
        Ok(value) => value.trim().to_string(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => {
            eprintln!("[Populator] cannot read {}: {error}", path.display());
            String::new()
        }
    }
}
pub fn save_selected_release(_output_root: &Path, release: &str) -> Result<(), String> {
    let parent = user_populator_root();
    fs::create_dir_all(&parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let path = parent.join("selected_release.txt");
    if release.trim().is_empty() {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("{}: {error}", path.display())),
        }
    } else {
        let label = safe_label(release)?;
        fs::write(&path, label).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

pub fn converted_map_file(release_dir: &Path, map_id: &str) -> Option<PathBuf> {
    let exact = release_dir.join(map_id).join("placements.pwp");
    if exact.is_file() {
        return Some(exact);
    }
    let entries = match fs::read_dir(release_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!(
                "[Populator] cannot enumerate {}: {error}",
                release_dir.display()
            );
            return None;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                eprintln!(
                    "[Populator] cannot read an entry in {}: {error}",
                    release_dir.display()
                );
                continue;
            }
        };
        let kind = match entry.file_type() {
            Ok(kind) => kind,
            Err(error) => {
                eprintln!(
                    "[Populator] cannot inspect {}: {error}",
                    entry.path().display()
                );
                continue;
            }
        };
        if kind.is_dir()
            && entry
                .file_name()
                .to_string_lossy()
                .eq_ignore_ascii_case(map_id)
        {
            let candidate = entry.path().join("placements.pwp");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn available_releases(output_root: &Path) -> Result<Vec<String>, String> {
    let mut releases = Vec::new();
    let mut roots = vec![output_root.to_path_buf()];
    for root in [
        user_populator_root().join("placements"),
        bundled_placement_store_root(),
    ] {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    for root in roots {
        if !root.exists() {
            continue;
        }
        for entry in fs::read_dir(&root).map_err(|e| format!("{}: {e}", root.display()))? {
            let entry = entry.map_err(|e| e.to_string())?;
            if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
                continue;
            }
            let marker = entry.path().join("release.txt");
            let contents = match fs::read_to_string(&marker) {
                Ok(contents) => contents,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    eprintln!("[Populator] cannot read {}: {error}", marker.display());
                    continue;
                }
            };
            if let Some(label) = contents
                .lines()
                .find_map(|line| line.strip_prefix("release="))
            {
                if !label.trim().is_empty() {
                    releases.push(label.trim().to_string());
                }
            }
        }
    }
    releases.sort_by(|a, b| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
    releases.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    Ok(releases)
}

pub fn release_slug(label: &str) -> Result<String, String> {
    Ok(slug(&safe_label(label)?))
}

fn discover_maps(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let mut maps = Vec::new();
    let entries = fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", root.display()))?;
        if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            continue;
        }
        let candidate = entry.path().join("npcgen.data");
        if candidate.is_file() {
            let id = entry.file_name().to_string_lossy().to_string();
            maps.push((id, entry.path()));
        }
    }
    maps.sort_by(|a, b| a.0.cmp(&b.0));
    if maps.is_empty() {
        // Some distributions pass config/<realm>/ as the selected root.
        for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
                continue;
            }
            let nested = entry.path().join("config");
            if nested.is_dir() {
                maps.extend(discover_maps(&nested)?);
            }
        }
    }
    if maps.is_empty() {
        return Err(format!(
            "no map folders containing npcgen.data were found under {}",
            root.display()
        ));
    }
    let mut seen = HashSet::new();
    for (map_id, _) in &maps {
        if !seen.insert(map_id.to_ascii_lowercase()) {
            return Err(format!(
                "multiple realms contain a map named {}; select one realm's config folder rather than a parent containing several realms",
                map_id
            ));
        }
    }
    Ok(maps)
}

/// Import all map-local npcgen.data files from a server config root. Every
/// map is validated before any output is replaced, so a malformed dungeon
/// cannot leave a half-imported release behind.
pub fn import_config(
    root: &Path,
    release_label: &str,
    output_root: &Path,
) -> Result<ImportReport, String> {
    let label = safe_label(release_label)?;
    let elements_path = find_elements_file(root)?.ok_or_else(|| format!(
        "server elements.data was not found in {}; select the realm config folder containing elements.data and the map folders",
        root.display()
    ))?;
    let elements_bytes =
        fs::read(&elements_path).map_err(|e| format!("{}: {e}", elements_path.display()))?;
    let (elements_version, server_models) = parse_server_template_models(&elements_bytes)
        .map_err(|e| format!("{}: {e}", elements_path.display()))?;
    let maps_found = discover_maps(root)?;
    let mut maps = Vec::with_capacity(maps_found.len());
    for (map_id, map_dir) in maps_found {
        let npcgen_path = map_dir.join("npcgen.data");
        let bytes =
            fs::read(&npcgen_path).map_err(|e| format!("{}: {e}", npcgen_path.display()))?;
        let mut parsed =
            parse_npcgen(&bytes, &map_id).map_err(|e| format!("{}: {e}", npcgen_path.display()))?;
        parsed.elements_version = elements_version;
        for spawn in &mut parsed.spawns {
            if let Some((is_npc, fingerprint)) = server_models.get(&spawn.template_id) {
                spawn.is_npc = *is_npc;
                spawn.model_fingerprint = *fingerprint;
            } else {
                spawn.model_fingerprint = 0;
            }
        }
        let path_path = map_dir.join("path.sev");
        let routes = if path_path.exists() {
            let path_bytes =
                fs::read(&path_path).map_err(|e| format!("{}: {e}", path_path.display()))?;
            parse_paths(&path_bytes).map_err(|e| format!("{}: {e}", path_path.display()))?
        } else {
            HashMap::new()
        };
        let mut missing = HashSet::new();
        for spawn in &parsed.spawns {
            if spawn.path_id > 0 && !routes.contains_key(&spawn.path_id) {
                missing.insert(spawn.path_id);
            }
        }
        parsed.missing_paths = missing.into_iter().collect();
        parsed.missing_paths.sort_unstable();
        parsed.routes = routes;
        maps.push(parsed);
    }

    let destination = output_root.join(slug(&label));
    let backup = output_root.join(format!(".{}-previous", slug(&label)));
    let staging = output_root.join(format!(".{}-importing", slug(&label)));
    if staging.exists() {
        fs::remove_dir_all(&staging).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    let write_result = (|| -> Result<(), String> {
        for map in &maps {
            let dir = staging.join(&map.map_id);
            fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            write_map(&dir.join("placements.pwp"), map)?;
            let mut metadata = format!(
                "release={}\nelements_format={}\nnpcgen_format={}\nareas={}\ngenerators={}\nspawns={}\nroutes={}\ninactive_areas={}\nmissing_paths={}\n",
                label, map.elements_version, map.npcgen_version, map.areas, map.generators, map.spawns.len(), map.routes.len(),
                map.inactive_areas, map.missing_paths.len()
            );
            for id in &map.missing_paths {
                metadata.push_str(&format!("missing_path={id}\n"));
            }
            fs::write(dir.join("metadata.txt"), metadata).map_err(|e| e.to_string())?;
        }
        fs::write(
            staging.join("release.txt"),
            format!("release={label}\nmaps={}\n", maps.len()),
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    })();
    if let Err(error) = write_result {
        if let Err(cleanup_error) = fs::remove_dir_all(&staging) {
            eprintln!(
                "[Populator] cannot clean failed import staging directory {}: {cleanup_error}",
                staging.display()
            );
        }
        return Err(error);
    }
    let publish_result = (|| -> Result<(), String> {
        if destination.exists() {
            if backup.exists() {
                fs::remove_dir_all(&backup).map_err(|e| {
                    format!("removing previous import backup {}: {e}", backup.display())
                })?;
            }
            fs::rename(&destination, &backup).map_err(|e| {
                format!(
                    "replacing existing placement release {}: {e}",
                    destination.display()
                )
            })?;
            if let Err(error) = fs::rename(&staging, &destination) {
                return Err(match fs::rename(&backup, &destination) {
                    Ok(()) => format!("publishing imported data: {error}"),
                    Err(restore) => format!(
                        "publishing imported data: {error}; restoring the previous release also failed: {restore}"
                    ),
                });
            }
            if let Err(error) = fs::remove_dir_all(&backup) {
                eprintln!(
                    "[Populator] cannot remove previous release backup {}: {error}",
                    backup.display()
                );
            }
            Ok(())
        } else {
            fs::rename(&staging, &destination).map_err(|e| format!("publishing imported data: {e}"))
        }
    })();
    if let Err(error) = publish_result {
        if let Err(cleanup_error) = fs::remove_dir_all(&staging) {
            eprintln!(
                "[Populator] cannot clean failed import staging directory {}: {cleanup_error}",
                staging.display()
            );
        }
        return Err(error);
    }
    Ok(ImportReport {
        release_label: label,
        config_root: root.to_path_buf(),
        maps,
        output_dir: destination,
    })
}

fn write_map(path: &Path, map: &MapImport) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(16 + map.spawns.len() * 88);
    bytes.extend_from_slice(DATA_MAGIC);
    bytes.extend_from_slice(&map.npcgen_version.to_le_bytes());
    bytes.extend_from_slice(&(map.spawns.len() as u64).to_le_bytes());
    for s in &map.spawns {
        bytes.extend_from_slice(&s.template_id.to_le_bytes());
        bytes.extend_from_slice(&s.model_fingerprint.to_le_bytes());
        for value in s
            .position
            .iter()
            .chain(s.direction.iter())
            .chain(s.area_center.iter())
            .chain(s.area_extents.iter())
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&s.area_type.to_le_bytes());
        bytes.extend_from_slice(&s.group_type.to_le_bytes());
        bytes.extend_from_slice(&s.area_index.to_le_bytes());
        bytes.extend_from_slice(&s.generator_index.to_le_bytes());
        bytes.extend_from_slice(&s.respawn_seconds.to_le_bytes());
        bytes.extend_from_slice(&s.dead_seconds.to_le_bytes());
        bytes.extend_from_slice(&s.aggressive.to_le_bytes());
        bytes.extend_from_slice(&s.path_id.to_le_bytes());
        bytes.extend_from_slice(&s.path_loop.to_le_bytes());
        bytes.push(u8::from(s.path_runs));
        bytes.extend_from_slice(&s.ground_offset.to_le_bytes());
        bytes.extend_from_slice(&s.water_offset.to_le_bytes());
        bytes.extend_from_slice(&s.respawn_lower.to_le_bytes());
        bytes.push(u8::from(s.is_npc));
    }
    let mut route_ids: Vec<_> = map.routes.keys().copied().collect();
    route_ids.sort_unstable();
    bytes.extend_from_slice(&(route_ids.len() as i32).to_le_bytes());
    for id in route_ids {
        let points = &map.routes[&id];
        bytes.extend_from_slice(&id.to_le_bytes());
        bytes.extend_from_slice(&(points.len() as i32).to_le_bytes());
        for point in points {
            for value in point {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// A converted dataset file, including decoded route point lists.
pub fn read_map(
    path: &Path,
) -> Result<(u32, Vec<ImportedSpawn>, HashMap<i32, Vec<[f32; 3]>>), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = Reader::new(&bytes);
    if r.take(8)? != DATA_MAGIC {
        return Err(format!(
            "{} is not a Populator placement file",
            path.display()
        ));
    }
    let version = r.u32()?;
    if !(4..=11).contains(&version) {
        return Err(format!(
            "{} has unsupported npcgen format version {version}",
            path.display()
        ));
    }
    let count = usize::try_from(r.u32()? as u64 | ((r.u32()? as u64) << 32))
        .map_err(|_| "spawn count overflow")?;
    if count > MAX_OUTPUT_SPAWNS {
        return Err(format!(
            "{} declares too many spawns ({count})",
            path.display()
        ));
    }
    const RECORD_SIZE: usize = 4 + 8 + 12 * 4 + 9 * 4 + 1 + 4 * 3 + 1;
    let expected_min = count
        .checked_mul(RECORD_SIZE)
        .and_then(|n| n.checked_add(20))
        .ok_or("placement file size overflow")?;
    if expected_min > bytes.len() {
        return Err(format!(
            "{} is truncated: needs at least {expected_min} bytes",
            path.display()
        ));
    }
    let mut spawns = Vec::with_capacity(count);
    for _ in 0..count {
        let template_id = r.u32()?;
        let model_fingerprint = r.u64()?;
        let position = r.vec3()?;
        let direction = r.vec3()?;
        let area_center = r.vec3()?;
        let area_extents = r.vec3()?;
        let area_type = r.i32()?;
        let group_type = r.i32()?;
        let area_index = r.u32()?;
        let generator_index = r.u32()?;
        let respawn_seconds = r.i32()?;
        let dead_seconds = r.i32()?;
        let aggressive = r.u32()?;
        let path_id = r.i32()?;
        let path_loop = r.i32()?;
        let path_runs = r.u8()? != 0;
        let ground_offset = r.f32()?;
        let water_offset = r.f32()?;
        let respawn_lower = r.i32()?;
        let is_npc = r.u8()? != 0;
        if template_id == 0
            || !matches!(area_type, 0 | 1)
            || !position
                .iter()
                .chain(direction.iter())
                .chain(area_center.iter())
                .chain(area_extents.iter())
                .chain([ground_offset, water_offset].iter())
                .all(|v| v.is_finite())
        {
            return Err(format!(
                "{} contains an invalid placement record",
                path.display()
            ));
        }
        spawns.push(ImportedSpawn {
            template_id,
            is_npc,
            model_fingerprint,
            position,
            direction,
            area_center,
            area_extents,
            area_type,
            group_type,
            area_index,
            generator_index,
            respawn_seconds,
            dead_seconds,
            aggressive,
            path_id,
            path_loop,
            path_runs,
            ground_offset,
            water_offset,
            respawn_lower,
        });
    }
    let route_count = checked_count(r.i32()?, "converted route", MAX_AREAS)?;
    if route_count
        .checked_mul(8)
        .is_none_or(|minimum| minimum > r.remaining())
    {
        return Err(format!("{} has a truncated route table", path.display()));
    }
    let mut routes = HashMap::with_capacity(route_count);
    for _ in 0..route_count {
        let id = r.i32()?;
        let points = checked_count(r.i32()?, "converted route point", MAX_OUTPUT_SPAWNS)?;
        if points
            .checked_mul(12)
            .is_none_or(|needed| needed > r.remaining())
        {
            return Err(format!("{} has a truncated route {id}", path.display()));
        }
        if points > 0 {
            let mut route = Vec::with_capacity(points);
            for _ in 0..points {
                let point = r.vec3()?;
                if !point.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "{} contains a non-finite route point",
                        path.display()
                    ));
                }
                route.push(point);
            }
            if routes.insert(id, route).is_some() {
                return Err(format!(
                    "{} contains duplicate route id {id}",
                    path.display()
                ));
            }
        }
    }
    if r.remaining() != 0 {
        return Err(format!("{} has trailing data", path.display()));
    }
    Ok((version, spawns, routes))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn push_i32(bytes: &mut Vec<u8>, value: i32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn push_f32(bytes: &mut Vec<u8>, value: f32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn push_vec3(bytes: &mut Vec<u8>, value: [f32; 3]) {
        for v in value {
            push_f32(bytes, v);
        }
    }

    fn one_spawn_npcgen(version: u32, controller_active: bool) -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, version);
        push_i32(&mut b, 1); // AI areas
        push_i32(&mut b, 0); // resource areas
        if version >= 6 {
            push_i32(&mut b, 0);
        } // dynamic objects
        if version >= 7 {
            push_i32(&mut b, 1);
        } // controllers
        push_i32(&mut b, 0); // ground area
        push_i32(&mut b, 1); // one generator
        push_vec3(&mut b, [10.0, 20.0, 30.0]);
        push_vec3(&mut b, [0.0, 0.0, 1.0]);
        push_vec3(&mut b, [8.0, 4.0, 6.0]);
        push_i32(&mut b, 0); // npc type
        push_i32(&mut b, 0); // group type
        b.extend_from_slice(&[1, 1, 1]); // init, auto revive, valid once
        push_u32(&mut b, 99); // generator id
        if version >= 7 {
            push_i32(&mut b, 7); // controller id
            push_i32(&mut b, 0); // lifetime
            push_i32(&mut b, 0); // max number
        }
        push_u32(&mut b, 12345); // template
        push_u32(&mut b, 2); // count
        push_i32(&mut b, 30); // refresh
        push_u32(&mut b, 0); // died times
        push_u32(&mut b, 1); // aggressive
        push_f32(&mut b, 0.0); // water offset
        push_f32(&mut b, 0.5); // ground offset
        b.extend_from_slice(&[0; 16]); // faction data
        push_i32(&mut b, 77); // path id
        push_i32(&mut b, 2); // loop type
        push_i32(&mut b, 1); // run flag
        push_i32(&mut b, 60); // dead time
        if version >= 11 {
            push_i32(&mut b, 15);
        } // lower refresh
        if version >= 7 {
            push_u32(&mut b, 7); // controller record id
            push_i32(&mut b, 0); // controller id
            b.extend_from_slice(&[0; 128]); // name
            b.push(u8::from(controller_active));
            let stride = if version >= 8 { 199 } else { 195 };
            b.extend_from_slice(&vec![0; stride - 137]);
        }
        b
    }

    fn auxiliary_npcgen(version: u32) -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, version);
        push_i32(&mut b, 0); // AI areas
        push_i32(&mut b, 1); // resource areas
        if version >= 6 {
            push_i32(&mut b, 1);
        } // dynamic objects
        if version >= 7 {
            push_i32(&mut b, 1);
        } // controllers
        push_vec3(&mut b, [1.0, 2.0, 3.0]); // resource position
        push_f32(&mut b, 4.0); // X extent
        push_f32(&mut b, 5.0); // Z extent
        push_i32(&mut b, 0); // resource generators
        b.extend_from_slice(&[1, 1, 1]); // init, auto revive, valid once
        push_u32(&mut b, 0); // generator id
        if version >= 6 {
            b.extend_from_slice(&[0, 0]); // compressed direction
            b.push(0); // radius
        }
        if version >= 7 {
            push_i32(&mut b, 0); // controller id
            push_i32(&mut b, 0); // max count
        }
        if version >= 6 {
            push_u32(&mut b, 92); // dynamic object id
            push_vec3(&mut b, [10.0, 20.0, 30.0]);
            b.extend_from_slice(&[0, 0]); // compressed direction
            b.push(0); // radius
            if version >= 9 {
                push_i32(&mut b, 0);
            }
            if version >= 10 {
                b.push(1);
            }
        }
        if version >= 7 {
            push_u32(&mut b, 7);
            push_i32(&mut b, 0);
            b.extend_from_slice(&[0; 128]);
            b.push(1);
            let stride = if version >= 8 { 199 } else { 195 };
            b.extend_from_slice(&vec![0; stride - 137]);
        }
        b
    }

    fn server_elements_fixture(version: u32) -> Vec<u8> {
        let sizes: &[usize] = match version {
            7 => &ELEMENTS_V7_SIZES,
            156 | 159 => &ELEMENTS_V156_SIZES,
            _ => panic!("unsupported test version"),
        };
        let mut bytes = Vec::new();
        push_u32(&mut bytes, 0x3000_0000 | version);
        if version >= 156 {
            push_u32(&mut bytes, 1_700_000_000);
        }
        for (index, size) in sizes.iter().copied().enumerate() {
            let count = if index == 38 || index == 57 { 1 } else { 0 };
            push_u32(&mut bytes, count);
            if count != 0 {
                let mut record = vec![0u8; size];
                let id = if index == 38 { 1234u32 } else { 10001u32 };
                record[..4].copy_from_slice(&id.to_le_bytes());
                let model_offset = if index == 38 { 144 } else { 80 };
                let model: &[u8] = if index == 38 {
                    b"models/monster/test.ecm"
                } else {
                    b"models/npc/test.ecm"
                };
                record[model_offset..model_offset + model.len()].copy_from_slice(model);
                bytes.extend_from_slice(&record);
            }
            if version >= 156 && index == 19 {
                push_u32(&mut bytes, 0xab76_89dd);
                push_u32(&mut bytes, 0); // exporter name length
                push_u32(&mut bytes, 1_700_000_000); // exporter timestamp
            }
        }
        bytes
    }

    fn empty_npcgen(version: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        if version >= 6 {
            b.extend_from_slice(&0i32.to_le_bytes());
        }
        if version >= 7 {
            b.extend_from_slice(&0i32.to_le_bytes());
        }
        b
    }
    #[test]
    fn server_elements_templates_are_read_for_v7_v156_and_v159() {
        for version in [7, 156, 159] {
            let bytes = server_elements_fixture(version);
            let (parsed_version, models) = parse_server_template_models(&bytes).unwrap();
            assert_eq!(parsed_version, version);
            assert_eq!(
                models.get(&1234),
                Some(&(false, model_fingerprint("models/monster/test.ecm")))
            );
            assert_eq!(
                models.get(&10001),
                Some(&(true, model_fingerprint("models/npc/test.ecm")))
            );
        }
    }

    #[test]
    fn server_elements_reject_unknown_layouts_and_headers() {
        let mut unsupported = server_elements_fixture(156);
        unsupported[..4].copy_from_slice(&(0x3000_009d_u32).to_le_bytes());
        assert!(parse_server_template_models(&unsupported).is_err());
        assert!(parse_server_template_models(&[0, 0, 0, 0]).is_err());
    }

    #[test]
    fn npcgen_versioned_records_decode_and_controller_state_is_respected() {
        for version in [5, 6, 7, 8, 9, 10, 11] {
            let parsed = parse_npcgen(&one_spawn_npcgen(version, true), "world").unwrap();
            assert_eq!(parsed.npcgen_version, version);
            assert_eq!(parsed.spawns.len(), 2, "format v{version}");
            assert_eq!(parsed.spawns[0].template_id, 12345);
            assert_eq!(parsed.spawns[0].path_id, 77);
            assert_eq!(parsed.spawns[0].direction, [0.0, 0.0, 1.0]);
            assert_eq!(parsed.spawns[0].ground_offset, 0.5);
            if version >= 11 {
                assert_eq!(parsed.spawns[0].respawn_lower, 15);
            }
        }
        let disabled = parse_npcgen(&one_spawn_npcgen(7, false), "world").unwrap();
        assert!(disabled.spawns.is_empty());
        assert_eq!(disabled.inactive_areas, 1);
    }

    #[test]
    fn resource_dynamic_and_controller_sections_keep_their_versioned_offsets() {
        for version in 4..=11 {
            let parsed = parse_npcgen(&auxiliary_npcgen(version), "world").unwrap();
            assert_eq!(parsed.npcgen_version, version);
            assert_eq!(parsed.spawns.len(), 0);
            assert_eq!(parsed.areas, 0);
        }
    }

    #[test]
    fn release_labels_keep_their_version_identity_in_storage_paths() {
        assert_eq!(release_slug("1.4.2").unwrap(), "1.4.2");
        assert_eq!(release_slug("PW 1.5.5").unwrap(), "pw-1.5.5");
        assert!(release_slug("../1.4.2").is_err());
    }

    #[test]
    fn model_fingerprint_normalizes_case_and_path_separators() {
        assert_eq!(
            model_fingerprint(r"Models\NPCs\Town\guard.ecm"),
            model_fingerprint("models/npcs/town/guard.ecm")
        );
    }

    #[test]
    fn accepts_all_supported_npcgen_headers_without_confusing_release_version() {
        for version in 4..=11 {
            let parsed = parse_npcgen(&empty_npcgen(version), "world").unwrap();
            assert_eq!(parsed.npcgen_version, version);
            assert!(parsed.spawns.is_empty());
        }
    }
    #[test]
    fn rejects_unknown_versions_and_trailing_bytes() {
        assert!(parse_npcgen(&empty_npcgen(12), "world").is_err());
        let mut bytes = empty_npcgen(7);
        bytes.push(0);
        assert!(parse_npcgen(&bytes, "world").is_err());
    }
    fn path_fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1i32.to_le_bytes()); // path file version
        bytes.extend_from_slice(&1i32.to_le_bytes()); // curve count
        bytes.extend_from_slice(&1u32.to_le_bytes()); // curve version
        bytes.extend_from_slice(&77i32.to_le_bytes()); // curve id
        bytes.extend_from_slice(&2i32.to_le_bytes()); // point count
        for point in [[0.0f32, 0.0, 0.0], [40.0, 0.0, 0.0]] {
            for v in point {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0f32, 0.0, 0.0] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&1i32.to_le_bytes()); // segment count
        for v in [40.0f32 / 3.0, 0.0, 0.0, 80.0 / 3.0, 0.0, 0.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&40.0f32.to_le_bytes());
        bytes
    }

    #[test]
    fn path_sev_decodes_server_sampled_bezier_waypoints() {
        let routes = parse_paths(&path_fixture()).unwrap();
        let points = routes.get(&77).unwrap();
        let xs: Vec<i32> = points.iter().map(|p| p[0].round() as i32).collect();
        assert_eq!(xs, vec![0, 8, 16, 24, 32, 40]);
    }

    #[test]
    fn path_sev_rebuilds_degenerate_non_finite_segments() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&77i32.to_le_bytes());
        bytes.extend_from_slice(&2i32.to_le_bytes());
        for point in [[0.0f32, 0.0, 0.0], [32.0, 0.0, 0.0]] {
            for v in point {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0f32, 0.0, 0.0] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&1i32.to_le_bytes());
        // Real shipped files contain NaN controls and lengths on unused
        // segments; the parser must keep the route walkable from its endpoints.
        for v in [f32::NAN, 0.0, 0.0, f32::INFINITY, 0.0, 0.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        let routes = parse_paths(&bytes).unwrap();
        let points = routes.get(&77).unwrap();
        assert!(points.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(
            points
                .iter()
                .map(|p| p[0].round() as i32)
                .collect::<Vec<_>>(),
            vec![0, 8, 16, 24, 32]
        );
    }

    #[test]
    fn converted_map_round_trips_spawn_metadata_and_routes() {
        let path = std::env::temp_dir().join(format!("pwe-populator-{}.pwp", std::process::id()));
        let mut map = MapImport {
            map_id: "world".into(),
            npcgen_version: 11,
            ..Default::default()
        };
        map.spawns.push(ImportedSpawn {
            template_id: 12345,
            is_npc: true,
            model_fingerprint: 0x12345678,
            position: [1.0, 2.0, 3.0],
            direction: [0.0, 0.0, 1.0],
            area_center: [1.0, 2.0, 3.0],
            area_extents: [10.0, 0.0, 10.0],
            area_type: 0,
            group_type: 0,
            area_index: 7,
            generator_index: 2,
            respawn_seconds: 30,
            dead_seconds: 60,
            aggressive: 1,
            path_id: 77,
            path_loop: 2,
            path_runs: true,
            ground_offset: 0.5,
            water_offset: 0.0,
            respawn_lower: 15,
        });
        map.routes
            .insert(77, vec![[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]);
        write_map(&path, &map).unwrap();
        let (version, spawns, routes) = read_map(&path).unwrap();
        if let Err(error) = fs::remove_file(&path) {
            eprintln!("test cleanup could not remove {}: {error}", path.display());
        }
        assert_eq!(version, 11);
        assert_eq!(spawns.len(), 1);
        assert_eq!(spawns[0].template_id, 12345);
        assert!(spawns[0].is_npc);
        assert_eq!(spawns[0].model_fingerprint, 0x12345678);
        assert_eq!(spawns[0].direction, [0.0, 0.0, 1.0]);
        assert_eq!(spawns[0].path_id, 77);
        assert_eq!(routes.get(&77).unwrap().len(), 2);
    }

    #[test]
    fn importing_an_existing_release_label_replaces_it_after_staging() {
        let root = std::env::temp_dir().join(format!(
            "pwe-populator-replace-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let config = root.join("config");
        let output = root.join("placements");
        fs::create_dir_all(config.join("world")).unwrap();
        fs::write(config.join("elements.data"), server_elements_fixture(156)).unwrap();
        fs::write(config.join("world/npcgen.data"), empty_npcgen(7)).unwrap();
        let first = import_config(&config, "9.9.9", &output).unwrap();
        assert!(first.output_dir.join("world/placements.pwp").is_file());
        fs::write(config.join("world/npcgen.data"), one_spawn_npcgen(7, true)).unwrap();
        let second = import_config(&config, "9.9.9", &output).unwrap();
        let (_, spawns, _) = read_map(&second.output_dir.join("world/placements.pwp")).unwrap();
        assert_eq!(spawns.len(), 2);
        assert!(!output.join(".9.9.9-previous").exists());
        assert!(!output.join(".9.9.9-importing").exists());
        if let Err(error) = fs::remove_dir_all(&root) {
            eprintln!("test cleanup could not remove {}: {error}", root.display());
        }
    }

    #[test]
    fn positions_are_stable_and_spread_inside_extents() {
        let center = [100., 20., -50.];
        let ext = [20., 10., 40.];
        let a = position_in_area(center, ext, 0x8000_03e9, 123);
        assert_eq!(a, position_in_area(center, ext, 0x8000_03e9, 123));
        assert!((90.0..=110.0).contains(&a[0]));
        assert!((15.0..=25.0).contains(&a[1]));
        assert!((-70.0..=-30.0).contains(&a[2]));
    }
}
