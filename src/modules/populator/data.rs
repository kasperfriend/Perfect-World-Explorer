//! Real population data for the Populator add-on.
//!
//! Two retail client files carry the shipped population:
//!
//! * `data/task_npc.data` — the main world's task-NPC table. The shipped file is
//!   18,876 bytes: `u32 total_size`, `u32 timestamp (0x4b39c937)`,
//!   `u16 version = 1`, `u16 count = 1,572`, then 1,572 records of
//!   `u32 npc_id`, `i16 x`, `i16 z`, `i16 height`, `u16 task_count`.
//!   1,057 of those records carry `x = z = 0`: they are the NPCs the server
//!   spawns for quests, and the client never places them, so the module does
//!   not draw them at the map origin — 515 records carry a real position.
//!   Every id resolves to an `NPC_ESSENCE` row and the two coordinate columns
//!   land on the client's own destination landmarks with the first column as
//!   world X and the second as world Z (Archosaur North
//!   `1470.490, 219.608, 1180.864` has 60 task NPCs within 400 units under that
//!   mapping and 17 under the swapped one; City of a Thousand Streams has 14
//!   against 0). `height` is 0 for 1,553 of the 1,572 records, which is the
//!   table's "stand on the terrain" encoding.
//! * `data/elements.data` v27 — `NPC_ESSENCE` (§58) and `MONSTER_ESSENCE` (§39)
//!   template tables, parsed by the existing zero-remainder v27 reader.
//!
//! Mob placement is **not** in the client: the server's `gamedata` owns
//! `npcgen.data`. [`Population`] therefore reports the real monster template
//! count next to an explicit "no placement source" note instead of inventing
//! coordinates.

use super::patrol::{Route, Waypoint};
use crate::modules::designer::catalog::Catalog;
use std::{fs, path::Path};

/// Header version of the shipped `task_npc.data`.
pub const TASK_NPC_VERSION: u16 = 1;
/// Main-world half extents (`x -4096..4096`, `z -5632..5632`), used to reject a
/// table from another map or another client build.
const WORLD_LIMIT_X: f32 = 4096.;
const WORLD_LIMIT_Z: f32 = 5632.;

/// Where a populated record's template came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TemplateKind {
    Npc,
    /// Reachable as soon as a real mob placement source exists; the client
    /// ships none, so nothing constructs this variant today.
    #[allow(dead_code)]
    Monster,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TaskNpcEntry {
    pub npc_id: u32,
    /// World X of the spawn.
    pub x: i16,
    /// World Z of the spawn.
    pub z: i16,
    /// Authored absolute height; 0 means "use the terrain height".
    pub height: i16,
    /// Task links owned by this NPC in `tasks.data`.
    pub task_count: u16,
}

#[derive(Clone, Debug)]
pub struct TaskNpcTable {
    pub declared_size: u32,
    pub timestamp: u32,
    pub version: u16,
    pub entries: Vec<TaskNpcEntry>,
}

impl TaskNpcTable {
    /// Exact parser: the declared size, the record count and the record stride
    /// must all agree with the file length, so a table from another build can
    /// never be read as plausible noise.
    pub fn parse_exact(bytes: &[u8]) -> Result<Self, String> {
        let header = bytes
            .get(..12)
            .ok_or_else(|| "truncated task_npc.data header".to_string())?;
        let declared_size = u32::from_le_bytes(header[0..4].try_into().unwrap());
        let timestamp = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let version = u16::from_le_bytes(header[8..10].try_into().unwrap());
        let count = u16::from_le_bytes(header[10..12].try_into().unwrap()) as usize;
        if declared_size as usize != bytes.len() {
            return Err(format!(
                "task_npc.data declares {declared_size} bytes, file has {}",
                bytes.len()
            ));
        }
        if version != TASK_NPC_VERSION {
            return Err(format!(
                "unsupported task_npc.data version {version}; expected {TASK_NPC_VERSION}"
            ));
        }
        let expected = 12usize
            .checked_add(
                count
                    .checked_mul(12)
                    .ok_or("task_npc.data count overflow")?,
            )
            .ok_or("task_npc.data size overflow")?;
        if expected != bytes.len() {
            return Err(format!(
                "{count} task_npc.data records need {expected} bytes, file has {}",
                bytes.len()
            ));
        }
        let mut entries = Vec::with_capacity(count);
        for (index, record) in bytes[12..].chunks_exact(12).enumerate() {
            let npc_id = u32::from_le_bytes(record[0..4].try_into().unwrap());
            let x = i16::from_le_bytes(record[4..6].try_into().unwrap());
            let z = i16::from_le_bytes(record[6..8].try_into().unwrap());
            let height = i16::from_le_bytes(record[8..10].try_into().unwrap());
            let task_count = u16::from_le_bytes(record[10..12].try_into().unwrap());
            if npc_id == 0 {
                return Err(format!("task_npc.data record {index} has a zero NPC id"));
            }
            if height < 0 || (x as f32).abs() > WORLD_LIMIT_X || (z as f32).abs() > WORLD_LIMIT_Z {
                return Err(format!(
                    "task_npc.data record {index} is outside the main world: {x}, {z}, {height}"
                ));
            }
            entries.push(TaskNpcEntry {
                npc_id,
                x,
                z,
                height,
                task_count,
            });
        }
        Ok(Self {
            declared_size,
            timestamp,
            version,
            entries,
        })
    }
}

/// One real placement: an `elements.data` template plus the authored anchor.
#[derive(Clone, Debug)]
pub struct Spawn {
    pub kind: TemplateKind,
    pub id: u32,
    pub name: String,
    /// Normalized `.ecm` path from the template table.
    pub model: String,
    /// World XZ of the feet position.
    pub anchor: [f32; 2],
    /// Authored absolute height, or `None` when the placement says "terrain".
    pub height: Option<f32>,
    /// Server-authored offset above the sampled terrain/floor.
    pub height_offset: f32,
    /// Box areas clamp their sampled Y to at least the terrain height.
    pub clamp_height_to_terrain: bool,
    /// Server-authored area direction. None means the source has no facing data.
    pub direction: Option<[f32; 3]>,
    pub task_count: u16,
    /// Index into [`Population::routes`], or `None` for a standing actor. The
    /// client's own placement table carries no waypoints, so this is always
    /// `None` until a server route source supplies one.
    pub route: Option<usize>,
}

/// A real population loaded from the client's own files.
#[derive(Clone, Debug, Default)]
pub struct Population {
    pub spawns: Vec<Spawn>,
    /// Records at `x = z = 0`, the table's "the server places this one" marker.
    pub unplaced: usize,
    /// Placements whose template was missing or not spawnable.
    pub skipped: usize,
    /// Real navigation paths, in spawn-index order of appearance. Empty for
    /// the shipped client data (see [`Population::route_source`]).
    pub routes: Vec<Route>,
    pub npc_templates: usize,
    pub monster_templates: usize,
    pub server_npc_placements: usize,
    pub server_monster_placements: usize,
    pub server_unresolved_templates: usize,
    pub table_size: u32,
    pub table_timestamp: u32,
    /// Why no mob placement exists, shown verbatim in the settings window.
    pub mob_placement: String,
    /// Why no patrol route exists today, shown verbatim.
    pub route_source: String,
    pub provenance: Vec<String>,
}

impl Population {
    /// Loads `elements.data` and `task_npc.data` from a retail `element` folder.
    pub fn open(element: &Path) -> Result<Self, String> {
        let elements_path = element.join("data/elements.data");
        let bytes = fs::read(&elements_path)
            .map_err(|error| format!("{}: {error}", elements_path.display()))?;
        let catalog = Catalog::parse_v27(&bytes)
            .map_err(|error| format!("{}: {error}", elements_path.display()))?;
        let spawns_path = element.join("data/task_npc.data");
        let spawns = fs::read(&spawns_path)
            .map_err(|error| format!("{}: {error}", spawns_path.display()))?;
        let table = TaskNpcTable::parse_exact(&spawns)
            .map_err(|error| format!("{}: {error}", spawns_path.display()))?;
        Ok(Self::from_tables(
            &catalog,
            &table,
            format!(
                "{}: v27, {} NPC templates, {} monster templates",
                elements_path.display(),
                catalog.npcs.len(),
                catalog.monsters.len()
            ),
        ))
    }

    /// Joins the placement table onto the template tables. Every spawn keeps
    /// the template's authored name and rig; nothing is substituted.
    pub fn from_tables(catalog: &Catalog, table: &TaskNpcTable, elements_label: String) -> Self {
        let mut spawns = Vec::with_capacity(table.entries.len());
        let mut unplaced = 0usize;
        let mut skipped = 0usize;
        for entry in &table.entries {
            // Zero/zero is the table's own "no client position" encoding: the
            // entry is a quest NPC the server spawns, and drawing it would put
            // a thousand characters on the map origin.
            if entry.x == 0 && entry.z == 0 {
                unplaced += 1;
                continue;
            }
            let Some(npc) = catalog.npc(entry.npc_id) else {
                skipped += 1;
                continue;
            };
            if !npc.is_spawnable() {
                skipped += 1;
                continue;
            }
            spawns.push(Spawn {
                kind: TemplateKind::Npc,
                id: npc.id,
                name: npc.name.clone(),
                model: npc.model.clone(),
                anchor: [entry.x as f32, entry.z as f32],
                height: (entry.height > 0).then_some(entry.height as f32),
                height_offset: 0.0,
                clamp_height_to_terrain: false,
                direction: None,
                task_count: entry.task_count,
                route: None,
            });
        }
        Self {
            provenance: vec![
                elements_label,
                format!(
                    "data/task_npc.data: v{}, {} B, {} records",
                    table.version,
                    table.declared_size,
                    table.entries.len()
                ),
            ],
            spawns,
            unplaced,
            skipped,
            routes: Vec::new(),
            npc_templates: catalog.npcs.len(),
            monster_templates: catalog.monsters.len(),
            server_npc_placements: 0,
            server_monster_placements: 0,
            server_unresolved_templates: 0,
            table_size: table.declared_size,
            table_timestamp: table.timestamp,
            mob_placement: "Client task-NPC placements are active. Select or import a server \
                            placement release in Populator settings to add authoritative NPC \
                            and monster locations."
                .to_string(),
            route_source: "no patrol route exists in the client data; routes arrive with the \
                           server npcgen.data"
                .to_string(),
        }
    }

    /// Load the selected converted server dataset on top of the client's own
    /// task-NPC placements. The selected release directory is explicit; no
    /// fallback to another server version is ever attempted.
    pub fn open_with_server(
        element: &Path,
        map_dir: &Path,
        release_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let mut population = Self::open(element)?;
        let Some(release_dir) = release_dir else {
            return Ok(population);
        };
        let map_id = map_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("cannot determine map id from {}", map_dir.display()))?;
        let Some(placement_file) = super::server_import::converted_map_file(release_dir, map_id)
        else {
            population.mob_placement = format!(
                "Selected placement release has no converted map {}; client placements remain active.",
                map_id
            );
            return Ok(population);
        };
        let elements_path = element.join("data/elements.data");
        let bytes = fs::read(&elements_path)
            .map_err(|error| format!("{}: {error}", elements_path.display()))?;
        let catalog = Catalog::parse_v27(&bytes)
            .map_err(|error| format!("{}: {error}", elements_path.display()))?;
        let (npcgen_version, imported, imported_routes) =
            super::server_import::read_map(&placement_file)?;
        let mut route_indices = std::collections::HashMap::<(i32, i32), usize>::new();
        let mut unresolved = 0usize;
        let mut server_npc_placements = 0usize;
        let mut server_monster_placements = 0usize;
        let mut appended = 0usize;
        let client_spawn_count = population.spawns.len();
        let mut matched_client_spawns = std::collections::HashSet::new();
        for record in imported {
            let template = if record.is_npc {
                catalog
                    .npc(record.template_id)
                    .filter(|item| item.is_spawnable())
                    .map(|item| (TemplateKind::Npc, item.name.clone(), item.model.clone()))
            } else {
                catalog
                    .monster(record.template_id)
                    .filter(|item| item.is_spawnable())
                    .map(|item| (TemplateKind::Monster, item.name.clone(), item.model.clone()))
            };
            let Some((kind, name, model)) = template else {
                unresolved += 1;
                continue;
            };
            if record.model_fingerprint == 0
                || super::server_import::model_fingerprint(&model) != record.model_fingerprint
            {
                unresolved += 1;
                continue;
            }
            let route = if record.path_id > 0 {
                let key = (record.path_id, record.path_loop);
                if let Some(index) = route_indices.get(&key).copied() {
                    Some(index)
                } else if let Some(points) = imported_routes.get(&record.path_id) {
                    let mut points = points.clone();
                    if record.path_loop == 1 && points.len() > 2 {
                        let reverse: Vec<_> = points.iter().rev().skip(1).copied().collect();
                        points.extend(reverse);
                    }
                    if points.len() >= 2 {
                        let looping = record.path_loop != 0;
                        let waypoints = points
                            .into_iter()
                            .map(|position| Waypoint {
                                position,
                                wait: 0.0,
                            })
                            .collect();
                        let index = population.routes.len();
                        population.routes.push(Route {
                            waypoints,
                            speed: 8.0,
                            looping,
                        });
                        route_indices.insert(key, index);
                        Some(index)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            match kind {
                TemplateKind::Npc => server_npc_placements += 1,
                TemplateKind::Monster => server_monster_placements += 1,
            }
            let matched_client = if kind == TemplateKind::Npc {
                let radius = record.area_extents[0]
                    .abs()
                    .hypot(record.area_extents[2].abs())
                    * 0.5
                    + 2.0;
                population
                    .spawns
                    .iter()
                    .take(client_spawn_count)
                    .enumerate()
                    .filter(|(index, spawn)| {
                        !matched_client_spawns.contains(index)
                            && spawn.kind == TemplateKind::Npc
                            && spawn.id == record.template_id
                    })
                    .map(|(index, spawn)| {
                        let dx = spawn.anchor[0] - record.area_center[0];
                        let dz = spawn.anchor[1] - record.area_center[2];
                        (index, dx * dx + dz * dz)
                    })
                    .filter(|(_, distance2)| *distance2 <= radius * radius)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(index, _)| index)
            } else {
                None
            };
            if let Some(index) = matched_client {
                matched_client_spawns.insert(index);
                let existing = &mut population.spawns[index];
                existing.anchor = [record.position[0], record.position[2]];
                existing.height = (record.area_type == 1).then_some(record.position[1]);
                existing.height_offset = record.ground_offset;
                existing.clamp_height_to_terrain = record.area_type == 1;
                existing.direction = Some(record.direction);
                existing.route = route;
            } else {
                population.spawns.push(Spawn {
                    kind,
                    id: record.template_id,
                    name,
                    model,
                    anchor: [record.position[0], record.position[2]],
                    height: (record.area_type == 1).then_some(record.position[1]),
                    height_offset: record.ground_offset,
                    clamp_height_to_terrain: record.area_type == 1,
                    direction: Some(record.direction),
                    task_count: 0,
                    route,
                });
            }
            appended += 1;
        }
        population.skipped += unresolved;
        population.server_npc_placements = server_npc_placements;
        population.server_monster_placements = server_monster_placements;
        population.server_unresolved_templates = unresolved;
        population.provenance.push(format!(
            "{}: npcgen format v{}, {} placements joined, {} unresolved templates",
            placement_file.display(),
            npcgen_version,
            appended,
            unresolved
        ));
        population.mob_placement = format!(
            "Server placements from selected release: {} NPC/monster instances loaded; {} templates could not be matched to this client. Patrol routes are decoded from path.sev and attached where the referenced curve exists.",
            appended, unresolved
        );
        Ok(population)
    }

    /// Number of real placements within `radius` of `camera`, for the status
    /// line: an empty radius is a data answer, not a rendering failure.
    pub fn count_within(&self, camera: [f32; 2], radius: f32) -> usize {
        if !radius.is_finite() || radius <= 0. {
            return 0;
        }
        let radius2 = radius * radius;
        self.spawns
            .iter()
            .filter(|spawn| {
                let dx = spawn.anchor[0] - camera[0];
                let dz = spawn.anchor[1] - camera[1];
                dx * dx + dz * dz <= radius2
            })
            .count()
    }

    /// Nearest spawns to `camera` within `radius`, closest first, capped at
    /// `limit`. Ties are broken by spawn order so the streamed set is stable.
    pub fn nearest(&self, camera: [f32; 2], radius: f32, limit: usize) -> Vec<(usize, f32)> {
        self.nearest_selective(camera, radius, limit, true)
    }

    /// Same as [`Population::nearest`], optionally leaving monster placements
    /// out of the result so the Populator's "Spawn mobs" checkbox can hide
    /// them without reloading the population.
    pub fn nearest_selective(
        &self,
        camera: [f32; 2],
        radius: f32,
        limit: usize,
        include_monsters: bool,
    ) -> Vec<(usize, f32)> {
        if !radius.is_finite() || radius <= 0. || limit == 0 {
            return Vec::new();
        }
        let radius2 = radius * radius;
        let mut candidates: Vec<(usize, f32)> = self
            .spawns
            .iter()
            .enumerate()
            .filter_map(|(index, spawn)| {
                if !include_monsters && spawn.kind == TemplateKind::Monster {
                    return None;
                }
                let dx = spawn.anchor[0] - camera[0];
                let dz = spawn.anchor[1] - camera[1];
                let distance2 = dx * dx + dz * dz;
                (distance2 <= radius2).then_some((index, distance2))
            })
            .collect();
        candidates.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        candidates.truncate(limit);
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: u32, x: i16, z: i16, height: i16, tasks: u16) -> Vec<u8> {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&z.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&tasks.to_le_bytes());
        out
    }

    fn table(entries: &[Vec<u8>]) -> Vec<u8> {
        let size = 12 + entries.len() * 12;
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(&0x4b39c937u32.to_le_bytes());
        out.extend_from_slice(&TASK_NPC_VERSION.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for entry in entries {
            out.extend_from_slice(entry);
        }
        out
    }

    #[test]
    fn exact_parser_reads_header_and_records() {
        let bytes = table(&[
            record(3124, 1778, 3447, 0, 70),
            record(3125, -985, 4204, 276, 66),
        ]);
        let parsed = TaskNpcTable::parse_exact(&bytes).unwrap();
        assert_eq!(parsed.version, 1);
        assert_eq!(parsed.declared_size as usize, bytes.len());
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(
            parsed.entries[0],
            TaskNpcEntry {
                npc_id: 3124,
                x: 1778,
                z: 3447,
                height: 0,
                task_count: 70
            }
        );
        assert_eq!(parsed.entries[1].height, 276);
        assert_eq!(parsed.entries[1].x, -985);
    }

    #[test]
    fn mismatched_size_count_and_stride_are_rejected() {
        let mut bytes = table(&[record(1, 0, 0, 0, 0)]);
        bytes[0] ^= 0xff;
        assert!(TaskNpcTable::parse_exact(&bytes).is_err());

        let mut bytes = table(&[record(1, 0, 0, 0, 0)]);
        bytes[10] = 2; // count says two records, file has one
        assert!(TaskNpcTable::parse_exact(&bytes).is_err());

        let mut bytes = table(&[record(1, 0, 0, 0, 0)]);
        bytes.push(0);
        let size = bytes.len() as u32;
        bytes[0..4].copy_from_slice(&size.to_le_bytes());
        assert!(TaskNpcTable::parse_exact(&bytes).is_err());
    }

    #[test]
    fn version_zero_ids_negative_heights_and_off_world_points_are_rejected() {
        let mut bytes = table(&[record(1, 0, 0, 0, 0)]);
        bytes[8] = 2;
        assert!(TaskNpcTable::parse_exact(&bytes).is_err());

        assert!(TaskNpcTable::parse_exact(&table(&[record(0, 0, 0, 0, 0)])).is_err());
        assert!(TaskNpcTable::parse_exact(&table(&[record(7, 0, 0, -1, 0)])).is_err());
        assert!(TaskNpcTable::parse_exact(&table(&[record(7, 9000, 0, 0, 0)])).is_err());
        assert!(TaskNpcTable::parse_exact(&table(&[record(7, 0, -9000, 0, 0)])).is_err());
    }

    #[test]
    fn nearest_is_closest_first_and_capped() {
        let population = Population {
            spawns: vec![
                spawn(1, [0., 0.]),
                spawn(2, [100., 0.]),
                spawn(3, [40., 0.]),
                spawn(4, [500., 0.]),
            ],
            ..Default::default()
        };
        let nearest = population.nearest([0., 0.], 200., 2);
        assert_eq!(
            nearest.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert!(population.nearest([0., 0.], 0., 4).is_empty());
        assert!(population.nearest([0., 0.], 200., 0).is_empty());
        assert_eq!(population.nearest([0., 0.], 200., 8).len(), 3);
    }

    fn spawn(id: u32, anchor: [f32; 2]) -> Spawn {
        Spawn {
            kind: TemplateKind::Npc,
            id,
            name: format!("npc {id}"),
            model: "models/npcs/npc/example/example.ecm".into(),
            anchor,
            height: None,
            height_offset: 0.0,
            clamp_height_to_terrain: false,
            direction: None,
            task_count: 0,
            route: None,
        }
    }

    #[test]
    fn shipped_table_matches_the_known_counts() {
        let path = Path::new("google_drive/pw142/element/data/task_npc.data");
        if !path.exists() {
            crate::pck::corpus_file_absent(&path);
            return;
        }
        let bytes = fs::read(path).unwrap();
        let table = TaskNpcTable::parse_exact(&bytes).unwrap();
        assert_eq!(table.entries.len(), 1_572);
        assert_eq!(table.timestamp, 0x4b39c937);
        // Archosaur North District: the authored destination in
        // `maps/world/world_targets.txt`.
        let near = table
            .entries
            .iter()
            .filter(|entry| {
                let dx = entry.x as f32 - 1470.490;
                let dz = entry.z as f32 - 1180.864;
                dx * dx + dz * dz < 400. * 400.
            })
            .count();
        assert_eq!(near, 60);
        // City of a Thousand Streams.
        let near = table
            .entries
            .iter()
            .filter(|entry| {
                let dx = entry.x as f32 + 2825.774;
                let dz = entry.z as f32 - 3092.210;
                dx * dx + dz * dz < 400. * 400.
            })
            .count();
        assert_eq!(near, 14);
    }

    #[test]
    fn shipped_client_joins_every_placement_onto_an_npc_template() {
        let element = Path::new("google_drive/pw142/element");
        for required in ["data/elements.data", "data/task_npc.data"] {
            if !element.join(required).exists() {
                crate::pck::corpus_file_absent(&element.join(required));
                return;
            }
        }
        let population = Population::open(element).unwrap();
        assert_eq!(population.npc_templates, 2_838);
        assert_eq!(population.monster_templates, 4_208);
        // 1,572 records: 515 with a real position, 1,057 marked `0,0` for the
        // server to place. None is dropped for its template or its name.
        assert_eq!(population.spawns.len(), 515);
        assert_eq!(population.unplaced, 1_057);
        assert_eq!(population.skipped, 0);
        let apothecary = population
            .spawns
            .iter()
            .find(|spawn| spawn.id == 2109)
            .unwrap();
        assert_eq!(apothecary.name, "Apothecary Cheng");
        assert!(apothecary.model.ends_with("/男npc4.ecm"));
        // Every real placement resolves to an `.ecm`; 514 sit under
        // `models/npcs`, one is an animated scene creature under
        // `models/场景活物`.
        assert!(population
            .spawns
            .iter()
            .all(|spawn| spawn.model.ends_with(".ecm")));
        assert_eq!(
            population
                .spawns
                .iter()
                .filter(|spawn| spawn.model.starts_with("models/npcs/"))
                .count(),
            514
        );
        // 19 placed NPCs sit at an authored height instead of on the terrain.
        assert_eq!(
            population
                .spawns
                .iter()
                .filter(|spawn| spawn.height.is_some())
                .count(),
            19
        );
        // Archosaur North stays the densest cluster the client can place.
        assert_eq!(population.count_within([1470.490, 1180.864], 420.), 61);
    }
}
