//! Retail CECSceneLights version 0x80000001 file records.
//! Client scene-light grid and candidate selection in 0x425470 / 0x4250c0.
//! Published runtime lights feed ordinary world-model queries. GFX controller
//! playback/production is a separate, still unfinished integration path.

use ahash::AHashMap;
use std::{
    fs,
    ops::{Deref, DerefMut},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_STATIC_GRID_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SCENE_LIGHT_REVISION: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq)]
pub struct SceneLight {
    pub position: [f32; 3],
    pub range: f32,
    pub stored_attenuation: [f32; 3],
    pub diffuse: [f32; 4],
    pub ambient: [f32; 4],
    pub bounds_center: [f32; 3],
    pub bounds_half_extent: [f32; 3],
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub flags: u32,
}
/// Vec-compatible scene-light storage with an exact mutation revision.
/// Scene lights are immutable after world load in the viewer, but the public
/// Vec-style operations remain available to tools and tests. Any mutable access
/// invalidates the revision, including same-length element replacement.
#[derive(Debug, Clone)]
pub struct SceneLightRecords {
    records: Vec<SceneLight>,
    revision: u64,
}

impl Default for SceneLightRecords {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            revision: 0,
        }
    }
}

impl From<Vec<SceneLight>> for SceneLightRecords {
    fn from(records: Vec<SceneLight>) -> Self {
        Self {
            records,
            revision: NEXT_SCENE_LIGHT_REVISION.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl SceneLightRecords {
    fn revision(&self) -> u64 {
        self.revision
    }
}

impl Deref for SceneLightRecords {
    type Target = Vec<SceneLight>;

    fn deref(&self) -> &Self::Target {
        &self.records
    }
}

impl DerefMut for SceneLightRecords {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.revision = NEXT_SCENE_LIGHT_REVISION.fetch_add(1, Ordering::Relaxed);
        &mut self.records
    }
}

impl IntoIterator for SceneLightRecords {
    type Item = SceneLight;
    type IntoIter = std::vec::IntoIter<SceneLight>;

    fn into_iter(self) -> Self::IntoIter {
        self.records.into_iter()
    }
}

impl<'a> IntoIterator for &'a SceneLightRecords {
    type Item = &'a SceneLight;
    type IntoIter = std::slice::Iter<'a, SceneLight>;

    fn into_iter(self) -> Self::IntoIter {
        self.records.iter()
    }
}

impl<'a> IntoIterator for &'a mut SceneLightRecords {
    type Item = &'a mut SceneLight;
    type IntoIter = std::slice::IterMut<'a, SceneLight>;

    fn into_iter(self) -> Self::IntoIter {
        self.revision = NEXT_SCENE_LIGHT_REVISION.fetch_add(1, Ordering::Relaxed);
        self.records.iter_mut()
    }
}

#[derive(Debug, Clone, Default)]
pub struct SceneLights {
    pub lights: SceneLightRecords,
}

/// CPU-side candidate emitted by the scene-light grid. The GPU renderer
/// converts it to its storage-buffer record at the rendering boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterLightCandidate {
    pub position_radius: [f32; 4],
    pub color: [f32; 4],
    pub attenuation: [f32; 4],
    pub ambient: [f32; 4],
}

impl SceneLights {
    pub fn new(lights: Vec<SceneLight>) -> Self {
        Self {
            lights: lights.into(),
        }
    }
}

impl From<Vec<SceneLight>> for SceneLights {
    fn from(lights: Vec<SceneLight>) -> Self {
        Self::new(lights)
    }
}
fn u32_at(b: &[u8], p: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        b.get(p..p + 4)
            .ok_or("truncated scene-light record")?
            .try_into()
            .unwrap(),
    ))
}
fn f32_at(b: &[u8], p: usize) -> Result<f32, String> {
    let f = f32::from_bits(u32_at(b, p)?);
    if !f.is_finite() {
        return Err("non-finite scene-light value".into());
    }
    Ok(f)
}
fn floats<const N: usize>(b: &[u8], p: usize) -> Result<[f32; N], String> {
    let mut a = [0.; N];
    for (i, v) in a.iter_mut().enumerate() {
        *v = f32_at(b, p + i * 4)?;
    }
    Ok(a)
}
impl SceneLights {
    pub fn load(path: &Path) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| e.to_string())?;
        Self::parse(&b)
    }
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if u32_at(b, 0)? != 0x80000001 {
            return Err("unsupported scene-light version".into());
        }
        let n = u32_at(b, 4)? as usize;
        let required = n
            .checked_mul(112)
            .and_then(|v| v.checked_add(8))
            .ok_or("scene-light size overflow")?;
        if n > 1_000_000 || required != b.len() {
            return Err(format!(
                "scene-light size mismatch: count {n}, bytes {}",
                b.len()
            ));
        }
        let mut lights = Vec::with_capacity(n);
        for i in 0..n {
            let r = &b[8 + i * 112..8 + (i + 1) * 112];
            let light = SceneLight {
                position: floats(r, 0)?,
                range: f32_at(r, 0x0c)?,
                stored_attenuation: floats(r, 0x10)?,
                diffuse: floats(r, 0x1c)?,
                ambient: floats(r, 0x2c)?,
                bounds_center: floats(r, 0x3c)?,
                bounds_half_extent: floats(r, 0x48)?,
                bounds_min: floats(r, 0x54)?,
                bounds_max: floats(r, 0x60)?,
                flags: u32_at(r, 0x6c)?,
            };
            if light.range < 0. || light.bounds_half_extent.iter().any(|x| *x < 0.) {
                return Err(format!("invalid scene light bounds at {i}"));
            }
            lights.push(light);
        }
        Ok(Self {
            lights: lights.into(),
        })
    }
}
/// Runtime effect light fields read by 0x42592f–0x425b09.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicLight {
    pub position: [f32; 3],
    pub radius: f32,
    /// RGBA vector at runtime-light offset +4; alpha is an intensity factor.
    pub color: [f32; 4],
}

/// Last consumed value and its position in publication order. The order matters
/// because cell ties retain the source's first three candidates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PublishedLight {
    light: DynamicLight,
    position: usize,
}

#[derive(Clone, Copy, Debug)]
struct LightPublication {
    identity: u64,
    light: DynamicLight,
    order: u64,
}

/// Per-consumption GFX publication queue, not the set of live FX objects.
/// Unregister uses swap-remove; the sequence key restores authored publication
/// order only when a removal has actually disturbed the vector.
#[derive(Default, Debug)]
pub struct LightPublications {
    entries: Vec<LightPublication>,
    entry_indices: AHashMap<u64, usize>,
    previous: AHashMap<u64, PublishedLight>,
    next_order: u64,
    order_dirty: bool,
    ordered_entries: Vec<(u64, DynamicLight)>,
    changed: bool,
    last_grid_identity: Option<u64>,
    last_grid_revision: Option<u64>,
}
impl LightPublications {
    /// Pending publications for this frame. Membership is cleared after the
    /// dynamic cells have consumed the complete live set.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn publish(&mut self, identity: u64, light: DynamicLight) {
        let position = if let Some(position) = self.entry_indices.get(&identity).copied() {
            self.entries[position].light = light;
            position
        } else {
            let position = self.entries.len();
            let order = self.next_order;
            self.next_order = self.next_order.wrapping_add(1);
            self.entries.push(LightPublication {
                identity,
                light,
                order,
            });
            self.entry_indices.insert(identity, position);
            position
        };
        let unchanged = self
            .previous
            .get(&identity)
            .is_some_and(|previous| previous.position == position && previous.light == light);
        if !unchanged {
            self.changed = true;
        }
    }
    /// Destroy/unregister before consumption, preserving remaining order.
    pub fn unregister(&mut self, identity: u64) {
        let Some(position) = self.entry_indices.remove(&identity) else {
            return;
        };
        self.entries.swap_remove(position);
        if let Some(moved) = self.entries.get(position) {
            self.entry_indices.insert(moved.identity, position);
        }
        self.order_dirty = true;
        self.changed = true;
    }
    pub fn consume_into(&mut self, grid: &mut StaticGrid) {
        // Each emitter already evaluates its live light. If every identity,
        // position and value matches the previous frame, the dynamic grid is
        // unchanged too: skip its second full scan, copies and cell rebuild.
        let grid_is_synced = self.last_grid_identity == Some(grid.identity)
            && self.last_grid_revision == Some(grid.revision);
        let changed = self.changed || self.entries.len() != self.previous.len() || !grid_is_synced;
        if changed {
            if self.order_dirty {
                self.entries.sort_unstable_by_key(|entry| entry.order);
            }
            self.ordered_entries.clear();
            self.ordered_entries.extend(
                self.entries
                    .iter()
                    .map(|entry| (entry.identity, entry.light)),
            );
            grid.update_dynamic_entries(&self.ordered_entries);
            self.previous.clear();
            self.previous
                .extend(self.ordered_entries.iter().enumerate().map(
                    |(position, (identity, light))| {
                        (
                            *identity,
                            PublishedLight {
                                light: *light,
                                position,
                            },
                        )
                    },
                ));
            self.last_grid_identity = Some(grid.identity);
            self.last_grid_revision = Some(grid.revision);
        }
        self.entries.clear();
        self.entry_indices.clear();
        self.ordered_entries.clear();
        self.order_dirty = false;
        self.changed = false;
    }
}

/// Static file-light grid. The client rebuilds a 10x10 grid of 12-unit
/// cells centered on the tracked position when it moves over one cell in X/Z.
/// A separate runtime list is rebuilt by update_dynamic.
#[derive(Debug)]
pub struct StaticGrid {
    identity: u64,
    center: [f32; 3],
    initialized: bool,
    static_records: Vec<SceneLight>,
    static_source_revision: Option<u64>,
    cells: [Vec<usize>; 100],
    dynamic_cells: [Vec<usize>; 100],
    dynamic: Vec<DynamicLight>,
    /// Changes whenever the static/dynamic candidate set is rebuilt.
    revision: u64,
}
impl Default for StaticGrid {
    fn default() -> Self {
        Self {
            identity: NEXT_STATIC_GRID_ID.fetch_add(1, Ordering::Relaxed),
            center: [0.; 3],
            initialized: false,
            static_records: Vec::new(),
            static_source_revision: None,
            cells: std::array::from_fn(|_| Vec::new()),
            dynamic_cells: std::array::from_fn(|_| Vec::new()),
            dynamic: Vec::new(),
            revision: 0,
        }
    }
}
impl StaticGrid {
    pub fn update(&mut self, lights: &SceneLights, center: [f32; 3]) {
        // The source revision changes on every mutable Vec-style access, so a
        // stationary camera can recognize its immutable light corpus in O(1).
        // Camera cell crossings retain the client's original 12-unit threshold.
        let source_revision = lights.lights.revision();
        if self.initialized
            && (center[0] - self.center[0]).abs() < 12.
            && (center[2] - self.center[2]).abs() < 12.
            && self.static_source_revision == Some(source_revision)
        {
            return;
        }
        // A Vec-style mutation bumps the source revision, so even a same-length
        // replacement invalidates captured indices without an O(N) comparison
        // on every stationary frame.
        self.revision = self.revision.wrapping_add(1);
        self.static_records.clone_from(&lights.lights);
        self.static_source_revision = Some(source_revision);
        self.center = center;
        self.initialized = true;
        for cell in &mut self.cells {
            cell.clear();
        }
        for cell in &mut self.dynamic_cells {
            cell.clear();
        }
        self.dynamic.clear();
        let min_x = center[0] - 60.;
        let max_x = center[0] + 60.;
        let min_z = center[2] - 60.;
        let max_z = center[2] + 60.;
        let index = |v: f32| (v as i32).clamp(0, 9) as usize;
        for (id, l) in lights.lights.iter().enumerate() {
            if l.bounds_min[0] > max_x
                || l.bounds_max[0] < min_x
                || l.bounds_min[2] > max_z
                || l.bounds_max[2] < min_z
            {
                continue;
            }
            const INV_CELL: f32 = 1. / 12.;
            let x0 = index((l.bounds_min[0] - min_x) * INV_CELL);
            let x1 = index((l.bounds_max[0] - min_x) * INV_CELL);
            let z0 = index((max_z - l.bounds_max[2]) * INV_CELL);
            let z1 = index((max_z - l.bounds_min[2]) * INV_CELL);
            for z in z0..=z1 {
                for x in x0..=x1 {
                    self.cells[z * 10 + x].push(id);
                }
            }
        }
    }
    /// Active dynamic lights published this frame (torches, lamps, GFX glows).
    pub fn dynamic_lights(&self) -> &[DynamicLight] {
        &self.dynamic
    }

    /// Copy every static/runtime candidate in the model's native 12-unit grid
    /// cell into the GPU cluster, preserving the same eligibility and colour
    /// transforms as query(). The nearest candidate is omitted because it is
    /// already supplied through the legacy single-point constants.
    pub fn cluster_candidates_into<T>(
        &self,
        point: [f32; 3],
        night: f32,
        primary: Option<([f32; 3], f32, [f32; 4], [f32; 4], [f32; 3])>,
        out: &mut Vec<T>,
    ) where
        T: From<ClusterLightCandidate>,
    {
        out.clear();
        if !self.initialized || point.iter().any(|value| !value.is_finite()) {
            return;
        }
        let min_x = self.center[0] - 60.0;
        let max_x = self.center[0] + 60.0;
        let min_z = self.center[2] - 60.0;
        let max_z = self.center[2] + 60.0;
        if point[0] < min_x
            || point[0] > max_x
            || point[2] < min_z
            || point[2] > max_z
            || point[1] < 0.0
            || point[1] > 800.0
        {
            return;
        }
        const INV_CELL: f32 = 1.0 / 12.0;
        let x = (((point[0] - min_x) * INV_CELL) as usize).min(9);
        let z = (((max_z - point[2]) * INV_CELL) as usize).min(9);
        let cell = z * 10 + x;
        let primary_matches = |position: [f32; 3],
                               range: f32,
                               diffuse: [f32; 4],
                               ambient: [f32; 4],
                               attenuation: [f32; 3]| {
            primary.is_some_and(
                |(
                    primary_position,
                    primary_range,
                    primary_diffuse,
                    primary_ambient,
                    primary_attenuation,
                )| {
                    position.map(f32::to_bits) == primary_position.map(f32::to_bits)
                        && range.to_bits() == primary_range.to_bits()
                        && diffuse.map(f32::to_bits) == primary_diffuse.map(f32::to_bits)
                        && ambient.map(f32::to_bits) == primary_ambient.map(f32::to_bits)
                        && attenuation.map(f32::to_bits) == primary_attenuation.map(f32::to_bits)
                },
            )
        };
        let night = if night.is_finite() {
            night.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for &id in &self.cells[cell] {
            let light = &self.static_records[id];
            if light.range <= 0.0 {
                continue;
            }
            let mut diffuse = light.diffuse;
            if light.flags & 1 != 0 {
                for value in &mut diffuse {
                    *value *= night;
                }
            }
            diffuse[3] = 1.0;
            let mut ambient = light.ambient;
            if light.flags & 1 != 0 {
                for component in &mut ambient {
                    *component *= night;
                }
            }
            ambient[3] = 1.0;
            let attenuation = [0.0, 0.4, 0.0];
            if primary_matches(light.position, light.range, diffuse, ambient, attenuation) {
                continue;
            }
            out.push(T::from(ClusterLightCandidate {
                position_radius: [
                    light.position[0],
                    light.position[1],
                    light.position[2],
                    light.range,
                ],
                color: diffuse,
                attenuation: [0.0, 0.4, 0.0, 0.0],
                ambient,
            }));
        }
        for &id in &self.dynamic_cells[cell] {
            let light = &self.dynamic[id];
            let intensity = light.color[3];
            let diffuse = [
                2.0 * light.color[0] * intensity,
                2.0 * light.color[1] * intensity,
                2.0 * light.color[2] * intensity,
                1.0,
            ];
            let ambient = [
                0.2 * light.color[0] * intensity,
                0.2 * light.color[1] * intensity,
                0.2 * light.color[2] * intensity,
                1.0,
            ];
            let attenuation = [0.0, 0.4, 0.0];
            if primary_matches(light.position, 10.0, diffuse, ambient, attenuation) {
                continue;
            }
            out.push(T::from(ClusterLightCandidate {
                position_radius: [
                    light.position[0],
                    light.position[1],
                    light.position[2],
                    10.0,
                ],
                color: diffuse,
                attenuation: [0.0, 0.4, 0.0, 0.0],
                ambient,
            }));
        }
    }
    /// Rebuild the dynamic list each frame. The client takes at most three
    /// runtime candidates per cell in source order (0x425b09).
    pub fn update_dynamic(&mut self, lights: &[DynamicLight]) {
        if self.dynamic.as_slice() == lights {
            return;
        }
        self.revision = self.revision.wrapping_add(1);
        self.dynamic.clear();
        self.dynamic.extend_from_slice(lights);
        self.rebuild_dynamic_cells();
    }

    fn update_dynamic_entries(&mut self, entries: &[(u64, DynamicLight)]) {
        if self.dynamic.len() == entries.len()
            && self
                .dynamic
                .iter()
                .zip(entries)
                .all(|(current, (_, next))| current == next)
        {
            return;
        }
        self.revision = self.revision.wrapping_add(1);
        self.dynamic.clear();
        self.dynamic
            .extend(entries.iter().map(|(_, light)| light.clone()));
        self.rebuild_dynamic_cells();
    }

    fn rebuild_dynamic_cells(&mut self) {
        for cell in &mut self.dynamic_cells {
            cell.clear();
        }
        if !self.initialized {
            return;
        }
        let min_x = self.center[0] - 60.;
        let max_x = self.center[0] + 60.;
        let min_z = self.center[2] - 60.;
        let max_z = self.center[2] + 60.;
        let index = |v: f32| (v as i32).clamp(0, 9) as usize;
        for (id, l) in self.dynamic.iter().enumerate() {
            if !l.radius.is_finite()
                || l.radius < 0.
                || l.position
                    .iter()
                    .chain(l.color.iter())
                    .any(|x| !x.is_finite())
            {
                continue;
            }
            let [x, _, z] = l.position;
            let r = l.radius;
            if x - r > max_x || x + r < min_x || z - r > max_z || z + r < min_z {
                continue;
            }
            const INV_CELL: f32 = 1. / 12.;
            let x0 = index((x - r - min_x) * INV_CELL);
            let x1 = index((x + r - min_x) * INV_CELL);
            let z0 = index((max_z - z - r) * INV_CELL);
            let z1 = index((max_z - z + r) * INV_CELL);
            for cz in z0..=z1 {
                for cx in x0..=x1 {
                    let cell = &mut self.dynamic_cells[cz * 10 + cx];
                    if cell.len() < 3 {
                        cell.push(id);
                    }
                }
            }
        }
    }
    /// Revision for per-frame query caches shared by main/reflection/refraction views.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// Nearest among the cell's static and runtime candidates, not globally nearest.
    /// Returns none outside the client's grid bounds (including y < 0 or > 800).
    /// The 0x4250c0 path scales flag-1 colors by the current night factor,
    /// forces attenuation to (0,.4,0) and color alpha to 1.
    pub fn query(&self, point: [f32; 3], night: f32) -> Option<SceneLight> {
        if !self.initialized || point.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let min_x = self.center[0] - 60.;
        let max_x = self.center[0] + 60.;
        let min_z = self.center[2] - 60.;
        let max_z = self.center[2] + 60.;
        if point[0] < min_x
            || point[0] > max_x
            || point[2] < min_z
            || point[2] > max_z
            || point[1] < 0.
            || point[1] > 800.
        {
            return None;
        }
        const INV_CELL: f32 = 1. / 12.;
        let x = (((point[0] - min_x) * INV_CELL) as usize).min(9);
        let z = (((max_z - point[2]) * INV_CELL) as usize).min(9);
        let mut best = None;
        let mut best_d_sq = 99999.8984375_f32 * 99999.8984375_f32;
        for &id in &self.cells[z * 10 + x] {
            let l = &self.static_records[id];
            let dx = l.position[0] - point[0];
            let dy = l.position[1] - point[1];
            let dz = l.position[2] - point[2];
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq < best_d_sq {
                best_d_sq = d_sq;
                best = Some(l);
            }
        }
        let mut result = best.cloned();
        if let Some(l) = &mut result {
            l.stored_attenuation = [0., 0.4, 0.];
            if l.flags & 1 != 0 {
                for v in &mut l.diffuse {
                    *v *= night;
                }
                for v in &mut l.ambient {
                    *v *= night;
                }
            }
        }
        for &id in &self.dynamic_cells[z * 10 + x] {
            let d = &self.dynamic[id];
            let dx = d.position[0] - point[0];
            let dy = d.position[1] - point[1];
            let dz = d.position[2] - point[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq < best_d_sq {
                best_d_sq = dist_sq;
                let scale = d.color[3];
                let diff = [
                    2. * d.color[0] * scale,
                    2. * d.color[1] * scale,
                    2. * d.color[2] * scale,
                    1.,
                ];
                let ambient = [
                    0.2 * d.color[0] * scale,
                    0.2 * d.color[1] * scale,
                    0.2 * d.color[2] * scale,
                    1.,
                ];
                result = Some(SceneLight {
                    position: d.position,
                    range: 10.,
                    stored_attenuation: [0., 0.4, 0.],
                    diffuse: diff,
                    ambient,
                    bounds_center: d.position,
                    bounds_half_extent: [d.radius; 3],
                    bounds_min: std::array::from_fn(|i| d.position[i] - d.radius),
                    bounds_max: std::array::from_fn(|i| d.position[i] + d.radius),
                    flags: 0,
                });
            }
        }
        if let Some(l) = &mut result {
            l.diffuse[3] = 1.;
            l.ambient[3] = 1.;
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(position: [f32; 3], range: f32) -> SceneLight {
        SceneLight {
            position,
            range,
            stored_attenuation: [1., 2., 3.],
            diffuse: [0.8, 0.4, 0.2, 0.5],
            ambient: [0.2, 0.1, 0.05, 0.25],
            bounds_center: position,
            bounds_half_extent: [100.; 3],
            bounds_min: position.map(|v| v - 100.),
            bounds_max: position.map(|v| v + 100.),
            flags: 1,
        }
    }

    #[test]
    fn scene_light_record_revision_tracks_mutable_vec_access() {
        let mut records = SceneLightRecords::from(vec![fixture([0.; 3], 10.)]);
        let original = records.revision();
        assert_eq!(records.len(), 1);
        records[0] = fixture([100.; 3], 10.);
        let replaced = records.revision();
        assert_ne!(
            replaced, original,
            "same-length index replacement invalidates the corpus"
        );
        records.push(fixture([200.; 3], 10.));
        assert_ne!(records.revision(), replaced, "push invalidates the corpus");
        records.clear();
        assert_eq!(records.len(), 0);
    }

    #[test]
    fn replacing_static_corpus_invalidates_cells_without_camera_motion() {
        let mut lights = SceneLights {
            lights: vec![fixture([0.; 3], 10.)].into(),
        };
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0.; 3]);
        assert!(grid.query([0.; 3], 1.).is_some());
        lights.lights.clear();
        // Queries own the captured corpus, never caller-mutated record IDs.
        assert!(grid.query([0.; 3], 1.).is_some());
        grid.update(&lights, [0.; 3]);
        assert!(grid.query([0.; 3], 1.).is_none());
        lights.lights.push(fixture([0.; 3], 10.));
        grid.update(&lights, [0.; 3]);
        assert!(grid.query([0.; 3], 1.).is_some());
        // Same-size replacement must also rebuild bounds, not reuse ID 0's cell.
        lights.lights[0] = fixture([1000.; 3], 10.);
        grid.update(&lights, [0.; 3]);
        assert!(grid.query([0.; 3], 1.).is_none());
    }
    #[test]
    fn grid_revision_tracks_static_and_dynamic_rebuilds() {
        let lights = SceneLights {
            lights: vec![fixture([0.; 3], 10.)].into(),
        };
        let mut grid = StaticGrid::default();
        let initial = grid.revision();
        grid.update(&lights, [0.; 3]);
        let static_revision = grid.revision();
        assert_ne!(static_revision, initial);
        // An unchanged static corpus and stationary camera retain the revision.
        grid.update(&lights, [0.; 3]);
        assert_eq!(grid.revision(), static_revision);

        // Identical runtime publications are not a candidate-set rebuild.
        grid.update_dynamic(&[]);
        assert_eq!(grid.revision(), static_revision);
        let runtime = [DynamicLight {
            position: [1., 0., 0.],
            radius: 20.,
            color: [0.5; 4],
        }];
        grid.update_dynamic(&runtime);
        let dynamic_revision = grid.revision();
        assert_ne!(dynamic_revision, static_revision);
        grid.update_dynamic(&runtime);
        assert_eq!(grid.revision(), dynamic_revision);
        grid.update_dynamic(&[]);
        assert_ne!(grid.revision(), dynamic_revision);
    }

    #[test]
    fn publications_overwrite_in_first_order_and_clear_after_consumption() {
        let light = |x| DynamicLight {
            position: [x, 0., 0.],
            radius: 20.,
            color: [1.; 4],
        };
        let mut q = LightPublications::default();
        let mut grid = StaticGrid::default();
        grid.update(&SceneLights::default(), [0.; 3]);
        q.publish(7, light(1.));
        q.publish(8, light(2.));
        q.publish(7, light(3.));
        q.consume_into(&mut grid);
        assert_eq!(
            grid.dynamic
                .iter()
                .map(|l| l.position[0])
                .collect::<Vec<_>>(),
            [3., 2.]
        );
        assert!(q.entries.is_empty());
        // Still-live object is eligible for a fresh insertion after consume.
        q.publish(7, light(4.));
        q.consume_into(&mut grid);
        assert_eq!(grid.dynamic.len(), 1);
        assert_eq!(grid.dynamic[0].position[0], 4.);
        q.consume_into(&mut grid);
        assert!(grid.dynamic.is_empty());
        assert!(grid.dynamic_cells.iter().all(Vec::is_empty));
    }
    #[test]
    fn publication_destruction_and_cell_cap_preserve_source_order() {
        let mut q = LightPublications::default();
        let mut grid = StaticGrid::default();
        grid.update(&SceneLights::default(), [0.; 3]);
        for id in 0..5 {
            q.publish(
                id,
                DynamicLight {
                    position: [id as f32, 0., 0.],
                    radius: 100.,
                    color: [1.; 4],
                },
            );
        }
        q.unregister(1);
        q.unregister(999);
        q.publish(
            1,
            DynamicLight {
                position: [9., 0., 0.],
                radius: 100.,
                color: [1.; 4],
            },
        );
        q.consume_into(&mut grid);
        assert_eq!(
            grid.dynamic
                .iter()
                .map(|l| l.position[0])
                .collect::<Vec<_>>(),
            [0., 2., 3., 4., 9.]
        );
        assert!(grid.dynamic_cells.iter().all(|c| c == &[0, 1, 2]));
        assert!(q.entries.is_empty());
    }
    #[test]
    fn unchanged_frame_publications_skip_grid_work_and_sync_each_grid() {
        let light = |x| DynamicLight {
            position: [x, 100., 0.],
            radius: 20.,
            color: [0.5; 4],
        };
        let mut publications = LightPublications::default();
        let mut first_grid = StaticGrid::default();
        first_grid.update(&SceneLights::default(), [0.; 3]);

        publications.publish(7, light(1.));
        publications.publish(8, light(2.));
        publications.consume_into(&mut first_grid);
        let revision = first_grid.revision();

        // A stable frame still receives every light from the owner, but it no
        // longer scans/copies the whole list into the already-synchronized grid.
        publications.publish(7, light(1.));
        publications.publish(8, light(2.));
        publications.consume_into(&mut first_grid);
        assert_eq!(first_grid.revision(), revision);

        // A new grid must receive the set even when the frame data itself is
        // identical to the previous consumer's data.
        let mut second_grid = StaticGrid::default();
        second_grid.update(&SceneLights::default(), [0.; 3]);
        publications.publish(7, light(1.));
        publications.publish(8, light(2.));
        publications.consume_into(&mut second_grid);
        assert_eq!(second_grid.dynamic_lights(), &[light(1.), light(2.)]);
    }

    #[test]
    fn candidate_range_is_not_a_query_cutoff_and_night_does_not_change_priority() {
        let first = fixture([0., 100., 0.], 1.);
        let mut second = first.clone();
        second.flags = 0;
        second.diffuse = [1.; 4];
        let lights = SceneLights {
            lights: vec![first.clone(), second].into(),
        };
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        // The chosen cell's AABBs overlap the query even though range does not.
        for night in [0., 0.5, 1.] {
            let chosen = grid.query([45., 100., 0.], night).unwrap();
            assert_eq!(chosen.range, 1.);
            assert_eq!(
                chosen.flags, 1,
                "equal-distance static ties keep source order"
            );
            assert_eq!(chosen.diffuse[0], first.diffuse[0] * night);
            assert_eq!(chosen.ambient[0], first.ambient[0] * night);
            assert_eq!(chosen.diffuse[3], 1.);
            assert_eq!(chosen.ambient[3], 1.);
        }
        assert_eq!(
            lights.lights[0], first,
            "queries must not rescale stored colors"
        );
    }

    #[test]
    fn runtime_light_replaces_static_only_when_strictly_closer() {
        let lights = SceneLights {
            lights: vec![fixture([8., 100., 0.], 20.)].into(),
        };
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        for (x, expected) in [(9., 8.), (8., 8.), (7., 7.)] {
            grid.update_dynamic(&[DynamicLight {
                position: [x, 100., 0.],
                radius: 20.,
                color: [0.25, 0.5, 1., 0.5],
            }]);
            let chosen = grid.query([0., 100., 0.], 1.).unwrap();
            assert_eq!(chosen.position[0], expected);
            if x == 7. {
                assert_eq!(chosen.diffuse, [0.25, 0.5, 1., 1.]);
                assert_eq!(chosen.ambient, [0.025, 0.05, 0.1, 1.]);
            }
        }
        grid.update(&lights, [12., 100., 0.]);
        assert!(
            grid.dynamic.is_empty(),
            "rebuild must discard old-frame runtime cells"
        );
    }

    #[test]
    fn query_bounds_are_inclusive_and_edge_indices_are_clamped() {
        let lights = SceneLights {
            lights: vec![fixture([0., 100., 0.], 1.)].into(),
        };
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        for x in [-60., 60.] {
            for z in [-60., 60.] {
                for y in [0., 800.] {
                    assert!(grid.query([x, y, z], 1.).is_some());
                }
            }
        }
        for p in [
            [-60.001, 100., 0.],
            [60.001, 100., 0.],
            [0., -0.001, 0.],
            [0., 800.001, 0.],
            [0., 100., -60.001],
            [0., 100., 60.001],
            [f32::NAN, 100., 0.],
            [0., f32::INFINITY, 0.],
        ] {
            assert!(grid.query(p, 1.).is_none());
        }
    }

    #[test]
    fn invalid_runtime_candidates_do_not_consume_the_cell_cap() {
        let lights = SceneLights::default();
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        let valid = DynamicLight {
            position: [0., 100., 0.],
            radius: 10.,
            color: [1.; 4],
        };
        let mut bad_radius = valid;
        bad_radius.radius = -1.;
        let mut bad_position = valid;
        bad_position.position[0] = f32::NAN;
        let mut bad_color = valid;
        bad_color.color[3] = f32::INFINITY;
        grid.update_dynamic(&[bad_radius, bad_position, bad_color, valid]);
        assert_eq!(
            grid.query(valid.position, 1.).unwrap().position,
            valid.position
        );
    }

    #[test]
    fn static_grid_scales_night_and_uses_cell_not_global_nearest() {
        fn light(x: f32, range: f32, flag: u32) -> SceneLight {
            SceneLight {
                position: [x, 100., 0.],
                range,
                stored_attenuation: [1., 2., 3.],
                diffuse: [1., 0.5, 0.25, 2.],
                ambient: [0.2, 0.1, 0.05, 0.4],
                bounds_center: [x, 100., 0.],
                bounds_half_extent: [range; 3],
                bounds_min: [x - range, 100. - range, -range],
                bounds_max: [x + range, 100. + range, range],
                flags: flag,
            }
        }
        let lights = SceneLights {
            lights: vec![light(0., 20., 1), light(30., 5., 0)].into(),
        };
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        let l = grid.query([0., 100., 0.], 0.5).unwrap();
        assert_eq!(l.diffuse, [0.5, 0.25, 0.125, 1.]);
        assert_eq!(l.stored_attenuation, [0., 0.4, 0.]);
        let l = grid.query([30., 100., 0.], 0.).unwrap();
        assert_eq!(l.diffuse, [1., 0.5, 0.25, 1.]);
        assert!(grid.query([0., 801., 0.], 1.).is_none());
        assert!(grid.query([59., 100., 59.], 1.).is_none());
        grid.update(&lights, [100., 100., 0.]);
        assert!(grid.query([0., 100., 0.], 1.).is_none());
    }
    #[test]
    fn dynamic_candidates_replace_nearer_static_and_are_capped_at_three() {
        let lights = SceneLights::default();
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        let mut dynamic = vec![];
        for x in [8., 7., 6., 0.] {
            dynamic.push(DynamicLight {
                position: [x, 100., 0.],
                radius: 20.,
                color: [0.5, 0.25, 0.125, 0.5],
            });
        }
        grid.update_dynamic(&dynamic);
        let chosen = grid.query([0., 100., 0.], 0.).unwrap();
        assert_eq!(chosen.position, [6., 100., 0.]);
        assert_eq!(chosen.diffuse, [0.5, 0.25, 0.125, 1.]);
        assert_eq!(chosen.ambient, [0.05, 0.025, 0.0125, 1.]);
        assert_eq!(chosen.range, 10.);
        assert_eq!(chosen.stored_attenuation, [0., 0.4, 0.]);
        grid.update_dynamic(&[]);
        assert!(grid.query([0., 100., 0.], 0.).is_none());
    }
    #[test]
    fn camera_cell_rebuilds_at_exact_boundary_and_dynamic_tie_keeps_static() {
        let mut b = vec![0u8; 120];
        b[0..4].copy_from_slice(&0x80000001u32.to_le_bytes());
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        for (o, v) in [
            (4, 100f32),
            (12, 50.),
            (28, 0.75),
            (0x54, -50.),
            (0x58, 50.),
            (0x5c, -50.),
            (0x60, 50.),
            (0x64, 150.),
            (0x68, 50.),
        ] {
            b[8 + o..12 + o].copy_from_slice(&v.to_le_bytes());
        }
        let lights = SceneLights::parse(&b).unwrap();
        let mut grid = StaticGrid::default();
        grid.update(&lights, [0., 100., 0.]);
        grid.update_dynamic(&[DynamicLight {
            position: [0., 100., 0.],
            radius: 10.,
            color: [1., 1., 1., 1.],
        }]);
        assert_eq!(grid.query([0., 100., 0.], 0.).unwrap().diffuse[0], 0.75);
        grid.update(&lights, [11.999, 100., 0.]);
        assert_eq!(grid.center[0], 0.);
        grid.update(&lights, [12., 100., 0.]);
        assert_eq!(grid.center[0], 12.);
    }
    #[test]
    fn parses_record_and_rejects_bad_inputs() {
        let mut b = vec![0; 120];
        b[0..4].copy_from_slice(&0x80000001u32.to_le_bytes());
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        let put =
            |b: &mut Vec<u8>, o: usize, v: f32| b[8 + o..12 + o].copy_from_slice(&v.to_le_bytes());
        put(&mut b, 0, 1.);
        put(&mut b, 0xc, 25.);
        put(&mut b, 0x1c, 0.5);
        put(&mut b, 0x28, 2.);
        put(&mut b, 0x48, 25.);
        b[116..120].copy_from_slice(&1u32.to_le_bytes());
        let s = SceneLights::parse(&b).unwrap();
        assert_eq!(s.lights[0].position[0], 1.);
        assert_eq!(s.lights[0].diffuse, [0.5, 0., 0., 2.]);
        assert_eq!(s.lights[0].flags, 1);
        assert!(SceneLights::parse(&b[..119]).is_err());
        put(&mut b, 0, f32::NAN);
        assert!(SceneLights::parse(&b).is_err());
    }
}
