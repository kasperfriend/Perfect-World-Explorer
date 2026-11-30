//! Offline per-page cluster LOD builder.
//!
//! Input vertex bytes are preserved verbatim. Meshopt reads only the float3
//! position at position_offset, using vertex_stride bytes between vertices.

use meshopt::clusterize::build_meshlets;
use meshopt::simplify::{simplify, SimplifyOptions};
use meshopt::utilities::VertexDataAdapter;
use std::{fs, path::Path};

const INPUT_MAGIC: &[u8; 8] = b"PWEINP01";
const OUTPUT_MAGIC: &[u8; 8] = b"PWECLOD1";
const VERSION: u32 = 1;
const MAX_VERTICES: usize = 16_000_000;
const MAX_INDICES: usize = 100_000_000;
const MAX_NODES: usize = 10_000_000;
const MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct PageInput {
    pub vertex_stride: u32,
    pub position_offset: u32,
    pub vertices: Vec<u8>,
    pub indices: Vec<u32>,
}

impl PageInput {
    pub fn vertex_count(&self) -> usize {
        self.vertices.len() / self.vertex_stride as usize
    }

    pub fn validate(&self) -> Result<(), String> {
        let stride = self.vertex_stride as usize;
        let offset = self.position_offset as usize;
        if stride < 12 || offset.checked_add(12).is_none_or(|end| end > stride) {
            return Err("vertex stride/position offset cannot contain float3 position".into());
        }
        if self.vertices.is_empty() || !self.vertices.len().is_multiple_of(stride) {
            return Err("vertex data is empty or not divisible by the vertex stride".into());
        }
        if self.vertex_count() > MAX_VERTICES {
            return Err("page exceeds the vertex allocation limit".into());
        }
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err("page indices must contain complete triangles".into());
        }
        if self.indices.len() > MAX_INDICES {
            return Err("page exceeds the index allocation limit".into());
        }
        if self.indices.iter().any(|&i| i as usize >= self.vertex_count()) {
            return Err("page contains an out-of-range index".into());
        }
        if !cfg!(target_endian = "little") {
            return Err("page interchange files currently require a little-endian host".into());
        }
        Ok(())
    }

    fn positions(&self) -> Vec<[f32; 3]> {
        let stride = self.vertex_stride as usize;
        let offset = self.position_offset as usize;
        self.vertices.chunks_exact(stride).map(|v| {
            let mut p = [0.0; 3];
            for (axis, value) in p.iter_mut().enumerate() {
                let start = offset + axis * 4;
                *value = f32::from_le_bytes(v[start..start + 4].try_into().unwrap());
            }
            p
        }).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LodNode {
    /// First triangle in the concatenated node-index array.
    pub first_triangle: u64,
    pub triangle_count: u32,
    pub center: [f32; 3],
    pub radius: f32,
    /// Absolute geometric error in page-space units.
    pub error: f32,
    /// -1 identifies the root.
    pub parent: i32,
    pub first_child: u32,
    pub child_count: u16,
    pub leaf: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusterPage {
    pub vertex_stride: u32,
    pub position_offset: u32,
    pub vertex_count: u32,
    pub vertices: Vec<u8>,
    pub nodes: Vec<LodNode>,
    /// Every node owns a triangle range in this concatenated index array.
    pub indices: Vec<u32>,
    pub levels: u32,
    pub leaf_triangles: u64,
    pub stored_triangles: u64,
    pub max_error: f32,
}

impl ClusterPage {
    pub fn root(&self) -> Option<&LodNode> {
        self.nodes.iter().find(|n| n.parent == -1)
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        validate(self)?;
        let mut out = Vec::new();
        out.extend_from_slice(OUTPUT_MAGIC);
        put_u32(&mut out, VERSION);
        put_u32(&mut out, self.vertex_stride);
        put_u32(&mut out, self.position_offset);
        put_u32(&mut out, self.vertex_count);
        put_u32(&mut out, u32::try_from(self.nodes.len()).map_err(|_| "node count overflow")?);
        put_u64(&mut out, self.indices.len() as u64);
        put_u32(&mut out, self.levels);
        put_u64(&mut out, self.leaf_triangles);
        put_u64(&mut out, self.stored_triangles);
        put_f32(&mut out, self.max_error);
        for n in &self.nodes {
            put_u64(&mut out, n.first_triangle);
            put_u32(&mut out, n.triangle_count);
            for v in n.center { put_f32(&mut out, v); }
            put_f32(&mut out, n.radius);
            put_f32(&mut out, n.error);
            out.extend_from_slice(&n.parent.to_le_bytes());
            put_u32(&mut out, n.first_child);
            out.extend_from_slice(&n.child_count.to_le_bytes());
            out.extend_from_slice(&u16::from(n.leaf).to_le_bytes());
        }
        out.extend_from_slice(&self.vertices);
        for &i in &self.indices { put_u32(&mut out, i); }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_BYTES { return Err("cluster file exceeds size limit".into()); }
        let mut c = Cursor::new(bytes);
        if c.take(8)? != OUTPUT_MAGIC { return Err("bad cluster file magic".into()); }
        if c.u32()? != VERSION { return Err("unsupported cluster file version".into()); }
        let vertex_stride = c.u32()?;
        let position_offset = c.u32()?;
        let vertex_count = c.u32()?;
        let node_count = c.u32()? as usize;
        let index_count = usize::try_from(c.u64()?).map_err(|_| "index count overflow")?;
        let levels = c.u32()?;
        let leaf_triangles = c.u64()?;
        let stored_triangles = c.u64()?;
        let max_error = c.f32()?;
        if node_count == 0 || node_count > MAX_NODES || index_count == 0 || index_count > MAX_INDICES {
            return Err("cluster table exceeds allocation limits".into());
        }
        let vertex_bytes = (vertex_count as usize).checked_mul(vertex_stride as usize)
            .ok_or("vertex byte length overflow")?;
        if vertex_bytes > MAX_BYTES { return Err("vertex table exceeds allocation limit".into()); }
        let mut nodes = Vec::with_capacity(node_count);
        for _ in 0..node_count {
            let first_triangle = c.u64()?;
            let triangle_count = c.u32()?;
            let center = [c.f32()?, c.f32()?, c.f32()?];
            let radius = c.f32()?;
            let error = c.f32()?;
            let parent = c.i32()?;
            let first_child = c.u32()?;
            let child_count = c.u16()?;
            let flags = c.u16()?;
            if flags > 1 { return Err("unknown node flags".into()); }
            nodes.push(LodNode {
                first_triangle, triangle_count, center, radius, error, parent,
                first_child, child_count, leaf: flags == 1,
            });
        }
        let vertices = c.take(vertex_bytes)?.to_vec();
        let mut indices = Vec::with_capacity(index_count);
        for _ in 0..index_count { indices.push(c.u32()?); }
        if !c.is_empty() { return Err("trailing data in cluster file".into()); }
        let page = Self {
            vertex_stride, position_offset, vertex_count, vertices, nodes, indices,
            levels, leaf_triangles, stored_triangles, max_error,
        };
        validate(&page)?;
        Ok(page)
    }
}

pub fn build_page(input: &PageInput) -> Result<ClusterPage, String> {
    input.validate()?;
    let positions = input.positions();
    if positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err("page contains a non-finite position".into());
    }
    let adapter = VertexDataAdapter::new(
        &input.vertices, input.vertex_stride as usize, input.position_offset as usize,
    ).map_err(|e| format!("invalid meshopt vertex adapter: {e}"))?;
    let meshlets = build_meshlets(&input.indices, &adapter, 64, 124, 0.0);
    if meshlets.is_empty() { return Err("meshopt produced no meshlets".into()); }

    let mut nodes = Vec::new();
    let mut indices = Vec::new();
    let mut level = Vec::with_capacity(meshlets.len());
    let mut leaf_triangles = 0_u64;

    for m in meshlets.iter() {
        let local = m.triangles.iter().map(|&i| {
            m.vertices.get(i as usize).copied()
                .ok_or_else(|| "invalid meshlet-local index".to_string())
        }).collect::<Result<Vec<_>, _>>()?;
        if local.is_empty() || local.len() % 3 != 0 {
            return Err("meshopt returned an incomplete meshlet".into());
        }
        let (center, radius) = sphere(&positions, &local)?;
        let first_triangle = (indices.len() / 3) as u64;
        let triangle_count = u32::try_from(local.len() / 3).map_err(|_| "triangle count overflow")?;
        leaf_triangles += u64::from(triangle_count);
        indices.extend_from_slice(&local);
        let id = u32::try_from(nodes.len()).map_err(|_| "node count overflow")?;
        nodes.push(LodNode {
            first_triangle, triangle_count, center, radius, error: 0.0,
            parent: -1, first_child: 0, child_count: 0, leaf: true,
        });
        level.push(id);
    }

    let mut levels = 1_u32;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for children in level.chunks(2) {
            let mut source = Vec::new();
            let mut child_error = 0.0_f32;
            for &id in children {
                let child = &nodes[id as usize];
                let start = child.first_triangle as usize * 3;
                let end = start + child.triangle_count as usize * 3;
                source.extend_from_slice(indices.get(start..end).ok_or("bad child index range")?);
                child_error = child_error.max(child.error);
            }
            let (center, radius) = sphere(&positions, &source)?;
            let target_triangles = (source.len() / 6).max(1);
            let target_indices = target_triangles * 3;
            let mut relative_error = 0.0_f32;
            let reduced = if target_indices < source.len() {
                simplify(
                    &source, &adapter, target_indices, 1.0,
                    SimplifyOptions::None, Some(&mut relative_error),
                )
            } else { source.clone() };
            if reduced.is_empty() || reduced.len() % 3 != 0 {
                return Err("meshopt simplification returned invalid triangles".into());
            }
            if reduced.iter().any(|&i| i as usize >= positions.len()) {
                return Err("meshopt simplification returned an invalid vertex index".into());
            }
            let first_triangle = (indices.len() / 3) as u64;
            let triangle_count = u32::try_from(reduced.len() / 3)
                .map_err(|_| "parent triangle count overflow")?;
            indices.extend_from_slice(&reduced);
            let error = (relative_error.max(0.0) * radius * 2.0)
                .max(child_error + f32::EPSILON);
            let parent_id = u32::try_from(nodes.len()).map_err(|_| "node count overflow")?;
            let first_child = children[0];
            for &id in children { nodes[id as usize].parent = parent_id as i32; }
            nodes.push(LodNode {
                first_triangle, triangle_count, center, radius, error,
                parent: -1, first_child,
                child_count: u16::try_from(children.len()).map_err(|_| "child count overflow")?,
                leaf: false,
            });
            next.push(parent_id);
        }
        level = next;
        levels = levels.checked_add(1).ok_or("LOD level count overflow")?;
    }

    let stored_triangles = nodes.iter().map(|n| u64::from(n.triangle_count)).sum();
    let max_error = nodes.iter().map(|n| n.error).fold(0.0_f32, f32::max);
    let page = ClusterPage {
        vertex_stride: input.vertex_stride,
        position_offset: input.position_offset,
        vertex_count: u32::try_from(input.vertex_count()).map_err(|_| "vertex count overflow")?,
        vertices: input.vertices.clone(), nodes, indices, levels,
        leaf_triangles, stored_triangles, max_error,
    };
    validate(&page)?;
    Ok(page)
}

fn sphere(positions: &[[f32; 3]], indices: &[u32]) -> Result<([f32; 3], f32), String> {
    if indices.is_empty() { return Err("cannot bound an empty cluster".into()); }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &i in indices {
        let p = positions.get(i as usize).ok_or("sphere index out of range")?;
        for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); }
    }
    let center = [(lo[0]+hi[0])*0.5, (lo[1]+hi[1])*0.5, (lo[2]+hi[2])*0.5];
    let mut r2 = 0.0_f32;
    for &i in indices {
        let p = positions[i as usize];
        let d2 = (0..3).map(|a| (p[a]-center[a]).powi(2)).sum::<f32>();
        r2 = r2.max(d2);
    }
    Ok((center, r2.sqrt()))
}

fn validate(p: &ClusterPage) -> Result<(), String> {
    let stride = p.vertex_stride as usize;
    let offset = p.position_offset as usize;
    if stride < 12 || offset.checked_add(12).is_none_or(|v| v > stride)
        || p.vertices.len() != p.vertex_count as usize * stride {
        return Err("invalid cluster vertex layout".into());
    }
    if p.nodes.is_empty() || p.nodes.len() > MAX_NODES || p.indices.is_empty()
        || !p.indices.len().is_multiple_of(3) || p.indices.len() > MAX_INDICES {
        return Err("invalid cluster node/index count".into());
    }
    if p.indices.iter().any(|&i| i >= p.vertex_count) {
        return Err("cluster index references a missing vertex".into());
    }
    if p.nodes.iter().filter(|n| n.parent == -1).count() != 1 {
        return Err("cluster hierarchy must have one root".into());
    }
    for (id, n) in p.nodes.iter().enumerate() {
        let start = usize::try_from(n.first_triangle).map_err(|_| "node range overflow")? * 3;
        let end = start.checked_add(n.triangle_count as usize * 3).ok_or("node range overflow")?;
        if n.triangle_count == 0 || end > p.indices.len()
            || !n.radius.is_finite() || n.radius < 0.0 || !n.error.is_finite() || n.error < 0.0 {
            return Err(format!("node {id} has an invalid range, sphere, or error"));
        }
        if n.leaf && n.child_count != 0 { return Err(format!("leaf {id} has children")); }
        if !n.leaf {
            let first = n.first_child as usize;
            let end = first.checked_add(n.child_count as usize).ok_or("child range overflow")?;
            if n.child_count == 0 || end > p.nodes.len() { return Err(format!("node {id} has invalid children")); }
            for child in &p.nodes[first..end] {
                if child.parent != id as i32 || n.error < child.error {
                    return Err(format!("node {id} has inconsistent parent/error links"));
                }
            }
        }
    }
    Ok(())
}

pub fn read_page_input(path: impl AsRef<Path>) -> Result<PageInput, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_BYTES { return Err("input page exceeds size limit".into()); }
    let mut c = Cursor::new(&bytes);
    if c.take(8)? != INPUT_MAGIC { return Err("bad page input magic (expected PWEINP01)".into()); }
    let vertex_stride = c.u32()?;
    let position_offset = c.u32()?;
    let vertex_count = c.u32()? as usize;
    let index_count = c.u32()? as usize;
    if vertex_count == 0 || vertex_count > MAX_VERTICES || index_count == 0 || index_count > MAX_INDICES {
        return Err("page input exceeds allocation limits".into());
    }
    let size = vertex_count.checked_mul(vertex_stride as usize).ok_or("vertex byte count overflow")?;
    let vertices = c.take(size)?.to_vec();
    let mut indices = Vec::with_capacity(index_count);
    for _ in 0..index_count { indices.push(c.u32()?); }
    if !c.is_empty() { return Err("page input has trailing bytes".into()); }
    let p = PageInput { vertex_stride, position_offset, vertices, indices };
    p.validate()?;
    Ok(p)
}

pub fn write_cluster_page(path: impl AsRef<Path>, page: &ClusterPage) -> Result<(), String> {
    fs::write(path, page.encode()?).map_err(|e| e.to_string())
}

pub fn read_cluster_page(path: impl AsRef<Path>) -> Result<ClusterPage, String> {
    ClusterPage::decode(&fs::read(path).map_err(|e| e.to_string())?)
}

fn put_u32(v: &mut Vec<u8>, n: u32) { v.extend_from_slice(&n.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, n: u64) { v.extend_from_slice(&n.to_le_bytes()); }
fn put_f32(v: &mut Vec<u8>, n: f32) { put_u32(v, n.to_bits()); }

struct Cursor<'a> { bytes: &'a [u8], pos: usize }
impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0 } }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("binary offset overflow")?;
        let b = self.bytes.get(self.pos..end).ok_or("truncated binary file")?;
        self.pos = end; Ok(b)
    }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32, String> { Ok(f32::from_bits(self.u32()?)) }
    fn is_empty(&self) -> bool { self.pos == self.bytes.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(w: usize, h: usize) -> PageInput {
        let mut vertices = Vec::new();
        for z in 0..h { for x in 0..w {
            for v in [x as f32, 0.0, z as f32] { vertices.extend_from_slice(&v.to_le_bytes()); }
        }}
        let mut indices = Vec::new();
        for z in 0..h-1 { for x in 0..w-1 {
            let a = (z*w+x) as u32; let b = a+1; let c = a+w as u32; let d = c+1;
            indices.extend_from_slice(&[a,c,b,b,c,d]);
        }}
        PageInput { vertex_stride:12, position_offset:0, vertices, indices }
    }

    #[test]
    fn root_is_below_ten_percent_of_leaf_triangles_on_a_grid() {
        let page = build_page(&grid(128,128)).unwrap();
        assert!(u64::from(page.root().unwrap().triangle_count) * 10 < page.leaf_triangles);
    }

    #[test]
    fn each_leaf_sphere_contains_all_referenced_vertices() {
        let input = grid(40,36);
        let positions = input.positions();
        let page = build_page(&input).unwrap();
        for n in page.nodes.iter().filter(|n| n.leaf) {
            let start = n.first_triangle as usize * 3;
            let end = start + n.triangle_count as usize * 3;
            for &i in &page.indices[start..end] {
                let p = positions[i as usize];
                let d = (0..3).map(|a| (p[a]-n.center[a]).powi(2)).sum::<f32>().sqrt();
                assert!(d <= n.radius + 1.0e-4);
            }
        }
    }

    #[test]
    fn error_is_non_decreasing_from_leaf_to_root() {
        let page = build_page(&grid(64,64)).unwrap();
        for (id,n) in page.nodes.iter().enumerate() {
            if n.parent >= 0 { assert!(page.nodes[n.parent as usize].error >= n.error, "node {id}"); }
        }
    }

    #[test]
    fn binary_file_round_trips_through_reader() {
        let page = build_page(&grid(32,32)).unwrap();
        let encoded = page.encode().unwrap();
        assert_eq!(ClusterPage::decode(&encoded).unwrap(), page);
        let mut corrupt = encoded;
        corrupt[0] ^= 1;
        assert!(ClusterPage::decode(&corrupt).is_err());
    }
}
