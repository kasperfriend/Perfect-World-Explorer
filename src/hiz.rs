//! Conservative hierarchical depth (Hi-Z) pyramid for reversed-Z depth buffers.
//!
//! A single compute dispatch writes every hierarchy level to a D2Array texture.
//! Each output texel reduces its complete source-depth footprint directly, so
//! levels do not depend on cross-workgroup synchronization. The final texel on
//! each odd edge absorbs the remaining source row/column. Clear depth (0) and
//! invalid values propagate through the minimum reduction and stay visible.
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

const MAX_LEVELS: usize = 16;
const WORKGROUP: u32 = 8;
const REDUCE_WGSL: &str = r#"
struct Params {
    source_width: u32,
    source_height: u32,
    base_width: u32,
    base_height: u32,
    level_count: u32,
    downsample_depth: u32,
    _pad0: u32,
    _pad1: u32,
    dimensions: array<vec4<u32>, 16>,
};
@group(0) @binding(0) var source_depth: texture_depth_2d;
@group(0) @binding(1) var destination: texture_storage_2d_array<r32float, write>;
@group(0) @binding(2) var<uniform> p: Params;

fn finite(v: f32) -> bool {
    return v >= -3.0e38 && v <= 3.0e38;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.base_width || id.y >= p.base_height {
        return;
    }

    // Every invocation owns one coordinate in every level in which that
    // coordinate exists. Each destination texel is written exactly once.
    for (var level = 0u; level < p.level_count; level += 1u) {
        let extent = p.dimensions[level].xy;
        if id.x >= extent.x || id.y >= extent.y {
            continue;
        }
        let scale = 1u << level;
        let base_x0 = id.x * scale;
        let base_y0 = id.y * scale;
        // Floor-halved mip extents make the last texel absorb every odd
        // trailing source element at every reduction level.
        let base_x1 = select(min((id.x + 1u) * scale, p.base_width),
                             p.base_width, id.x == extent.x - 1u);
        let base_y1 = select(min((id.y + 1u) * scale, p.base_height),
                             p.base_height, id.y == extent.y - 1u);

        var source_x0 = base_x0;
        var source_y0 = base_y0;
        var source_x1 = base_x1;
        var source_y1 = base_y1;
        if p.downsample_depth != 0u {
            source_x0 = base_x0 * 2u;
            source_y0 = base_y0 * 2u;
            source_x1 = min(base_x1 * 2u, p.source_width);
            source_y1 = min(base_y1 * 2u, p.source_height);
        }

        var minimum = 1.0;
        for (var sy = source_y0; sy < source_y1; sy += 1u) {
            for (var sx = source_x0; sx < source_x1; sx += 1u) {
                let value = textureLoad(source_depth, vec2<i32>(i32(sx), i32(sy)), 0);
                // Reversed-Z clear pixels and uncertain samples are zero:
                // either one prevents an unsafe occlusion decision.
                if !finite(value) || value < 0.0 || value > 1.0 {
                    minimum = 0.0;
                } else {
                    minimum = min(minimum, value);
                }
            }
        }
        textureStore(destination, vec2<i32>(id.xy), i32(level),
                     vec4<f32>(minimum, 0.0, 0.0, 0.0));
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PyramidParams {
    header: [u32; 8],
    dimensions: [[u32; 4]; MAX_LEVELS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelInfo {
    pub width: u32,
    pub height: u32,
    /// Array-layer index in the single-dispatch hierarchy texture.
    pub offset: u32,
}

pub struct Pyramid {
    /// Base layer extent. Production uses half the source depth resolution.
    extent: (u32, u32),
    source_extent: (u32, u32),
    downsample_depth: bool,
    levels: Vec<LevelInfo>,
    texture: crate::mem_stats::TrackedGpuTexture,
    view: wgpu::TextureView,
    _params: crate::mem_stats::TrackedGpuBuffer,
    pipeline: wgpu::ComputePipeline,
    bind_layout: wgpu::BindGroupLayout,
    depth_binding: Option<wgpu::BindGroup>,
}

impl Pyramid {
    /// Full-resolution hierarchy, retained for diagnostics and exact tests.
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, String> {
        Self::new_scaled(device, width, height, width, height, false)
    }

    /// Production hierarchy: half-resolution base layer, conservatively formed
    /// by taking the minimum of every 2x2 source-depth footprint.
    pub fn new_half_resolution(
        device: &wgpu::Device,
        source_width: u32,
        source_height: u32,
    ) -> Result<Self, String> {
        if source_width == 0 || source_height == 0 {
            return Err("Hi-Z source extent must be non-zero".into());
        }
        Self::new_scaled(
            device,
            source_width,
            source_height,
            source_width.div_ceil(2),
            source_height.div_ceil(2),
            true,
        )
    }

    fn new_scaled(
        device: &wgpu::Device,
        source_width: u32,
        source_height: u32,
        width: u32,
        height: u32,
        downsample_depth: bool,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || source_width == 0 || source_height == 0 {
            return Err("Hi-Z extent must be non-zero".into());
        }
        let limits = device.limits();
        if source_width > limits.max_texture_dimension_2d
            || source_height > limits.max_texture_dimension_2d
            || width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
        {
            return Err(format!(
                "Hi-Z extent {width}x{height} exceeds the {}px texture limit",
                limits.max_texture_dimension_2d
            ));
        }

        let mut levels = Vec::with_capacity(MAX_LEVELS);
        let (mut w, mut h) = (width, height);
        loop {
            if levels.len() == MAX_LEVELS {
                return Err("Hi-Z requires more than 16 levels".into());
            }
            levels.push(LevelInfo {
                width: w,
                height: h,
                offset: (levels.len()) as u32,
            });
            if w == 1 && h == 1 {
                break;
            }
            // Preserve the existing floor-halved mip dimensions. The last
            // output texel at an odd edge owns the full remaining source tail.
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        if levels.len() as u32 > limits.max_texture_array_layers {
            return Err(format!(
                "Hi-Z needs {} array layers but the adapter supports {}",
                levels.len(), limits.max_texture_array_layers
            ));
        }

        let texture = crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("single-dispatch reversed-Z minimum depth pyramid"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: levels.len() as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
            crate::mem_stats::Category::RenderTarget,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Hi-Z D2Array pyramid view"),
            format: Some(wgpu::TextureFormat::R32Float),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(levels.len() as u32),
        });

        let mut dimensions = [[1, 1, 0, 0]; MAX_LEVELS];
        for (i, level) in levels.iter().enumerate() {
            dimensions[i] = [level.width, level.height, level.offset, 0];
        }
        let params = PyramidParams {
            header: [
                source_width,
                source_height,
                width,
                height,
                levels.len() as u32,
                if downsample_depth { 1 } else { 0 },
                0,
                0,
            ],
            dimensions,
        };
        let params_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("single-dispatch Hi-Z pyramid parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            crate::mem_stats::Category::Other,
        );

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("single-dispatch Hi-Z reduction bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("single-dispatch Hi-Z WGSL"),
            source: wgpu::ShaderSource::Wgsl(REDUCE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("single-dispatch Hi-Z pipeline layout"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("single-dispatch reversed-Z Hi-Z pyramid"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: "main",
        });

        Ok(Self {
            extent: (width, height),
            source_extent: (source_width, source_height),
            downsample_depth,
            levels,
            texture,
            view,
            _params: params_buffer,
            pipeline,
            bind_layout,
            depth_binding: None,
        })
    }

    pub fn extent(&self) -> (u32, u32) {
        self.extent
    }
    pub fn source_extent(&self) -> (u32, u32) {
        self.source_extent
    }
    pub fn levels(&self) -> &[LevelInfo] {
        &self.levels
    }
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
    /// Actual allocation size: array layers share the base extent even though
    /// each coarser level writes only its own smaller rectangle.
    pub fn memory_size(&self) -> u64 {
        u64::from(self.extent.0)
            * u64::from(self.extent.1)
            * self.levels.len() as u64
            * 4
    }

    /// Per-level (width, height, array-layer, 0) table for WGSL.
    pub fn shader_mips(&self) -> [[u32; 4]; MAX_LEVELS] {
        let mut out = [[1, 1, 0, 0]; MAX_LEVELS];
        for (slot, level) in out.iter_mut().zip(&self.levels) {
            *slot = [level.width, level.height, level.offset, 0];
        }
        out
    }

    /// Cache the current scene-depth view against the array-layer destination.
    /// Call once after creating or resizing the depth target.
    pub fn set_depth_view(&mut self, device: &wgpu::Device, depth_view: &wgpu::TextureView) {
        self.depth_binding = Some(self.make_depth_binding(device, depth_view));
    }

    fn make_depth_binding(
        &self,
        device: &wgpu::Device,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("single-dispatch Hi-Z depth and pyramid bindings"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self._params.as_entire_binding(),
                },
            ],
        })
    }

    /// One compute pass and one dispatch generate every level of the hierarchy.
    /// Production calls use cached bindings; diagnostics retain the uncached path.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
    ) {
        let temporary;
        let binding = if let Some(binding) = self.depth_binding.as_ref() {
            binding
        } else {
            temporary = self.make_depth_binding(device, depth_view);
            &temporary
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("single-dispatch reversed-Z Hi-Z pyramid"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(
            self.extent.0.div_ceil(WORKGROUP),
            self.extent.1.div_ceil(WORKGROUP),
            1,
        );
    }
}

/// CPU reference for one ceil-halved minimum-reduction level.
pub fn reduce_min_level(source: &[f32], width: u32, height: u32) -> (Vec<f32>, u32, u32) {
    assert_eq!(source.len(), width as usize * height as usize);
    let dst_width = (width / 2).max(1);
    let dst_height = (height / 2).max(1);
    let mut destination = vec![1.0f32; dst_width as usize * dst_height as usize];
    for y in 0..dst_height {
        for x in 0..dst_width {
            let mut minimum = 1.0f32;
            let x_count = if x + 1 == dst_width && width % 2 == 1 {
                3
            } else {
                2
            };
            let y_count = if y + 1 == dst_height && height % 2 == 1 {
                3
            } else {
                2
            };
            for oy in 0..y_count {
                for ox in 0..x_count {
                    let sx = x * 2 + ox;
                    let sy = y * 2 + oy;
                    if sx < width && sy < height {
                        let value = source[(sy * width + sx) as usize];
                        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                            minimum = 0.0;
                        } else {
                            minimum = minimum.min(value);
                        }
                    }
                }
            }
            destination[(y * dst_width + x) as usize] = minimum;
        }
    }
    (destination, dst_width, dst_height)
}

/// Project a conservative AABB. None means uncertain, so the candidate stays
/// visible (near-plane crossings, invalid clips and off-screen bounds included).
pub fn project_aabb(
    view_projection: Mat4,
    center: [f32; 3],
    radius: f32,
    extent: (u32, u32),
    near_plane: f32,
) -> Option<([u32; 4], f32)> {
    if extent.0 == 0
        || extent.1 == 0
        || !radius.is_finite()
        || radius < 0.0
        || !near_plane.is_finite()
        || near_plane < 0.0
        || !center.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let center = Vec3::from_array(center);
    let mut min_pixel = [f32::INFINITY; 2];
    let mut max_pixel = [f32::NEG_INFINITY; 2];
    let mut nearest_depth = 0.0f32;
    for corner in 0..8 {
        let sign = |bit: u32| if corner & bit == 0 { -1.0 } else { 1.0 };
        let world = center + Vec3::new(sign(1), sign(2), sign(4)) * radius;
        let clip = view_projection * world.extend(1.0);
        if !clip.is_finite() || clip.w <= near_plane {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.is_finite() || ndc.z < 0.0 || ndc.z >= 1.0 {
            return None;
        }
        let pixel = [
            (ndc.x * 0.5 + 0.5) * extent.0 as f32,
            (0.5 - ndc.y * 0.5) * extent.1 as f32,
        ];
        for axis in 0..2 {
            min_pixel[axis] = min_pixel[axis].min(pixel[axis]);
            max_pixel[axis] = max_pixel[axis].max(pixel[axis]);
        }
        nearest_depth = nearest_depth.max(ndc.z);
    }
    let min_x = (min_pixel[0].floor() as i64 - 2).max(0);
    let min_y = (min_pixel[1].floor() as i64 - 2).max(0);
    let max_x = (max_pixel[0].ceil() as i64 + 2).min(i64::from(extent.0) - 1);
    let max_y = (max_pixel[1].ceil() as i64 + 2).min(i64::from(extent.1) - 1);
    if min_x > max_x || min_y > max_y {
        return None;
    }
    Some((
        [min_x as u32, min_y as u32, max_x as u32, max_y as u32],
        nearest_depth,
    ))
}

/// All overlapped Hi-Z cells must be strictly in front of the candidate.
pub fn rectangle_occluded(
    levels: &[Vec<f32>],
    dimensions: &[(u32, u32)],
    rect: [u32; 4],
    nearest_depth: f32,
    bias: f32,
) -> bool {
    if levels.is_empty()
        || levels.len() != dimensions.len()
        || rect[0] > rect[2]
        || rect[1] > rect[3]
        || !nearest_depth.is_finite()
        || !(0.0..1.0).contains(&nearest_depth)
        || !bias.is_finite()
        || bias < 0.0
    {
        return false;
    }
    let mut selected = levels.len() - 1;
    for index in 0..dimensions.len() {
        let shift = index.min(31) as u32;
        let x0 = rect[0] >> shift;
        let y0 = rect[1] >> shift;
        let x1 = rect[2] >> shift;
        let y1 = rect[3] >> shift;
        if x1 - x0 < 2 && y1 - y0 < 2 {
            selected = index;
            break;
        }
    }
    let (width, height) = dimensions[selected];
    if width == 0 || height == 0 || levels[selected].len() != width as usize * height as usize {
        return false;
    }
    let shift = selected.min(31) as u32;
    let x0 = (rect[0] >> shift).min(width - 1);
    let y0 = (rect[1] >> shift).min(height - 1);
    let x1 = (rect[2] >> shift).min(width - 1);
    let y1 = (rect[3] >> shift).min(height - 1);
    let threshold = nearest_depth + bias;
    if !threshold.is_finite() || threshold >= 1.0 {
        return false;
    }
    for y in y0..=y1 {
        for x in x0..=x1 {
            let depth = levels[selected][(y * width + x) as usize];
            if !depth.is_finite() || !(0.0..=1.0).contains(&depth) || depth <= threshold {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pyramid(
        mut level: Vec<f32>,
        mut width: u32,
        mut height: u32,
    ) -> (Vec<Vec<f32>>, Vec<(u32, u32)>) {
        let mut levels = vec![level.clone()];
        let mut dimensions = vec![(width, height)];
        while width > 1 || height > 1 {
            let (next, w, h) = reduce_min_level(&level, width, height);
            levels.push(next.clone());
            dimensions.push((w, h));
            level = next;
            width = w;
            height = h;
        }
        (levels, dimensions)
    }

    #[test]
    fn reduction_covers_odd_right_and_bottom_edges() {
        let source: Vec<f32> = (1..=15).map(|v| v as f32 / 16.0).collect();
        let (level, width, height) = reduce_min_level(&source, 5, 3);
        assert_eq!((width, height), (2, 1));
        assert_eq!(level, vec![source[0], source[2]]);
    }

    #[test]
    fn clear_depth_hole_propagates_through_every_reversed_z_mip() {
        let mut source = vec![0.8; 5 * 3];
        source[2 * 5 + 4] = 0.0;
        let (levels, dimensions) = pyramid(source, 5, 3);
        assert_eq!(dimensions, vec![(5, 3), (2, 1), (1, 1)]);
        assert_eq!(levels[1][1], 0.0);
        assert_eq!(levels[2], vec![0.0]);
    }

    #[test]
    fn occlusion_requires_every_overlapped_cell_to_be_in_front() {
        let (levels, dimensions) = pyramid(vec![0.8; 16], 4, 4);
        assert!(rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 3, 3],
            0.6,
            0.002
        ));
        let mut with_hole = vec![0.8; 16];
        with_hole[10] = 0.0;
        let (levels, dimensions) = pyramid(with_hole, 4, 4);
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 3, 3],
            0.6,
            0.002
        ));
    }

    #[test]
    fn depth_ties_and_uncertain_values_are_visible() {
        let (levels, dimensions) = pyramid(vec![0.6; 4], 2, 2);
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 1, 1],
            0.6,
            0.0
        ));
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 1, 1],
            0.6,
            0.01
        ));
        let mut invalid = vec![0.9; 4];
        invalid[1] = f32::NAN;
        let (levels, dimensions) = pyramid(invalid, 2, 2);
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 1, 1],
            0.6,
            0.001
        ));
    }

    #[test]
    fn opaque_building_occludes_covered_bounds_but_clear_holes_stay_visible() {
        // Reversed-Z: terrain is farther (0.35); a large opaque structure writes
        // a nearer surface (0.9). A tree behind its fully covered rectangle is
        // safely occluded, but one clear-depth hole invalidates that evidence.
        let mut depth = vec![0.35; 64 * 64];
        for y in 8..56 {
            for x in 8..56 {
                depth[(y * 64 + x) as usize] = 0.9;
            }
        }
        let (levels, dimensions) = pyramid(depth.clone(), 64, 64);
        assert!(rectangle_occluded(
            &levels,
            &dimensions,
            [12, 12, 20, 20],
            0.7,
            0.001
        ));

        depth[16 * 64 + 16] = 0.0;
        let (levels, dimensions) = pyramid(depth, 64, 64);
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [12, 12, 20, 20],
            0.7,
            0.001
        ));
    }

    #[test]
    fn mip_selection_bounds_sample_work_without_dropping_edge_cells() {
        let (levels, dimensions) = pyramid(vec![0.9; 1024 * 512], 1024, 512);
        assert!(rectangle_occluded(
            &levels,
            &dimensions,
            [129, 33, 831, 477],
            0.5,
            0.001
        ));
        let (levels, dimensions) = pyramid(vec![0.9; 13 * 7], 13, 7);
        assert!(rectangle_occluded(
            &levels,
            &dimensions,
            [11, 5, 12, 6],
            0.5,
            0.001
        ));
    }

    #[test]
    fn coarser_mip_sampling_keeps_clear_depth_holes_conservative() {
        let mut depth = vec![0.9; 8 * 8];
        depth[3 * 8 + 3] = 0.0;
        let (levels, dimensions) = pyramid(depth, 8, 8);
        assert!(!rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 7, 7],
            0.5,
            0.001
        ));

        let (levels, dimensions) = pyramid(vec![0.9; 8 * 8], 8, 8);
        assert!(rectangle_occluded(
            &levels,
            &dimensions,
            [0, 0, 7, 7],
            0.5,
            0.001
        ));
    }

    #[test]
    fn projection_keeps_near_plane_intersections_visible() {
        let projection = Mat4::perspective_rh(70f32.to_radians(), 1.0, 1000.0, 1.0);
        let vp = projection * Mat4::look_to_rh(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        assert!(project_aabb(vp, [0.0, 0.0, -10.0], 1.0, (320, 240), 1.0).is_some());
        assert!(project_aabb(vp, [0.0, 0.0, -1.5], 1.0, (320, 240), 1.0).is_none());
    }

    #[test]
    fn degenerate_or_offscreen_projection_is_not_occlusion_evidence() {
        let projection = Mat4::perspective_rh(70f32.to_radians(), 1.0, 1000.0, 1.0);
        let vp = projection * Mat4::look_to_rh(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        assert!(project_aabb(vp, [0.0, 0.0, -10.0], 0.0, (0, 240), 1.0).is_none());
        assert!(project_aabb(vp, [10000.0, 0.0, -10.0], 1.0, (320, 240), 1.0).is_none());
    }

    #[test]
    fn odd_dimensions_build_a_finite_hierarchy() {
        let source: Vec<f32> = (0..35).map(|v| v as f32 / 35.0).collect();
        let (levels, dimensions) = pyramid(source, 7, 5);
        assert_eq!(dimensions, vec![(7, 5), (3, 2), (1, 1)]);
        assert_eq!(levels.last().unwrap(), &[0.0]);
    }
}
