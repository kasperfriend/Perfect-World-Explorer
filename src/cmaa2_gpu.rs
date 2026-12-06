//! CMAA2 compute pipeline (single-sample WGSL port).
//!
//! The shader is an Apache-2.0 WGSL port of Intel's CMAA2 2.3 by the Real
//! Disunity contributors; attribution and license are in shaders/CMAA2-LICENSE.txt.
//! It retains the reference edge/candidate/deferred-blend stages while adapting
//! storage lists and dispatch arguments to portable WebGPU buffers.

use crate::mem_stats::{Category, TrackedGpuBuffer};

const SHADER: &str = include_str!("shaders/cmaa2.wgsl");
const EDGE_GROUP_PIXELS: u32 = 28;
const CONTROL_BYTES: u64 = 20;
const ARGUMENT_BYTES: u64 = 12;
const MAX_BLEND_ITEMS: u64 = 262_144;
// The portable compute path has a full-frame edge pass and per-pixel resolve.
// Keep it off very large outputs where driver watchdogs can stall the viewer.
const MAX_CMAA2_PIXELS: u64 = 2_500_000;
const MAX_CANDIDATES: u32 = 2048;
const REQUIRED_STORAGE_BUFFERS: u32 = 5;

struct Buffers {
    edges: TrackedGpuBuffer,
    control: TrackedGpuBuffer,
    arguments: TrackedGpuBuffer,
    candidates: TrackedGpuBuffer,
    heads: TrackedGpuBuffer,
    items: TrackedGpuBuffer,
    candidate_limit: u32,
}

fn extent_within_work_budget(extent: (u32, u32)) -> bool {
    u64::from(extent.0.max(1)).saturating_mul(u64::from(extent.1.max(1))) <= MAX_CMAA2_PIXELS
}

fn candidate_buffer_bytes(candidate_capacity: u64, max_binding: u64) -> u64 {
    // Candidate collection samples before appending, so this buffer only needs
    // to hold the bounded per-frame work budget rather than one entry per pixel.
    candidate_capacity
        .saturating_mul(4)
        .max(4)
        .min(max_binding.max(4))
}

fn candidate_work_budget(candidate_capacity: u64, max_workgroups: u32) -> u32 {
    let workgroups = u64::from(max_workgroups.max(1));
    let dispatch_capacity = workgroups.saturating_mul(workgroups).saturating_mul(128);
    candidate_capacity
        .min(dispatch_capacity)
        .min(u64::from(MAX_CANDIDATES))
        .max(1) as u32
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    extra: wgpu::BufferUsages,
) -> TrackedGpuBuffer {
    TrackedGpuBuffer::new(
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage: wgpu::BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        }),
        Category::Other,
    )
}

impl Buffers {
    fn new(device: &wgpu::Device, extent: (u32, u32)) -> Result<Self, String> {
        let width = extent.0.max(1);
        let height = extent.1.max(1);
        let pixels = u64::from(width) * u64::from(height);
        let quads = u64::from(width.div_ceil(2)) * u64::from(height.div_ceil(2));
        let max_binding = u64::from(device.limits().max_storage_buffer_binding_size);
        let edge_bytes = quads * 4;
        if edge_bytes > max_binding {
            return Err(format!(
                "CMAA2 needs {edge_bytes} bytes for edge and quad-head buffers, \
                 above this device's {max_binding}-byte storage-binding limit"
            ));
        }
        // Cap expensive shape work before candidates contend on the global
        // append counter. The shader samples pixel indices across the whole image.
        let candidate_limit = candidate_work_budget(
            u64::from(MAX_CANDIDATES),
            device.limits().max_compute_workgroups_per_dimension,
        );
        let candidate_bytes = candidate_buffer_bytes(u64::from(candidate_limit), max_binding);
        let candidate_limit = candidate_limit.min((candidate_bytes / 4) as u32);
        let item_bytes = (pixels.div_ceil(2).max(32) * 8)
            .min(MAX_BLEND_ITEMS * 8)
            .min(max_binding);
        Ok(Self {
            edges: storage_buffer(
                device,
                "CMAA2 packed edge map",
                edge_bytes,
                wgpu::BufferUsages::empty(),
            ),
            control: storage_buffer(
                device,
                "CMAA2 atomic counters",
                CONTROL_BYTES,
                wgpu::BufferUsages::COPY_DST,
            ),
            arguments: storage_buffer(
                device,
                "CMAA2 indirect dispatch arguments",
                ARGUMENT_BYTES,
                wgpu::BufferUsages::INDIRECT,
            ),
            candidates: storage_buffer(
                device,
                "CMAA2 shape candidates",
                candidate_bytes,
                wgpu::BufferUsages::empty(),
            ),
            heads: storage_buffer(
                device,
                "CMAA2 per-quad blend-list heads",
                edge_bytes,
                wgpu::BufferUsages::empty(),
            ),
            items: storage_buffer(
                device,
                "CMAA2 deferred blend items",
                item_bytes,
                wgpu::BufferUsages::empty(),
            ),
            candidate_limit,
        })
    }
}

pub struct Cmaa2Gpu {
    edge_pipeline: wgpu::ComputePipeline,
    args_pipeline: wgpu::ComputePipeline,
    candidates_pipeline: wgpu::ComputePipeline,
    present_pipeline: wgpu::RenderPipeline,
    args_group: wgpu::BindGroup,
    buffers: Buffers,
    extent: (u32, u32),
}

impl Cmaa2Gpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        extent: (u32, u32),
    ) -> Result<Self, String> {
        if !extent_within_work_budget(extent) {
            let pixels = u64::from(extent.0.max(1)) * u64::from(extent.1.max(1));
            return Err(format!(
                "CMAA2 is limited to {MAX_CMAA2_PIXELS} output pixels on this portable compute path; this target has {pixels} pixels"
            ));
        }
        let available_storage_buffers = device.limits().max_storage_buffers_per_shader_stage;
        if available_storage_buffers < REQUIRED_STORAGE_BUFFERS {
            return Err(format!(
                "CMAA2 requires {REQUIRED_STORAGE_BUFFERS} compute storage-buffer bindings; device supports {available_storage_buffers}"
            ));
        }
        let buffers = Buffers::new(device, extent)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMAA2 2.3 WGSL"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let edge_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("CMAA2 edge detection"),
            layout: None,
            module: &module,
            entry_point: "cmaa2_edges",
        });
        let args_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("CMAA2 candidate dispatch arguments"),
            layout: None,
            module: &module,
            entry_point: "cmaa2_candidate_args",
        });
        let candidates_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("CMAA2 shape candidate processing"),
                layout: None,
                module: &module,
                entry_point: "cmaa2_candidates",
            });
        let present_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMAA2 deferred blend resolve"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vertex",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "cmaa2_present",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let args_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMAA2 candidate argument inputs"),
            layout: &args_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buffers.control.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: buffers.candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: buffers.arguments.as_entire_binding(),
                },
            ],
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("CMAA2 pipeline validation failed: {error}"));
        }
        Ok(Self {
            edge_pipeline,
            args_pipeline,
            candidates_pipeline,
            present_pipeline,
            args_group,
            buffers,
            extent,
        })
    }

    pub fn resize(&mut self, device: &wgpu::Device, extent: (u32, u32)) -> Result<(), String> {
        if self.extent != extent {
            let buffers = Buffers::new(device, extent)?;
            let args_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMAA2 candidate argument inputs"),
                layout: &self.args_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buffers.control.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buffers.candidates.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: buffers.arguments.as_entire_binding(),
                    },
                ],
            });
            self.buffers = buffers;
            self.args_group = args_group;
            self.extent = extent;
        }
        Ok(())
    }

    pub fn present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        // The edge pass resets every quad head and writes every edge word; only
        // the two append counters need an explicit clear before this frame.
        let control = [
            0u32,
            0,
            0,
            device.limits().max_compute_workgroups_per_dimension.max(1),
            self.buffers.candidate_limit,
        ];
        queue.write_buffer(&self.buffers.control, 0, bytemuck::cast_slice(&control));

        let edge_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMAA2 edge inputs"),
            layout: &self.edge_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.buffers.edges.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.buffers.control.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.buffers.candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.buffers.heads.as_entire_binding(),
                },
            ],
        });
        let candidates_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMAA2 candidate processing inputs"),
            layout: &self.candidates_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.buffers.edges.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.buffers.control.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.buffers.candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.buffers.heads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.buffers.items.as_entire_binding(),
                },
            ],
        });
        let present_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMAA2 deferred blend inputs"),
            layout: &self.present_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.buffers.heads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.buffers.items.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMAA2 three-stage compute and deferred resolve"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMAA2 edge detection"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.edge_pipeline);
            pass.set_bind_group(0, &edge_group, &[]);
            pass.dispatch_workgroups(
                self.extent.0.max(1).div_ceil(EDGE_GROUP_PIXELS),
                self.extent.1.max(1).div_ceil(EDGE_GROUP_PIXELS),
                1,
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMAA2 indirect candidate count"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.args_pipeline);
            pass.set_bind_group(0, &self.args_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMAA2 shape processing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.candidates_pipeline);
            pass.set_bind_group(0, &candidates_group, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers.arguments, 0);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMAA2 deferred color resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.present_pipeline);
            pass.set_bind_group(0, &present_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::{candidate_buffer_bytes, candidate_work_budget, MAX_BLEND_ITEMS, SHADER};

    #[test]
    fn cmaa2_refuses_full_frame_workloads_above_the_safe_pixel_budget() {
        assert!(super::extent_within_work_budget((1920, 1080)));
        assert!(super::extent_within_work_budget((2500, 1000)));
        assert!(!super::extent_within_work_budget((2560, 1440)));
        assert!(!super::extent_within_work_budget((3440, 1440)));
        assert!(super::extent_within_work_budget((0, 0)));
    }

    #[test]
    fn candidate_work_budget_adapts_to_device_dispatch_limits() {
        assert_eq!(candidate_work_budget(1_000_000, 1), 128);
        assert_eq!(candidate_work_budget(4_096, 1_024), 2_048);
        assert_eq!(candidate_work_budget(100_000, 1_024), 2_048);
        assert_eq!(candidate_work_budget(0, 0), 1);
    }

    #[test]
    fn candidate_buffer_is_bounded_by_the_sampled_work_budget() {
        assert_eq!(candidate_buffer_bytes(2048, 128 * 1024 * 1024), 2048 * 4);
        assert_eq!(candidate_buffer_bytes(8192, 1024), 1024);
        assert_eq!(candidate_buffer_bytes(0, 16), 4);
    }

    #[test]
    fn work_lists_have_hard_per_frame_caps() {
        assert_eq!(MAX_BLEND_ITEMS, 262_144);
        assert!(SHADER.contains("const MAX_CANDIDATE_COUNT: u32 = 2048u;"));
        assert!(SHADER
            .contains("min(atomicLoad(&control[COUNT_CANDIDATE_LIMIT]), MAX_CANDIDATE_COUNT)"));
        assert!(SHADER.contains("COUNT_CANDIDATE_ROW"));
        assert!(SHADER.contains("fn candidate_sample_hash"));
        assert!(SHADER.contains("let sample_stride"));
        assert!(SHADER.contains("slot < arrayLength(&candidates)"));
        assert!(SHADER.contains("atomicLoad(&candidates[candidate])"));
        assert!(SHADER.contains("iteration < 86u"));
        assert!(SHADER.contains("if local < total"));
        assert!(SHADER.contains("total - 1u - local"));
        assert!(SHADER.contains("var<private> lumas: array<f32, 9>;"));
    }

    #[test]
    fn cmaa2_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|error| panic!("invalid CMAA2 WGSL: {}", error.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("CMAA2 WGSL validation");
    }

    fn software_vulkan_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .expect("software Vulkan adapter (lavapipe)");
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = super::REQUIRED_STORAGE_BUFFERS;
        pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("AA software-Vulkan regression device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
            },
            None,
        ))
        .expect("AA software-Vulkan device")
    }

    fn diagonal_rgba8(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let value = if x > y { 255 } else { 0 };
                data.extend_from_slice(&[value, value, value, 255]);
            }
        }
        data
    }

    fn checkerboard_rgba8(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let value = if (x + y) & 1 == 0 { 255 } else { 0 };
                data.extend_from_slice(&[value, value, value, 255]);
            }
        }
        data
    }

    fn software_vulkan_device_with_binding_limit(
        max_storage_buffer_binding_size: u32,
    ) -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .expect("software Vulkan adapter (lavapipe)");
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = super::REQUIRED_STORAGE_BUFFERS;
        limits.max_storage_buffer_binding_size = max_storage_buffer_binding_size;
        pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("CMAA2 overflow regression device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
            },
            None,
        ))
        .expect("software Vulkan device with constrained storage bindings")
    }

    fn read_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let row_bytes = width * 4;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AA software-Vulkan readback"),
            size: u64::from(row_bytes) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("AA software-Vulkan readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .expect("readback callback")
            .expect("readback map");
        let bytes = slice.get_mapped_range().to_vec();
        buffer.unmap();
        bytes
    }

    fn assert_nonblack_edge_result(bytes: &[u8]) {
        let mut dark = 0usize;
        let mut bright = 0usize;
        let mut blended = 0usize;
        for pixel in bytes.chunks_exact(4) {
            let value = pixel[0];
            dark += if value < 24 { 1 } else { 0 };
            bright += if value > 231 { 1 } else { 0 };
            blended += if (24..=231).contains(&value) { 1 } else { 0 };
        }
        assert!(
            dark > 100,
            "filtered frame lost its dark half ({dark} pixels)"
        );
        assert!(
            bright > 100,
            "filtered frame lost its bright half ({bright} pixels)"
        );
        assert!(
            blended > 0,
            "edge pass produced no antialiased transition pixels"
        );
    }

    #[test]
    #[ignore = "requires software Vulkan; run in the PR's lavapipe regression step"]
    fn software_vulkan_cmaa2_keeps_scene_and_blends_a_diagonal() {
        let (device, queue) = software_vulkan_device();
        let (width, height) = (64u32, 64u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 synthetic diagonal source"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pixels = diagonal_rgba8(width, height);
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 synthetic diagonal target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut cmaa2 = super::Cmaa2Gpu::new(&device, format, (width, height))
            .expect("CMAA2 pipelines initialize on software Vulkan");
        cmaa2.present(
            &device,
            &queue,
            &source.create_view(&Default::default()),
            &target.create_view(&Default::default()),
        );
        device.poll(wgpu::Maintain::Wait);
        assert_nonblack_edge_result(&read_rgba8(&device, &queue, &target, width, height));

        // The indirect-argument bind group must follow the replacement buffers
        // after a resize, rather than retaining handles from the old extent.
        let (resized_width, resized_height) = (128u32, 64u32);
        cmaa2
            .resize(&device, (resized_width, resized_height))
            .expect("CMAA2 buffers resize on software Vulkan");
        let resized_source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 resized diagonal source"),
            size: wgpu::Extent3d {
                width: resized_width,
                height: resized_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let resized_pixels = diagonal_rgba8(resized_width, resized_height);
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &resized_source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &resized_pixels,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(resized_width * 4),
                rows_per_image: Some(resized_height),
            },
            wgpu::Extent3d {
                width: resized_width,
                height: resized_height,
                depth_or_array_layers: 1,
            },
        );
        let resized_target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 resized diagonal target"),
            size: wgpu::Extent3d {
                width: resized_width,
                height: resized_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        cmaa2.present(
            &device,
            &queue,
            &resized_source.create_view(&Default::default()),
            &resized_target.create_view(&Default::default()),
        );
        device.poll(wgpu::Maintain::Wait);
        assert_nonblack_edge_result(&read_rgba8(
            &device,
            &queue,
            &resized_target,
            resized_width,
            resized_height,
        ));

        // Constrain storage bindings so the candidate buffer retains at most
        // 4096 entries while the checkerboard supplies candidate opportunities
        // across all 16384 pixels. This exercises spatial pre-sampling and the
        // bounded append path on a device with a small binding limit.
        let (overflow_device, overflow_queue) =
            software_vulkan_device_with_binding_limit(16 * 1024);
        let (overflow_width, overflow_height) = (128u32, 128u32);
        let overflow_source = overflow_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 overflowing checkerboard source"),
            size: wgpu::Extent3d {
                width: overflow_width,
                height: overflow_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let checkerboard = checkerboard_rgba8(overflow_width, overflow_height);
        overflow_queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &overflow_source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &checkerboard,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(overflow_width * 4),
                rows_per_image: Some(overflow_height),
            },
            wgpu::Extent3d {
                width: overflow_width,
                height: overflow_height,
                depth_or_array_layers: 1,
            },
        );
        let overflow_target = overflow_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMAA2 overflowing checkerboard target"),
            size: wgpu::Extent3d {
                width: overflow_width,
                height: overflow_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let overflow_cmaa2 =
            super::Cmaa2Gpu::new(&overflow_device, format, (overflow_width, overflow_height))
                .expect("CMAA2 initializes with a constrained storage binding");
        overflow_cmaa2.present(
            &overflow_device,
            &overflow_queue,
            &overflow_source.create_view(&Default::default()),
            &overflow_target.create_view(&Default::default()),
        );
        overflow_device.poll(wgpu::Maintain::Wait);
        assert_nonblack_edge_result(&read_rgba8(
            &overflow_device,
            &overflow_queue,
            &overflow_target,
            overflow_width,
            overflow_height,
        ));
    }
}
