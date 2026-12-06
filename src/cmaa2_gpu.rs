//! CMAA2 compute pipeline (single-sample WGSL port).
//!
//! The shader is an Apache-2.0 WGSL port of Intel's CMAA2 2.3 by the Real
//! Disunity contributors; attribution and license are in shaders/CMAA2-LICENSE.txt.
//! It retains the reference edge/candidate/deferred-blend stages while adapting
//! storage lists and dispatch arguments to portable WebGPU buffers.

use crate::mem_stats::{Category, TrackedGpuBuffer};

const SHADER: &str = include_str!("shaders/cmaa2.wgsl");
const EDGE_GROUP_PIXELS: u32 = 28;
const CONTROL_BYTES: u64 = 8;
const ARGUMENT_BYTES: u64 = 12;
const MAX_CANDIDATES: u64 = 65_536;
const MAX_BLEND_ITEMS: u64 = 262_144;

struct Buffers {
    edges: TrackedGpuBuffer,
    control: TrackedGpuBuffer,
    arguments: TrackedGpuBuffer,
    candidates: TrackedGpuBuffer,
    heads: TrackedGpuBuffer,
    items: TrackedGpuBuffer,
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
        // Candidate work is the expensive part of CMAA2: each selected pixel can
        // walk several edge runs and append multiple deferred blends. Keep the
        // storage and dispatch bounded even on 4K/ultrawide windows.
        let candidate_bytes = (pixels.div_ceil(4).max(16) * 4)
            .min(MAX_CANDIDATES * 4)
            .min(max_binding);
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
        })
    }
}

pub struct Cmaa2Gpu {
    edge_pipeline: wgpu::ComputePipeline,
    args_pipeline: wgpu::ComputePipeline,
    candidates_pipeline: wgpu::ComputePipeline,
    present_pipeline: wgpu::RenderPipeline,
    buffers: Buffers,
    extent: (u32, u32),
}

impl Cmaa2Gpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        extent: (u32, u32),
    ) -> Result<Self, String> {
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
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("CMAA2 pipeline validation failed: {error}"));
        }
        Ok(Self {
            edge_pipeline,
            args_pipeline,
            candidates_pipeline,
            present_pipeline,
            buffers,
            extent,
        })
    }

    pub fn resize(&mut self, device: &wgpu::Device, extent: (u32, u32)) -> Result<(), String> {
        if self.extent != extent {
            self.buffers = Buffers::new(device, extent)?;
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
        queue.write_buffer(&self.buffers.control, 0, &[0u8; CONTROL_BYTES as usize]);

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
        let args_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMAA2 candidate argument inputs"),
            layout: &self.args_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.buffers.control.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.buffers.candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.buffers.arguments.as_entire_binding(),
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
            pass.set_bind_group(0, &args_group, &[]);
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
    use super::{MAX_BLEND_ITEMS, MAX_CANDIDATES, SHADER};

    #[test]
    fn work_lists_have_hard_per_frame_caps() {
        assert_eq!(MAX_CANDIDATES, 65_536);
        assert_eq!(MAX_BLEND_ITEMS, 262_144);
        assert!(SHADER.contains("MAX_CANDIDATE_COUNT"));
        assert!(SHADER.contains("candidate_is_selected"));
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
}
