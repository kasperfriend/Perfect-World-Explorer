//! Reference SMAA 1x post-process (three passes + reference lookup textures).
//! Shader port and lookup data: dmnsgn/shaders-smaa, MIT; see SMAA-LICENSE.md.
use wgpu::util::DeviceExt;

const EDGE_SHADER: &str = include_str!("shaders/smaa-edges-luma.wgsl");
const WEIGHT_SHADER: &str = include_str!("shaders/smaa-weights.wgsl");
const BLEND_SHADER: &str = include_str!("shaders/smaa-blend.wgsl");
const AREA_B64: &str = include_str!("shaders/smaa-area.png.b64");
const SEARCH_B64: &str = include_str!("shaders/smaa-search.png.b64");

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut output = Vec::with_capacity(input.len() * 3 / 4);
    let mut accumulator = 0u32;
    let mut bits = 0u8;
    for byte in input.bytes().filter(|b| !b.is_ascii_whitespace()) {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err(format!("invalid base64 byte {byte}")),
        };
        accumulator = (accumulator << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((accumulator >> bits) as u8);
        }
    }
    Ok(output)
}

fn tracked_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &'static str,
) -> crate::mem_stats::TrackedGpuTexture {
    crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
        crate::mem_stats::texture_allocation_bytes(format, width, height, 1, 1, 1),
    )
}

fn lookup_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoded: &str,
    label: &'static str,
) -> Result<crate::mem_stats::TrackedGpuTexture, String> {
    let png = decode_base64(encoded)?;
    let image = image::load_from_memory(&png)
        .map_err(|error| format!("decode SMAA {label} lookup texture: {error}"))?
        .to_rgba8();
    let (width, height) = image.dimensions();
    let texture = crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::Other,
        crate::mem_stats::texture_allocation_bytes(
            wgpu::TextureFormat::Rgba8Unorm,
            width,
            height,
            1,
            1,
            1,
        ),
    );
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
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
    Ok(texture)
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

fn pipeline(
    device: &wgpu::Device,
    label: &'static str,
    shader_source: &str,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader_source.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vertexMain",
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fragmentMain",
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
    })
}

/// SMAA 1x: luma edge detection, reference area/search lookups and
/// neighborhood blending. The lookup textures are uploaded once per instance.
pub struct SmaaGpu {
    extent: (u32, u32),
    edge_target: crate::mem_stats::TrackedGpuTexture,
    weight_target: crate::mem_stats::TrackedGpuTexture,
    area_texture: crate::mem_stats::TrackedGpuTexture,
    search_texture: crate::mem_stats::TrackedGpuTexture,
    edge_layout: wgpu::BindGroupLayout,
    weight_layout: wgpu::BindGroupLayout,
    blend_layout: wgpu::BindGroupLayout,
    edge_pipeline: wgpu::RenderPipeline,
    weight_pipeline: wgpu::RenderPipeline,
    blend_pipeline: wgpu::RenderPipeline,
    point_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    subsample_indices: crate::mem_stats::TrackedGpuBuffer,
}

impl SmaaGpu {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        extent: (u32, u32),
    ) -> Result<Self, String> {
        let edge_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SMAA edge-detection layout"),
            entries: &[sampler_entry(0, false), texture_entry(1, false)],
        });
        let weight_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SMAA blending-weight layout"),
            entries: &[
                sampler_entry(0, true),
                texture_entry(1, true),
                texture_entry(2, true),
                texture_entry(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let blend_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SMAA neighborhood-blend layout"),
            entries: &[
                sampler_entry(0, true),
                texture_entry(1, true),
                texture_entry(2, true),
            ],
        });
        let edge_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SMAA edge-detection pipeline layout"),
            bind_group_layouts: &[&edge_layout],
            push_constant_ranges: &[],
        });
        let weight_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SMAA blending-weight pipeline layout"),
                bind_group_layouts: &[&weight_layout],
                push_constant_ranges: &[],
            });
        let blend_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SMAA neighborhood-blend pipeline layout"),
                bind_group_layouts: &[&blend_layout],
                push_constant_ranges: &[],
            });
        // Capture backend-specific pipeline validation failures (including target-format
        // mismatches) instead of keeping an invalid pipeline that presents a black frame.
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let edge_pipeline = pipeline(
            device,
            "SMAA reference luma edge detection",
            EDGE_SHADER,
            &edge_pipeline_layout,
            wgpu::TextureFormat::Rg8Unorm,
        );
        let weight_pipeline = pipeline(
            device,
            "SMAA reference blending weights",
            WEIGHT_SHADER,
            &weight_pipeline_layout,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let blend_pipeline = pipeline(
            device,
            "SMAA reference neighborhood blending",
            BLEND_SHADER,
            &blend_pipeline_layout,
            format,
        );
        let point_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SMAA point sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SMAA linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let area_texture = lookup_texture(device, queue, AREA_B64, "SMAA reference area lookup")?;
        let search_texture =
            lookup_texture(device, queue, SEARCH_B64, "SMAA reference search lookup")?;
        let subsample_indices = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SMAA 1x subsample indices"),
                contents: bytemuck::cast_slice(&[0.0f32; 4]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            crate::mem_stats::Category::Other,
        );
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("SMAA pipeline validation failed: {error}"));
        }
        Ok(Self {
            extent,
            edge_target: tracked_target(
                device,
                wgpu::TextureFormat::Rg8Unorm,
                extent.0,
                extent.1,
                "SMAA edge target",
            ),
            weight_target: tracked_target(
                device,
                wgpu::TextureFormat::Rgba8Unorm,
                extent.0,
                extent.1,
                "SMAA weight target",
            ),
            area_texture,
            search_texture,
            edge_layout,
            weight_layout,
            blend_layout,
            edge_pipeline,
            weight_pipeline,
            blend_pipeline,
            point_sampler,
            linear_sampler,
            subsample_indices,
        })
    }

    pub fn resize(&mut self, device: &wgpu::Device, extent: (u32, u32)) {
        if self.extent == extent {
            return;
        }
        self.extent = extent;
        self.edge_target = tracked_target(
            device,
            wgpu::TextureFormat::Rg8Unorm,
            extent.0,
            extent.1,
            "SMAA edge target",
        );
        self.weight_target = tracked_target(
            device,
            wgpu::TextureFormat::Rgba8Unorm,
            extent.0,
            extent.1,
            "SMAA weight target",
        );
    }

    pub fn present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        let edge_view = self.edge_target.create_view(&Default::default());
        let weight_view = self.weight_target.create_view(&Default::default());
        let area_view = self.area_texture.create_view(&Default::default());
        let search_view = self.search_texture.create_view(&Default::default());
        let edge_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SMAA edge-detection source"),
            layout: &self.edge_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.point_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(source),
                },
            ],
        });
        let weight_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SMAA blending-weight sources"),
            layout: &self.weight_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&edge_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&area_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&search_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.subsample_indices.as_entire_binding(),
                },
            ],
        });
        let blend_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SMAA neighborhood-blend sources"),
            layout: &self.blend_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&weight_view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("SMAA 1x three-pass resolve"),
        });
        for (label, view, pipeline, group) in [
            (
                "SMAA edge detection",
                &edge_view,
                &self.edge_pipeline,
                &edge_group,
            ),
            (
                "SMAA blending weights",
                &weight_view,
                &self.weight_pipeline,
                &weight_group,
            ),
            (
                "SMAA neighborhood blending",
                target,
                &self.blend_pipeline,
                &blend_group,
            ),
        ] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_base64, AREA_B64, BLEND_SHADER, EDGE_SHADER, SEARCH_B64, WEIGHT_SHADER};
    use image::GenericImageView;

    #[test]
    fn reference_shaders_parse_and_validate() {
        for (name, shader) in [
            ("edge", EDGE_SHADER),
            ("weights", WEIGHT_SHADER),
            ("blend", BLEND_SHADER),
        ] {
            let module = naga::front::wgsl::parse_str(shader).unwrap_or_else(|error| {
                panic!("invalid SMAA {name} WGSL: {}", error.emit_to_string(shader))
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("SMAA {name} WGSL validation failed: {error:?}"));
        }
    }

    #[test]
    fn reference_lookup_assets_decode() {
        let area = image::load_from_memory(&decode_base64(AREA_B64).unwrap()).unwrap();
        let search = image::load_from_memory(&decode_base64(SEARCH_B64).unwrap()).unwrap();
        assert_eq!(area.dimensions(), (160, 560));
        assert_eq!(search.dimensions(), (64, 16));
    }
}
