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
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
        wgpu::TexelCopyBufferLayout {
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

fn create_weight_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    edge_view: &wgpu::TextureView,
    area_view: &wgpu::TextureView,
    search_view: &wgpu::TextureView,
    subsample_indices: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SMAA blending-weight sources"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(edge_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(area_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(search_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: subsample_indices.as_entire_binding(),
            },
        ],
    })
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
            entry_point: Some("vertexMain"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fragmentMain"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// SMAA 1x: luma edge detection, reference area/search lookups and
/// neighborhood blending. The lookup textures are uploaded once per instance.
pub struct SmaaGpu {
    extent: (u32, u32),
    // Drop bind groups and views before their tracked texture handles so GPU
    // memory accounting follows the actual lifetime of the referenced resources.
    weight_group: wgpu::BindGroup,
    edge_view: wgpu::TextureView,
    weight_view: wgpu::TextureView,
    area_view: wgpu::TextureView,
    search_view: wgpu::TextureView,
    edge_target: crate::mem_stats::TrackedGpuTexture,
    weight_target: crate::mem_stats::TrackedGpuTexture,
    _area_texture: crate::mem_stats::TrackedGpuTexture,
    _search_texture: crate::mem_stats::TrackedGpuTexture,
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
            bind_group_layouts: &[Some(&edge_layout)],
            immediate_size: 0,
        });
        let weight_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SMAA blending-weight pipeline layout"),
                bind_group_layouts: &[Some(&weight_layout)],
                immediate_size: 0,
            });
        let blend_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SMAA neighborhood-blend pipeline layout"),
                bind_group_layouts: &[Some(&blend_layout)],
                immediate_size: 0,
            });
        // Capture backend-specific pipeline validation failures (including target-format
        // mismatches) instead of keeping an invalid pipeline that presents a black frame.
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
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
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SMAA linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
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
        let edge_target = tracked_target(
            device,
            wgpu::TextureFormat::Rg8Unorm,
            extent.0,
            extent.1,
            "SMAA edge target",
        );
        let weight_target = tracked_target(
            device,
            wgpu::TextureFormat::Rgba8Unorm,
            extent.0,
            extent.1,
            "SMAA weight target",
        );
        let edge_view = edge_target.create_view(&Default::default());
        let weight_view = weight_target.create_view(&Default::default());
        let area_view = area_texture.create_view(&Default::default());
        let search_view = search_texture.create_view(&Default::default());
        let weight_group = create_weight_group(
            device,
            &weight_layout,
            &linear_sampler,
            &edge_view,
            &area_view,
            &search_view,
            &subsample_indices,
        );
        if let Some(error) = pollster::block_on(validation_scope.pop()) {
            return Err(format!("SMAA pipeline validation failed: {error}"));
        }
        Ok(Self {
            extent,
            edge_target,
            weight_target,
            edge_view,
            weight_view,
            _area_texture: area_texture,
            _search_texture: search_texture,
            area_view,
            search_view,
            weight_group,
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
        let edge_target = tracked_target(
            device,
            wgpu::TextureFormat::Rg8Unorm,
            extent.0,
            extent.1,
            "SMAA edge target",
        );
        let weight_target = tracked_target(
            device,
            wgpu::TextureFormat::Rgba8Unorm,
            extent.0,
            extent.1,
            "SMAA weight target",
        );
        let edge_view = edge_target.create_view(&Default::default());
        let weight_view = weight_target.create_view(&Default::default());
        let weight_group = create_weight_group(
            device,
            &self.weight_layout,
            &self.linear_sampler,
            &edge_view,
            &self.area_view,
            &self.search_view,
            &self.subsample_indices,
        );
        let old_weight_group = std::mem::replace(&mut self.weight_group, weight_group);
        drop(old_weight_group);
        let old_edge_view = std::mem::replace(&mut self.edge_view, edge_view);
        let old_weight_view = std::mem::replace(&mut self.weight_view, weight_view);
        drop((old_edge_view, old_weight_view));
        self.extent = extent;
        self.edge_target = edge_target;
        self.weight_target = weight_target;
    }

    pub fn present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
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
                    resource: wgpu::BindingResource::TextureView(&self.weight_view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("SMAA 1x three-pass resolve"),
        });
        for (label, view, pipeline, group) in [
            (
                "SMAA edge detection",
                &self.edge_view,
                &self.edge_pipeline,
                &edge_group,
            ),
            (
                "SMAA blending weights",
                &self.weight_view,
                &self.weight_pipeline,
                &self.weight_group,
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
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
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
    fn edge_search_is_bounded_and_handles_texture_boundaries() {
        // The reference search stops within a fixed pixel radius in all four
        // directions. Clamp-to-edge samplers make the quarter-texel probes at
        // the image border deterministic rather than reading undefined texels.
        assert!(WEIGHT_SHADER.contains("const SMAA_MAX_SEARCH_STEPS: i32 = 16;"));
        assert!(WEIGHT_SHADER.contains("const SMAA_MAX_SEARCH_STEPS_DIAG: i32 = 8;"));
        assert!(WEIGHT_SHADER.contains("f32(SMAA_MAX_SEARCH_STEPS)"));
        for direction in [
            "while (texCoord.x > end",
            "while (texCoord.x < end",
            "while (texCoord.y > end",
            "while (texCoord.y < end",
        ] {
            assert!(
                WEIGHT_SHADER.contains(direction),
                "missing bounded search: {direction}"
            );
        }
        assert!(EDGE_SHADER.contains("textureSampleLevel"));
        assert!(WEIGHT_SHADER.contains("textureSampleLevel"));
    }

    #[test]
    fn reference_lookup_assets_decode() {
        let area = image::load_from_memory(&decode_base64(AREA_B64).unwrap()).unwrap();
        let search = image::load_from_memory(&decode_base64(SEARCH_B64).unwrap()).unwrap();
        assert_eq!(area.dimensions(), (160, 560));
        assert_eq!(search.dimensions(), (64, 16));
    }

    fn software_vulkan_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            apply_limit_buckets: false,
        }))
        .expect("software Vulkan adapter (lavapipe)");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("AA software-Vulkan regression device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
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
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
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
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        receiver
            .recv()
            .expect("readback callback")
            .expect("readback map");
        let bytes = slice
            .get_mapped_range()
            .expect("mapped buffer range")
            .expect("mapped buffer range")
            .expect("mapped buffer range")
            .expect("mapped buffer range")
            .to_vec();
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
    fn software_vulkan_smaa_keeps_scene_and_blends_a_diagonal() {
        let (device, queue) = software_vulkan_device();
        let (width, height) = (64u32, 64u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SMAA synthetic diagonal source"),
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
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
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
            label: Some("SMAA synthetic diagonal target"),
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
        let mut smaa = super::SmaaGpu::new(&device, &queue, format, (width, height))
            .expect("SMAA pipelines initialize on software Vulkan");
        smaa.present(
            &device,
            &queue,
            &source.create_view(&Default::default()),
            &target.create_view(&Default::default()),
        );
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let diagonal = read_rgba8(&device, &queue, &target, width, height);
        assert_nonblack_edge_result(&diagonal);

        // A high-contrast line touching the top and left image borders exercises
        // the clamped search taps at the exact edge, not only interior diagonals.
        let mut border = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let value = if x == 0 || y == 0 { 255 } else { 0 };
                border.extend_from_slice(&[value, value, value, 255]);
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &border,
            wgpu::TexelCopyBufferLayout {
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
        smaa.present(
            &device,
            &queue,
            &source.create_view(&Default::default()),
            &target.create_view(&Default::default()),
        );
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let border_result = read_rgba8(&device, &queue, &target, width, height);
        assert!(
            border_result
                .chunks_exact(4)
                .any(|pixel| (24..=231).contains(&pixel[0])),
            "SMAA did not blend the border-touching edge"
        );
        let top_left = &border_result[..4];
        let bottom_right = &border_result[((height - 1) * width * 4 + (width - 1) * 4) as usize..];
        assert!(
            top_left[0] > 100,
            "SMAA lost the bright border corner: {}",
            top_left[0]
        );
        assert!(
            bottom_right[0] < 24,
            "SMAA leaked the bright border across the image"
        );

        // A uniform frame must remain uniform, including its four borders:
        // clamp-to-edge sampling must not manufacture a false edge or tint.
        let solid_pixel = [64u8, 128, 192, 255];
        let solid = solid_pixel.repeat((width * height) as usize);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &solid,
            wgpu::TexelCopyBufferLayout {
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
        smaa.present(
            &device,
            &queue,
            &source.create_view(&Default::default()),
            &target.create_view(&Default::default()),
        );
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let solid_result = read_rgba8(&device, &queue, &target, width, height);
        for pixel in solid_result.chunks_exact(4) {
            for channel in 0..4 {
                assert!(
                    pixel[channel].abs_diff(solid_pixel[channel]) <= 1,
                    "SMAA changed a flat frame at a border/interior pixel: {pixel:?}"
                );
            }
        }

        // Resizing must rebuild the cached edge/weight views and their bind
        // group before the next frame uses the new intermediate targets.
        let (resized_width, resized_height) = (128u32, 64u32);
        smaa.resize(&device, (resized_width, resized_height));
        let resized_source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SMAA resized diagonal source"),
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
            wgpu::TexelCopyTextureInfo {
                texture: &resized_source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &resized_pixels,
            wgpu::TexelCopyBufferLayout {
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
            label: Some("SMAA resized diagonal target"),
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
        smaa.present(
            &device,
            &queue,
            &resized_source.create_view(&Default::default()),
            &resized_target.create_view(&Default::default()),
        );
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        assert_nonblack_edge_result(&read_rgba8(
            &device,
            &queue,
            &resized_target,
            resized_width,
            resized_height,
        ));
    }
}
