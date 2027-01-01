//! Encoded-UNORM receiver for the native static 3D decal quads.
//!
//! A3DGFXRenderSlotMan uses MODULATE for colour and alpha, disables lighting,
//! culling and depth writes, and selects the authored D3D8 blend pair. Fog and
//! alpha testing default off in that manager; neither is invented here.

use crate::{gfx_decal, model_queue, model_texture_gpu};
use ahash::AHashMap as HashMap;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

impl From<&gfx_decal::Vertex> for Vertex {
    fn from(vertex: &gfx_decal::Vertex) -> Self {
        Self {
            position: vertex.position,
            uv: vertex.uv,
            color: vertex.color,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    matrix: [[f32; 4]; 4],
    clip_plane: [f32; 4],
}

/// Per-pass constant slots: main (0), reflection (1), refraction (2), spare (3).
const VIEW_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    source: u32,
    destination: u32,
    depth_test: bool,
}

struct Quad {
    key: PipelineKey,
    texture: String,
    vertices: crate::mem_stats::TrackedGpuBuffer,
    binding_index: usize,
}

pub struct Draw {
    quads: Vec<Quad>,
    source_indices: Vec<usize>,
    source_quad_count: usize,
    bindings: Vec<wgpu::BindGroup>,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    /// Per-pass frame constants: main, reflection, refraction and one spare.
    uniform: crate::mem_stats::TrackedGpuBuffer,
    uniform_stride: u32,
    /// Ring slot of the most recent `update_in_slot`, bound by `draw_quads`.
    view_slot: std::cell::Cell<usize>,
    // Bind groups retain references to these resources internally.
    _textures: HashMap<String, model_texture_gpu::TrackedTexture>,
    emissive_palettes: HashMap<String, model_texture_gpu::EmissivePalette>,
    _sampler: wgpu::Sampler,
    indices: crate::mem_stats::TrackedGpuBuffer,
}

fn blend_factor(code: u32) -> Result<wgpu::BlendFactor, String> {
    Ok(match model_queue::blend_factor(code)? {
        model_queue::Factor::Zero => wgpu::BlendFactor::Zero,
        model_queue::Factor::One => wgpu::BlendFactor::One,
        model_queue::Factor::SrcColor => wgpu::BlendFactor::Src,
        model_queue::Factor::InvSrcColor => wgpu::BlendFactor::OneMinusSrc,
        model_queue::Factor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        model_queue::Factor::InvSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        model_queue::Factor::DestAlpha => wgpu::BlendFactor::DstAlpha,
        model_queue::Factor::InvDestAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        model_queue::Factor::DestColor => wgpu::BlendFactor::Dst,
        model_queue::Factor::InvDestColor => wgpu::BlendFactor::OneMinusDst,
    })
}

impl Draw {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        quads: &[gfx_decal::Quad],
        read: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        Self::new_internal(device, queue, format, depth, quads, read, false).map(|(draw, _)| draw)
    }

    /// Build the available static decal subset without allowing an absent or
    /// unsupported decorative texture to cancel the owning character draw.
    /// Source indices are retained so later pose updates still address the
    /// surviving quads in the original CPU list.
    pub fn new_tolerant(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        quads: &[gfx_decal::Quad],
        read: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(Self, Vec<String>), String> {
        Self::new_internal(device, queue, format, depth, quads, read, true)
    }

    fn new_internal(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        quads: &[gfx_decal::Quad],
        mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
        tolerate_missing_assets: bool,
    ) -> Result<(Self, Vec<String>), String> {
        if !matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err("GFX decals require an encoded UNORM target".into());
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("native static GFX decal sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniform_stride = crate::model_receiver_gpu::aligned_uniform_stride(
            std::mem::size_of::<Params>() as u64,
            u64::from(device.limits().min_uniform_buffer_offset_alignment),
        );
        let uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("static GFX decal frame constants"),
                size: uniform_stride * VIEW_SLOTS as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let indices = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("native GFX quad indices"),
                contents: bytemuck::cast_slice(&[0u16, 1, 2, 2, 1, 3]),
                usage: wgpu::BufferUsages::INDEX,
            }),
            crate::mem_stats::Category::Other,
        );
        let binding_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("static GFX decal binding layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("static GFX decal pipeline layout"),
            bind_group_layouts: &[Some(&binding_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native static GFX decal shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let mut pipelines = HashMap::new();
        let mut textures = HashMap::new();
        let mut emissive_palettes = HashMap::new();
        let mut binding_indices: HashMap<String, usize> = HashMap::new();
        let mut bindings = Vec::new();
        let mut gpu_quads = Vec::with_capacity(quads.len());
        let mut source_indices = Vec::with_capacity(quads.len());
        let mut warnings = Vec::new();
        for (source_index, quad) in quads.iter().enumerate() {
            let key = PipelineKey {
                source: quad.source_blend,
                destination: quad.destination_blend,
                depth_test: quad.depth_test,
            };
            if !pipelines.contains_key(&key) {
                match pipeline(device, &pipeline_layout, &shader, format, depth, key) {
                    Ok(pipeline) => {
                        pipelines.insert(key, pipeline);
                    }
                    Err(error) if tolerate_missing_assets => {
                        warnings.push(format!(
                            "static GFX quad {source_index} skipped (unsupported render state): {error}"
                        ));
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            }
            let binding_index = if let Some(&idx) = binding_indices.get(&quad.texture) {
                idx
            } else {
                let bytes = match read(&quad.texture) {
                    Ok(bytes) => bytes,
                    Err(error) if tolerate_missing_assets => {
                        warnings.push(format!(
                            "static GFX quad {source_index} texture {} unavailable: {error}",
                            quad.texture
                        ));
                        continue;
                    }
                    Err(error) => return Err(format!("{}: {error}", quad.texture)),
                };
                let texture = match model_texture_gpu::upload(
                    device,
                    queue,
                    &bytes,
                    model_texture_gpu::UploadMode::Auto,
                ) {
                    Ok(texture) => texture,
                    Err(error) if tolerate_missing_assets => {
                        warnings.push(format!(
                            "static GFX quad {source_index} texture {} cannot be uploaded: {error}",
                            quad.texture
                        ));
                        continue;
                    }
                    Err(error) => return Err(format!("{}: {error}", quad.texture)),
                };
                let view = texture.create_view(&Default::default());
                let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("static GFX decal texture/frame binding"),
                    layout: &binding_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &uniform,
                                offset: 0,
                                size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
                let idx = bindings.len();
                bindings.push(binding);
                emissive_palettes.insert(quad.texture.clone(), model_texture_gpu::sample_emissive_palette(&bytes));
                textures.insert(quad.texture.clone(), texture);
                binding_indices.insert(quad.texture.clone(), idx);
                idx
            };
            let vertices: [Vertex; 4] = std::array::from_fn(|i| Vertex::from(&quad.vertices[i]));
            let vertices = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("native static GFX decal quad"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                crate::mem_stats::Category::Other,
            );
            gpu_quads.push(Quad {
                key,
                texture: quad.texture.clone(),
                vertices,
                binding_index,
            });
            source_indices.push(source_index);
        }
        Ok((
            Self {
                quads: gpu_quads,
                source_indices,
                source_quad_count: quads.len(),
                bindings,
                pipelines,
                uniform,
                uniform_stride: uniform_stride as u32,
                view_slot: std::cell::Cell::new(0),
                _textures: textures,
                emissive_palettes,
                _sampler: sampler,
                indices,
            },
            warnings,
        ))
    }

    pub fn texture_emissive_palette(&self, texture: &str) -> Option<model_texture_gpu::EmissivePalette> {
        self.emissive_palettes.get(texture).copied()
    }

    pub fn update(
        &self,
        queue: &wgpu::Queue,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        quads: &[gfx_decal::Quad],
    ) -> Result<(), String> {
        self.update_in_slot(queue, 0, matrix, clip_plane, quads)
    }

    /// Update the constants for one view pass into its own ring slot. All
    /// passes of a deferred frame are recorded before a single submit, so
    /// `queue.write_buffer` into one shared slot would let the last pass
    /// overwrite the matrix/clip of the earlier encoded passes.
    pub fn update_in_slot(
        &self,
        queue: &wgpu::Queue,
        slot: usize,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        quads: &[gfx_decal::Quad],
    ) -> Result<(), String> {
        if matrix
            .iter()
            .flatten()
            .chain(clip_plane.iter())
            .any(|v| !v.is_finite())
        {
            return Err("non-finite GFX decal frame constants".into());
        }
        if quads.len() != self.source_quad_count {
            return Err("GFX decal topology changed without rebuilding GPU resources".into());
        }
        let slot = slot % VIEW_SLOTS;
        self.view_slot.set(slot);
        if self.quads.is_empty() {
            return Ok(());
        }
        queue.write_buffer(
            &self.uniform,
            slot as u64 * u64::from(self.uniform_stride),
            bytemuck::bytes_of(&Params { matrix, clip_plane }),
        );
        // The posed quad vertices are identical for every pass of the frame and
        // were uploaded by the main pass (slot 0); secondary passes only need
        // their own frame constants.
        if slot != 0 {
            return Ok(());
        }
        for (gpu, &source_index) in self.quads.iter().zip(&self.source_indices) {
            let quad = quads
                .get(source_index)
                .ok_or("GFX decal source quad index is no longer valid")?;
            let key = PipelineKey {
                source: quad.source_blend,
                destination: quad.destination_blend,
                depth_test: quad.depth_test,
            };
            if key != gpu.key || quad.texture != gpu.texture {
                return Err(
                    "GFX decal texture/state changed without rebuilding GPU resources".into(),
                );
            }
            let vertices: [Vertex; 4] = std::array::from_fn(|i| Vertex::from(&quad.vertices[i]));
            if bytemuck::cast_slice::<Vertex, f32>(&vertices)
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err("non-finite GFX decal vertex".into());
            }
            queue.write_buffer(&gpu.vertices, 0, bytemuck::cast_slice(&vertices));
        }
        Ok(())
    }

    pub fn draw_quads<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.quads.is_empty() {
            return;
        }
        let slot_offset = self.view_slot.get() as u32 * self.uniform_stride;
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        let mut last_key = None;
        let mut last_binding = None;
        for quad in &self.quads {
            if last_key != Some(quad.key) {
                pass.set_pipeline(&self.pipelines[&quad.key]);
                last_key = Some(quad.key);
            }
            if last_binding != Some(quad.binding_index) {
                pass.set_bind_group(
                    0,
                    Some(&self.bindings[quad.binding_index]),
                    std::slice::from_ref(&slot_offset),
                );
                last_binding = Some(quad.binding_index);
            }
            pass.set_vertex_buffer(0, quad.vertices.slice(..));
            pass.draw_indexed(0..6, 0, 0..1);
        }
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
    key: PipelineKey,
) -> Result<wgpu::RenderPipeline, String> {
    let component = wgpu::BlendComponent {
        src_factor: blend_factor(key.source)?,
        dst_factor: blend_factor(key.destination)?,
        operation: wgpu::BlendOperation::Add,
    };
    let attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x2,2=>Float32x4];
    let buffers = [Some(wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attributes,
    })];
    Ok(
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native static GFX decal receiver"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs"),
                buffers: &buffers,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: component,
                        alpha: component,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth.map(|(format, compare)| wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(false),
                depth_compare: Some(if key.depth_test {
                    compare
                } else {
                    wgpu::CompareFunction::Always
                }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        }),
    )
}

const WGSL: &str = r#"
struct Params { matrix:mat4x4<f32>, clip_plane:vec4<f32> };
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var image:texture_2d<f32>;
@group(0) @binding(2) var image_sampler:sampler;
struct Input {
 @location(0) position:vec3<f32>,
 @location(1) uv:vec2<f32>,
 @location(2) color:vec4<f32>,
};
struct Output {
 @builtin(position) position:vec4<f32>,
 @location(0) uv:vec2<f32>,
 @location(1) color:vec4<f32>,
 @location(2) world:vec3<f32>,
};
@vertex fn vs(v:Input)->Output {
 var o:Output;
 o.position=p.matrix*vec4<f32>(v.position,1.);
 o.world=v.position;
 o.uv=v.uv;
 o.color=v.color;
 return o;
}
@fragment fn fs(v:Output)->@location(0) vec4<f32> {
 if dot(vec4<f32>(v.world,1.),p.clip_plane)<0. {discard;}
 return textureSample(image,image_sampler,v.uv)*v.color;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_static_decals_modulate_and_blend_on_encoded_unorm() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("static decal raster test skipped: no WGPU adapter");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .unwrap();
        let vertex = |position, uv| gfx_decal::Vertex {
            position,
            uv,
            color: [0.5, 1., 0.25, 0.5],
        };
        let quad = gfx_decal::Quad {
            texture: "test.dds".into(),
            source_blend: 5,
            destination_blend: 2,
            depth_test: false,
            vertices: [
                vertex([-1., 1., 0.], [0., 0.]),
                vertex([1., 1., 0.], [1., 0.]),
                vertex([-1., -1., 0.], [0., 1.]),
                vertex([1., -1., 0.], [1., 1.]),
            ],
        };
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([128, 64, 32, 128]),
        ));
        let mut png = Vec::new();
        image
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let draw = Draw::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
            std::slice::from_ref(&quad),
            |_| Ok(png.clone()),
        )
        .unwrap();
        draw.update(
            &queue,
            glam::Mat4::IDENTITY.to_cols_array_2d(),
            [0.; 4],
            std::slice::from_ref(&quad),
        )
        .unwrap();
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("static decal raster target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("static decal raster pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.2,
                            g: 0.4,
                            b: 0.6,
                            a: 1.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw.draw_quads(&mut pass);
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("static decal raster readback"),
            size: 256 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().expect("mapped buffer range");
        let source: [f32; 4] = [
            128. / 255. * 0.5,
            64. / 255.,
            32. / 255. * 0.25,
            128. / 255. * 0.5,
        ];
        let destination: [f32; 4] = [0.2, 0.4, 0.6, 1.];
        let alpha = source[3];
        for (actual, (source, destination)) in
            bytes[..4].iter().zip(source.into_iter().zip(destination))
        {
            let expected = ((source * alpha + destination) * 255.).clamp(0., 255.);
            assert!(
                ((*actual as f32) - expected).abs() <= 2.,
                "encoded static decal MODULATE/blend mismatch: {:?}, expected {expected}",
                &bytes[..4]
            );
        }
    }
}
