//! Raster receiver for ordinary pre-posed model meshes. Not used for baked BMD,
//! terrain or the approved tree fallback. Callers must supply verified material,
//! fog, clipping and sampler inputs; this does not schedule ECM actions/effects.
//! Uses an encoded UNORM attachment so SRCALPHA blending happens in the client's
//! encoded space. An sRGB scene must expose a compatible non-sRGB attachment view.
use std::cell::Cell;
use wgpu::util::DeviceExt;
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub fog: f32,
}
/// Per-instance transform pair. Model-space positions are transformed into
/// world space before lighting, clipping, fog absorption and projection.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub normal: [[f32; 4]; 4],
}
impl InstanceData {
    pub const CAPACITY: usize = 16;
    pub fn from_model(model: glam::Mat4) -> Result<Self, String> {
        let determinant = model.determinant();
        if !model.is_finite() || !determinant.is_finite() || determinant.abs() < 1.0e-8 {
            return Err("non-invertible model instance transform".into());
        }
        let normal = model.inverse().transpose();
        if !normal.is_finite() {
            return Err("non-finite model instance normal transform".into());
        }
        Ok(Self {
            model: model.to_cols_array_2d(),
            normal: normal.to_cols_array_2d(),
        })
    }
    pub fn identity() -> Self {
        Self::from_model(glam::Mat4::IDENTITY).expect("identity transform is finite")
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub matrix: [[f32; 4]; 4],
    pub ambient: [f32; 4],
    pub diffuse: [f32; 4],
    pub point_ambient: [f32; 4],
    pub point_diffuse: [f32; 4],
    pub direction: [f32; 4],
    pub point_position: [f32; 4],
    pub attenuation: [f32; 4],
    pub eye_direction: [f32; 4],
    pub specular: [f32; 4],
    /// power, point enabled, specular variant enabled, reserved.
    pub lighting: [f32; 4],
    pub fog_color: [f32; 4],
    /// Table fog: start, end, enabled, reserved. Disabled uses supplied vertex fog.
    pub fog_range: [f32; 4],
    /// World clip plane; zero disables clipping.
    pub clip_plane: [f32; 4],
    /// Two sided, reverse front face, D3DCMPFUNC (0 disables), alpha reference.
    pub raster: [f32; 4],
    /// x: base-texture alpha weight (0 for native armor/fashion, 1 otherwise).
    /// y: dedicated native shader (0 ordinary, 1 brow, 2 body, 3 eye, 4 eyeball).
    pub alpha: [f32; 4],
    /// Native part `c0` (`colorBrow`/`colorBody`/`colorEye`/`colorEyeBall`),
    /// and brow/eye `c1` (`colorFace`). Unused otherwise.
    pub face_color: [f32; 4],
    pub face_skin: [f32; 4],
    /// `x`: LOD bias for the object atlas (see `crate::render_scale::mip_bias`).
    pub lod: [f32; 4],
    /// World-space eye position used by the water absorption ray.
    pub eye_position: [f32; 4],
    /// Water plane Y, absorption density, enabled for clipped refraction, reserved.
    pub water_fog: [f32; 4],
}
/// Per-view reusable upload context. Staging copies are appended to the
/// caller's command encoder, preserving update-before-draw order without a
/// separate queue submission for every main/reflection/refraction model pass.
pub struct UploadContext<'a> {
    device: &'a wgpu::Device,
    encoder: &'a mut wgpu::CommandEncoder,
    belt: &'a mut wgpu::util::StagingBelt,
}
impl<'a> UploadContext<'a> {
    pub fn new(
        device: &'a wgpu::Device,
        encoder: &'a mut wgpu::CommandEncoder,
        belt: &'a mut wgpu::util::StagingBelt,
    ) -> Self {
        Self {
            device,
            encoder,
            belt,
        }
    }
    pub fn write(&mut self, target: &wgpu::Buffer, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() || bytes.len() % wgpu::COPY_BUFFER_ALIGNMENT as usize != 0 {
            return Err("GPU staging upload size must be nonzero and four-byte aligned".into());
        }
        let size =
            std::num::NonZeroU64::new(bytes.len() as u64).ok_or("empty GPU staging upload")?;
        let mut mapped = self
            .belt
            .write_buffer(self.encoder, target, 0, size, self.device);
        mapped.copy_from_slice(bytes);
        Ok(())
    }
}
pub struct Mesh {
    vertex: crate::mem_stats::TrackedGpuBuffer,
    index: crate::mem_stats::TrackedGpuBuffer,
    count: u32,
    vertices: usize,
}
impl Mesh {
    pub fn new(
        device: &wgpu::Device,
        vertices: &[Vertex],
        indices: &[u16],
    ) -> Result<Self, String> {
        if vertices.is_empty()
            || indices.is_empty()
            || indices.len() % 3 != 0
            || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            return Err("invalid model receiver triangle data".into());
        }
        validate_vertices(vertices)?;
        Ok(Self {
            vertex: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("posed model receiver vertices"),
                    contents: bytemuck::cast_slice(vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                crate::mem_stats::Category::Other,
            ),
            index: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("model receiver triangles"),
                    contents: bytemuck::cast_slice(indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                crate::mem_stats::Category::Other,
            ),
            count: indices.len() as u32,
            vertices: vertices.len(),
        })
    }
    pub fn update(&self, queue: &wgpu::Queue, vertices: &[Vertex]) -> Result<(), String> {
        if vertices.len() != self.vertices {
            return Err("model receiver update changes vertex count".into());
        }
        validate_vertices(vertices)?;
        queue.write_buffer(&self.vertex, 0, bytemuck::cast_slice(vertices));
        Ok(())
    }
    pub fn update_staged(
        &self,
        upload: &mut UploadContext<'_>,
        vertices: &[Vertex],
    ) -> Result<(), String> {
        if vertices.len() != self.vertices {
            return Err("model receiver update changes vertex count".into());
        }
        validate_vertices(vertices)?;
        upload.write(&self.vertex, bytemuck::cast_slice(vertices))
    }
}
fn validate_vertices(vertices: &[Vertex]) -> Result<(), String> {
    if bytemuck::cast_slice::<Vertex, f32>(vertices)
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite model receiver vertex".into());
    }
    Ok(())
}
pub struct Binding {
    uniform: crate::mem_stats::TrackedGpuBuffer,
    instances: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    bind: wgpu::BindGroup,
    last_params: Cell<Option<Params>>,
}
impl Binding {
    pub fn update(&self, queue: &wgpu::Queue, params: &Params) -> Result<(), String> {
        if self
            .last_params
            .get()
            .is_some_and(|previous| bytemuck::bytes_of(&previous) == bytemuck::bytes_of(params))
        {
            return Ok(());
        }
        validate_params(params)?;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
        self.last_params.set(Some(*params));
        Ok(())
    }
    pub fn update_instances_staged(
        &self,
        upload: &mut UploadContext<'_>,
        instances: &[InstanceData],
    ) -> Result<(), String> {
        if instances.is_empty() || instances.len() > InstanceData::CAPACITY {
            return Err("model instance batch exceeds the retained GPU buffer capacity".into());
        }
        if instances
            .iter()
            .flat_map(|i| i.model.iter().chain(i.normal.iter()))
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("non-finite model instance transform".into());
        }
        upload.write(&self.instances, bytemuck::cast_slice(instances))
    }
    pub fn update_staged(
        &self,
        upload: &mut UploadContext<'_>,
        params: &Params,
    ) -> Result<(), String> {
        if self
            .last_params
            .get()
            .is_some_and(|previous| bytemuck::bytes_of(&previous) == bytemuck::bytes_of(params))
        {
            return Ok(());
        }
        validate_params(params)?;
        upload.write(&self.uniform, bytemuck::bytes_of(params))?;
        self.last_params.set(Some(*params));
        Ok(())
    }
}
fn validate_params(params: &Params) -> Result<(), String> {
    if bytemuck::cast_slice::<Params, f32>(std::slice::from_ref(params))
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite model receiver constants".into());
    }
    Ok(())
}
pub struct Receiver {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
}
impl Receiver {
    /// Ordinary MODULATE + SRCALPHA/INVSRCALPHA only. Other texture/shader/
    /// blend overrides must have their own verified pipeline, not be coerced here.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            true,
            wgpu::BlendFactor::SrcAlpha,
            wgpu::BlendFactor::OneMinusSrcAlpha,
        )
    }
    /// Non-alpha skin queue: the retail caller disables blending, even when
    /// an ordinary DDS contains graded alpha. Alpha testing remains independent.
    pub fn new_opaque(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            false,
            wgpu::BlendFactor::SrcAlpha,
            wgpu::BlendFactor::OneMinusSrcAlpha,
        )
    }
    /// Retail alpha list: the model's authored D3D8 blend factors (0x7a76a0
    /// applies them) instead of the fixed MODULATE defaults. Factors with no
    /// `wgpu` equivalent are rejected by the caller before reaching here.
    pub fn new_blended(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        source: wgpu::BlendFactor,
        destination: wgpu::BlendFactor,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            true,
            source,
            destination,
        )
    }
    fn with_blending(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        enabled: bool,
        src_factor: wgpu::BlendFactor,
        dst_factor: wgpu::BlendFactor,
    ) -> Result<Self, String> {
        if !matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err(
                "model receiver requires encoded UNORM attachment, not sRGB/linear blending".into(),
            );
        }
        let source = format!("{}\n{}", crate::model_light::WGSL, WGSL);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ordinary model receiving shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let blend = wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        let attributes =
            wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32];
        let buffers = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        }];
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: enabled.then_some(wgpu::BlendState {
                color: blend,
                alpha: blend,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let depth_stencil = depth.map(|(format, depth_compare)| wgpu::DepthStencilState {
            format,
            depth_write_enabled: depth_write,
            depth_compare,
            stencil: Default::default(),
            bias: Default::default(),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("encoded ordinary model receiver"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: Default::default(),
            multiview: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Ok(Self {
            pipeline,
            layout,
            format,
            depth_format: depth.map(|(format, _)| format),
        })
    }
    pub fn binding(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        highlight: &wgpu::TextureView,
        gloss: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        params: &Params,
        instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    ) -> Result<Binding, String> {
        validate_params(params)?;
        let uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model receiving material/light constants"),
                contents: bytemuck::bytes_of(params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(highlight),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(gloss),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: instances.as_entire_binding(),
                },
            ],
        });
        Ok(Binding {
            uniform,
            instances: instances.clone(),
            bind,
            last_params: Cell::new(Some(*params)),
        })
    }
    pub fn set_pipeline<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
    }
    pub fn draw_bound<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
    ) {
        self.draw_bound_instanced(pass, mesh, binding, 1);
    }
    pub fn draw_bound_instanced<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
        instances: u32,
    ) {
        pass.set_bind_group(0, &binding.bind, &[]);
        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..mesh.count, 0, 0..instances);
    }
    /// Record an immutable opaque command stream once for this retained draw.
    ///
    /// The bundle captures only stable pipeline/bind-group/geometry references.
    /// Per-frame vertex and uniform contents remain in their existing GPU buffers,
    /// so queue writes update animation and per-view constants without rebuilding
    /// the command stream. Callers keep alpha meshes out of this bundle because
    /// their insertion order is global across model placements.
    pub fn opaque_bundle(
        &self,
        device: &wgpu::Device,
        meshes: &[(&Mesh, &Binding)],
    ) -> wgpu::RenderBundle {
        let color_formats = [Some(self.format)];
        let depth_stencil = self
            .depth_format
            .map(|format| wgpu::RenderBundleDepthStencil {
                format,
                depth_read_only: false,
                stencil_read_only: false,
            });
        let mut encoder =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: Some("retained opaque model commands"),
                color_formats: &color_formats,
                depth_stencil,
                sample_count: 1,
                multiview: None,
            });
        encoder.set_pipeline(&self.pipeline);
        for (mesh, binding) in meshes {
            encoder.set_bind_group(0, &binding.bind, &[]);
            encoder.set_vertex_buffer(0, mesh.vertex.slice(..));
            encoder.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
            encoder.draw_indexed(0..mesh.count, 0, 0..1);
        }
        encoder.finish(&wgpu::RenderBundleDescriptor {
            label: Some("retained opaque model commands"),
        })
    }
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
    ) {
        self.set_pipeline(pass);
        self.draw_bound(pass, mesh, binding);
    }
}
pub const WGSL: &str = r#"
struct Params {
 matrix:mat4x4<f32>,ambient:vec4<f32>,diffuse:vec4<f32>,point_ambient:vec4<f32>,point_diffuse:vec4<f32>,
 direction:vec4<f32>,point_position:vec4<f32>,attenuation:vec4<f32>,eye_direction:vec4<f32>,specular:vec4<f32>,lighting:vec4<f32>,
 fog_color:vec4<f32>,fog_range:vec4<f32>,clip_plane:vec4<f32>,raster:vec4<f32>,alpha:vec4<f32>,
 face_color:vec4<f32>,face_skin:vec4<f32>,lod:vec4<f32>,eye_position:vec4<f32>,water_fog:vec4<f32>
};
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var image:texture_2d<f32>;
@group(0) @binding(2) var image_sampler:sampler;
@group(0) @binding(3) var highlight_image:texture_2d<f32>;
@group(0) @binding(4) var gloss_image:texture_2d<f32>;
struct InstanceData { model:mat4x4<f32>, normal:mat4x4<f32> };
@group(0) @binding(5) var<storage,read> instances:array<InstanceData>;
struct Input {@location(0) position:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) uv:vec2<f32>,@location(3) fog:f32,@builtin(instance_index) instance:u32};
struct Output {@builtin(position) position:vec4<f32>,@location(0) uv:vec2<f32>,@location(1) diffuse:vec4<f32>,@location(2) specular:vec3<f32>,@location(3) fog:f32,@location(4) world:vec3<f32>};
@vertex fn vs(v:Input)->Output {
 let instance=instances[v.instance];
 let world=(instance.model*vec4<f32>(v.position,1.)).xyz;
 let normal=normalize((instance.normal*vec4<f32>(v.normal,0.)).xyz);
 var o:Output;o.position=p.matrix*vec4<f32>(world,1.);o.world=world;o.uv=v.uv;o.fog=clamp(v.fog,0.,1.);o.specular=vec3<f32>(0.);
 if p.lighting.z>0.5 {
  o.diffuse=model_specular_variant_diffuse(world,normal,p.direction.xyz,p.point_position.xyz,p.attenuation.xyz,p.ambient,p.diffuse,p.point_diffuse,p.point_ambient,p.lighting.y);
  o.specular=model_directional_specular(normal,p.direction.xyz,p.eye_direction.xyz,p.lighting.x,p.specular.rgb);
 } else {
  o.diffuse=model_vertex_light_rgba(world,normal,p.direction.xyz,p.point_position.xyz,p.attenuation.xyz,p.ambient,p.diffuse,p.point_diffuse,p.point_ambient,p.lighting.y);
 }
 return o;
}
@fragment fn fs(v:Output,@builtin(front_facing) front:bool)->@location(0) vec4<f32> {
 if p.raster.x<0.5 && front==(p.raster.y>0.5) {discard;}
 if dot(vec4<f32>(v.world,1.),p.clip_plane)<0. {discard;}
 let t=textureSampleBias(image,image_sampler,v.uv,p.lod.x);
 let h=textureSampleBias(highlight_image,image_sampler,v.uv,p.lod.x);
 let g=textureSampleBias(gloss_image,image_sampler,v.uv,p.lod.x);
 var rgb=t.rgb;
 // Native armor/fashion write v0.a. Other ordinary model shaders use base
 // alpha as opacity too; dedicated shaders below override that calculation.
 var opacity=v.diffuse.a*mix(1.,t.a,p.alpha.x);
 if p.alpha.y>5.5 {
  // Shaders/ps/facerender/mouthrender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then lrp(t2.a, t2, r0).
  // The lip gloss replaces post-lighting colour; there is no +v1 term.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>4.5 {
  // Shaders/ps/facerender/facerender.txt and noserender.txt:
  // t0*c0 (or c1 for nose), then ordinary untinted v0/v1 and t0.a*v0.a.
  rgb=t.rgb*p.face_color.rgb;
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>3.5 {
  // Shaders/ps/facerender/eyeballrender.txt (ps.1.1):
  // lrp(t1.a, t1, t0*c0) * v0, then lrp(t2.a, t2, r0)
  // after vertex lighting. EyeBall has no +v1 specular term.
  rgb=mix(t.rgb*p.face_color.rgb,h.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>2.5 {
  // Shaders/ps/facerender/eyerender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then +v1 and t0.a*v0.a.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>1.5 {
  // Shaders/ps/bodyrender.txt (ps.1.1):
  // lrp(t0.a, t0*c0, t0) * v0, then +v1 and v0.a.
  // In particular, t0.a is a colour mask, never an opacity multiplier.
  rgb=mix(t.rgb,t.rgb*p.face_color.rgb,t.a);
  opacity=v.diffuse.a;
 } else if p.alpha.y>0.5 {
  // Shaders/ps/facerender/browrender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then +v1 and t0.a*v0.a.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 }
 let alpha=clamp(opacity,0.,1.);
 let reference=p.raster.w;
 var alpha_pass=true;
 switch u32(p.raster.z) {
  case 1u: {alpha_pass=false;}
  case 2u: {alpha_pass=alpha<reference;}
  case 3u: {alpha_pass=alpha==reference;}
  case 4u: {alpha_pass=alpha<=reference;}
  case 5u: {alpha_pass=alpha>reference;}
  case 6u: {alpha_pass=alpha!=reference;}
  case 7u: {alpha_pass=alpha>=reference;}
  default: {}
 }
 if !alpha_pass {discard;}
 var encoded=clamp(rgb*v.diffuse.rgb+v.specular,vec3<f32>(0.),vec3<f32>(1.));
 if (p.alpha.y>3.5 && p.alpha.y<4.5) || p.alpha.y>5.5 {
  encoded=clamp(mix(rgb*v.diffuse.rgb,g.rgb,g.a),vec3<f32>(0.),vec3<f32>(1.));
 }
 var fog=v.fog;
 if p.fog_range.z>0.5 {
  let depth=1./max(v.position.w,0.0000001);
  let span=p.fog_range.y-p.fog_range.x;
  if abs(span)<0.001 {fog=select(1.,0.,depth>=p.fog_range.y);}
  else {fog=clamp((p.fog_range.y-depth)/span,0.,1.);}
 }
 // Clipped refraction combines plane-relative table fog with water absorption.
 if p.water_fog.z>0.5 {
  fog*=model_water_transmittance(v.world,p.eye_position.xyz,p.water_fog.x,p.water_fog.y);
 }
 return vec4<f32>(mix(p.fog_color.rgb,encoded,fog),alpha);
}
"#;

#[cfg(test)]
mod instance_data_tests {
    use super::*;

    #[test]
    fn instance_data_preserves_world_transform_and_inverse_transpose_normals() {
        let model = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(2.0, 3.0, 4.0),
            glam::Quat::from_rotation_y(0.7),
            glam::Vec3::new(17.0, -2.0, 9.0),
        );
        let instance = InstanceData::from_model(model).unwrap();
        let restored_model = glam::Mat4::from_cols_array_2d(&instance.model);
        let restored_normal = glam::Mat4::from_cols_array_2d(&instance.normal);
        let point = glam::Vec3::new(1.0, 2.0, -3.0);
        let normal = glam::Vec3::new(0.0, 1.0, 0.0);
        assert!(
            (restored_model.transform_point3(point) - model.transform_point3(point)).length()
                < 1.0e-5
        );
        let expected_normal = model.inverse().transpose().transform_vector3(normal);
        assert!((restored_normal.transform_vector3(normal) - expected_normal).length() < 1.0e-5);
    }

    #[test]
    fn relative_instance_transform_reproduces_another_world_placement() {
        let base = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(1.5, 2.0, 0.75),
            glam::Quat::from_rotation_y(0.35),
            glam::Vec3::new(12.0, 0.0, -4.0),
        );
        let target = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(1.5, 2.0, 0.75),
            glam::Quat::from_rotation_y(-0.8),
            glam::Vec3::new(-31.0, 3.0, 18.0),
        );
        let relative = InstanceData::from_model(target * base.inverse()).unwrap();
        let relative = glam::Mat4::from_cols_array_2d(&relative.model);
        let local = glam::Vec3::new(2.0, -1.0, 5.0);
        let base_world = base.transform_point3(local);
        let instanced_world = relative.transform_point3(base_world);
        assert!((instanced_world - target.transform_point3(local)).length() < 1.0e-4);
    }

    #[test]
    fn instance_data_rejects_singular_transforms() {
        let singular = glam::Mat4::from_scale(glam::Vec3::new(1.0, 0.0, 1.0));
        assert!(InstanceData::from_model(singular).is_err());
    }
}
