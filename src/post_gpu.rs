//! Fullscreen glow based on the client's fullglow1_14/fullglow2_14 shader arithmetic,
//! plus client-region-driven underwater fog, spacewarp and optional display gamma.
//! Which stages run is decided by the shared `post_plan` audit matrix, never by
//! ad-hoc conditions at the call site.
#[path = "gamma_curve.rs"]
mod gamma_curve;
#[path = "glow_modulation.rs"]
pub mod glow_modulation;
#[path = "post_plan.rs"]
pub mod post_plan;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
#[path = "glow_state.rs"]
pub mod glow_state;
pub use glow_state::WorldGlow;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    screen: [f32; 4],
    effect: [f32; 4],
    fog: [f32; 4],
    fog_color: [f32; 4],
    gamma: [f32; 4],
    mono: [f32; 4],
    modulation: [f32; 4],
    photo: [f32; 4],
    photo_tone: [f32; 4],
    ramp: [[f32; 4]; 64],
}
const SHADER: &str = r#"
struct Params {screen:vec4<f32>,effect:vec4<f32>,fog:vec4<f32>,fog_color:vec4<f32>,gamma:vec4<f32>,mono:vec4<f32>,modulation:vec4<f32>,photo:vec4<f32>,photo_tone:vec4<f32>,ramp:array<vec4<f32>,64>};
@group(0) @binding(0) var scene:texture_2d<f32>;
@group(0) @binding(1) var blur:texture_2d<f32>;
@group(0) @binding(2) var smp:sampler;
@group(0) @binding(3) var depth:texture_depth_2d;
@group(0) @binding(4) var<uniform> p:Params;
struct Out {@builtin(position) pos:vec4<f32>, @location(0) uv:vec2<f32>};
@vertex fn vs(@builtin(vertex_index) id:u32)->Out {
 var o:Out; let x=f32((id<<1u)&2u);let y=f32(id&2u);
 o.uv=vec2<f32>(x,y);o.pos=vec4<f32>(x*2.-1.,1.-y*2.,0.,1.);return o;
}
// The client first stretch-copies the full-resolution back target into a
// quarter-size render target, then applies the horizontal five-tap pass.
@fragment fn downsample(i:Out)->@location(0) vec4<f32> {return vec4<f32>(textureSample(scene,smp,i.uv).rgb,1.);}
// fullglow1_14: center*c1.r + two inner*c1.a + two outer*c0.a.
@fragment fn glow_h(i:Out)->@location(0) vec4<f32> {
 // 0x40edd0 uses 4/full_width, not 1/floor(full_width/4).
 // These differ for window sizes that are not divisible by four.
 let dx=vec2<f32>(4.0/p.screen.x,0.);
 let c=textureSample(blur,smp,i.uv).rgb*0.310;
 let a=(textureSample(blur,smp,i.uv-dx).rgb+textureSample(blur,smp,i.uv+dx).rgb)*0.238;
 let b=(textureSample(blur,smp,i.uv-dx*2.).rgb+textureSample(blur,smp,i.uv+dx*2.).rgb)*0.107;
 return vec4<f32>(c+a+b,1.);
}
@fragment fn fog_scene(i:Out)->@location(0) vec4<f32> {
 let uv=i.uv;let underwater=p.effect.x>0.;
 var out=textureSample(scene,smp,uv).rgb;
 {
   let pixel=vec2<i32>(clamp(uv*p.screen.xy,vec2<f32>(0.),p.screen.xy-vec2<f32>(1.)));
   let d=textureLoad(depth,pixel,0);
   let far=p.screen.w;let distance=far/max(1.+d*(far-1.),0.0001);
   // Client defaults to D3DFOG_LINEAR (3); depth is view-space z.
   let fog_span=p.fog.y-p.fog.x;
   var fog=select(clamp((distance-p.fog.x)/select(fog_span,0.001,abs(fog_span)<0.001),0.,1.),select(0.,1.,distance>=p.fog.y),abs(fog_span)<0.001);
   if !underwater && d<=0.0000001 { fog=0.; }
   // Scene and intermediate blur are sampled as encoded UNORM values.
   out=mix(out,p.fog_color.rgb,fog);
 }
 return vec4<f32>(out,1.);
}
// Emulate the 256x256 ARGB procedural bump texture built by 0x410f10.
// The client converts -32*sin/cos to integer before subtracting from 128.
fn bump_texel(p:vec2<f32>)->vec2<f32> {
 let theta=12.56637061436*((p.x+p.y)/256.0-1.0);
 return (vec2<f32>(128.0)-trunc(vec2<f32>(cos(theta),sin(theta))*-32.0))/255.0;
}
fn bump_bilinear(uv:vec2<f32>)->vec2<f32> {
 // Half-texel convention of normalized linear texture sampling.
 let p=fract(uv)*256.0-vec2<f32>(0.5);let base=floor(p);let f=fract(p);
 let a=mix(bump_texel(base),bump_texel(base+vec2<f32>(1.,0.)),f.x);
 let b=mix(bump_texel(base+vec2<f32>(0.,1.)),bump_texel(base+vec2<f32>(1.,1.)),f.x);
 return mix(a,b,f.y)*2.0-vec2<f32>(1.0);
}
// 0x40fd33 executes spacewarp, copies its result back, then 0x40fd64
// starts glow. Blur must therefore consume the quantized warped scene.
@fragment fn warp_scene(i:Out)->@location(0) vec4<f32> {
 let uv=i.uv;
 let bump_uv=vec2<f32>(uv.x*3.,uv.y*3.*p.screen.y/p.screen.x+p.screen.z*0.5);
 let normal=bump_bilinear(bump_uv);
 // spacewarp.txt / spacewarp_tl.txt:
 //   mul r2.rg, r2, c1        ; r2 = vertex texcoord * (-1, 1)
 //   mul r3.rg, r0_bx2, r2    ; normal (-1..1) * that scale
 //   mad r1.rg, r3, r0.a, r1  ; offset scaled by the normal map's alpha
 //   sub r0.r, r0.a, c2.r     ; c2.r = 0.05
 //   texkill r0
 // So c2.r is a kill threshold on the normal-map alpha, NOT the offset size.
 // The viewer has no alpha channel here: `bump_texel` synthesises only the
 // (cos, sin) pair at 0x410f10, so the texkill cannot be reproduced yet and is
 // left out rather than guessed. The 0.005 scale below remains an
 // approximation of the per-vertex texcoord the client builds (0x94ef44).
 return vec4<f32>(textureSample(scene,smp,uv+normal*vec2<f32>(-0.005,0.005)).rgb,1.);
}
fn composite(uv:vec2<f32>)->vec3<f32> {
 let original=textureSample(scene,smp,uv).rgb;
 var out=original;
 if p.effect.y>0.5 {
   // Matching vertical vertex coordinates at 0x40f04b–0x40f053.
   let dy=vec2<f32>(0.,4.0/p.screen.y);
   let c=textureSample(blur,smp,uv).rgb*0.310;
   let a=(textureSample(blur,smp,uv-dy).rgb+textureSample(blur,smp,uv+dy).rgb)*0.238;
   let b=(textureSample(blur,smp,uv-dy*2.).rgb+textureSample(blur,smp,uv+dy*2.).rgb)*0.107;
   let glow=c+a+b;
   // fullglow2_14: lrp(original, blur, glow_level) + glow_power*blur².
   let strength=p.effect.z;
   if p.mono.w>0. {
     // monofullglow_14 uses blur*original (not blur squared) before
     // saturating the luma dot and mixing the monochrome hue.
     let base=mix(original,glow,clamp(p.gamma.z*strength,0.,1.))+p.gamma.w*strength*glow*original;
     let luminance=clamp(dot(base,vec3<f32>(0.35,0.6,0.25)),0.,1.);
     out=mix(base,luminance*p.mono.rgb,p.mono.w);
   } else {
     out=mix(original,glow,clamp(p.gamma.z*strength,0.,1.))+p.gamma.w*strength*glow*glow;
   }
 }
 // PS c3 and D3DBLEND_SRCALPHA / INVSRCALPHA (0x41007b–0x410089).
 // Blend in encoded RGB before display gamma / sRGB presentation.
 if p.effect.y>0.5 {
   let source=clamp(out*p.modulation.rgb,vec3<f32>(0.),vec3<f32>(1.));
   out=mix(original,source,p.modulation.a);
 }
 return out;
}
fn photo_grade(source:vec3<f32>, uv:vec2<f32>)->vec3<f32> {
 let id=u32(p.photo.x+0.5);
 let strength=clamp(p.photo.y,0.0,1.0);
 var c=source;
 if (id>0u && strength>0.0) {
  let l=dot(source,vec3<f32>(0.2126,0.7152,0.0722));
  var look=source;
  switch (id) {
   case 1u: { look=mix(vec3<f32>(l),source,1.38); look=(look-vec3<f32>(0.5))*1.08+vec3<f32>(0.5); }
   case 2u: { look=source*vec3<f32>(1.12,1.02,0.88)+vec3<f32>(0.025,0.005,-0.015); }
   case 3u: { look=source*vec3<f32>(0.88,1.02,1.14)+vec3<f32>(-0.01,0.005,0.025); }
   case 4u: { look=vec3<f32>(l*1.08+0.12,l*0.98+0.055,l*0.78+0.015); }
   case 5u: { look=vec3<f32>(l); }
   case 6u: { look=vec3<f32>(clamp((l-0.42)*1.8+0.5,0.0,1.0)); }
   case 7u: { look=source*vec3<f32>(1.10,1.00,0.82)+vec3<f32>(0.035,0.018,0.0); look=mix(vec3<f32>(dot(look,vec3<f32>(0.25,0.65,0.10))),look,0.72); }
   case 8u: { look=source*0.78+vec3<f32>(0.12,0.11,0.10); }
   case 9u: { look=source*vec3<f32>(0.90,1.04,1.08)+vec3<f32>(0.015,0.025,0.035); look=mix(look,vec3<f32>(l*1.08,l*0.72,l*0.56),clamp((l-0.48)*0.65,0.0,0.45)); }
   case 10u: { look=source*vec3<f32>(1.18,1.03,0.82)+vec3<f32>(0.025,0.012,-0.015); }
   case 11u: { look=source*vec3<f32>(0.82,1.04,1.18)+vec3<f32>(0.015,0.025,0.045); }
   case 12u: { look=source*vec3<f32>(0.86,1.12,0.82)+vec3<f32>(0.005,0.025,0.0); }
   case 13u: { look=source*vec3<f32>(1.12,0.88,0.96)+vec3<f32>(0.025,0.0,0.018); }
   case 14u: { look=source*vec3<f32>(0.96,0.88,1.14)+vec3<f32>(0.012,0.0,0.03); }
   case 15u: { look=vec3<f32>(l*0.25,l*1.18,l*0.18); }
   case 16u: { look=mix(vec3<f32>(l),source,0.50); look=(look-vec3<f32>(0.42))*1.38+vec3<f32>(0.42); }
   case 17u: { look=vec3<f32>(l*0.14,l*1.35,l*0.20)+vec3<f32>(0.0,0.045,0.005); }
   case 18u: { look=source*vec3<f32>(1.08,0.98,0.90)+vec3<f32>(0.015,0.005,0.0); look=pow(max(look,vec3<f32>(0.0)),vec3<f32>(0.94,1.0,1.07)); }
   case 19u: { look=source*vec3<f32>(1.06,1.02,0.94); look=mix(look,vec3<f32>(l*0.78,l*0.94,l*1.08),clamp((0.5-l)*0.42,0.0,0.22)); look=(look-vec3<f32>(0.5))*1.06+vec3<f32>(0.5); }
   case 20u: { look=(source-vec3<f32>(0.5))*0.88+vec3<f32>(0.5); look=mix(look,vec3<f32>(l),0.12); }
   default: {}
  }
  c=mix(source,look,strength);
 }
 c=c*exp2(clamp(p.photo.z,-4.0,4.0));
 c=(c-vec3<f32>(0.5))*clamp(p.photo.w,0.25,2.0)+vec3<f32>(0.5);
 let luma=dot(c,vec3<f32>(0.2126,0.7152,0.0722));
 c=mix(vec3<f32>(luma),c,clamp(p.photo_tone.x,0.0,2.0));
 let aspect=p.screen.x/max(p.screen.y,1.0);
 let vignette_radius=length((uv-vec2<f32>(0.5))*vec2<f32>(aspect,1.0));
 let vignette_mask=smoothstep(0.25,0.82,vignette_radius);
 c=c*(1.0-vignette_mask*clamp(p.photo_tone.y,0.0,1.0));
 // Deterministic per-pixel grain keeps a still frame stable instead of shimmering.
 let pixel=vec2<f32>(floor(uv*p.screen.xy));
 let noise=fract(sin(dot(pixel,vec2<f32>(12.9898,78.233)))*43758.5453)-0.5;
 c=c+noise*clamp(p.photo_tone.z,0.0,0.35)*0.10;
 return clamp(c,vec3<f32>(0.0),vec3<f32>(1.0));
}
fn display_color(encoded:vec3<f32>, uv:vec2<f32>)->vec4<f32> {
 var out=photo_grade(encoded,uv);
 // Emulate the client's 256-entry 16-bit D3D8 display ramp without
 // changing the desktop display. Linear interpolation models LUT lookup.
 if p.gamma.x>0.5 {
   out=client_gamma_ramp(out);
 }
 // Present encoded D3D-style output through an sRGB render target exactly once.
 if p.fog.w>0.5 {out=select(out/12.92,pow((max(out,vec3<f32>(0.))+0.055)/1.055,vec3<f32>(2.4)),out>vec3<f32>(0.04045));}
 return vec4<f32>(out,1.);
}
@fragment fn finish(i:Out)->@location(0) vec4<f32> {return display_color(composite(i.uv),i.uv);}
@fragment fn finish_encoded(i:Out)->@location(0) vec4<f32> {return vec4<f32>(composite(i.uv),1.);}
@fragment fn sharpen_finish(i:Out)->@location(0) vec4<f32> {
 let size=vec2<i32>(textureDimensions(scene));
 let pixel=clamp(vec2<i32>(i.pos.xy),vec2<i32>(0),size-vec2<i32>(1));
 let center=textureLoad(scene,pixel,0).rgb;
 let below=textureLoad(scene,min(pixel+vec2<i32>(0,1),size-vec2<i32>(1)),0).rgb;
 // Actual fullsharpen_14 overwrites r0 in EACH mad using the original r5.
 // Earlier left/right/up results do NOT accumulate. Preserve that authored
 // behavior, not an invented symmetric five-tap unsharp mask.
 return display_color(clamp(2.*center-below,vec3<f32>(0.),vec3<f32>(1.)),i.uv);
}
"#;
fn texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
    label: &str,
) -> crate::mem_stats::TrackedGpuTexture {
    let alternate = [format.remove_srgb_suffix()];
    crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: if format.is_srgb() { &alternate } else { &[] },
        }),
        crate::mem_stats::Category::RenderTarget,
        crate::mem_stats::texture_allocation_bytes(format, w, h, 1, 1, 1),
    )
}
struct CachedTarget {
    texture: crate::mem_stats::TrackedGpuTexture,
    view: wgpu::TextureView,
}
impl CachedTarget {
    fn new(texture: crate::mem_stats::TrackedGpuTexture) -> Self {
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }
}
struct CachedScene {
    texture: crate::mem_stats::TrackedGpuTexture,
    view: wgpu::TextureView,
    raw_view: wgpu::TextureView,
}
impl CachedScene {
    fn new(texture: crate::mem_stats::TrackedGpuTexture, format: wgpu::TextureFormat) -> Self {
        let view = texture.create_view(&Default::default());
        let raw_view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format.remove_srgb_suffix()),
            usage: None,
            ..Default::default()
        });
        Self {
            texture,
            view,
            raw_view,
        }
    }
}
pub struct PostGpu {
    modulation: [f32; 4],
    photographer_grade: [f32; 7],
    sharpen: bool,
    /// Lazily allocated only when sharpen is enabled; dropped when disabled
    /// (saves 8.3 MiB at 1080p / 33 MiB at 4K VRAM).
    composite_target: std::sync::Mutex<Option<CachedTarget>>,
    encoded_finish: wgpu::RenderPipeline,
    sharpen_finish: wgpu::RenderPipeline,
    format: wgpu::TextureFormat,
    /// Lazily retained only while `use_post` is active; initialized `Some(...)`
    /// in `PostGpu::new` so standalone checks (`post-gpu-check`, `bloom-gpu-check`)
    /// continue to work without calling `set_scene_active`.
    scene: std::sync::Mutex<Option<CachedScene>>,
    /// One full-size transient shared by serial fog and warp passes. Both use
    /// the same format/extent and never attach it at the same time.
    intermediate: std::sync::Mutex<Option<CachedTarget>>,
    /// Quarter-res glow targets; allocated only when `plan.glow`.
    downsample: std::sync::Mutex<Option<CachedTarget>>,
    blur: std::sync::Mutex<Option<CachedTarget>>,
    /// 1x1 stand-in bound at `@binding(1)` when `!plan.glow`.
    blur_dummy: crate::mem_stats::TrackedGpuTexture,
    blur_dummy_view: wgpu::TextureView,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: crate::mem_stats::TrackedGpuBuffer,
    fog_pipeline: wgpu::RenderPipeline,
    warp_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    horizontal: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
}
impl PostGpu {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) -> Self {
        let scene = std::sync::Mutex::new(Some(CachedScene::new(
            texture(device, format, w, h, "post scene"),
            format,
        )));
        let intermediate = std::sync::Mutex::new(None);
        let downsample = std::sync::Mutex::new(None);
        let blur = std::sync::Mutex::new(None);
        let blur_dummy = texture(device, format.remove_srgb_suffix(), 1, 1, "glow blur dummy");
        let blur_dummy_view = blur_dummy.create_view(&Default::default());
        let uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("post parameters"),
                contents: bytemuck::bytes_of(&Params {
                    screen: [1.; 4],
                    effect: [0.; 4],
                    fog: [0.; 4],
                    fog_color: [0.; 4],
                    gamma: [0.; 4],
                    mono: [0.; 4],
                    modulation: [1.; 4],
                    photo: [0.; 4],
                    photo_tone: [1.0, 0.0, 0.0, 0.0],
                    ramp: gamma_curve::table(41.),
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post bindings"),
            entries: &[
                tex(0),
                tex(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("client-inspired glow and underwater"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}", gamma_curve::WGSL, SHADER).into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry, target_format| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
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
        };
        Self {
            modulation: [1.; 4],
            photographer_grade: [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            sharpen: false,
            composite_target: std::sync::Mutex::new(None),
            encoded_finish: make("finish_encoded", format.remove_srgb_suffix()),
            sharpen_finish: make("sharpen_finish", format),
            format,
            scene,
            intermediate,
            downsample,
            blur,
            blur_dummy,
            blur_dummy_view,
            layout,
            sampler,
            uniform,
            fog_pipeline: make("fog_scene", format.remove_srgb_suffix()),
            warp_pipeline: make("warp_scene", format.remove_srgb_suffix()),
            downsample_pipeline: make("downsample", format.remove_srgb_suffix()),
            horizontal: make("glow_h", format.remove_srgb_suffix()),
            finish: make("finish", format),
        }
    }
    /// Bind the caller tint and the effect object's independent fade channels.
    pub fn set_glow_color(&mut self, argb: u32, brightness_fade: f32, opacity_fade: f32) {
        self.modulation = glow_modulation::constant(argb, brightness_fade, opacity_fade);
    }
    /// Cache the module's grade; equality prevents unnecessary state churn.
    pub fn set_photographer_grade(
        &mut self,
        filter: u32,
        strength: f32,
        exposure_ev: f32,
        contrast: f32,
        saturation: f32,
        vignette: f32,
        grain: f32,
    ) {
        let grade = [
            filter.min(20) as f32,
            strength.clamp(0.0, 1.0),
            exposure_ev.clamp(-4.0, 4.0),
            contrast.clamp(0.25, 2.0),
            saturation.clamp(0.0, 2.0),
            vignette.clamp(0.0, 1.0),
            grain.clamp(0.0, 0.35),
        ];
        if self.photographer_grade != grade {
            self.photographer_grade = grade;
        }
    }

    /// True when any photo adjustment needs the post chain, even with preset Off.
    pub fn photographer_grade_active(&self) -> bool {
        let grade = self.photographer_grade;
        (grade[0] > 0.0 && grade[1] > 0.0)
            || grade[2].abs() > f32::EPSILON
            || (grade[3] - 1.0).abs() > f32::EPSILON
            || (grade[4] - 1.0).abs() > f32::EPSILON
            || grade[5] > 0.0
            || grade[6] > 0.0
    }
    /// Native renderer flag +6, 0x40fd69 -> 0x410970. Independent of bloom.
    pub fn set_sharpen(&mut self, enabled: bool) {
        self.sharpen = enabled;
        if !enabled {
            if let Ok(mut guard) = self.composite_target.lock() {
                *guard = None;
            }
        }
    }
    fn ensure_target(
        slot: &std::sync::Mutex<Option<CachedTarget>>,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        label: &str,
    ) -> wgpu::TextureView {
        let mut guard = slot.lock().unwrap();
        let tw = w.max(1);
        let th = h.max(1);
        let need_alloc = match guard.as_ref() {
            Some(entry) => {
                let sz = entry.texture.size();
                sz.width != tw || sz.height != th
            }
            None => true,
        };
        if need_alloc {
            *guard = Some(CachedTarget::new(texture(device, format, tw, th, label)));
        }
        guard.as_ref().unwrap().view.clone()
    }
    /// Allocate or release the post-processing `scene` target (and any
    /// transient post intermediates when inactive) based on `use_post`.
    pub fn set_scene_active(&self, device: &wgpu::Device, w: u32, h: u32, active: bool) {
        let mut guard = self.scene.lock().unwrap();
        if active {
            let tw = w.max(1);
            let th = h.max(1);
            let need_alloc = match guard.as_ref() {
                Some(entry) => {
                    let sz = entry.texture.size();
                    sz.width != tw || sz.height != th
                }
                None => true,
            };
            if need_alloc {
                *guard = Some(CachedScene::new(
                    texture(device, self.format, tw, th, "post scene"),
                    self.format,
                ));
            }
        } else {
            *guard = None;
            if let Ok(mut g) = self.intermediate.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.downsample.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.blur.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.composite_target.lock() {
                *g = None;
            }
        }
    }
    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if let Ok(mut guard) = self.scene.lock() {
            if guard.is_some() {
                *guard = Some(CachedScene::new(
                    texture(device, self.format, w, h, "post scene"),
                    self.format,
                ));
            }
        }
        if let Ok(mut guard) = self.composite_target.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.intermediate.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.downsample.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.blur.lock() {
            *guard = None;
        }
    }
    pub fn scene_view(&self) -> wgpu::TextureView {
        self.scene
            .lock()
            .unwrap()
            .as_ref()
            .expect("post scene texture must be active")
            .view
            .clone()
    }
    /// Raw view permits legacy encoded-space alpha blending for shoreline waves.
    pub fn scene_raw_view(&self) -> wgpu::TextureView {
        self.scene
            .lock()
            .unwrap()
            .as_ref()
            .expect("post scene texture must be active")
            .raw_view
            .clone()
    }
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        w: u32,
        h: u32,
        time: f32,
        far: f32,
        underwater: f32,
        fog: crate::environment::Fog,
        atmospheric_fog: bool,
        screen_fog: bool,
        bloom: bool,
        bloom_strength: f32,
        glow_parameters: [f32; 6],
        client_gamma: bool,
        gamma_setting: f32,
    ) -> Option<wgpu::CommandBuffer> {
        let mut encoder = device.create_command_encoder(&Default::default());
        if self.render_into(
            device,
            queue,
            &mut encoder,
            target,
            depth,
            w,
            h,
            time,
            far,
            underwater,
            fog,
            atmospheric_fog,
            screen_fog,
            bloom,
            bloom_strength,
            glow_parameters,
            client_gamma,
            gamma_setting,
        ) {
            Some(encoder.finish())
        } else {
            None
        }
    }

    pub fn render_into(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        w: u32,
        h: u32,
        time: f32,
        far: f32,
        underwater: f32,
        fog: crate::environment::Fog,
        atmospheric_fog: bool,
        screen_fog: bool,
        bloom: bool,
        bloom_strength: f32,
        glow_parameters: [f32; 6],
        client_gamma: bool,
        gamma_setting: f32,
    ) -> bool {
        // Resolve every enable/disable rule in one audited place.
        let plan = post_plan::plan(post_plan::Inputs {
            bloom,
            sharpen: self.sharpen,
            underwater: underwater > 0.,
            screen_fog,
            fog_enabled: atmospheric_fog || underwater > 0.,
            display_gamma: client_gamma,
            photographer_filter: self.photographer_grade_active(),
            srgb_target: self.format.is_srgb(),
        });
        if !plan.active() {
            // Nothing writes the frame: release any inactive intermediates.
            if let Ok(mut g) = self.intermediate.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.downsample.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.blur.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.composite_target.lock() {
                *g = None;
            }
            return false;
        }
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&Params {
                screen: [w as f32, h as f32, time, far],
                effect: [
                    underwater,
                    if bloom { 1. } else { 0. },
                    bloom_strength,
                    if atmospheric_fog { 1. } else { 0. },
                ],
                fog: [
                    fog.start,
                    fog.end,
                    fog.density,
                    if self.format.is_srgb() { 1. } else { 0. },
                ],
                fog_color: [fog.color[0], fog.color[1], fog.color[2], 1.],
                gamma: [
                    if client_gamma { 1. } else { 0. },
                    gamma_curve::setting(gamma_setting),
                    glow_parameters[0],
                    glow_parameters[1],
                ],
                mono: [
                    glow_parameters[2],
                    glow_parameters[3],
                    glow_parameters[4],
                    glow_parameters[5],
                ],
                modulation: self.modulation,
                photo: [
                    self.photographer_grade[0],
                    self.photographer_grade[1],
                    self.photographer_grade[2],
                    self.photographer_grade[3],
                ],
                photo_tone: [
                    self.photographer_grade[4],
                    self.photographer_grade[5],
                    self.photographer_grade[6],
                    0.0,
                ],
                ramp: gamma_curve::table(gamma_setting),
            }),
        );
        let raw_format = self.format.remove_srgb_suffix();
        let scene = self.scene_raw_view();
        // Fog and warp share format and dimensions. Their attachment lifetimes
        // are serial, so one transient is reused by ping-ponging through scene.
        let intermediate = if plan.fog || plan.warp {
            Some(Self::ensure_target(
                &self.intermediate,
                device,
                raw_format,
                w,
                h,
                "fog/warp shared transient",
            ))
        } else {
            if let Ok(mut guard) = self.intermediate.lock() {
                *guard = None;
            }
            None
        };
        let (downsample, blur) = if plan.glow {
            let qw = (w / 4).max(1);
            let qh = (h / 4).max(1);
            let ds = Self::ensure_target(
                &self.downsample,
                device,
                raw_format,
                qw,
                qh,
                "glow quarter-size copy",
            );
            let bl = Self::ensure_target(&self.blur, device, raw_format, qw, qh, "glow blur");
            (Some(ds), bl)
        } else {
            if let Ok(mut g) = self.downsample.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.blur.lock() {
                *g = None;
            }
            (None, self.blur_dummy_view.clone())
        };
        // Separate horizontal and composite bind groups avoid binding the blur texture
        // as both render target and shader resource in the same pass.
        let bind = |input: &wgpu::TextureView, other: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post textures"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(input),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(other),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.uniform.as_entire_binding(),
                    },
                ],
            })
        };
        // Reuse the caller-supplied command encoder to avoid an extra submit/finish.
        let mut input: &wgpu::TextureView = &scene;
        if plan.fog {
            let output = intermediate.as_ref().unwrap();
            let group = bind(input, input);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene fog before glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.fog_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
            input = output;
        }
        if plan.warp {
            let output = if plan.fog {
                &scene
            } else {
                intermediate.as_ref().unwrap()
            };
            let group = bind(input, input);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("underwater distortion before glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.warp_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
            input = output;
        }
        // 0x40fdb0/0x40f053: quarter-size copy, horizontal blur, then the
        // vertical blur + composite in the finish pass.
        if let Some(ref downsample_view) = downsample {
            {
                let group = bind(input, input);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("glow quarter-size stretch copy"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: downsample_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.downsample_pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            let group = bind(input, downsample_view);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glow horizontal"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &blur,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.horizontal);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        let composite_target = if plan.sharpen {
            Some(Self::ensure_target(
                &self.composite_target,
                device,
                raw_format,
                w,
                h,
                "encoded glow before sharpen",
            ))
        } else {
            if let Ok(mut g) = self.composite_target.lock() {
                *g = None;
            }
            None
        };
        {
            let group = bind(input, &blur);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("underwater and glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: composite_target.as_ref().unwrap_or(target),
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if plan.sharpen {
                &self.encoded_finish
            } else {
                &self.finish
            });
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        // 0x40fd64..0x40fd9c: authored fullsharpen_14 after the encoded glow.
        if let Some(ref composite_view) = composite_target {
            let group = bind(composite_view, &blur);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("client fullscreen sharpen after encoded glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.sharpen_finish);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        true
    }
}
