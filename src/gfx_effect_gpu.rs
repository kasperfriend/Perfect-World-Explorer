//! Batched receiver for the runtime effect quads.
//!
//! The static decal pass in `gfx_decal_gpu` builds one vertex buffer and one
//! bind group per quad, which is right for a handful of character decals and
//! wrong for a particle system: a single retail torch root can hold three
//! emitters at a quota of a hundred particles each, and a scene block can hold
//! dozens of those roots. This pass therefore groups the frame's quads by
//! `(RenderLayer, depth test, depth write, blend pair, texture)` and draws one
//! buffer per group, growing the buffers instead of reallocating them.
//!
//! Render state follows `A3DGFXRenderSlotMan`, the same manager the verified
//! static path reproduces: colour and alpha modulate, lighting off, culling off,
//! the authored D3D8 blend pair selected per element, and depth writes off —
//! except on a skin draw, where element 160's own `WriteZ` decides, because the
//! slot manager hands a model to `A3DSkinModel::RenderAtOnce` rather than to a
//! quad slot. The
//! element's `RenderLayer` decides the draw order, which is what the field is
//! for; within a layer, depth-tested quads go first so the additive ones blend
//! against settled geometry.

use crate::{
    gfx_player::{effect_texture_id, effect_texture_path, EffectMesh, EffectQuad},
    model_queue, model_texture_gpu,
};
type FastMap<K, V> = ahash::AHashMap<K, V>;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
    /// The shaded colour. For a quad this is the element colour; for a skin mesh
    /// it is the lighting constant `c7` — `material ambient * environment
    /// ambient + emissive + extra ambient` — because `A3DGFXModel` spends the
    /// element diffuse on the *material*, not on a vertex tint.
    lit: [f32; 4],
    /// `c8`, the directional diffuse constant: `material diffuse * light
    /// diffuse`, scaled by the Lambert term in the shader. Zero for a quad.
    directional: [f32; 4],
    /// World-space normal for a skin mesh, zero for a quad.
    normal: [f32; 3],
    /// The slot's `m_enumFogFlag`, not a yes/no switch: `0` would mean unfogged,
    /// `1` fades towards the frame's `fog_color` (`GFX_FOG_CURRENT`) and `2`
    /// fades towards black (`GFX_FOG_ZERO`). `A3DGFXRenderSlot.cpp:341` starts
    /// every slot at `CURRENT` and `:349-352` downgrades only an additive slot
    /// (`DestBlend == A3DBLEND_ONE`) to `ZERO`, so an added glow dims into black
    /// with distance while every other sheet dims into the region's fog.
    ///
    /// Declared before `specular` so its byte offset (64) matches the packed
    /// offsets that `wgpu::vertex_attr_array!` assigns sequentially: locations
    /// 0..4 occupy 0..64, then location 5 (`fog`) and location 6 (`specular`)
    /// follow with no alignment gap.
    fog: f32,
    /// `c9` and the Blinn exponent: `xyz` is the material specular colour bound
    /// against the frame's directional specular light, `w` the material power.
    /// Zero for a quad, which the client never shades specularly.
    specular: [f32; 4],
}

/// One compact storage record per sprite quad. The shader pulls the six
/// vertices in the client's exact [0, 1, 3, 0, 3, 2] order.
#[inline]
fn pack_rgba8unorm(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let a = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    r | (g << 8) | (b << 16) | (a << 24)
}

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QuadRecord {
    /// World positions in `.xyz`; `positions[0].w` packs the fog flag.
    positions: [[f32; 4]; 4],
    uvs: [[f32; 2]; 4],
    /// Corner RGBA colours packed as RGBA8 unorm (matches `unpack4x8unorm`).
    colors: [u32; 4],
}

impl From<&EffectQuad> for QuadRecord {
    fn from(quad: &EffectQuad) -> Self {
        let fog = if quad.destination_blend == 2 { 2. } else { 1. };
        let mut positions = quad
            .positions
            .map(|position| [position[0], position[1], position[2], 0.]);
        positions[0][3] = fog;
        let colors = match quad.vertex_colors {
            Some(c) => [
                pack_rgba8unorm(c[0]),
                pack_rgba8unorm(c[1]),
                pack_rgba8unorm(c[2]),
                pack_rgba8unorm(c[3]),
            ],
            None => [pack_rgba8unorm(quad.color); 4],
        };
        Self {
            positions,
            uvs: quad.uv,
            colors,
        }
    }
}

/// The light an element-160 mesh is shaded with, in the client's own terms.
///
/// `A3DGFXModel::UpdateModel` builds an `A3DSkinModel::LIGHTINFO` from
/// `AfxGetLightparam()`: device ambient, the directional light's direction and
/// its diffuse and specular colours, with `bPtLight = false` — a model never
/// takes the dynamic point light. The same `LIGHTINFO` reaches both a scenery
/// skin model and an effect model, because they are the same class.
#[derive(Clone, Copy, Debug)]
pub struct EffectLight {
    pub lighting: crate::model_material::Lighting,
    pub direction: [f32; 3],
    /// The frame's `fog_range`: `x` starts, `y` ends, `z` enables.
    pub fog_range: [f32; 4],
    /// Linear fog colour, `rgb` only.
    pub fog_color: [f32; 4],
    /// Water plane Y, absorption density, enabled for clipped refraction, reserved.
    pub water_fog: [f32; 4],
    /// The frame's `directional_specular`: the light's specular colour, which
    /// `bind_specular` binds against each material's own specular colour.
    pub directional_specular: [f32; 4],
    /// The camera's forward direction, which is what the client's Blinn term
    /// takes as its eye input (not a per-vertex vector to the eye).
    pub eye_direction: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    matrix: [[f32; 4]; 4],
    clip_plane: [f32; 4],
    /// `xyz` is the camera position. The root's `FadeByDist` ramp is already
    /// folded into the vertex colours on the CPU (`gfx_player::distance_fade`),
    /// so the shader does not read this field; it is uploaded because the
    /// client's GFX constants carry the eye position alongside the matrix.
    camera: [f32; 4],
    /// `xyz` is the directional light's direction, the `vLightDir` of the
    /// model's `LIGHTINFO`. Quads ignore it; a skin mesh needs it for the
    /// Lambert term its material constants are multiplied by.
    light: [f32; 4],
    /// `x` starts the fog, `y` ends it and `z` enables it, the same
    /// `fog_range` the scenery model shader reads.
    fog_range: [f32; 4],
    fog_color: [f32; 4],
    water_fog: [f32; 4],
    /// `xyz` is the camera's forward direction for the model Blinn term.
    eye: [f32; 4],
    /// The unjittered view-projection the sheet motion pass reprojects with, and
    /// the one the previous frame used. Only `cover` reads them.
    mv_matrix: [[f32; 4]; 4],
    prev_matrix: [[f32; 4]; 4],
    /// `xy` is the render extent in pixels, which turns a clip-space difference
    /// into the pixel motion the shared motion-vector pass expects.
    mv_size: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    source: u32,
    destination: u32,
    depth_test: bool,
    /// Element 160's `WriteZ`. The slot manager never writes depth for a
    /// *quad*, but a model slot is a skin draw: `A3DGFXModel::PrepareRenderSkinModel`
    /// ends with `SetZWriteEnable(m_bZWriteEnable)`, a member whose constructor
    /// value is false and which only the version-49 `WriteZ` key turns on — 115
    /// of the shipped 447 models author `1`, 131 author `0`, 201 predate the key.
    /// Without it a crystal cannot occlude the sheet drawn after it.
    write_depth: bool,
    /// Sprite quads use storage-buffer vertex pulling; meshes retain the vertex-buffer path.
    pull: bool,
    /// The motion twin used by the sheet-motion pass, not by the colour pass.
    ///
    /// A blended sheet may not write depth while it is being coloured — the next
    /// sheet in the same layer must still blend over it — and it must not write
    /// depth *afterwards* either: the sheets are the nearest blended content in
    /// the scene, and a depth write there rejects the water surface, the player
    /// and the add-ons that are drawn later, leaving a hole the shape of the
    /// sheet. So the twin rasterises the same vertices with the same discard
    /// rule into the object-motion attachment, never touches depth, and the
    /// shared motion-vector pass substitutes that vector for the pixel
    /// (`docs/blockers.md` B-26). It is a pipeline key field rather than a
    /// separate map so both variants share one cache and one creation path.
    motion: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BucketKey {
    layer: i32,
    /// `Priority` orders elements *inside* a layer. It is a sort key only, so it
    /// lives here rather than in `PipelineKey` — a distinct pipeline per
    /// priority would reload the shader for no gain.
    priority: i32,
    /// `TileMode`: the sampler state is per slot (`A3DGFXRenderSlot.cpp:547-549`),
    /// so a tile group binds the WRAP sampler and every other group CLAMPs.
    tile: bool,
    pipeline: PipelineKey,
    texture: u32,
}

struct TextureEntry {
    // The view keeps the texture alive for the bind groups that reference it.
    #[allow(dead_code)]
    texture: model_texture_gpu::TrackedTexture,
    view: wgpu::TextureView,
    /// Dominant linear emissive RGB extracted once at load time for RT effect lighting.
    emissive_color: [f32; 3],
    /// Up to 3 dominant linear emissive RGB clusters for multi-colour RT effect lighting.
    emissive_palette: model_texture_gpu::EmissivePalette,
}

struct Bucket {
    binding: wgpu::BindGroup,
    /// Whether `binding` points at the placeholder rather than the real
    /// texture. A bucket built while the texture was missing must rebind
    /// once it loads — the cache key matches, so nothing else would.
    bound_fallback: bool,
}

enum GroupSegment {
    /// Indices form a linked list in Draw::quad_next; records are written to
    /// quad_upload only after the final group order is known.
    Quads {
        first: usize,
        last: usize,
        count: usize,
    },
    Meshes(Vec<Vertex>),
}

struct EffectGroup {
    /// The original grouping/sort key; `pull` is false here so meshes and quads
    /// with otherwise identical state remain one ordered group.
    key: BucketKey,
    /// Runs of quad and mesh data in their original per-owner order.
    segments: Vec<GroupSegment>,
}

#[derive(Clone, Copy)]
struct DrawOrder {
    bucket_index: usize,
    pipeline_index: usize,
    motion_pipeline_index: Option<usize>,
    pipeline_key: PipelineKey,
    pull: bool,
    write_depth: bool,
    first: u32,
    count: u32,
}

/// How many distinct (layer, state, texture) groups are cached before the pass
/// drops them all. Retail roots reuse a few hundred at most.
const BUCKET_CACHE_LIMIT: usize = 4096;

/// Per-pass constant slots: main (0), reflection (1), refraction (2), spare (3).
const VIEW_SLOTS: usize = 4;

pub struct Draw {
    device_format: wgpu::TextureFormat,
    depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
    binding_layout: wgpu::BindGroupLayout,
    quad_layout: wgpu::BindGroupLayout,
    quad_buffer: crate::mem_stats::TrackedGpuBuffer,
    quad_binding: wgpu::BindGroup,
    quad_capacity: usize,
    quad_upload: Vec<QuadRecord>,
    last_quad_len: usize,
    last_quad_hash: u64,
    /// Reused next-index links for quads, grouped without per-bucket payload Vecs.
    quad_next: Vec<usize>,
    mesh_buffer: crate::mem_stats::TrackedGpuBuffer,
    mesh_capacity: usize,
    mesh_upload: Vec<Vertex>,
    last_mesh_len: usize,
    last_mesh_hash: u64,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    /// Draw records cache indices so the render pass performs no hash lookups.
    pipelines: Vec<(PipelineKey, wgpu::RenderPipeline)>,
    pipeline_indices: FastMap<PipelineKey, usize>,
    textures: FastMap<u32, TextureEntry>,
    /// Texture IDs that failed to load or upload; skip retrying disk/PCK I/O every frame.
    failed_textures: ahash::AHashSet<u32>,
    /// Optional per-frame cap on synchronous effect texture reads/uploads (count, elapsed budget).
    texture_upload_budget: Option<(usize, std::time::Duration)>,
    /// Paths are resolved only once per process-wide texture ID, never per quad.
    texture_paths: Vec<String>,
    buckets: Vec<(BucketKey, Bucket)>,
    bucket_indices: FastMap<BucketKey, usize>,
    /// Per-pass frame constants: main, reflection, refraction and one spare.
    uniform: crate::mem_stats::TrackedGpuBuffer,
    uniform_stride: u32,
    /// Ring slot of the most recent frame write, bound by `draw`/`draw_motion`.
    frame_slot: std::cell::Cell<usize>,
    sampler_repeat: wgpu::Sampler,
    sampler_clamp: wgpu::Sampler,
    /// Stand-in used when an element's texture will not load.
    ///
    /// Dropping the bucket instead — which this used to do — means a single
    /// unreadable file hides every quad that shares it, and on the shipped
    /// corpus there is no guarantee that every named texture is present. The
    /// client keeps drawing such an element with its vertex colour, so a white
    /// opaque pixel reproduces that: the geometry is still there, the colour is
    /// still the authored one, only the detail is missing.
    fallback: TextureEntry,
    /// The frame block the last `update` wrote, so the motion pass can add its
    /// own matrices without re-deriving them from the mirror or refraction view
    /// that has overwritten the uniform in between.
    last_params: Option<Params>,
    /// The view-projection the previous sheet-motion pass used.
    prev_motion_vp: Option<[[f32; 4]; 4]>,
    /// Group order is cached separately from the draw records (mesh/quad runs).
    group_order_keys: Vec<BucketKey>,
    /// Reused hash index for grouping new frame quads before final draw order.
    order: Vec<DrawOrder>,
    scratch_index: FastMap<BucketKey, usize>,
    scratch_pool: Vec<Vec<Vertex>>,
    /// Reuse the per-frame grouping and segment containers as well as payload buffers.
    group_scratch: Vec<EffectGroup>,
    segment_scratch_pool: Vec<Vec<GroupSegment>>,
    failed: Vec<String>,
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

/// The material constants one element-160 mesh draws with, in `A3DSkinModel`'s
/// own arithmetic.
///
/// `A3DGFXModel::UpdateModel` spends the element diffuse — keypoint colour times
/// the root's actual alpha — on the *material*: when its RGB is not white it
/// switches the skin model to `MTL_SCALED` and multiplies each material colour by
/// `diffuse.rgb / 255`, clamped; when its alpha is not 255 it passes
/// `m_fTransparent = 1 - a/255` instead. `model_material::bind` then produces
/// `c7` (ambient) and `c8` (directional diffuse) from the scaled material and the
/// frame's light. A mesh with no material keeps the element colour and takes no
/// light, which is the flat look the pass had before this.
fn shade(
    mesh: &crate::gfx_player::EffectMesh,
    color: [f32; 4],
    light: Option<EffectLight>,
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let (Some(material), Some(light)) = (mesh.material, light) else {
        return (color, [0.; 4], [0.; 4]);
    };
    let scale = [color[0], color[1], color[2], 1.];
    let mut lighting = light.lighting;
    // `A3DGFXModel` sets `bPtLight = false` in every `LIGHTINFO` it builds, so a
    // model element never takes the dynamic point light.
    lighting.point_enabled = false;
    // The client's `_white_alpha` test: an alpha of 255 leaves the material
    // alpha alone (`m_fTransparent` stays -1), anything else overrides `c8.a`.
    lighting.transparency = if color[3] < 1. { 1. - color[3] } else { -1. };
    let scaled = crate::model_material::Material {
        ambient: crate::model_material::scale_rgba(material.ambient, scale),
        diffuse: crate::model_material::scale_rgba(material.diffuse, scale),
        emissive: crate::model_material::scale_rgba(material.emissive, scale),
    };
    let constants = crate::model_material::bind(scaled, lighting);
    // `c9`: the material's specular colour bound against the directional light's
    // specular colour, with the same `MTL_SCALED` factor the other coefficients
    // take. The exponent rides in `w`.
    let specular = crate::model_material::bind_specular(
        crate::model_material::scale_rgba(material.specular, scale),
        light.directional_specular,
    );
    (
        constants.ambient,
        constants.directional_diffuse,
        [specular[0], specular[1], specular[2], material.power],
    )
}

impl Draw {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
    ) -> Result<Self, String> {
        if !matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err("GFX effects require an encoded UNORM target".into());
        }
        // The sampler state is **per slot** in the client:
        // `A3DGFXRenderSlotMan::PreRender` gives a `m_bTileMode` slot
        // `A3DTADDR_WRAP` and every other slot `A3DTADDR_CLAMP`
        // (A3DGFXRenderSlot.cpp:547-549). Both halves matter:
        //
        // * a tile must wrap — a waterfall has no flipbook (its sheet is one
        //   image, `TexRow`/`TexCol` 1) and its whole animation is the
        //   `TexSpeed` UV scroll, which walks past [0,1] for as long as the
        //   effect plays. Clamping that scroll freezes the sheet on its edge
        //   texel — the waterfall stops dead — and stretches those edge texels
        //   across the quad as vertical streaks. Clamping was tried and produced
        //   exactly that, so a tile keeps the wrap.
        // * a non-tile card must clamp. The fractal strips put
        //   `m_fTexWid * ratio + m_fTexU` along their length
        //   (A3DGFXLightning.cpp:836) and the pair's two vertices share one u
        //   (`:953-958`), so a widened strip corner crosses u = 1 and the wrap
        //   sampler drew the opposite edge of the lightning sheet there — the
        //   `u = 1.033` sheared corners logged on 血鲷封印台罩子闪电 and
        //   闪电子.
        //
        // One Repeat sampler for every slot was both bugs at once: it was the
        // only reason the tile scroll ran, and the only reason the lightning
        // wrapped. The bucket key carries `tile` so each group binds its own.
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("native GFX effect sampler (tile slot, WRAP)"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("native GFX effect sampler (non-tile slot, CLAMP)"),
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
                label: Some("GFX effect frame constants"),
                size: uniform_stride * VIEW_SLOTS as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let binding_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GFX effect binding layout"),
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
        let quad_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GFX effect quad storage layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let quad_capacity = 1024usize;
        let quad_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GFX effect compact quad records"),
                size: (quad_capacity * std::mem::size_of::<QuadRecord>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let quad_binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GFX effect compact quad records binding"),
            layout: &quad_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: quad_buffer.as_entire_binding(),
            }],
        });
        let mesh_capacity = 2048usize;
        let mesh_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GFX effect mesh vertex stream"),
                size: (mesh_capacity * std::mem::size_of::<Vertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GFX effect pipeline layout"),
            bind_group_layouts: &[Some(&binding_layout), Some(&quad_layout)],
            immediate_size: 0,
        });
        // `model_light::WGSL` is the ported skin-model vertex lighting
        // (`model_specular_variant_diffuse`, `model_directional_specular`) with
        // no bindings of its own, so the effect shader composes it in rather
        // than carrying a second copy of the maths.
        let source = format!("{}\n{}", crate::model_light::WGSL, WGSL);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native GFX effect shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let fallback = {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("native GFX effect placeholder texture"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            // Fully transparent is the wrong stand-in: the client never draws
            // a zero texel for a missing map. `A3DGFXRenderSlotMan` keeps the
            // slot untextured and runs its NOTEX pixel shader
            // (`m_pDefaultPS_NoTex`, "gfx.hlslp#NOTEX$1"), i.e. the quad comes
            // out as its **vertex colour** — the recorded fallback law at
            // A3DGFXRenderSlot.cpp:78/227. A white texel through the WGSL
            // multiply path reproduces that exactly: colour = texel × vertex
            // = vertex. The zero texel made every unresolved map cost the
            // element its sprite; the client still draws the quad (a
            // `RingGlowWhite9` ring becomes a white slab in retail too, which
            // is why the earlier white run looked wrong but matched).
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[255, 255, 255, 255],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let texture = model_texture_gpu::TrackedTexture::track(
                texture,
                4,
                "native GFX effect placeholder",
            );
            let view = texture.create_view(&Default::default());
            TextureEntry {
                texture,
                view,
                emissive_color: [1.0, 1.0, 1.0],
                emissive_palette: model_texture_gpu::EmissivePalette::DEFAULT_WHITE,
            }
        };
        Ok(Self {
            device_format: format,
            depth,
            binding_layout,
            uniform_stride: uniform_stride as u32,
            frame_slot: std::cell::Cell::new(0),
            quad_layout,
            quad_buffer,
            quad_binding,
            quad_capacity,
            quad_upload: Vec::with_capacity(quad_capacity),
            last_quad_len: usize::MAX,
            last_quad_hash: 0,
            quad_next: Vec::new(),
            mesh_buffer,
            mesh_capacity,
            mesh_upload: Vec::new(),
            last_mesh_len: usize::MAX,
            last_mesh_hash: 0,
            pipeline_layout,
            shader,
            pipelines: Vec::new(),
            pipeline_indices: FastMap::default(),
            textures: FastMap::default(),
            failed_textures: ahash::AHashSet::default(),
            texture_upload_budget: None,
            texture_paths: Vec::new(),
            buckets: Vec::new(),
            bucket_indices: FastMap::default(),
            uniform,
            last_params: None,
            prev_motion_vp: None,
            sampler_repeat,
            sampler_clamp,
            fallback,
            group_order_keys: Vec::new(),
            order: Vec::new(),
            scratch_index: FastMap::default(),
            scratch_pool: Vec::new(),
            group_scratch: Vec::new(),
            segment_scratch_pool: Vec::new(),
            failed: Vec::new(),
        })
    }

    /// Cap synchronous texture disk reads/uploads per `update_with_meshes` call.
    /// Remaining uncached textures bind the white fallback until subsequent frames.
    pub fn set_texture_upload_budget(
        &mut self,
        max_textures: usize,
        max_duration: std::time::Duration,
    ) {
        self.texture_upload_budget = Some((max_textures.max(1), max_duration));
    }

    /// Textures that failed to load, for the status line.
    pub fn failures(&self) -> &[String] {
        &self.failed
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Cached dominant linear emissive RGB colour of a loaded effect texture.
    pub fn texture_emissive_color(&self, texture: &str) -> [f32; 3] {
        effect_texture_id(texture)
            .and_then(|id| self.textures.get(&id))
            .map(|e| e.emissive_color)
            .unwrap_or([1.0, 1.0, 1.0])
    }

    pub fn texture_emissive_color_id(&self, texture_id: u32) -> [f32; 3] {
        self.textures
            .get(&texture_id)
            .map(|entry| entry.emissive_color)
            .unwrap_or([1.0, 1.0, 1.0])
    }

    pub fn texture_emissive_palette(&self, texture: &str) -> model_texture_gpu::EmissivePalette {
        effect_texture_id(texture)
            .and_then(|id| self.textures.get(&id))
            .map(|e| e.emissive_palette)
            .unwrap_or(model_texture_gpu::EmissivePalette::DEFAULT_WHITE)
    }

    pub fn texture_emissive_palette_id(&self, texture_id: u32) -> Option<model_texture_gpu::EmissivePalette> {
        self.textures.get(&texture_id).map(|entry| entry.emissive_palette)
    }

    pub fn vertex_count(&self) -> usize {
        self.order
            .iter()
            .map(|draw| {
                if draw.pull {
                    draw.count as usize * 6
                } else {
                    draw.count as usize
                }
            })
            .sum()
    }

    /// Update only view-dependent constants. Secondary views call this instead
    /// of advancing their effect graph or rebuilding its vertex buffers.
    /// Update a normal/main view and retain its constants for draw_motion.
    pub fn update_frame(
        &mut self,
        queue: &wgpu::Queue,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
    ) -> Result<(), String> {
        self.update_frame_in_slot(queue, 0, matrix, clip_plane, camera, light)
    }

    /// Main-view update into an explicit per-pass constant slot.
    pub fn update_frame_in_slot(
        &mut self,
        queue: &wgpu::Queue,
        slot: usize,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
    ) -> Result<(), String> {
        self.write_frame(queue, slot, matrix, clip_plane, camera, light, true)
    }

    /// Restore the saved main-view frame constants after secondary water views
    /// have overwritten the shared uniform buffer.
    pub fn restore_main_frame(&self, queue: &wgpu::Queue) {
        if let Some(params) = self.last_params {
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        }
    }

    /// Update a secondary view without replacing the main-view motion snapshot.
    pub fn update_view_frame(
        &mut self,
        queue: &wgpu::Queue,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
    ) -> Result<(), String> {
        self.update_view_frame_in_slot(queue, 0, matrix, clip_plane, camera, light)
    }

    /// Secondary-view update into its own constant slot. Deferred frames submit
    /// main, reflection and refraction together, so a single shared slot would
    /// let the last pass's matrix/clip overwrite the earlier encoded passes.
    pub fn update_view_frame_in_slot(
        &mut self,
        queue: &wgpu::Queue,
        slot: usize,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
    ) -> Result<(), String> {
        self.write_frame(queue, slot, matrix, clip_plane, camera, light, false)
    }

    fn write_frame(
        &mut self,
        queue: &wgpu::Queue,
        slot: usize,
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
        remember_motion: bool,
    ) -> Result<(), String> {
        if matrix
            .iter()
            .flatten()
            .chain(clip_plane.iter())
            .chain(camera.iter())
            .any(|value| !value.is_finite())
        {
            return Err("non-finite GFX effect frame constants".into());
        }
        let direction = light.map_or([0.; 3], |light| light.direction);
        let eye = light.map_or([0.; 3], |light| light.eye_direction);
        let (fog_range, fog_color, water_fog) = light
            .map_or(([0.; 4], [0.; 4], [0.; 4]), |light| {
                (light.fog_range, light.fog_color, light.water_fog)
            });
        if direction
            .iter()
            .chain(eye.iter())
            .any(|value| !value.is_finite())
            || fog_range
                .iter()
                .chain(fog_color.iter())
                .chain(water_fog.iter())
                .any(|value| !value.is_finite())
        {
            return Err("non-finite GFX effect lighting/fog constants".into());
        }
        let params = Params {
            matrix,
            clip_plane,
            camera,
            light: [direction[0], direction[1], direction[2], 0.],
            fog_range,
            fog_color,
            water_fog,
            eye: [eye[0], eye[1], eye[2], 0.],
            // Filled in by `draw_motion`, which is the only reader.
            mv_matrix: matrix,
            prev_matrix: matrix,
            mv_size: [0.; 4],
        };
        let slot = slot % VIEW_SLOTS;
        self.frame_slot.set(slot);
        queue.write_buffer(
            &self.uniform,
            slot as u64 * u64::from(self.uniform_stride),
            bytemuck::bytes_of(&params),
        );
        if remember_motion {
            self.last_params = Some(params);
        }
        Ok(())
    }

    /// Compatibility path for frames containing only card quads.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &[EffectQuad],
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        self.update_with_meshes(
            device,
            queue,
            quads,
            &[],
            matrix,
            clip_plane,
            camera,
            light,
            read,
        )
    }

    /// Main-view update into an explicit per-pass constant slot.
    pub fn update_in_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
        quads: &[EffectQuad],
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        self.update_with_meshes_in_slot(
            device,
            queue,
            slot,
            quads,
            &[],
            matrix,
            clip_plane,
            camera,
            light,
            read,
        )
    }

    /// Refill every group from this frame's quads and shared mesh table. Texture
    /// IDs are resolved to paths at most once, when an ID is first observed.
    pub fn update_with_meshes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &[EffectQuad],
        meshes: &[EffectMesh],
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        self.update_with_meshes_in_slot(
            device, queue, 0, quads, meshes, matrix, clip_plane, camera, light, read,
        )
    }

    /// Main-view update into an explicit per-pass constant slot.
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_meshes_in_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
        quads: &[EffectQuad],
        meshes: &[EffectMesh],
        matrix: [[f32; 4]; 4],
        clip_plane: [f32; 4],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        self.update_frame_in_slot(queue, slot, matrix, clip_plane, camera, light)?;

        // No sheets this frame — switched off, none admitted yet, nothing
        // visible — means the previous vector has no successor. Dropping it makes
        // the first frame back publish a still sheet's zero motion instead of
        // reprojecting against a view from before the gap.
        if quads.is_empty() {
            self.prev_motion_vp = None;
        }
        // Group and order: `RenderLayer` first, then depth-tested quads, then
        // the blend pair and the texture so a group reuses one pipeline.
        let mut groups = std::mem::take(&mut self.group_scratch);
        // The previous update returns only empty groups to this scratch vector.
        groups.clear();
        self.quad_upload.clear();
        if self.quad_upload.capacity() < quads.len() {
            self.quad_upload
                .reserve(quads.len() - self.quad_upload.capacity());
        }
        self.mesh_upload.clear();
        if self.quad_next.len() < quads.len() {
            self.quad_next.resize(quads.len(), usize::MAX);
        }
        #[cfg(debug_assertions)]
        self.quad_next[..quads.len()].fill(usize::MAX);
        self.scratch_index.clear();

        // Keep one logical bucket for every key the previous vertex path used.
        // When a mesh and a sprite share that state, store ordered runs instead
        // of merging them into one vertex array: their draw order stays exact,
        // while each run can use its optimal GPU representation.
        for (quad_index, quad) in quads.iter().enumerate() {
            let texture_id = quad.texture_id;
            let texture_index = texture_id as usize;
            if self.texture_paths.len() <= texture_index {
                self.texture_paths
                    .resize_with(texture_index + 1, String::new);
            }
            if self.texture_paths[texture_index].is_empty() {
                self.texture_paths[texture_index] =
                    effect_texture_path(texture_id).ok_or_else(|| {
                        format!("effect quad references unknown texture ID {texture_id}")
                    })?;
            }
            let mesh =
                match quad.mesh_index {
                    Some(index) => Some(meshes.get(index as usize).ok_or_else(|| {
                        format!("effect quad references missing mesh index {index}")
                    })?),
                    None => None,
                };
            let key = BucketKey {
                layer: quad.layer,
                pipeline: PipelineKey {
                    source: quad.source_blend,
                    destination: quad.destination_blend,
                    depth_test: quad.depth_test,
                    write_depth: mesh.is_some_and(|mesh| mesh.write_depth),
                    motion: false,
                    pull: false,
                },
                priority: quad.priority,
                tile: quad.tile,
                texture: texture_id,
            };
            let position = if groups.last().is_some_and(|group| group.key == key) {
                groups.len() - 1
            } else {
                match self.scratch_index.get(&key) {
                    Some(position) => *position,
                    None => {
                        self.scratch_index.insert(key.clone(), groups.len());
                        let mut segments = match self.segment_scratch_pool.pop() {
                            Some(segments) => segments,
                            None => Vec::new(),
                        };
                        segments.clear();
                        groups.push(EffectGroup { key, segments });
                        groups.len() - 1
                    }
                }
            };
            let group = &mut groups[position];
            if let Some(mesh) = mesh {
                let append_to_last = matches!(group.segments.last(), Some(GroupSegment::Meshes(_)));
                if !append_to_last {
                    let mut vertices = self.scratch_pool.pop().unwrap_or_else(Vec::new);
                    vertices.clear();
                    group.segments.push(GroupSegment::Meshes(vertices));
                }
                let Some(GroupSegment::Meshes(vertices)) = group.segments.last_mut() else {
                    unreachable!("mesh segment was just created");
                };
                let (lit, directional, specular) = shade(mesh, quad.color, light);
                for vertex in mesh.vertices.iter() {
                    vertices.push(Vertex {
                        position: vertex.position,
                        uv: vertex.uv,
                        lit,
                        directional,
                        normal: vertex.normal,
                        specular,
                        fog: 1.,
                    });
                }
            } else {
                if let Some(GroupSegment::Quads { last, count, .. }) = group.segments.last_mut() {
                    self.quad_next[*last] = quad_index;
                    *last = quad_index;
                    *count += 1;
                } else {
                    group.segments.push(GroupSegment::Quads {
                        first: quad_index,
                        last: quad_index,
                        count: 1,
                    });
                }
            }
        }

        // The group keys deliberately exclude the pulled/mesh representation,
        // so this comparison is the same stable grouping identity as before.
        let order_is_unchanged = groups.len() == self.group_order_keys.len()
            && groups
                .iter()
                .zip(&self.group_order_keys)
                .all(|(group, previous)| group.key == *previous);
        if !order_is_unchanged {
            groups.sort_by(|a, b| {
                let a = &a.key;
                let b = &b.key;
                a.layer
                    .cmp(&b.layer)
                    // Depth writers establish the buffer the blended sheets are
                    // tested against, so within a layer they go first whatever the
                    // authored Priority says.
                    .then_with(|| b.pipeline.write_depth.cmp(&a.pipeline.write_depth))
                    .then_with(|| a.priority.cmp(&b.priority))
                    .then_with(|| a.pipeline.depth_test.cmp(&b.pipeline.depth_test).reverse())
                    .then_with(|| a.pipeline.source.cmp(&b.pipeline.source))
                    .then_with(|| a.pipeline.destination.cmp(&b.pipeline.destination))
                    .then_with(|| {
                        self.texture_paths[a.texture as usize]
                            .cmp(&self.texture_paths[b.texture as usize])
                    })
                    .then_with(|| a.tile.cmp(&b.tile))
            });
        }
        if !order_is_unchanged {
            self.group_order_keys.clear();
            self.group_order_keys.reserve(groups.len());
            self.group_order_keys
                .extend(groups.iter().map(|group| group.key.clone()));
        }

        let segment_count = groups
            .iter()
            .map(|group| group.segments.len())
            .sum::<usize>();
        if self.buckets.len() > BUCKET_CACHE_LIMIT {
            self.buckets.clear();
            self.bucket_indices.clear();
        }
        self.order.clear();
        self.order.reserve(segment_count);

        let mut uploaded_textures = 0usize;
        let texture_upload_started = std::time::Instant::now();
        for group in &groups {
            let key = &group.key;
            let budget_exhausted = self.texture_upload_budget.is_some_and(|(max_n, max_dur)| {
                uploaded_textures >= max_n
                    || (uploaded_textures > 0 && texture_upload_started.elapsed() >= max_dur)
            });
            if !budget_exhausted
                && !self.textures.contains_key(&key.texture)
                && !self.failed_textures.contains(&key.texture)
            {
                uploaded_textures += 1;
                let texture_path = self
                    .texture_paths
                    .get(key.texture as usize)
                    .filter(|path| !path.is_empty())
                    .cloned()
                    .ok_or_else(|| {
                        format!("effect bucket has unknown texture ID {}", key.texture)
                    })?;
                match read(&texture_path) {
                    Ok(bytes) => match model_texture_gpu::upload(
                        device,
                        queue,
                        &bytes,
                        model_texture_gpu::UploadMode::Auto,
                    ) {
                        Ok(texture) => {
                            let view = texture.create_view(&Default::default());
                            let emissive_palette = model_texture_gpu::sample_emissive_palette(&bytes);
                            let emissive_color = emissive_palette.primary();
                            self.textures.insert(
                                key.texture,
                                TextureEntry {
                                    texture,
                                    view,
                                    emissive_color,
                                    emissive_palette,
                                },
                            );
                        }
                        Err(error) => {
                            self.failed_textures.insert(key.texture);
                            self.note_failure(&texture_path, &error);
                        }
                    },
                    // Missing textures retain the original draw and bind the white
                    // stand-in, rather than deleting the whole element.
                    Err(error) => {
                        self.failed_textures.insert(key.texture);
                        self.note_failure(&texture_path, &error);
                    }
                }
            }
            let (entry, loaded) = match self.textures.get(&key.texture) {
                Some(entry) => (entry, true),
                None => (&self.fallback, false),
            };
            for segment in &group.segments {
                let pull = matches!(segment, GroupSegment::Quads { .. });
                let draw_key = BucketKey {
                    pipeline: PipelineKey {
                        pull,
                        ..key.pipeline
                    },
                    ..key.clone()
                };
                let pipeline_index = match self.pipeline_indices.get(&draw_key.pipeline) {
                    Some(index) => *index,
                    None => {
                        let pipeline = self.pipeline(device, draw_key.pipeline)?;
                        let index = self.pipelines.len();
                        self.pipelines.push((draw_key.pipeline, pipeline));
                        self.pipeline_indices.insert(draw_key.pipeline, index);
                        index
                    }
                };
                let motion_pipeline_index = if draw_key.pipeline.write_depth {
                    None
                } else {
                    let motion = PipelineKey {
                        motion: true,
                        ..draw_key.pipeline
                    };
                    Some(match self.pipeline_indices.get(&motion) {
                        Some(index) => *index,
                        None => {
                            let pipeline = self.pipeline(device, motion)?;
                            let index = self.pipelines.len();
                            self.pipelines.push((motion, pipeline));
                            self.pipeline_indices.insert(motion, index);
                            index
                        }
                    })
                };
                let bucket_index = match self.bucket_indices.get(&draw_key) {
                    Some(index) => {
                        let index = *index;
                        if loaded && self.buckets[index].1.bound_fallback {
                            let binding = self.binding_for(device, entry, draw_key.tile);
                            let bucket = &mut self.buckets[index].1;
                            bucket.binding = binding;
                            bucket.bound_fallback = false;
                        }
                        index
                    }
                    None => {
                        let binding = self.binding_for(device, entry, draw_key.tile);
                        let index = self.buckets.len();
                        self.buckets.push((
                            draw_key.clone(),
                            Bucket {
                                binding,
                                bound_fallback: !loaded,
                            },
                        ));
                        self.bucket_indices.insert(draw_key.clone(), index);
                        index
                    }
                };

                let (first, count) = match segment {
                    GroupSegment::Quads { first, count, .. } => {
                        let first_upload = self.quad_upload.len() as u32;
                        let mut quad_index = *first;
                        for record_index in 0..*count {
                            let quad = &quads[quad_index];
                            self.quad_upload.push(QuadRecord::from(quad));
                            if record_index + 1 < *count {
                                quad_index = self.quad_next[quad_index];
                                debug_assert_ne!(quad_index, usize::MAX);
                            }
                        }
                        (first_upload, *count as u32)
                    }
                    GroupSegment::Meshes(vertices) => {
                        let first = self.mesh_upload.len() as u32;
                        self.mesh_upload.extend_from_slice(vertices);
                        (first, vertices.len() as u32)
                    }
                };
                self.order.push(DrawOrder {
                    bucket_index,
                    pipeline_index,
                    motion_pipeline_index,
                    pipeline_key: draw_key.pipeline,
                    pull,
                    write_depth: draw_key.pipeline.write_depth,
                    first,
                    count,
                });
            }
        }

        // Return mesh vertex scratch allocations to their pools. Quad records
        // were written directly into the final upload buffer in their sorted
        // group positions, so there are no per-group quad payload vectors.
        for mut group in groups.drain(..) {
            for segment in group.segments.drain(..) {
                if let GroupSegment::Meshes(mut vertices) = segment {
                    vertices.clear();
                    self.scratch_pool.push(vertices);
                }
            }
            // Keep each group's segment-vector capacity instead of discarding it
            // at the end of the frame. The largest authored group layout becomes
            // a reusable high-water mark just like the vertex/quad payload pools.
            group.segments.clear();
            if self.segment_scratch_pool.len() < BUCKET_CACHE_LIMIT {
                self.segment_scratch_pool.push(group.segments);
            }
        }
        self.group_scratch = groups;

        let required_quads = self.quad_upload.len().max(1);
        if required_quads > self.quad_capacity {
            self.quad_capacity = required_quads.next_power_of_two();
            self.quad_buffer = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("GFX effect compact quad records"),
                    size: (self.quad_capacity * std::mem::size_of::<QuadRecord>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
            self.quad_binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GFX effect compact quad records binding"),
                layout: &self.quad_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.quad_buffer.as_entire_binding(),
                }],
            });
            self.last_quad_len = usize::MAX;
        }
        if !self.quad_upload.is_empty() {
            use std::hash::Hasher;
            let bytes: &[u8] = bytemuck::cast_slice(&self.quad_upload);
            let mut hasher = ahash::AHasher::default();
            hasher.write(bytes);
            let hash = hasher.finish();
            if self.quad_upload.len() != self.last_quad_len || hash != self.last_quad_hash {
                queue.write_buffer(&self.quad_buffer, 0, bytes);
                self.last_quad_len = self.quad_upload.len();
                self.last_quad_hash = hash;
            }
        }

        let required_meshes = self.mesh_upload.len().max(1);
        if required_meshes > self.mesh_capacity {
            self.mesh_capacity = required_meshes.next_power_of_two();
            self.mesh_buffer = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("GFX effect mesh vertex stream"),
                    size: (self.mesh_capacity * std::mem::size_of::<Vertex>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
            self.last_mesh_len = usize::MAX;
        }
        if !self.mesh_upload.is_empty() {
            use std::hash::Hasher;
            let bytes: &[u8] = bytemuck::cast_slice(&self.mesh_upload);
            let mut hasher = ahash::AHasher::default();
            hasher.write(bytes);
            let hash = hasher.finish();
            if self.mesh_upload.len() != self.last_mesh_len || hash != self.last_mesh_hash {
                queue.write_buffer(&self.mesh_buffer, 0, bytes);
                self.last_mesh_len = self.mesh_upload.len();
                self.last_mesh_hash = hash;
            }
        }
        Ok(())
    }

    fn note_failure(&mut self, texture: &str, error: &str) {
        let message = format!("{texture}: {error}");
        if !self.failed.contains(&message) {
            self.failed.push(message);
        }
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.order.is_empty() {
            return;
        }
        let mut last_pipeline = None;
        let mut mesh_vb_bound = false;
        // The pipeline layout declares both groups for every entry point, and
        // group 1 (compact quad storage buffer) is invariant across the pass.
        let slot_offset = self.frame_slot.get() as u32 * self.uniform_stride;
        let offsets = std::slice::from_ref(&slot_offset);
        pass.set_bind_group(1, &self.quad_binding, &[]);
        for draw in &self.order {
            let Some((_, bucket)) = self.buckets.get(draw.bucket_index) else {
                continue;
            };
            let Some((_, pipeline)) = self.pipelines.get(draw.pipeline_index) else {
                continue;
            };
            if last_pipeline != Some(draw.pipeline_key) {
                pass.set_pipeline(pipeline);
                last_pipeline = Some(draw.pipeline_key);
            }
            pass.set_bind_group(0, &bucket.binding, offsets);
            if draw.pull {
                pass.draw(0..6, draw.first..draw.first + draw.count);
            } else {
                if !mesh_vb_bound {
                    pass.set_vertex_buffer(0, self.mesh_buffer.slice(..));
                    mesh_vb_bound = true;
                }
                pass.draw(draw.first..draw.first + draw.count, 0..1);
            }
        }
    }

    /// Publish the blended sheets' own motion vectors into the object-motion attachment.
    pub fn draw_motion<'a>(
        &'a mut self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'a>,
        current_vp: [[f32; 4]; 4],
        extent: (u32, u32),
    ) {
        let Some(params) = self.last_params else {
            return;
        };
        let previous = self.prev_motion_vp.unwrap_or(current_vp);
        self.prev_motion_vp = Some(current_vp);
        let slot = self.frame_slot.get() % VIEW_SLOTS;
        let slot_offset = slot as u32 * self.uniform_stride;
        let offsets = std::slice::from_ref(&slot_offset);
        queue.write_buffer(
            &self.uniform,
            slot_offset as u64,
            bytemuck::bytes_of(&Params {
                mv_matrix: current_vp,
                prev_matrix: previous,
                mv_size: [extent.0 as f32, extent.1 as f32, 0., 0.],
                ..params
            }),
        );
        let mut last = None;
        for draw in &self.order {
            let Some(motion_pipeline_index) = draw.motion_pipeline_index else {
                continue;
            };
            let Some((_, bucket)) = self.buckets.get(draw.bucket_index) else {
                continue;
            };
            let Some((_, pipeline)) = self.pipelines.get(motion_pipeline_index) else {
                continue;
            };
            if last != Some(draw.pipeline_key) {
                pass.set_pipeline(pipeline);
                last = Some(draw.pipeline_key);
            }
            pass.set_bind_group(0, &bucket.binding, offsets);
            pass.set_bind_group(1, &self.quad_binding, &[]);
            if draw.pull {
                pass.draw(0..6, draw.first..draw.first + draw.count);
            } else {
                pass.set_vertex_buffer(0, self.mesh_buffer.slice(..));
                pass.draw(draw.first..draw.first + draw.count, 0..1);
            }
        }
    }

    /// The texture binding one bucket draws with: the uniform frame block, the
    /// entry's texture view (the real map or the placeholder), and the
    /// per-slot sampler (`A3DGFXRenderSlot` WRAP for a tile, CLAMP otherwise).
    fn binding_for(
        &self,
        device: &wgpu::Device,
        entry: &TextureEntry,
        tile: bool,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GFX effect texture binding"),
            layout: &self.binding_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniform,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&entry.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(if tile {
                        &self.sampler_repeat
                    } else {
                        &self.sampler_clamp
                    }),
                },
            ],
        })
    }

    fn pipeline(
        &self,
        device: &wgpu::Device,
        key: PipelineKey,
    ) -> Result<wgpu::RenderPipeline, String> {
        let component = wgpu::BlendComponent {
            src_factor: blend_factor(key.source)?,
            dst_factor: blend_factor(key.destination)?,
            operation: wgpu::BlendOperation::Add,
        };
        // position, uv, lit, directional, normal: a quad leaves the last three
        // at zero, a skin mesh fills them from its material and its pose.
        let attributes = wgpu::vertex_attr_array![
            0=>Float32x3,1=>Float32x2,2=>Float32x4,
            3=>Float32x4,4=>Float32x3,5=>Float32,
            6=>Float32x4
        ];
        let targets = if key.motion {
            vec![
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rg16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ]
        } else {
            vec![Some(wgpu::ColorTargetState {
                format: self.device_format,
                blend: Some(wgpu::BlendState {
                    color: component,
                    alpha: component,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })]
        };
        let buffers = if key.pull {
            Vec::new()
        } else {
            vec![Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })]
        };
        Ok(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("native GFX effect receiver"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some(if key.pull { "vs_quad" } else { "vs" }),
                    buffers: &buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(if key.motion { "cover" } else { "fs" }),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: self.depth.map(|(format, compare)| wgpu::DepthStencilState {
                    format,
                    // Only a mesh whose element asks for `WriteZ` writes; a
                    // quad slot never does (A3DGFXRenderSlot has no Z-write
                    // field) and a missing depth attachment suppresses it. The
                    // motion twin never writes: it tests, so a sheet behind a
                    // wall claims nothing, and leaves the buffer alone, so
                    // nothing drawn afterwards is rejected behind it.
                    depth_write_enabled: Some(key.write_depth && !key.motion),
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
}

const WGSL: &str = r#"
struct Params { matrix:mat4x4<f32>, clip_plane:vec4<f32>, camera:vec4<f32>, light:vec4<f32>, fog_range:vec4<f32>, fog_color:vec4<f32>, water_fog:vec4<f32>, eye:vec4<f32>, mv_matrix:mat4x4<f32>, prev_matrix:mat4x4<f32>, mv_size:vec4<f32> };
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var image:texture_2d<f32>;
@group(0) @binding(2) var image_sampler:sampler;
// Keep the storage binding flat. Naga/wgpu 0.19 requires dynamic indices
// to address the runtime-sized storage array itself; dynamically indexing a
// fixed-size array nested inside a storage struct is rejected by validation.
// Each CPU QuadRecord is exactly seven vec4 words: four positions (with fog
// packed in word 0 `.w`), two packed UV pairs, and one word of four RGBA8 colours.
@group(1) @binding(0) var<storage,read> quad_words:array<vec4<f32>>;
struct Input {
 @location(0) position:vec3<f32>,
 @location(1) uv:vec2<f32>,
 @location(2) lit:vec4<f32>,
 @location(3) directional:vec4<f32>,
 @location(4) normal:vec3<f32>,
 @location(5) fog:f32,
 @location(6) specular:vec4<f32>,
};
struct Output {
 @builtin(position) position:vec4<f32>,
 @location(0) uv:vec2<f32>,
 @location(1) color:vec4<f32>,
 @location(2) world:vec3<f32>,
 @location(3) fog:f32,
 @location(4) specular:vec3<f32>,
};
@vertex fn vs(v:Input)->Output {
 var o:Output;
 o.position=p.matrix*vec4<f32>(v.position,1.);
 o.world=v.position;
 o.uv=v.uv;
 o.fog=v.fog;
 // The shading sum is the ported skin-model function itself, called with the
 // point light off: `ambient + directional * lambert` clamped to one per channel,
 // and an alpha of `ambient.a + directional.a` that is NOT scaled by the Lambert
 // term (only the point-light variant multiplies alpha by it). A quad carries a
 // zero normal and a zero directional constant, so this reduces to its element
 // colour and the pass keeps drawing it unlit.
 o.color=model_specular_variant_diffuse(v.position,v.normal,p.light.xyz,vec3<f32>(0.),vec3<f32>(1.,0.,0.),v.lit,v.directional,vec4<f32>(0.),vec4<f32>(0.),0.);
 // `model_directional_specular`: `A3DGFXModel::ChangeModel` calls
 // `EnableSpecular(true)` on every effect model, so the Blinn term is always
 // evaluated; a quad's `specular` is zero and its normal is zero, which the
 // function rejects with a zero result.
 o.specular=model_directional_specular(v.normal,p.light.xyz,p.eye.xyz,v.specular.w,v.specular.rgb);
 return o;
}
fn quad_corner(vertex_index:u32)->u32 {
 switch vertex_index {
  case 0u: { return 0u; }
  case 1u: { return 1u; }
  case 2u: { return 3u; }
  case 3u: { return 0u; }
  case 4u: { return 3u; }
  default: { return 2u; }
 }
}
@vertex fn vs_quad(@builtin(vertex_index) vertex_index:u32,@builtin(instance_index) instance_index:u32)->Output {
 let corner=quad_corner(vertex_index);
 let base=instance_index*7u;
 let position=quad_words[base+corner].xyz;
 let uv_pair=quad_words[base+4u+(corner/2u)];
 let uv=select(uv_pair.xy,uv_pair.zw,(corner%2u)==1u);
 let colour=unpack4x8unorm(bitcast<u32>(quad_words[base+6u][corner]));
 let fog=quad_words[base].w;
 var o:Output;
 o.position=p.matrix*vec4<f32>(position,1.);
 o.world=position;
 o.uv=uv;
 o.fog=fog;
 // This is the same unlit quad path as `vs`: zero normal and directional
 // constants leave the authored per-corner colour unchanged.
 o.color=model_specular_variant_diffuse(position,vec3<f32>(0.),p.light.xyz,vec3<f32>(0.),vec3<f32>(1.,0.,0.),colour,vec4<f32>(0.),vec4<f32>(0.),vec4<f32>(0.),0.);
 o.specular=model_directional_specular(vec3<f32>(0.),p.light.xyz,p.eye.xyz,0.,vec3<f32>(0.));
 return o;
}
@fragment fn fs(v:Output)->@location(0) vec4<f32> {
 if dot(vec4<f32>(v.world,1.),p.clip_plane)<0. {discard;}
 let tex=textureSample(image,image_sampler,v.uv);
 // The client's fragment stage is `clamp(texel.rgb * diffuse.rgb + specular)`,
 // and its opacity is the vertex alpha times the texture alpha.
 var rgb=clamp(tex.rgb*v.color.rgb+v.specular,vec3<f32>(0.),vec3<f32>(1.));
 let opacity=clamp(tex.a*v.color.a,0.,1.);
 // Every slot is fogged while the device's fog is on; the retained fraction is
 // `(end - depth) / span` on the reciprocal of the clip w, and zero below the
 // near plane, the same formula a scenery skin model uses. `m_enumFogFlag`
 // selects the colour rather than the yes/no: `GFX_FOG_CURRENT` (1) fades to the
 // frame's fog colour and `GFX_FOG_ZERO` (2, additive slots) fades to black.
 var keep=1.;
 // Guard against zero or negative span (invalid fog range)
 if p.fog_range.z>0.5 && v.fog>0.5 {
  let depth=1./max(v.position.w,0.0000001);
  let span=p.fog_range.y-p.fog_range.x;
  if abs(span)<0.001 || span<=0. {
    keep=select(1.,0.,depth>=p.fog_range.y);
  } else {
    keep=clamp((p.fog_range.y-depth)/span,0.,1.);
  }
 }
 let fog_rgb=select(p.fog_color.rgb,vec3<f32>(0.),v.fog>1.5);
 if p.water_fog.z>0.5 && v.fog>0.5 {
  keep*=model_water_transmittance(v.world,p.camera.xyz,p.water_fog.x,p.water_fog.y);
 }
 rgb=mix(fog_rgb,rgb,keep);
 return vec4<f32>(rgb,opacity);
}
// The sheet's own motion, for the shared motion-vector pass, written into the
// object-motion attachment: the same quad, the same clip plane and the same
// effective opacity. A sheet owns the pixel only where it dominates what is
// drawn there, and it owns it with the motion of its own surface -- the camera
// reprojection of the world position the vertex stage carried -- instead of the
// motion of whatever wall lies behind it.
struct MotionCoverageOut {
 @location(0) motion:vec2<f32>,
 @location(1) coverage:f32,
};
@fragment fn cover(v:Output)->MotionCoverageOut {
 if dot(vec4<f32>(v.world,1.),p.clip_plane)<0. {discard;}
 if clamp(textureSample(image,image_sampler,v.uv).a*v.color.a,0.,1.)<0.5 {discard;}
 let cur=p.mv_matrix*vec4<f32>(v.world,1.);
 let prev=p.prev_matrix*vec4<f32>(v.world,1.);
 // In render pixels with y down, `current + motion = previous`, the same
 // convention the shared pass writes for everything else.
 let motion=(prev.xy/prev.w-cur.xy/cur.w)*vec2<f32>(0.5*p.mv_size.x,-0.5*p.mv_size.y);
 var result:MotionCoverageOut;
 result.motion=motion;
 result.coverage=1.;
 return result;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(
        texture: &str,
        source: u32,
        destination: u32,
        layer: i32,
        depth_test: bool,
        color: [f32; 4],
    ) -> EffectQuad {
        EffectQuad {
            texture_id: crate::gfx_player::intern_effect_texture(texture),
            source_blend: source,
            destination_blend: destination,
            depth_test,
            layer,
            priority: 0,
            tile: false,
            positions: [[-1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]],
            uv: [[0., 0.], [1., 0.], [0., 1.], [1., 1.]],
            color,
            vertex_colors: None,
            mesh_index: None,
        }
    }

    /// A single screen-covering triangle of an element-160 mesh, shaded with
    /// `material` and the given world normal.
    fn mesh_quad(
        material: crate::gfx_player::MeshMaterial,
        normal: [f32; 3],
    ) -> (EffectQuad, EffectMesh) {
        let vertex = |position: [f32; 3]| crate::gfx_player::EffectVertex {
            position,
            uv: [0., 0.],
            normal,
        };
        let texture_id = crate::gfx_player::intern_effect_texture("a.png");
        let mesh = EffectMesh {
            texture_id,
            vertices: vec![
                vertex([-1., -1., 0.]),
                vertex([3., -1., 0.]),
                vertex([-1., 3., 0.]),
            ]
            .into(),
            write_depth: false,
            material: Some(material),
        };
        let quad = EffectQuad {
            texture_id,
            source_blend: 5,
            destination_blend: 2,
            depth_test: false,
            layer: 0,
            priority: 0,
            tile: true,
            positions: [[0.; 3]; 4],
            uv: [[0.; 2]; 4],
            color: [1.; 4],
            vertex_colors: None,
            mesh_index: Some(0),
        };
        (quad, mesh)
    }

    /// The source's own lighting, plus point-light colours that must be ignored:
    /// `A3DGFXModel::UpdateModel` fills `LIGHTINFO` with `bPtLight = false` for
    /// every model it builds, so no model element takes the dynamic point light.
    fn effect_light() -> EffectLight {
        EffectLight {
            lighting: crate::model_material::Lighting {
                environment_ambient: [0.; 4],
                additional_ambient: [0.; 4],
                directional_diffuse: [1.; 4],
                point_ambient: [1.; 4],
                point_diffuse: [1.; 4],
                transparency: -1.,
                point_enabled: true,
            },
            direction: [0., 0., -1.],
            // Fog off, so the shading assertions read the light alone.
            fog_range: [0.; 4],
            fog_color: [0.; 4],
            water_fog: [0.; 4],
            // No specular light, so the diffuse assertions stay exact; the
            // specular test raises this itself.
            directional_specular: [0.; 4],
            eye_direction: [0., 0., -1.],
        }
    }

    /// A solid 64-grey 4x4 texture: the blend arithmetic is the only variable.
    fn grey_png() -> Vec<u8> {
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            4,
            4,
            image::Rgba([64, 64, 64, 255]),
        ));
        let mut png = Vec::new();
        image
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    fn white_png() -> Vec<u8> {
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([255, 255, 255, 255]),
        ));
        let mut png = Vec::new();
        image
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    struct Harness {
        device: wgpu::Device,
        queue: wgpu::Queue,
        target: wgpu::Texture,
        readback: crate::mem_stats::TrackedGpuBuffer,
    }

    fn harness() -> Option<Harness> {
        let instance = wgpu::Instance::default();
        let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("GPU effect harness adapter request failed: {error:?}");
                return None;
            }
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()?;
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("effect target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let readback = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("effect readback"),
                size: 256 * 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        Some(Harness {
            device,
            queue,
            target,
            readback,
        })
    }

    /// Render `quads` over `background` and return the first pixel's channels.
    fn render(
        draw: &mut Draw,
        harness: &Harness,
        background: f64,
        quads: &[EffectQuad],
        light: Option<EffectLight>,
    ) -> [f32; 4] {
        let png = grey_png();
        let mut read = |_: &str| Ok(png.clone());
        render_with(draw, harness, background, quads, light, &mut read)
    }

    fn render_with(
        draw: &mut Draw,
        harness: &Harness,
        background: f64,
        quads: &[EffectQuad],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> [f32; 4] {
        render_with_camera(
            draw,
            harness,
            background,
            quads,
            [0., 0., 0., 100.],
            light,
            read,
        )
    }

    fn render_with_camera(
        draw: &mut Draw,
        harness: &Harness,
        background: f64,
        quads: &[EffectQuad],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> [f32; 4] {
        render_with_camera_and_meshes(draw, harness, background, quads, &[], camera, light, read)
    }

    fn render_with_camera_and_meshes(
        draw: &mut Draw,
        harness: &Harness,
        background: f64,
        quads: &[EffectQuad],
        meshes: &[EffectMesh],
        camera: [f32; 4],
        light: Option<EffectLight>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> [f32; 4] {
        draw.update_with_meshes(
            &harness.device,
            &harness.queue,
            quads,
            meshes,
            glam::Mat4::IDENTITY.to_cols_array_2d(),
            [0.; 4],
            camera,
            light,
            read,
        )
        .unwrap();
        let view = harness.target.create_view(&Default::default());
        let mut encoder = harness.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("effect test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: background,
                            g: background,
                            b: background,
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
            draw.draw(&mut pass);
        }
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &harness.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &harness.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        harness.queue.submit(Some(encoder.finish()));
        let slice = harness.readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        harness
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().expect("mapped buffer range");
        let pixel = [
            bytes[0] as f32 / 255.,
            bytes[1] as f32 / 255.,
            bytes[2] as f32 / 255.,
            bytes[3] as f32 / 255.,
        ];
        drop(bytes);
        harness.readback.unmap();
        pixel
    }

    fn render_mesh(
        draw: &mut Draw,
        harness: &Harness,
        background: f64,
        quad_and_mesh: (EffectQuad, EffectMesh),
        light: Option<EffectLight>,
    ) -> [f32; 4] {
        let (quad, mesh) = quad_and_mesh;
        let png = grey_png();
        let mut read = |_: &str| Ok(png.clone());
        render_with_camera_and_meshes(
            draw,
            harness,
            background,
            &[quad],
            &[mesh],
            [0., 0., 0., 100.],
            light,
            &mut read,
        )
    }

    /// The motion entry point is the only place the effect pass can tell the
    /// motion-vector pass where its sheets were, so both halves of the rule — the
    /// entry point and the opacity threshold — have to stay in the shader, and so
    /// does the convention the shared pass reads (`current + motion = previous`,
    /// in pixels, y down) with the y flip that makes it so.
    #[test]
    fn the_shader_carries_the_motion_entry_point() {
        // One entry point, one opacity gate, one convention. The shared pass
        // reads `current + motion = previous` in pixels with y down, and nothing
        // in this shader may drift from that: a sign flip slides every sheet the
        // wrong way at twice the camera's speed.
        assert!(WGSL.matches("@fragment fn cover(").count() == 1);
        assert!(WGSL.matches("<0.5 {discard;}").count() == 1);
        assert!(WGSL.contains("struct MotionCoverageOut"));
        assert!(WGSL.contains("@location(0) motion:vec2<f32>"));
        assert!(WGSL.contains("@location(1) coverage:f32"));
        let motion =
            "let motion=(prev.xy/prev.w-cur.xy/cur.w)*vec2<f32>(0.5*p.mv_size.x,-0.5*p.mv_size.y);";
        assert!(WGSL.matches(motion).count() == 1);
    }

    /// The object-motion pixel and the depth at (0,0) of a 4x4 target after a
    /// colour pass and a motion pass over `quads`, with `current_vp` as this
    /// frame's unjittered view-projection.
    ///
    /// The depth buffer starts cleared to zero — the far plane in this renderer's
    /// reversed-Z convention — and nothing in the motion pass is allowed to
    /// change it: that is the whole point of publishing a vector instead of a
    /// surface.
    fn covered_motion(
        draw: &mut Draw,
        harness: &Harness,
        quads: &[EffectQuad],
        current_vp: [[f32; 4]; 4],
    ) -> ([u8; 4], u8, f32) {
        let png = grey_png();
        let mut read = |_: &str| Ok(png.clone());
        draw.update(
            &harness.device,
            &harness.queue,
            quads,
            glam::Mat4::IDENTITY.to_cols_array_2d(),
            [0.; 4],
            [0., 0., 0., 100.],
            None,
            &mut read,
        )
        .unwrap();
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let motion = harness.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("effect RG16 motion attachment"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let coverage = harness.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("effect R8 coverage attachment"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = harness.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("effect motion depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let motion_view = motion.create_view(&Default::default());
        let coverage_view = coverage.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let colour = harness.target.create_view(&Default::default());
        let pixels = harness.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("effect motion readback"),
            size: 1024,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let coverage_readback = harness.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("effect coverage readback"),
            size: 1024,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let depths = harness.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("effect motion depth readback"),
            size: 1024,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = harness.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("effect colour test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &colour,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw.draw(&mut pass);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("effect motion test pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &motion_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &coverage_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw.draw_motion(&harness.queue, &mut pass, current_vp, (4, 4));
        }
        for (texture, buffer, aspect) in [
            (&motion, &pixels, wgpu::TextureAspect::All),
            (&coverage, &coverage_readback, wgpu::TextureAspect::All),
            (&depth, &depths, wgpu::TextureAspect::DepthOnly),
        ] {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(4),
                    },
                },
                size,
            );
        }
        harness.queue.submit(Some(encoder.finish()));
        let read = |buffer: &wgpu::Buffer| {
            let slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap();
            });
            harness
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .unwrap();
            receiver.recv().unwrap().unwrap();
            let bytes = slice
                .get_mapped_range()
                .expect("mapped buffer range")
                .to_vec();
            buffer.unmap();
            bytes
        };
        let pixel = read(&pixels);
        let coverage = read(&coverage_readback)[0];
        let depth = read(&depths);
        let value = f32::from_le_bytes([depth[0], depth[1], depth[2], depth[3]]);
        ([pixel[0], pixel[1], pixel[2], pixel[3]], coverage, value)
    }

    /// True when both RG16Float components are zero, ignoring the sign of zero:
    /// a stationary sheet's y motion is produced by `+0 * -0.5 * height`, which
    /// is IEEE negative zero even though its numeric value is zero.
    fn motion_is_zero(bytes: [u8; 4]) -> bool {
        let x = u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7fff;
        let y = u16::from_le_bytes([bytes[2], bytes[3]]) & 0x7fff;
        x == 0 && y == 0
    }

    /// A blended sheet may not write depth, so the motion pass is the only thing
    /// that can tell the shared motion-vector pass how the sheet moved. It has to
    /// publish the sheet's own vector where the sheet dominates the pixel, leave
    /// the pixel alone where it does not, and it must not record a surface: a
    /// depth write there would depth-reject the water and the player drawn after
    /// the sheet (`docs/blockers.md` B-26).
    #[test]
    fn motion_publishes_the_sheets_own_vector_and_never_a_surface() {
        let Some(harness) = harness() else {
            eprintln!("effect motion test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            Some((
                wgpu::TextureFormat::Depth32Float,
                wgpu::CompareFunction::GreaterEqual,
            )),
        )
        .unwrap();
        // Frame one: opaque sheet, zero motion and a separate R8 coverage bit.
        let (still, still_coverage, depth) = covered_motion(
            &mut draw,
            &harness,
            &[quad("a.png", 5, 6, 0, true, [1., 1., 1., 1.])],
            glam::Mat4::IDENTITY.to_cols_array_2d(),
        );
        // Owned, and the vector is zero because the camera has not moved.
        assert!(
            motion_is_zero(still),
            "still motion pixel must be zero: {still:?}"
        );
        assert_eq!(still_coverage, 255);
        // And the pass recorded no surface: the depth buffer is still the clear.
        assert!(depth == 0.0);
        // Frame two: the same sheet, and a camera that moved one world unit along
        // x. The vector is previous minus current in pixels, so it is non-zero and
        // the sheet still owns the pixel.
        let (moved, moved_coverage, depth) = covered_motion(
            &mut draw,
            &harness,
            &[quad("a.png", 5, 6, 0, true, [1., 1., 1., 1.])],
            glam::Mat4::from_translation(glam::Vec3::new(1., 0., 0.)).to_cols_array_2d(),
        );
        assert_eq!(moved_coverage, 255);
        assert!(moved.iter().any(|byte| *byte != 0));
        assert!(depth == 0.0);
        // Frame three: the same sheet at 20% opacity does not dominate the pixel,
        // so it claims nothing at all -- no vector and no surface.
        let (faint, faint_coverage, depth) = covered_motion(
            &mut draw,
            &harness,
            &[quad("a.png", 5, 6, 0, true, [1., 1., 1., 0.2])],
            glam::Mat4::IDENTITY.to_cols_array_2d(),
        );
        assert!(
            motion_is_zero(faint),
            "faint motion pixel must be zero: {faint:?}"
        );
        assert_eq!(faint_coverage, 0);
        assert!(depth == 0.0);
    }

    #[test]
    fn gpu_effect_batches_honour_blend_mode_layer_and_depth_test() {
        let Some(harness) = harness() else {
            eprintln!("effect raster test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();

        // Additive over a 0.25 background: texture grey 64/255 times colour 1.
        // is 0.25, added to 0.25 gives 0.5. An alpha-blended pipeline would
        // have replaced the background instead, so this pins the blend pair.
        let additive = render(
            &mut draw,
            &harness,
            0.25,
            &[quad("a.png", 5, 2, 0, false, [1., 1., 1., 1.])],
            None,
        );
        assert!(
            (additive[0] - 0.5).abs() <= 0.02,
            "additive blend mismatch: {additive:?}"
        );

        // SrcAlpha/InvSrcAlpha with alpha 0.5 over the same background. The
        // fragment stage samples the texel and multiplies it by the quad
        // colour, so the source is the 64-grey map (0.25098), not 1:
        // 0.25098*0.5 + 0.25*0.5 = 0.25049.
        let alpha = render(
            &mut draw,
            &harness,
            0.25,
            &[quad("a.png", 5, 6, 0, false, [1., 1., 1., 0.5])],
            None,
        );
        assert!(
            (alpha[0] - 0.2505).abs() <= 0.02,
            "alpha blend mismatch: {alpha:?}"
        );

        // Two quads in different layers must both draw, and the pass must group
        // four quads over two textures and three states into three batches.
        let png = grey_png();
        let mut read = |_: &str| Ok(png.clone());
        draw.update(
            &harness.device,
            &harness.queue,
            &[
                quad("a.png", 5, 6, 1, false, [0.5, 0.5, 0.5, 1.]),
                quad("a.png", 5, 6, 1, false, [0.5, 0.5, 0.5, 1.]),
                quad("b.png", 5, 2, 0, false, [0.25, 0.25, 0.25, 1.]),
                quad("a.png", 5, 6, 0, true, [0.25, 0.25, 0.25, 1.]),
            ],
            glam::Mat4::IDENTITY.to_cols_array_2d(),
            [0.; 4],
            [0., 0., 0., 100.],
            None,
            &mut read,
        )
        .unwrap();
        assert_eq!(draw.texture_count(), 2);
        assert_eq!(draw.order.len(), 3, "four quads collapse into three groups");
        assert_eq!(draw.vertex_count(), 24);
        assert_eq!(draw.buckets[draw.order[0].bucket_index].0.layer, 0);
        assert!(draw.order[0].pipeline_key.depth_test, "depth-tested first");
        assert_eq!(draw.buckets[draw.order[2].bucket_index].0.layer, 1);
        assert_eq!(draw.order[2].count, 2);
        // The second frame reused the cached buffers: every group's buffer can
        // still hold its own draw (a 6-vertex group only needs 8), and the pair
        // that grew to twelve vertices kept a buffer at least that large.
        assert!(draw.order.iter().all(|record| {
            draw.buckets.get(record.bucket_index).is_some()
                && draw.pipelines.get(record.pipeline_index).is_some()
                && record.motion_pipeline_index.is_some() == !record.write_depth
                && if record.pull {
                    record.first + record.count <= draw.quad_upload.len() as u32
                } else {
                    record.first + record.count <= draw.mesh_upload.len() as u32
                }
        }));
    }

    /// Element 160 draws through `A3DSkinModel`, so its vertex colour is the
    /// lighting sum `A3DGFXModel` feeds it — `c7 + c8 * lambert`, clamped — and
    /// the element diffuse scales the *material*, not a tint. With a material
    /// ambient of zero and a directional diffuse of one, a facet turned towards
    /// the light renders at the texture's brightness and the same facet turned
    /// away renders black; the pass used to paint both with the flat element
    /// colour. The point-light colours in the fixture prove `bPtLight = false`
    /// is honoured: were they used, the away-facing facet could not be black.
    #[test]
    fn gpu_effect_shades_a_model_mesh_against_the_directional_light() {
        let Some(harness) = harness() else {
            eprintln!("effect shading test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let material = crate::gfx_player::MeshMaterial {
            ambient: [0.; 4],
            diffuse: [1.; 4],
            emissive: [0.; 4],
            specular: [0.; 4],
            power: 1.,
        };
        // Grey 64/255 = 0.25 of texture times a full Lambert, over black.
        let facing = render_mesh(
            &mut draw,
            &harness,
            0.,
            mesh_quad(material, [0., 0., 1.]),
            Some(effect_light()),
        );
        assert!(
            (facing[0] - 0.25).abs() <= 0.02,
            "lit facet mismatch: {facing:?}"
        );
        let away = render_mesh(
            &mut draw,
            &harness,
            0.,
            mesh_quad(material, [0., 0., -1.]),
            Some(effect_light()),
        );
        assert!(away[0] <= 0.02, "unlit facet must be black: {away:?}");
        // A mesh with no material keeps the flat element colour, and a quad is
        // never shaded: both still render the texture times that colour.
        let (flat, mut flat_mesh) = mesh_quad(material, [0., 0., -1.]);
        flat_mesh.material = None;
        let flat = render_mesh(
            &mut draw,
            &harness,
            0.,
            (flat, flat_mesh),
            Some(effect_light()),
        );
        assert!(
            (flat[0] - 0.25).abs() <= 0.02,
            "a material-less mesh keeps its flat colour: {flat:?}"
        );
    }

    /// Every slot is fogged the way a scenery skin model is: the same
    /// `fog_range` and `fog_color`, applied in the fragment stage to the shaded
    /// colour. At depth 1 with the range `[0, 2]` the retained fraction is a
    /// half, so a grey 0.25 surface picks up half the red fog and lands at red
    /// 0.625, green 0.125. A quad is fogged too, but towards the colour its
    /// slot's `m_enumFogFlag` names: black for an additive slot, the frame's fog
    /// colour for every other one (`A3DGFXRenderSlot.cpp:341`, `:349-352`,
    /// `:565-573`).
    #[test]
    fn gpu_effect_fogs_every_slot_towards_its_own_fog_colour() {
        let Some(harness) = harness() else {
            eprintln!("effect fog test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let mut light = effect_light();
        light.fog_range = [0., 2., 1., 0.];
        light.fog_color = [1., 0., 0., 1.];
        let material = crate::gfx_player::MeshMaterial {
            ambient: [0.; 4],
            diffuse: [1.; 4],
            emissive: [0.; 4],
            specular: [0.; 4],
            power: 1.,
        };
        let fogged = render_mesh(
            &mut draw,
            &harness,
            0.,
            mesh_quad(material, [0., 0., 1.]),
            Some(light),
        );
        assert!(
            (fogged[0] - 0.625).abs() <= 0.02 && (fogged[1] - 0.125).abs() <= 0.02,
            "fogged mesh mismatch: {fogged:?}"
        );
        // `DestBlend == A3DBLEND_ONE` (code 2) is the client's additive slot, so
        // its flag is `GFX_FOG_ZERO`: the 64-grey sheet fades halfway into black,
        // not into the red fog, leaving 0.25098 * 0.5.
        let additive = render(
            &mut draw,
            &harness,
            0.,
            &[quad("a.png", 5, 2, 0, false, [1., 1., 1., 1.])],
            Some(light),
        );
        assert!(
            (additive[0] - 0.1255).abs() <= 0.02 && (additive[2] - 0.1255).abs() <= 0.02,
            "an additive quad must fade to black: {additive:?}"
        );
        // Every other slot keeps `GFX_FOG_CURRENT`, so the same sheet under
        // SrcAlpha/InvSrcAlpha fades into the red fog instead.
        let current = render(
            &mut draw,
            &harness,
            0.,
            &[quad("a.png", 5, 6, 0, false, [1., 1., 1., 1.])],
            Some(light),
        );
        assert!(
            (current[0] - 0.625).abs() <= 0.02 && (current[1] - 0.125).abs() <= 0.02,
            "a non-additive quad must fade to the current fog colour: {current:?}"
        );

        // The whole test sheet is below y=2 while the eye is above it at y=3.
        // A deliberately strong density makes water absorption visible in this
        // tiny GPU fixture without changing the production density of 0.075.
        let mut water_light = effect_light();
        water_light.fog_range = [0., 100., 1., 0.];
        water_light.fog_color = [0.; 4];
        let sheet = quad("a.png", 5, 6, 0, false, [1.; 4]);
        let dry = {
            let png = grey_png();
            let mut read = |_: &str| Ok(png.clone());
            render_with_camera(
                &mut draw,
                &harness,
                0.,
                &[sheet.clone()],
                [0., 3., 0., 100.],
                Some(water_light),
                &mut read,
            )
        };
        water_light.water_fog = [2., 2., 1., 0.];
        let absorbed = {
            let png = grey_png();
            let mut read = |_: &str| Ok(png.clone());
            render_with_camera(
                &mut draw,
                &harness,
                0.,
                &[sheet],
                [0., 3., 0., 100.],
                Some(water_light),
                &mut read,
            )
        };
        assert!(
            absorbed[0] < dry[0] * 0.5,
            "submerged effect did not absorb through water: dry={dry:?}, absorbed={absorbed:?}"
        );
    }

    /// The element's alpha reaches the material as `m_fTransparent = 1 - a/255`
    /// and therefore as `c8.a`, so a model authored at 0.5 opacity must compose as
    /// half coverage. This pins a regression that the compiler could not: the
    /// assignment below the `_white_alpha` comment had been swallowed by the
    /// comment itself, leaving `transparency` at the frame's value and every
    /// element-160 model fully opaque.
    #[test]
    fn gpu_effect_applies_the_element_alpha_as_material_transparency() {
        let Some(harness) = harness() else {
            eprintln!("effect transparency test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let material = crate::gfx_player::MeshMaterial {
            ambient: [0.; 4],
            diffuse: [1.; 4],
            emissive: [0.; 4],
            specular: [0.; 4],
            power: 1.,
        };
        let (mut half, half_mesh) = mesh_quad(material, [0., 0., 1.]);
        half.color = [1., 1., 1., 0.5];
        half.source_blend = 5;
        half.destination_blend = 6;
        let half = render_mesh(
            &mut draw,
            &harness,
            0.,
            (half, half_mesh),
            Some(effect_light()),
        );
        // 0.25098 of texture times material diffuse 1, then SrcAlpha over black
        // with the element's 0.5 opacity.
        assert!(
            (half[0] - 0.1255).abs() <= 0.01,
            "half-opacity model mismatch: {half:?}"
        );
    }

    /// `A3DGFXModel::ChangeModel` calls `A3DSkinModel::EnableSpecular(true)`, so
    /// an element-160 mesh carries the Blinn term: `c9` is the material specular
    /// colour bound against the direction light's specular colour, and the
    /// fragment stage adds it after the texture multiply. With the light and the
    /// material both white, a facet facing the half-vector saturates.
    #[test]
    fn gpu_effect_adds_the_model_blinn_term() {
        let Some(harness) = harness() else {
            eprintln!("effect specular test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let material = crate::gfx_player::MeshMaterial {
            ambient: [0.; 4],
            diffuse: [1.; 4],
            emissive: [0.; 4],
            specular: [1.; 4],
            power: 8.,
        };
        let mut light = effect_light();
        light.directional_specular = [1.; 4];
        // Direction and eye both along -Z: the half-vector is +Z, the facet's
        // normal, so the Blinn exponent is 1 and the coefficient is c9 itself.
        let lit = render_mesh(
            &mut draw,
            &harness,
            0.,
            mesh_quad(material, [0., 0., 1.]),
            Some(light),
        );
        assert!(
            lit[0] >= 0.99,
            "a white specular term must saturate: {lit:?}"
        );
        // The same material with no specular light keeps the diffuse-only value,
        // which is what the pass drew before this.
        let plain = render_mesh(
            &mut draw,
            &harness,
            0.,
            mesh_quad(material, [0., 0., 1.]),
            Some(effect_light()),
        );
        assert!(
            (plain[0] - 0.25).abs() <= 0.02,
            "diffuse-only mismatch: {plain:?}"
        );
    }

    #[test]
    fn gpu_effect_rejects_non_unorm_targets_and_reports_missing_textures() {
        let Some(harness) = harness() else {
            eprintln!("effect target test skipped: no WGPU adapter");
            return;
        };
        // `Draw` holds GPU resources and is not `Debug`, so the rejection is
        // matched rather than unwrapped.
        let error = match Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba16Float,
            None,
        ) {
            Ok(_) => panic!("a non-UNORM target must be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("encoded UNORM"), "{error}");

        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let mut read = |_: &str| -> Result<Vec<u8>, String> { Err("absent".into()) };
        draw.update(
            &harness.device,
            &harness.queue,
            &[quad("missing.png", 5, 2, 0, false, [1.; 4])],
            glam::Mat4::IDENTITY.to_cols_array_2d(),
            [0., 0., 0., 1.],
            [0., 0., 0., 100.],
            None,
            &mut read,
        )
        .unwrap();
        // A missing texture is reported, never fatal: the group survives on
        // the white stand-in (`self.fallback`, the NOTEX vertex-colour law),
        // so the quad keeps its place in the order and only its map is lost.
        // Deleting the bucket instead would drop the element from the frame.
        assert_eq!(draw.order.len(), 1);
        assert_eq!(draw.failures(), ["missing.png: absent"]);
        assert_eq!(draw.vertex_count(), 6);

        let error = draw
            .update(
                &harness.device,
                &harness.queue,
                &[],
                [[f32::NAN; 4]; 4],
                [0., 0., 0., 1.],
                [0., 0., 0., 100.],
                None,
                &mut read,
            )
            .unwrap_err();
        assert!(error.contains("non-finite"), "{error}");
    }

    /// A quad that carries per-corner colours must interpolate them across the
    /// triangle: the effect vertex attribute is the grid's authored `dwColor`
    /// lattice colour, not one flat tint for the whole cell.
    #[test]
    fn quad_vertex_colours_interpolate_across_the_cell() {
        let Some(harness) = harness() else {
            eprintln!("effect colour test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let mut quad = quad("grey.png", 5, 2, 0, false, [1.; 4]);
        // Left edge black, right edge white: the left-edge readback pixel is
        // dark only if the shader interpolates the four tints.
        quad.vertex_colors = Some([
            [0., 0., 0., 1.],
            [1., 1., 1., 1.],
            [0., 0., 0., 1.],
            [1., 1., 1., 1.],
        ]);
        let pixel = render(&mut draw, &harness, 0., &[quad], None);
        assert!(
            pixel[0] < 0.1,
            "the left-edge pixel must be near black through interpolation: {pixel:?}"
        );
    }

    /// The white fallback must render the same pixel as an explicit 1x1 white
    /// texture: the client's NOTEX placeholder IS a white sheet
    /// (`A3DGFXTexMan::LoadTextureFromFile` failure path binds one), so a
    /// bucket whose texture failed and a bucket bound to white cannot be told
    /// apart on screen. Only a rendered-pixel comparison proves that.
    #[test]
    fn a_failed_texture_renders_the_same_pixel_as_white() {
        let Some(harness) = harness() else {
            eprintln!("effect fallback test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let tint = [1., 0.5, 0.25, 1.];
        let missing = quad("missing.png", 5, 2, 0, false, tint);
        let mut fail = |_: &str| Err("no such texture".to_string());
        let fallback = render_with(
            &mut draw,
            &harness,
            0.,
            std::slice::from_ref(&missing),
            None,
            &mut fail,
        );
        let explicit = quad("white.png", 5, 2, 0, false, tint);
        let white = white_png();
        let mut found = move |_: &str| Ok(white.clone());
        let bound = render_with(
            &mut draw,
            &harness,
            0.,
            std::slice::from_ref(&explicit),
            None,
            &mut found,
        );
        for channel in 0..4 {
            assert!(
                (fallback[channel] - bound[channel]).abs() < 2. / 255.,
                "channel {channel}: failed {fallback:?} vs white {bound:?}"
            );
        }
        assert!(
            fallback[0] > 0.95 && fallback[1] > 0.45 && fallback[2] > 0.2,
            "the fallback renders the tint through white: {fallback:?}"
        );
    }

    /// A bucket that bound the placeholder while its texture was missing must
    /// rebind once the texture loads. The bucket cache is keyed by the frame
    /// group, which does not change, so without the explicit check the element
    /// draws the placeholder for the rest of the session (fail-then-succeed).
    #[test]
    fn a_late_texture_replaces_the_placeholder_binding() {
        let Some(harness) = harness() else {
            eprintln!("effect binding test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let frame = [quad("late.png", 5, 2, 0, false, [1.; 4])];
        let matrix = glam::Mat4::IDENTITY.to_cols_array_2d();
        let mut absent = |_: &str| -> Result<Vec<u8>, String> { Err("absent".into()) };
        draw.update(
            &harness.device,
            &harness.queue,
            &frame,
            matrix,
            [0., 0., 0., 1.],
            [0., 0., 0., 100.],
            None,
            &mut absent,
        )
        .unwrap();
        assert!(
            draw.buckets.first().unwrap().1.bound_fallback,
            "the first frame must bind the placeholder"
        );
        // The archive answers on the next frame: a 1x1 uncompressed TGA.
        let mut present = |_: &str| -> Result<Vec<u8>, String> {
            let mut bytes = vec![0; 18];
            bytes[2] = 2;
            bytes[12..14].copy_from_slice(&1u16.to_le_bytes());
            bytes[14..16].copy_from_slice(&1u16.to_le_bytes());
            bytes[16] = 32;
            bytes[17] = 8;
            bytes.extend_from_slice(&[3, 2, 1, 4]);
            Ok(bytes)
        };
        draw.update(
            &harness.device,
            &harness.queue,
            &frame,
            matrix,
            [0., 0., 0., 1.],
            [0., 0., 0., 100.],
            None,
            &mut present,
        )
        .unwrap();
        assert!(
            !draw.buckets.first().unwrap().1.bound_fallback,
            "a texture that loads after failing must replace the placeholder binding"
        );
    }

    #[test]
    fn gpu_effect_grows_buffers_when_a_burst_arrives() {
        let Some(harness) = harness() else {
            eprintln!("effect growth test skipped: no WGPU adapter");
            return;
        };
        let mut draw = Draw::new(
            &harness.device,
            &harness.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
        )
        .unwrap();
        let png = grey_png();
        let mut read = |_: &str| Ok(png.clone());
        let projection = glam::Mat4::IDENTITY.to_cols_array_2d();
        draw.update(
            &harness.device,
            &harness.queue,
            &[quad("a.png", 5, 2, 0, false, [1.; 4])],
            projection,
            [0.; 4],
            [0.; 4],
            None,
            &mut read,
        )
        .unwrap();
        let small = draw.quad_capacity;
        let burst: Vec<EffectQuad> = (0..200)
            .map(|_| quad("a.png", 5, 2, 0, false, [1.; 4]))
            .collect();
        draw.update(
            &harness.device,
            &harness.queue,
            &burst,
            projection,
            [0.; 4],
            [0.; 4],
            None,
            &mut read,
        )
        .unwrap();
        let large = draw.quad_capacity;
        assert!(large >= 200, "{small} -> {large}");
        assert_eq!(draw.vertex_count(), 200 * 6);
        // Emptying the frame keeps the group but draws nothing.
        draw.update(
            &harness.device,
            &harness.queue,
            &[],
            projection,
            [0.; 4],
            [0.; 4],
            None,
            &mut read,
        )
        .unwrap();
        assert_eq!(draw.order.len(), 0);
        assert_eq!(draw.vertex_count(), 0);
    }

    #[test]
    fn grouping_order_is_deterministic_without_a_device() {
        // The sort key is pure, so the draw order can be checked headless.
        let pipeline = |source, destination, depth_test| PipelineKey {
            source,
            destination,
            depth_test,
            write_depth: false,
            motion: false,
            pull: false,
        };
        let mut sorted = vec![
            BucketKey {
                layer: 1,
                priority: 0,
                pipeline: pipeline(5, 2, false),
                texture: 1,
                tile: false,
            },
            BucketKey {
                layer: 0,
                priority: 0,
                pipeline: pipeline(5, 6, true),
                texture: 0,
                tile: false,
            },
            BucketKey {
                layer: 0,
                priority: 0,
                pipeline: pipeline(5, 2, false),
                texture: 2,
                tile: false,
            },
        ];
        sorted.sort_by(|a, b| {
            a.layer
                .cmp(&b.layer)
                // Depth writers establish the buffer the blended sheets are
                // tested against, so within a layer they go first whatever the
                // authored `Priority` says: a model drawn after the sheet it
                // stands in front of would otherwise be painted over.
                .then_with(|| b.pipeline.write_depth.cmp(&a.pipeline.write_depth))
                // `Priority` orders the elements inside one `RenderLayer`: the
                // client authors it 1..5 on every element (7,820 are a 4 and
                // 5,586 a 2) and nothing read it, so a background dust sheet
                // and the flash over it landed in whatever order the texture
                // bucket happened to produce.
                .then_with(|| a.priority.cmp(&b.priority))
                .then_with(|| a.pipeline.depth_test.cmp(&b.pipeline.depth_test).reverse())
                .then_with(|| a.pipeline.source.cmp(&b.pipeline.source))
                .then_with(|| a.pipeline.destination.cmp(&b.pipeline.destination))
                .then_with(|| a.texture.cmp(&b.texture))
                .then_with(|| a.tile.cmp(&b.tile))
        });
        assert!(sorted[0].pipeline.depth_test);
        assert_eq!(sorted[1].pipeline.destination, 2);
        assert_eq!(sorted[2].layer, 1);
        assert_eq!(blend_factor(5).unwrap(), wgpu::BlendFactor::SrcAlpha);
        assert_eq!(blend_factor(2).unwrap(), wgpu::BlendFactor::One);
        assert!(blend_factor(99).is_err());
    }

    /// `Priority` is authored 1..5 on every corpus element and nothing read it,
    /// so two elements in the same layer and blend state could draw in either
    /// order. It now orders them inside the layer, and only inside it.
    #[test]
    fn priority_orders_elements_within_a_layer() {
        let pipeline = |source, destination, depth_test| PipelineKey {
            source,
            destination,
            depth_test,
            write_depth: false,
            motion: false,
            pull: false,
        };
        let mut sorted = vec![
            BucketKey {
                layer: 0,
                priority: 4,
                pipeline: pipeline(5, 2, true),
                texture: 1,
                tile: false,
            },
            BucketKey {
                layer: 0,
                priority: 1,
                pipeline: pipeline(5, 2, true),
                texture: 0,
                tile: false,
            },
            BucketKey {
                layer: 1,
                priority: 1,
                pipeline: pipeline(5, 2, true),
                texture: 2,
                tile: false,
            },
        ];
        sorted.sort_by(|a, b| {
            a.layer
                .cmp(&b.layer)
                // Depth writers establish the buffer the blended sheets are
                // tested against, so within a layer they go first whatever the
                // authored `Priority` says: a model drawn after the sheet it
                // stands in front of would otherwise be painted over.
                .then_with(|| b.pipeline.write_depth.cmp(&a.pipeline.write_depth))
                .then_with(|| a.priority.cmp(&b.priority))
                .then_with(|| a.pipeline.depth_test.cmp(&b.pipeline.depth_test).reverse())
                .then_with(|| a.pipeline.source.cmp(&b.pipeline.source))
                .then_with(|| a.pipeline.destination.cmp(&b.pipeline.destination))
                .then_with(|| a.texture.cmp(&b.texture))
                .then_with(|| a.tile.cmp(&b.tile))
        });
        assert_eq!(
            sorted[0].texture, 0,
            "priority 1 inside layer 0 draws before priority 4"
        );
        assert_eq!(sorted[1].texture, 1);
        // Layer still dominates: a priority-1 element in layer 1 comes last.
        assert_eq!(sorted[2].texture, 2);
    }

    /// A model slot is a skin draw, not a quad slot, so element 160's `WriteZ`
    /// decides whether it writes depth — and a writer has to draw before the
    /// blended sheets it should occlude, whatever `Priority` it carries. 115 of
    /// the shipped `gfx.pck` models author `WriteZ: 1`; the other 332 (131
    /// authored `0`, 201 older than the key) keep `A3DGFXModel`'s constructor
    /// value of false and write nothing.
    #[test]
    fn a_model_that_writes_depth_draws_before_the_sheets_in_its_layer() {
        let model = PipelineKey {
            source: 5,
            destination: 2,
            depth_test: true,
            write_depth: true,
            motion: false,
            pull: false,
        };
        let sheet = PipelineKey {
            source: 5,
            destination: 2,
            depth_test: true,
            write_depth: false,
            motion: false,
            pull: false,
        };
        let mut sorted = vec![
            BucketKey {
                layer: 0,
                priority: 1,
                pipeline: sheet,
                texture: 0,
                tile: false,
            },
            BucketKey {
                layer: 0,
                priority: 4,
                pipeline: model,
                texture: 1,
                tile: false,
            },
            BucketKey {
                layer: 1,
                priority: 1,
                pipeline: model,
                texture: 2,
                tile: false,
            },
        ];
        sorted.sort_by(|a, b| {
            a.layer
                .cmp(&b.layer)
                .then_with(|| b.pipeline.write_depth.cmp(&a.pipeline.write_depth))
                .then_with(|| a.priority.cmp(&b.priority))
                .then_with(|| a.pipeline.depth_test.cmp(&b.pipeline.depth_test).reverse())
                .then_with(|| a.pipeline.source.cmp(&b.pipeline.source))
                .then_with(|| a.pipeline.destination.cmp(&b.pipeline.destination))
                .then_with(|| a.texture.cmp(&b.texture))
                .then_with(|| a.tile.cmp(&b.tile))
        });
        assert_eq!(
            sorted[0].texture, 1,
            "the depth writer goes first even at priority 4"
        );
        assert_eq!(sorted[1].texture, 0);
        assert_eq!(sorted[2].texture, 2);
        // A writer and a non-writer must not share a pipeline: the state differs.
        assert_ne!(sorted[0].pipeline, sorted[1].pipeline);
    }
}
