//! Offscreen item-model preview. The target is independent of the world depth
//! buffer and uses an unmirrored, reversed-depth camera (screen right is world right).
use super::archive::LibrarianAssets;
use crate::{
    model_asset::ModelAsset,
    model_draw_gpu::{Draw, Frame},
    model_material::Lighting,
};
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashMap;

// The model shader blends encoded colors; the window surface may be sRGB.
const PREVIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

// GFX can contain many independently animated elements. This intentionally
// extracts only the first embedded skin model; it is not a GFX renderer.
fn effect_model_paths(text: &str) -> Vec<String> {
    let mut kind = "";
    let mut paths = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("GFXELEMENTID:") {
            kind = value.trim();
        } else if kind == "160" {
            if let Some(value) = line.strip_prefix("ModelPath:") {
                let path = crate::ecmodel::normalize(value);
                if !path.is_empty()
                    && path.ends_with(".smd")
                    && !path
                        .split('/')
                        .any(|part| part == "." || part == ".." || part.contains(':'))
                {
                    paths.push(format!("gfx/models/{path}"));
                }
            }
        }
    }
    paths
}

fn load_effect_model(
    assets: &mut LibrarianAssets,
    asset: &ModelAsset,
) -> Result<ModelAsset, String> {
    let mut errors = Vec::new();
    for gfx in asset
        .descriptor
        .events
        .iter()
        .filter_map(|event| event.gfx_path())
    {
        let gfx = crate::ecmodel::normalize(&gfx);
        if gfx
            .split('/')
            .any(|part| part == "." || part == ".." || part.contains(':'))
        {
            continue;
        }
        let path = if gfx.starts_with("gfx/") {
            gfx
        } else {
            format!("gfx/{gfx}")
        };
        let data = match assets.read_model_resource(&path) {
            Ok(data) => data,
            Err(error) => {
                errors.push(error);
                continue;
            }
        };
        let (text, _, bad) = encoding_rs::GBK.decode(&data);
        if bad {
            errors.push(format!("{path}: invalid GBK GFX"));
            continue;
        }
        for model in effect_model_paths(&text) {
            let result = (|| {
                let smd = crate::ecmodel::parse_smd(&assets.read_model_resource(&model)?)?;
                let parent = model.rsplit_once('/').map_or("", |v| v.0);
                let relative = |value: &str| {
                    let path = crate::ecmodel::normalize(value);
                    if path.starts_with("gfx/") || path.starts_with("models/") {
                        path
                    } else {
                        format!("{parent}/{path}")
                    }
                };
                let skeleton = relative(&smd.skeleton);
                let skins: Vec<_> = smd.skins.iter().map(|p| relative(p)).collect();
                ModelAsset::load_static_skins_with(&skeleton, &skins, |p| {
                    assets.read_model_resource(p)
                })
            })();
            match result {
                Ok(model) => return Ok(model),
                Err(error) => errors.push(error),
            }
        }
    }
    Err(format!(
        "Effect-only model has no supported embedded GFX model{}",
        if errors.is_empty() {
            String::new()
        } else {
            format!(": {}", errors.join("; "))
        }
    ))
}

// The client reflection replacement uses R_ texture alpha as a specular
// mask, not opacity. Other texture names retain their authored opacity.
fn apply_reflect_alpha(asset: &mut ModelAsset) {
    for (skin_index, skin) in asset.skins.iter().enumerate() {
        for (mesh_index, mesh) in skin.data.meshes.iter().enumerate() {
            let reflect = usize::try_from(mesh.texture)
                .ok()
                .and_then(|index| skin.data.textures.get(index))
                .and_then(|path| path.rsplit(['/', '\\']).next())
                .is_some_and(|name| name.to_ascii_lowercase().starts_with("r_"));
            if reflect {
                asset.diffuse_alpha_meshes.insert((skin_index, mesh_index));
            }
        }
    }
}

fn apply_preview_dye(asset: &mut ModelAsset, color: [u8; 3]) {
    let argb = 0xff00_0000
        | (u32::from(color[0]) << 16)
        | (u32::from(color[1]) << 8)
        | u32::from(color[2]);
    for (skin, data) in asset.skins.iter().enumerate() {
        for mesh in 0..data.data.meshes.len() {
            asset.mesh_tints.insert((skin, mesh), argb);
        }
    }
}

/// Pointer drags move the view: the orbit angle or the look-at point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drag {
    Orbit,
    Pan,
}

/// Right-button drags (or Shift+left) pan; plain left drags orbit. Dragging
/// on the preview is otherwise ignored.
pub fn drag_mode(response: &egui::Response, shift: bool) -> Option<Drag> {
    if !response.dragged() {
        return None;
    }
    Some(
        if response.dragged_by(egui::PointerButton::Secondary) || shift {
            Drag::Pan
        } else {
            Drag::Orbit
        },
    )
}

/// Moves the look-at point so the model follows the pointer.
pub fn pan_offset(yaw: f32, radius: f32, zoom: f32, delta: egui::Vec2) -> Vec3 {
    let right = Vec3::new(yaw.cos(), 0., -yaw.sin());
    (-right * delta.x + Vec3::Y * delta.y) * radius * zoom * 0.004
}

/// Dragging right turns the model so its front follows the pointer.
pub fn orbit_yaw(yaw: f32, horizontal_drag: f32) -> f32 {
    yaw + horizontal_drag * 0.01
}

pub fn orbit_pitch(pitch: f32, vertical_drag: f32) -> f32 {
    (pitch + vertical_drag * 0.01).clamp(-1.45, 1.45)
}

fn animation_index(allowed: bool, action: usize) -> Option<usize> {
    allowed.then_some(action)
}

fn action_time(start: f32, end: f32, fps: i32, elapsed: f32) -> f32 {
    let fps = fps.max(1) as f32;
    let duration = (end - start) / fps;
    if duration <= 0.0 {
        start / fps
    } else {
        start / fps + elapsed % duration
    }
}

// SMD action identifiers are internal Chinese names, not translated item data.
// Keep unrecognized names identifiable without pretending to translate them.
pub fn action_label(name: &str, index: usize) -> String {
    let mut parts = Vec::new();
    let mut unknown = false;
    for word in name.split('_') {
        let translated = match word {
            "ok" => "Idle pose",
            "通用" => "General",
            "站立" => "Stand",
            "战斗站立" => "Combat stance",
            "行走" => "Walk",
            "奔跑" => "Run",
            "双手长" => "Two-handed long",
            "双手短" => "Two-handed short",
            "单手短" => "One-handed short",
            "空拳" => "Unarmed",
            "绑定" => "Bound",
            "骑乘" => "Mounted",
            "吟唱" => "Cast preparation",
            "吟唱循环" => "Casting loop",
            "施放起" => "Cast start",
            "施放落" => "Cast finish",
            "施放" => "Cast",
            "打坐" => "Meditate",
            "打坐循环" => "Meditation loop",
            "打坐站起" => "Stand up",
            "被击倒" => "Knockdown",
            "被击退" => "Knockback",
            "地面死亡" => "Death",
            "地面死亡循环" => "Death loop",
            "倒地循环" => "Prone loop",
            "防御" => "Defend",
            "防御循环" => "Defense loop",
            "复活" => "Revive",
            "起跳" => "Jump",
            "跳跃空中循环" => "Jump loop",
            "跳跃落地" => "Land",
            "回城" => "Return to town",
            "回城循环" => "Return to town loop",
            "捡东西" => "Pick up",
            "伸懒腰" => "Stretch",
            "四处张望" => "Look around",
            "普通攻击1" => "Attack 1",
            "普通攻击2" => "Attack 2",
            "普通攻击3" => "Attack 3",
            "普通攻击4" => "Attack 4",
            _ if word.is_ascii() => word,
            _ => {
                unknown = true;
                continue;
            }
        };
        if !translated.is_empty() {
            parts.push(translated);
        }
    }
    if unknown {
        parts.insert(0, "Untranslated action");
    }
    if parts.is_empty() {
        return format!("Action {}", index + 1);
    }
    if unknown {
        format!("{} ({})", parts.join(" · "), index + 1)
    } else {
        parts.join(" · ")
    }
}

pub struct Target {
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    #[cfg(test)]
    color: wgpu::Texture,
    #[cfg(test)]
    depth: wgpu::Texture,
    pub texture_id: egui::TextureId,
}
impl Target {
    #[cfg(test)]
    pub(super) fn pixels(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 512 * 512 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(512 * 4),
                    rows_per_image: Some(512),
                },
            },
            wgpu::Extent3d {
                width: 512,
                height: 512,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("map preview");
        let data = slice.get_mapped_range().to_vec();
        data
    }
    pub fn new(device: &wgpu::Device, renderer: &mut egui_wgpu::Renderer) -> Self {
        let texture = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 512,
                    height: 512,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: if format == PREVIEW_FORMAT {
                    &[wgpu::TextureFormat::Rgba8UnormSrgb]
                } else {
                    &[]
                },
            })
        };
        let color = texture(
            "Librarian preview",
            PREVIEW_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let depth = texture(
            "Librarian preview depth",
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let texture_id = renderer.register_native_texture(
            device,
            // Model blending writes encoded colors to UNORM; egui expects an
            // sRGB-sampling view and performs its own display conversion.
            &color.create_view(&wgpu::TextureViewDescriptor {
                format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                ..Default::default()
            }),
            wgpu::FilterMode::Linear,
        );
        Self {
            color_view: color.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            #[cfg(test)]
            color,
            #[cfg(test)]
            depth,
            texture_id,
        }
    }
    pub fn pass<'a>(&'a self, encoder: &'a mut wgpu::CommandEncoder) -> wgpu::RenderPass<'a> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Librarian preview"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.18,
                        g: 0.21,
                        b: 0.25,
                        a: 1.,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        })
    }
}
const BMD_PREVIEW_SIDE: u32 = 512;
const BMD_PREVIEW_TEXTURE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct BmdPreviewVertex {
    position: Vec3,
    normal: Vec3,
    color: Vec3,
    uv: Vec2,
}

struct BmdPreviewTriangle {
    indices: [usize; 3],
    texture: Option<usize>,
}

struct BmdPreviewTexture {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
}
impl BmdPreviewTexture {
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        if self.width == 0
            || self.height == 0
            || self.rgba.len() != self.width.saturating_mul(self.height).saturating_mul(4)
        {
            return [1.0; 4];
        }
        // Malformed BMD UVs must not propagate NaNs into raster coordinates.
        let u = if u.is_finite() { u.rem_euclid(1.0) } else { 0.0 };
        let v = if v.is_finite() { v.rem_euclid(1.0) } else { 0.0 };
        let wrap = |value: i32, size: usize| value.rem_euclid(size as i32) as usize;
        let x = u * self.width as f32 - 0.5;
        let y = v * self.height as f32 - 0.5;
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let tx = x - x.floor();
        let ty = y - y.floor();
        let texel = |x: i32, y: i32| {
            let offset = (wrap(y, self.height) * self.width + wrap(x, self.width)) * 4;
            [
                self.rgba[offset] as f32 / 255.0,
                self.rgba[offset + 1] as f32 / 255.0,
                self.rgba[offset + 2] as f32 / 255.0,
                self.rgba[offset + 3] as f32 / 255.0,
            ]
        };
        let a = texel(x0, y0);
        let b = texel(x0 + 1, y0);
        let c = texel(x0, y0 + 1);
        let d = texel(x0 + 1, y0 + 1);
        let mut result = [0.0; 4];
        for channel in 0..4 {
            let top = a[channel] + (b[channel] - a[channel]) * tx;
            let bottom = c[channel] + (d[channel] - c[channel]) * tx;
            result[channel] = top + (bottom - top) * ty;
        }
        result
    }
}

/// BMD geometry preview with its authored diffuse textures. It uses the same
/// client archive reader and image decoders as model rendering; the native
/// world placement still goes through the baked-scenery material/lighting path.
pub struct BmdPreview {
    pub path: String,
    texture: wgpu::Texture,
    pub texture_id: egui::TextureId,
    vertices: Vec<BmdPreviewVertex>,
    triangles: Vec<BmdPreviewTriangle>,
    textures: Vec<BmdPreviewTexture>,
    texture_warnings: Vec<String>,
    center: Vec3,
    radius: f32,
    bounds_min: Vec3,
    bounds_max: Vec3,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    pan: egui::Vec2,
    dirty: bool,
}
impl BmdPreview {
    pub fn from_model(
        device: &wgpu::Device,
        renderer: &mut egui_wgpu::Renderer,
        path: String,
        model: &crate::bmd::Model,
        assets: &mut super::archive::LibrarianAssets,
    ) -> Result<Self, String> {
        let identity = crate::scene::Ornament {
            export_id: 0,
            offset: 0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0],
            extra: 0,
            path: path.clone(),
            map_id: String::new(),
        };
        let mut vertices = Vec::new();
        let mut valid_vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut textures = Vec::<BmdPreviewTexture>::new();
        let mut texture_indices = HashMap::<String, Option<usize>>::new();
        let mut texture_warnings = Vec::new();
        let mut texture_bytes = 0usize;
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for mesh in &model.meshes {
            let base = vertices.len();
            let material = mesh.material.as_ref().map(|material| material.diffuse);
            // PCK keys are case-insensitive; normalize the cache key too so
            // differently-cased mesh references share one decoded preview image.
            let texture_key = super::archive::normalize_archive_path(&mesh.texture);
            let texture_index = if texture_key.is_empty() || texture_key.len() <= 4 {
                None
            } else if let Some(index) = texture_indices.get(&texture_key) {
                *index
            } else {
                let decoded = assets
                    .read_bmd_texture(&texture_key)
                    .and_then(|bytes| crate::model_texture_gpu::decode_preview_rgba(&bytes));
                let index = match decoded {
                    Ok(image) => {
                        let (width, height) = image.dimensions();
                        if width == 0 || height == 0 {
                            texture_warnings
                                .push(format!("{texture_key}: image has zero dimensions"));
                            None
                        } else {
                            let byte_len = image.as_raw().len();
                            if texture_bytes.saturating_add(byte_len)
                                > BMD_PREVIEW_TEXTURE_BUDGET_BYTES
                            {
                                texture_warnings.push(format!(
                                    "{texture_key}: skipped because the preview texture budget ({} MiB) is full",
                                    BMD_PREVIEW_TEXTURE_BUDGET_BYTES / (1024 * 1024)
                                ));
                                None
                            } else {
                                texture_bytes += byte_len;
                                let index = textures.len();
                                textures.push(BmdPreviewTexture {
                                    width: width as usize,
                                    height: height as usize,
                                    rgba: image.into_raw(),
                                });
                                Some(index)
                            }
                        }
                    }
                    Err(error) => {
                        texture_warnings.push(format!("{texture_key}: {error}"));
                        None
                    }
                };
                texture_indices.insert(texture_key.clone(), index);
                index
            };
            for source in &mesh.vertices {
                let (position, normal) =
                    crate::gpu::editor_bmd_vertex_transform(model, &identity, source, [1.0; 3]);
                if !position.is_finite() || !normal.is_finite() {
                    vertices.push(BmdPreviewVertex {
                        position: Vec3::ZERO,
                        normal: Vec3::Y,
                        color: Vec3::ZERO,
                        uv: Vec2::ZERO,
                    });
                    valid_vertices.push(false);
                    continue;
                }
                min = min.min(position);
                max = max.max(position);
                let packed = if source.day_diffuse != 0 {
                    source.day_diffuse
                } else if source.diffuse != 0 {
                    source.diffuse
                } else {
                    u32::MAX
                };
                let mut color = Vec3::new(
                    ((packed >> 16) & 0xff) as f32 / 255.0,
                    ((packed >> 8) & 0xff) as f32 / 255.0,
                    (packed & 0xff) as f32 / 255.0,
                );
                if let Some(diffuse) =
                    material.filter(|diffuse| diffuse.iter().all(|value| value.is_finite()))
                {
                    color *= Vec3::new(diffuse[0], diffuse[1], diffuse[2]).max(Vec3::ZERO);
                }
                vertices.push(BmdPreviewVertex {
                    position,
                    normal: if normal.length_squared() > 1.0e-8 {
                        normal.normalize()
                    } else {
                        Vec3::Y
                    },
                    color,
                    uv: Vec2::from_array(source.uv),
                });
                valid_vertices.push(true);
            }
            for face in mesh.indices.chunks_exact(3) {
                let a = face[0] as usize;
                let b = face[1] as usize;
                let c = face[2] as usize;
                if a < mesh.vertices.len()
                    && b < mesh.vertices.len()
                    && c < mesh.vertices.len()
                    && valid_vertices[base + a]
                    && valid_vertices[base + b]
                    && valid_vertices[base + c]
                {
                    triangles.push(BmdPreviewTriangle {
                        indices: [base + a, base + b, base + c],
                        texture: texture_index,
                    });
                }
            }
        }
        if vertices.is_empty() || triangles.is_empty() || !min.is_finite() || !max.is_finite() {
            return Err("BMD contains no finite indexed triangles for 3D preview".into());
        }
        let center = (min + max) * 0.5;
        let radius = ((max - min).length() * 0.5).max(0.1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Architect BMD geometry preview"),
            size: wgpu::Extent3d {
                width: BMD_PREVIEW_SIDE,
                height: BMD_PREVIEW_SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PREVIEW_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            ..Default::default()
        });
        let texture_id = renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear);
        Ok(Self {
            path,
            texture,
            texture_id,
            vertices,
            triangles,
            textures,
            texture_warnings,
            center,
            radius,
            bounds_min: min,
            bounds_max: max,
            yaw: 0.65,
            pitch: 0.2,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            dirty: true,
        })
    }

    pub fn model_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min.to_array(), self.bounds_max.to_array())
    }

    pub fn texture_status(&self) -> String {
        let textured_triangles = self
            .triangles
            .iter()
            .filter(|triangle| triangle.texture.is_some())
            .count();
        if self.texture_warnings.is_empty() {
            format!(
                "Diffuse textures loaded: {} · textured triangles: {textured_triangles}",
                self.textures.len()
            )
        } else {
            format!(
                "Diffuse textures loaded: {} · {} missing/unsupported",
                self.textures.len(),
                self.texture_warnings.len()
            )
        }
    }

    pub fn texture_warnings(&self) -> &[String] {
        &self.texture_warnings
    }

    /// Rasterize a small, shaded turntable view only when the camera changes.
    /// The texture is reused while the preview is idle, so it has no per-frame
    /// GPU allocations and does not rebuild the main world scenery atlas.
    pub fn prepare(&mut self, queue: &wgpu::Queue) {
        if !self.dirty {
            return;
        }
        let side = BMD_PREVIEW_SIDE as usize;
        let mut pixels = vec![0u8; side * side * 4];
        let mut depth = vec![f32::INFINITY; side * side];
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.copy_from_slice(&[29, 34, 43, 255]);
        }
        let rotation =
            glam::Quat::from_rotation_y(self.yaw) * glam::Quat::from_rotation_x(self.pitch);
        let distance = self.radius * 3.2 / self.zoom.clamp(0.3, 2.8);
        let focal = side as f32 * 1.12;
        let center = side as f32 * 0.5;
        let pan_scale = self.radius * 2.0 / side as f32;
        let pan = Vec3::new(self.pan.x * pan_scale, -self.pan.y * pan_scale, 0.0);
        let light = Vec3::new(-0.45, 0.78, 0.42).normalize();
        let projected = |vertex: BmdPreviewVertex| {
            let position = rotation * (vertex.position - self.center) + pan;
            let z = distance - position.z;
            if !z.is_finite() || z <= 0.01 {
                return None;
            }
            Some((
                egui::pos2(
                    center + position.x * focal / z,
                    center - position.y * focal / z,
                ),
                z,
                rotation * vertex.normal,
                vertex.color,
                vertex.uv,
            ))
        };
        for triangle in &self.triangles {
            let Some(a) = projected(self.vertices[triangle.indices[0]]) else {
                continue;
            };
            let Some(b) = projected(self.vertices[triangle.indices[1]]) else {
                continue;
            };
            let Some(c) = projected(self.vertices[triangle.indices[2]]) else {
                continue;
            };
            let area = (b.0.x - a.0.x) * (c.0.y - a.0.y) - (b.0.y - a.0.y) * (c.0.x - a.0.x);
            if !area.is_finite() || area.abs() < 1.0e-5 {
                continue;
            }
            let min_x = a.0.x.min(b.0.x).min(c.0.x).floor().max(0.0) as usize;
            let max_x = a.0.x.max(b.0.x).max(c.0.x).ceil().min((side - 1) as f32) as usize;
            let min_y = a.0.y.min(b.0.y).min(c.0.y).floor().max(0.0) as usize;
            let max_y = a.0.y.max(b.0.y).max(c.0.y).ceil().min((side - 1) as f32) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let inverse_area = 1.0 / area;
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let point_x = x as f32 + 0.5;
                    let point_y = y as f32 + 0.5;
                    let wa = ((b.0.y - c.0.y) * (point_x - c.0.x)
                        + (c.0.x - b.0.x) * (point_y - c.0.y))
                        * inverse_area;
                    let wb = ((c.0.y - a.0.y) * (point_x - c.0.x)
                        + (a.0.x - c.0.x) * (point_y - c.0.y))
                        * inverse_area;
                    let wc = 1.0 - wa - wb;
                    if wa < -1.0e-4 || wb < -1.0e-4 || wc < -1.0e-4 {
                        continue;
                    }
                    let z = wa * a.1 + wb * b.1 + wc * c.1;
                    let offset = y * side + x;
                    if z >= depth[offset] {
                        continue;
                    }
                    let reciprocal_depth = wa / a.1 + wb / b.1 + wc / c.1;
                    if !reciprocal_depth.is_finite() || reciprocal_depth <= 0.0 {
                        continue;
                    }
                    let uv =
                        (a.4 * (wa / a.1) + b.4 * (wb / b.1) + c.4 * (wc / c.1)) / reciprocal_depth;
                    let texel = triangle
                        .texture
                        .and_then(|index| self.textures.get(index))
                        .map(|texture| texture.sample(uv.x, uv.y))
                        .unwrap_or([1.0; 4]);
                    if texel[3] <= 0.005 {
                        continue;
                    }
                    depth[offset] = z;
                    let normal = (a.2 * wa + b.2 * wb + c.2 * wc).normalize_or_zero();
                    let diffuse = (normal.dot(light).max(0.0) * 0.78 + 0.22).clamp(0.0, 1.0);
                    let vertex_color = (a.3 * wa + b.3 * wb + c.3 * wc) * diffuse;
                    let color = vertex_color * Vec3::new(texel[0], texel[1], texel[2]);
                    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let pixel = &mut pixels[offset * 4..offset * 4 + 4];
                    let alpha = texel[3].clamp(0.0, 1.0);
                    let background = Vec3::new(
                        pixel[0] as f32 / 255.0,
                        pixel[1] as f32 / 255.0,
                        pixel[2] as f32 / 255.0,
                    );
                    let composited = color * alpha + background * (1.0 - alpha);
                    pixel.copy_from_slice(&[
                        byte(composited.x),
                        byte(composited.y),
                        byte(composited.z),
                        255,
                    ]);
                }
            }
        }
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(BMD_PREVIEW_SIDE * 4),
                rows_per_image: Some(BMD_PREVIEW_SIDE),
            },
            wgpu::Extent3d {
                width: BMD_PREVIEW_SIDE,
                height: BMD_PREVIEW_SIDE,
                depth_or_array_layers: 1,
            },
        );
        self.dirty = false;
    }

    pub fn show_interactive(&mut self, ui: &mut egui::Ui, size: egui::Vec2) -> egui::Response {
        let response =
            ui.add(egui::Image::new((self.texture_id, size)).sense(egui::Sense::click_and_drag()));
        if let Some(mode) = drag_mode(&response, ui.input(|input| input.modifiers.shift)) {
            let delta = ui.input(|input| input.pointer.delta());
            match mode {
                Drag::Pan => self.pan += delta,
                Drag::Orbit => {
                    self.yaw = orbit_yaw(self.yaw, delta.x);
                    self.pitch = orbit_pitch(self.pitch, delta.y);
                }
            }
            self.dirty = true;
        }
        if response.hovered() {
            let wheel = ui.input(|input| input.smooth_scroll_delta.y);
            if wheel.abs() > f32::EPSILON {
                self.zoom = (self.zoom * (-wheel * 0.002).exp()).clamp(0.3, 2.8);
                self.dirty = true;
            }
        }
        response
    }
}

pub struct Preview {
    pub target: Target,
    asset: Option<ModelAsset>,
    draw: Option<Draw>,
    loaded_path: String,
    pub error: Option<String>,
    pub warnings: Vec<String>,
    pub animation_error: Option<String>,
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub turntable: bool,
    pub flip_vertical: bool,
    pub playing: bool,
    center: Vec3,
    pub pan: Vec3,
    radius: f32,
    bounds_min: Vec3,
    bounds_max: Vec3,
    updated: std::time::Instant,
    elapsed: f32,
    pub action: usize,
    /// Combined scene action to start on once a model loads. The client asks a
    /// scene NPC for `站立` and falls back to `休闲`; leaving this empty keeps
    /// the first clip, which is what an item preview wants.
    pub idle_action: Option<String>,
}
impl Preview {
    pub fn new(
        device: &wgpu::Device,
        renderer: &mut egui_wgpu::Renderer,
        _format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            target: Target::new(device, renderer),
            asset: None,
            draw: None,
            loaded_path: String::new(),
            error: Some("Select an item with a supported model.".into()),
            warnings: Vec::new(),
            animation_error: None,
            // Player meshes face toward negative Z; start on their front.
            yaw: std::f32::consts::PI + 0.6,
            pitch: 0.2,
            zoom: 1.,
            turntable: false,
            flip_vertical: false,
            playing: true,
            center: Vec3::ZERO,
            pan: Vec3::ZERO,
            radius: 1.,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            updated: std::time::Instant::now(),
            elapsed: 0.,
            action: 0,
            idle_action: None,
        }
    }
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _format: wgpu::TextureFormat,
        assets: &mut LibrarianAssets,
        path: &str,
        dye: Option<[u8; 3]>,
        allow_animation: bool,
    ) {
        if self.loaded_path != path {
            self.loaded_path = path.to_owned();
            self.asset = None;
            self.draw = None;
            self.error = None;
            self.warnings.clear();
            self.animation_error = None;
            if path.is_empty() || path == "0" {
                self.error = Some("No model is referenced by this item.".into());
            } else {
                let path = if path.starts_with("worn:")
                    || path.starts_with("hair:")
                    || path.starts_with("models/")
                {
                    path.to_owned()
                } else {
                    format!("models/{path}")
                };
                let result = if let Some(hair) = path.strip_prefix("hair:") {
                    load_hair(assets, hair).map(|asset| (asset, Vec::new()))
                } else if let Some(worn) = path.strip_prefix("worn:") {
                    load_worn(assets, worn).map(|asset| (asset, Vec::new()))
                } else if path.ends_with(".ecm") {
                    ModelAsset::load_unique_with(&path, |p| assets.read_model_resource(p))
                } else if path.ends_with(".smd") {
                    assets
                        .read_model_resource(&path)
                        .and_then(|bytes| crate::ecmodel::parse_smd(&bytes))
                        .and_then(|smd| {
                            let relative = |p: &str| {
                                let p = crate::ecmodel::normalize(p);
                                if p.starts_with("models/") {
                                    p
                                } else {
                                    format!("{}/{}", path.rsplit_once('/').map_or("", |v| v.0), p)
                                }
                            };
                            let skeleton = relative(&smd.skeleton);
                            let skins: Vec<_> = smd.skins.iter().map(|p| relative(p)).collect();
                            ModelAsset::load_static_skins_with(&skeleton, &skins, |p| {
                                assets.read_model_resource(p)
                            })
                            .map(|asset| (asset, Vec::new()))
                        })
                } else {
                    Err("This item does not reference a supported ECM or SMD model.".into())
                };
                match result.and_then(|(mut asset, mut warnings)| {
                    apply_reflect_alpha(&mut asset);
                    let (mut poses, mut approximate) = preview_pose(&asset, None)?;
                    if poses.iter().flat_map(|mesh| &mesh.vertices).next().is_none()
                        && asset.descriptor.events.iter().any(|event| event.gfx_path().is_some())
                    {
                        asset = load_effect_model(assets, &asset)?;
                        apply_reflect_alpha(&mut asset);
                        (poses, approximate) = preview_pose(&asset, None)?;
                        warnings.push("Partial GFX preview: first embedded model only, in bind pose; effects, animation and GFX transforms are omitted.".into());
                    }
                    if approximate {
                        warnings.push("Approximate preview: skeleton reflection or constraints are not applied.".into());
                    }
                    let mut min = Vec3::splat(f32::INFINITY);
                    let mut max = Vec3::splat(f32::NEG_INFINITY);
                    for vertex in poses.iter().flat_map(|mesh| &mesh.vertices) {
                        let p = Vec3::from_array(vertex.position);
                        if p.is_finite() {
                            min = min.min(p);
                            max = max.max(p);
                        }
                    }
                    if !min.is_finite() || !max.is_finite() {
                        if asset.descriptor.events.iter().any(|event| event.gfx_path().is_some()) {
                            return Err("This effect-only model has no finite preview geometry.".into());
                        }
                        return Err("Model contains no finite geometry".into());
                    }
                    self.center = (min + max) * 0.5;
                    self.bounds_min = min;
                    self.bounds_max = max;
                    self.pan = Vec3::ZERO;
                    self.radius = ((max - min).length() * 0.5).max(0.1);
                    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                        label: Some("Librarian model sampler"),
                        address_mode_u: wgpu::AddressMode::Repeat,
                        address_mode_v: wgpu::AddressMode::Repeat,
                        mag_filter: wgpu::FilterMode::Linear,
                        min_filter: wgpu::FilterMode::Linear,
                        mipmap_filter: wgpu::FilterMode::Linear,
                        ..Default::default()
                    });
                    let draw = Draw::new(
                        device,
                        queue,
                        PREVIEW_FORMAT,
                        Some((
                            wgpu::TextureFormat::Depth32Float,
                            wgpu::CompareFunction::Greater,
                        )),
                        true,
                        &sampler,
                        &asset,
                        &poses,
                        self.frame(),
                        |p| assets.read_model_resource(p),
                    )?;
                    Ok((asset, draw, warnings))
                }) {
                    Ok((asset, draw, warnings)) => {
                        // A combined scene action names the base clip that
                        // should play; without one the first clip stays.
                        let idle = self.idle_action.as_deref().and_then(|requested| {
                            let combined = asset.descriptor.scene_action(requested)?;
                            let base = asset
                                .descriptor
                                .actions
                                .get(combined)?
                                .bases
                                .first()?
                                .name
                                .clone();
                            asset
                                .model
                                .actions
                                .iter()
                                .position(|action| action.name == base)
                        });
                        self.warnings = warnings;
                        self.asset = Some(asset);
                        self.draw = Some(draw);
                        self.elapsed = 0.;
                        self.action = idle.unwrap_or(0);
                    }
                    Err(error) => self.error = Some(error),
                }
            }
        }
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.updated).as_secs_f32().min(0.1);
        self.updated = now;
        if self.turntable {
            self.yaw += 0.6 * dt;
        }
        if self.playing && allow_animation {
            self.elapsed += dt;
        }
        if let Some(color) = dye {
            if let Some(asset) = &mut self.asset {
                apply_preview_dye(asset, color);
            }
        }
        if let (Some(asset), Some(draw)) = (&self.asset, &self.draw) {
            let poses = if let Some(clip) = animation_index(allow_animation, self.action)
                .and_then(|index| asset.model.actions.get(index))
            {
                let fps = clip
                    .fps
                    .filter(|fps| *fps > 0)
                    .unwrap_or(asset.skeleton.fps)
                    .max(1) as f32;
                let time = action_time(clip.start, clip.end, fps as i32, self.elapsed);
                match preview_pose(asset, Some((self.action, time))) {
                    Ok((poses, _)) => {
                        self.animation_error = None;
                        Ok(poses)
                    }
                    Err(error) => {
                        self.animation_error = Some(format!(
                            "Animation unavailable: {error}; showing bind pose."
                        ));
                        preview_pose(asset, None).map(|(poses, _)| poses)
                    }
                }
            } else {
                self.animation_error = None;
                preview_pose(asset, None).map(|(poses, _)| poses)
            };
            match poses {
                Ok(poses) => {
                    if let Err(error) = draw.update(queue, asset, &poses, self.frame()) {
                        self.animation_error = Some(format!("Preview update failed: {error}"));
                    }
                }
                Err(error) => self.animation_error = Some(format!("Preview pose failed: {error}")),
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = self.target.pass(&mut encoder);
            if let Some(draw) = &self.draw {
                draw.draw(&mut pass);
            }
        }
        queue.submit(Some(encoder.finish()));
    }
    /// Local-space geometry bounds from the currently loaded client mesh.
    /// These are used by Architect for selection outlines, not guessed object sizes.
    pub fn model_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        self.asset
            .as_ref()
            .map(|_| (self.bounds_min.to_array(), self.bounds_max.to_array()))
    }

    /// Draw an interactive preview for compact asset-browser popups.
    /// Left-drag orbits, Shift+left-drag pans, and the wheel zooms while the
    /// pointer is over the image. The response is returned so the owning
    /// floating window can keep the hovered asset alive as the pointer moves
    /// from the file list into this preview.
    pub fn show_interactive(&mut self, ui: &mut egui::Ui, size: egui::Vec2) -> egui::Response {
        let response = if let Some(error) = &self.error {
            ui.colored_label(egui::Color32::LIGHT_RED, error)
        } else {
            ui.add(
                egui::Image::new((self.target.texture_id, size))
                    .sense(egui::Sense::click_and_drag()),
            )
        };
        let shift = ui.input(|input| input.modifiers.shift);
        if let Some(mode) = drag_mode(&response, shift) {
            let delta = ui.input(|input| input.pointer.delta());
            match mode {
                Drag::Pan => self.pan_by(delta),
                Drag::Orbit => {
                    self.yaw = orbit_yaw(self.yaw, delta.x);
                    self.pitch = orbit_pitch(self.pitch, delta.y);
                }
            }
        }
        if response.hovered() {
            let wheel = ui.input(|input| input.smooth_scroll_delta.y);
            if wheel.abs() > f32::EPSILON {
                self.zoom = (self.zoom * (-wheel * 0.002).exp()).clamp(0.3, 5.0);
            }
        }
        for warning in &self.warnings {
            ui.label(egui::RichText::new(warning).small().weak());
        }
        if let Some(error) = &self.animation_error {
            ui.label(
                egui::RichText::new(error)
                    .small()
                    .color(egui::Color32::YELLOW),
            );
        }
        response
    }

    /// Draw the offscreen model target inside an egui panel.
    pub fn show(&self, ui: &mut egui::Ui, size: egui::Vec2) {
        if let Some(error) = &self.error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        } else {
            ui.add(egui::Image::new((self.target.texture_id, size)));
        }
        for warning in &self.warnings {
            ui.label(egui::RichText::new(warning).small().weak());
        }
        if let Some(error) = &self.animation_error {
            ui.label(
                egui::RichText::new(error)
                    .small()
                    .color(egui::Color32::YELLOW),
            );
        }
    }
    pub fn select_action(&mut self, action: usize) {
        if self.action != action {
            self.action = action;
            self.elapsed = 0.;
        }
    }
    pub fn action_names(&self) -> Vec<String> {
        self.asset
            .as_ref()
            .map(|asset| {
                asset
                    .model
                    .actions
                    .iter()
                    .map(|action| action.name.clone())
                    .collect()
            })
            .unwrap_or_default()
    }
    pub fn pan_by(&mut self, delta: egui::Vec2) {
        self.pan += pan_offset(self.yaw, self.radius, self.zoom, delta);
    }
    fn frame(&self) -> Frame {
        let matrix = camera_matrix(
            self.center + self.pan,
            self.radius,
            self.zoom,
            self.yaw,
            self.pitch,
        );
        Frame {
            blend_enabled: false,
            matrix: matrix.to_cols_array_2d(),
            lighting: Lighting {
                environment_ambient: [0.6, 0.6, 0.6, 1.],
                additional_ambient: [0.; 4],
                directional_diffuse: [0.7, 0.7, 0.7, 1.],
                point_ambient: [0.; 4],
                point_diffuse: [0.; 4],
                transparency: -1.,
                point_enabled: false,
            },
            direction: [0.3, -0.8, 0.5],
            point_position: [0.; 3],
            attenuation: [0., 0.4, 0.],
            eye_direction: [0., 0., 1.],
            directional_specular: [0.; 4],
            specular_variant: false,
            vertex_fog: 1.,
            fog_color: [0.; 4],
            fog_range: [0.; 4],
            clip_plane: [0.; 4],
            reverse_front: false,
            alpha_compare: 5,
            alpha_reference: 84. / 255.,
            // The librarian preview draws a single model into its own target:
            // there is no world atlas and no upscaler, so no LOD bias.
            lod_bias: 0.,
        }
    }
}

/// The main renderer deliberately rejects controllers it cannot reproduce.
/// A preview may still show the authored local transforms as an explicitly
/// approximate pose, without relaxing the production skeleton evaluator.
fn preview_pose(
    asset: &ModelAsset,
    action: Option<(usize, f32)>,
) -> Result<(Vec<crate::model_asset::PosedMesh>, bool), String> {
    let skeleton = &asset.skeleton;
    let approximate = skeleton.bones.iter().any(|bone| bone.flags != 0)
        || skeleton.joints.iter().any(|joint| joint.class != 15);
    let mut fallback;
    let skeleton = if approximate {
        fallback = skeleton.clone();
        for bone in &mut fallback.bones {
            bone.flags = 0;
        }
        for joint in &mut fallback.joints {
            joint.class = 15;
        }
        &fallback
    } else {
        skeleton
    };
    let tracks = match action {
        None => &[][..],
        Some((index, _)) => match asset
            .tracks
            .get(index)
            .ok_or("model action index out of range")?
        {
            Some(set) => &set.tracks,
            None if !skeleton.embedded_tracks.is_empty() => &skeleton.embedded_tracks,
            None => return Err("action has neither external nor embedded bone tracks".into()),
        },
    };
    let seconds = action.map_or(0., |(_, seconds)| seconds);
    let pose = crate::skeleton_pose::evaluate(skeleton, tracks, seconds, Mat4::IDENTITY)?;
    Ok((asset.meshes_from_pose(&pose)?, approximate))
}

/// Right-handed, unmirrored: a point to the viewer's right is at +X on screen.
pub(super) fn camera_matrix(target: Vec3, radius: f32, zoom: f32, yaw: f32, pitch: f32) -> Mat4 {
    let distance = radius * 3.5 * zoom;
    let eye = target
        + Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        ) * distance;
    let near = (distance * 0.01).max(0.001);
    let far = distance + radius * 10.;
    Mat4::perspective_rh(45f32.to_radians(), 1., far, near) * Mat4::look_at_rh(eye, target, Vec3::Y)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dragging_right_rotates_preview_to_the_right() {
        assert!(orbit_yaw(0.0, 20.0) > 0.0);
        assert!(orbit_yaw(0.0, -20.0) < 0.0);
    }

    #[test]
    fn bmd_preview_texture_sampling_wraps_and_interpolates() {
        let texture = BmdPreviewTexture {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        };
        assert_eq!(texture.sample(0.25, 0.25), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texture.sample(0.75, 0.25), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(texture.sample(1.25, 0.25), [1.0, 0.0, 0.0, 1.0]);
        assert!(texture
            .sample(f32::NAN, f32::INFINITY)
            .iter()
            .all(|channel| channel.is_finite()));
    }

    #[test]
    fn authentic_client_models_when_available() {
        let Ok(root) = std::env::var("PW_LIBRARIAN_ELEMENT_ROOT") else {
            return;
        };
        let mut assets = LibrarianAssets::open(std::path::Path::new(&root));
        let db = super::super::database::Database::parse_v27(&assets.read_elements_data().unwrap())
            .unwrap();
        let weapon = &db.items[*db.by_id.get(&6).expect("weapon 6")];
        let (asset, _) =
            ModelAsset::load_unique_with(&weapon.model, |path| assets.read_model_resource(path))
                .expect("load real weapon model");
        assert!(!preview_pose(&asset, None)
            .expect("weapon bind pose")
            .0
            .is_empty());

        let name =
            db.items
                .iter()
                .filter(|item| item.section == 6)
                .filter_map(|item| item.equipment_name())
                .find(|name| {
                    let path = crate::modules::designer::catalog::Class::Blademaster
                        .equipment_skin(crate::modules::designer::catalog::Gender::Male, name, 0);
                    assets.read_model_resource(&path).is_ok()
                })
                .expect("an armor skin for the male blademaster");
        let worn = load_worn(&mut assets, &format!("0:m:{name}")).expect("load worn armor");
        assert!(!preview_pose(&worn, None)
            .expect("worn bind pose")
            .0
            .is_empty());
        if let Some(action) = worn.model.actions.first() {
            let fps = action
                .fps
                .filter(|v| *v > 0)
                .unwrap_or(worn.skeleton.fps)
                .max(1) as f32;
            preview_pose(&worn, Some((0, action.start / fps))).expect("worn animation pose");
        }
    }

    #[test]
    fn authentic_reflective_weapons_when_available() {
        let Ok(root) = std::env::var("PW_LIBRARIAN_ELEMENT_ROOT") else {
            return;
        };
        let mut assets = LibrarianAssets::open(std::path::Path::new(&root));
        let db = super::super::database::Database::parse_v27(&assets.read_elements_data().unwrap())
            .unwrap();
        for id in [89, 119] {
            let item = &db.items[*db.by_id.get(&id).expect("weapon ID")];
            let (mut asset, _) =
                ModelAsset::load_unique_with(&item.model, |path| assets.read_model_resource(path))
                    .expect("load weapon");
            apply_reflect_alpha(&mut asset);
            assert!(
                !asset.diffuse_alpha_meshes.is_empty(),
                "weapon {id} needs reflective texture alpha"
            );
        }
    }

    #[test]
    fn authentic_client_equipment_variants_when_available() {
        let Ok(root) = std::env::var("PW_LIBRARIAN_ELEMENT_ROOT") else {
            return;
        };
        use crate::modules::designer::catalog::{Class, Gender};
        let mut assets = LibrarianAssets::open(std::path::Path::new(&root));
        let db = super::super::database::Database::parse_v27(&assets.read_elements_data().unwrap())
            .unwrap();
        for class in Class::ALL {
            for gender in Gender::ALL {
                if !class.allows(gender) {
                    continue;
                }
                let name = db
                    .items
                    .iter()
                    .filter(|item| item.section == 6)
                    .filter_map(|item| item.equipment_name())
                    .find(|name| assets.model_exists(&class.equipment_skin(gender, name, 0)))
                    .unwrap_or_else(|| {
                        panic!("no armor skin for {} {}", class.name(), gender.name())
                    });
                let request = format!(
                    "{}:{}:{name}",
                    class.index(),
                    if gender == Gender::Female { "f" } else { "m" }
                );
                let asset = load_worn(&mut assets, &request).unwrap_or_else(|error| {
                    panic!("{} {} {name}: {error}", class.name(), gender.name())
                });
                let poses = preview_pose(&asset, None).expect("equipment bind pose").0;
                assert_eq!(
                    asset.skins.len(),
                    1,
                    "only the equipment skin should be loaded"
                );
                assert!(poses
                    .iter()
                    .any(|pose| pose.skin == 0 && !pose.vertices.is_empty()));
            }
        }
    }

    #[test]
    fn reflect_alpha_and_dye_apply_only_to_expected_meshes() {
        let (mut asset, _) = crate::model_draw_fixture::fixture();
        asset.skins[0].data.textures[0] = "R_club.dds".into();
        apply_reflect_alpha(&mut asset);
        assert!(asset.diffuse_alpha_meshes.contains(&(0, 0)));
        asset.diffuse_alpha_meshes.clear();
        asset.skins[0].data.textures[0] = "rw_club.dds".into();
        apply_reflect_alpha(&mut asset);
        assert!(asset.diffuse_alpha_meshes.is_empty());
        apply_preview_dye(&mut asset, [10, 20, 30]);
        assert_eq!(asset.mesh_tints[&(0, 0)], 0xff0a141e);
    }

    #[test]
    fn drag_directions_follow_pointer_and_weapon_animation_is_disabled() {
        // Panning right moves the model right on screen.
        let delta = pan_offset(0., 1., 1., egui::vec2(10., 0.));
        let before = camera_matrix(Vec3::ZERO, 1., 1., 0., 0.) * Vec3::ZERO.extend(1.);
        let after = camera_matrix(delta, 1., 1., 0., 0.) * Vec3::ZERO.extend(1.);
        assert!(after.x / after.w > before.x / before.w);
        // Dragging right rotates the camera to the right, so the model's
        // front moves left on screen. This is the non-mirrored horizontal drag.
        let front = Vec3::new(0., 0., 1.);
        let screen_x = |yaw: f32| {
            let p = camera_matrix(Vec3::ZERO, 1., 1., yaw, 0.) * front.extend(1.);
            p.x / p.w
        };
        assert!(screen_x(orbit_yaw(0., 10.)) < screen_x(0.));
        assert!(orbit_pitch(0., 10.) > 0.);
        assert_eq!(animation_index(false, 2), None);
        assert_eq!(animation_index(true, 2), Some(2));
    }

    #[test]
    fn static_action_does_not_jitter_and_labels_are_localized() {
        for elapsed in [0.0, 0.0005, 0.01, 2.3] {
            assert_eq!(action_time(0., 0., 30, elapsed), 0.);
            assert_eq!(action_time(30., 30., 30, elapsed), 1.);
        }
        assert_eq!(action_label("ok", 0), "Idle pose");
        assert_eq!(action_label("奔跑_通用", 1), "Run · General");
        assert!(!action_label("未知_通用", 2).contains("未知"));
    }

    #[test]
    fn effect_model_paths_accept_only_safe_embedded_smds() {
        let text = "GFXELEMENTID: 123\nModelPath: wrong.smd\nGFXELEMENTID: 160\nModelPath: 飞剑\\飞剑.SMD\nModelPath: ../bad.smd\nModelPath: C:/bad.smd\nGFXELEMENTID: 100\nModelPath: wrong.smd";
        assert_eq!(
            super::effect_model_paths(text),
            vec!["gfx/models/飞剑/飞剑.smd"]
        );
    }

    #[test]
    fn srgb_window_uses_encoded_unorm_preview_attachment() {
        if std::env::var_os("PW_LIBRARIAN_SYNTHETIC_GPU").is_none() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Librarian sRGB preview regression"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        ))
        .unwrap();
        let mut renderer =
            egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb, None, 1);
        let preview = Preview::new(&device, &mut renderer, wgpu::TextureFormat::Bgra8UnormSrgb);
        assert_eq!(preview.target.color.format(), PREVIEW_FORMAT);
        assert!(
            !preview.frame().reverse_front,
            "the preview is unmirrored, so front faces keep their native winding"
        );
        let (asset, poses) = crate::model_draw_fixture::fixture();
        let sampler = device.create_sampler(&Default::default());
        let texture = std::sync::Arc::new(device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }));
        let draw = Draw::with_textures(
            &device,
            &queue,
            PREVIEW_FORMAT,
            Some((
                wgpu::TextureFormat::Depth32Float,
                wgpu::CompareFunction::Greater,
            )),
            true,
            &sampler,
            &asset,
            &poses,
            preview.frame(),
            &mut crate::model_draw_gpu::ReceiverCache::default(),
            |_| Ok((texture.clone(), false)),
        )
        .expect("sRGB window must not be used as the model attachment format");
        let color = preview.target.color.create_view(&Default::default());
        let depth = preview.target.depth.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            draw.draw(&mut pass);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::Maintain::Wait);
    }

    #[test]
    fn authentic_client_gpu_preview_when_available() {
        if std::env::var_os("PW_LIBRARIAN_GPU").is_none() {
            return;
        }
        let root = std::env::var("PW_LIBRARIAN_ELEMENT_ROOT").expect("client root");
        let mut assets = LibrarianAssets::open(std::path::Path::new(&root));
        let db = super::super::database::Database::parse_v27(&assets.read_elements_data().unwrap())
            .unwrap();
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("headless GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Librarian client preview test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        ))
        .expect("device");
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut renderer = egui_wgpu::Renderer::new(&device, format, None, 1);
        let mut preview = Preview::new(&device, &mut renderer, format);
        let weapon = &db.items[*db.by_id.get(&6).unwrap()];
        let club = &db.items[*db.by_id.get(&89).unwrap()].model;
        let hammer = &db.items[*db.by_id.get(&119).unwrap()].model;
        let armor = &db.items[*db.by_id.get(&128).unwrap()];
        let worn = format!("worn:0:m:{}", armor.equipment_name().unwrap());
        let fashion = &db.items[*db.by_id.get(&4276).unwrap()];
        let fashion = format!("worn:0:m:{}", fashion.equipment_name().unwrap());
        let hair_item = &db.items[*db.by_id.get(&26175).unwrap()];
        let (hair_id, texture_id) = hair_item.head_hair().expect("fashion hair reference");
        let hair = format!(
            "hair:0:m:{}:{}",
            db.hair_skins.get(&hair_id).unwrap(),
            db.face_textures.get(&texture_id).unwrap()
        );
        let flight = &db.items[*db.by_id.get(&2092).unwrap()].model;
        let flight_sword = &db.items[*db.by_id.get(&2093).unwrap()].model;
        let pet = &db.items[*db.by_id.get(&9069).unwrap()].model;
        let genie = &db.items[*db.by_id.get(&22181).unwrap()].model;
        for (label, path) in [
            ("weapon", &weapon.model),
            ("club", club),
            ("hammer", hammer),
            ("worn", &worn),
            ("fashion", &fashion),
            ("hair", &hair),
            ("flight", flight),
            ("flight_sword", flight_sword),
            ("pet", pet),
            ("genie", genie),
        ] {
            preview.update(
                &device,
                &queue,
                format,
                &mut assets,
                path,
                None,
                !matches!(label, "weapon" | "club" | "hammer"),
            );
            assert!(preview.error.is_none(), "{path}: {:?}", preview.error);
            if path == flight_sword {
                assert!(preview
                    .warnings
                    .iter()
                    .any(|w| w.contains("Partial GFX preview")));
            }
            if path == &worn {
                assert!(
                    !preview.action_names().is_empty(),
                    "equipment rig has no actions"
                );
                assert!(
                    preview.animation_error.is_none(),
                    "worn animation: {:?}",
                    preview.animation_error
                );
            }
            let data = preview.target.pixels(&device, &queue);
            if let Some(dir) = std::env::var_os("PW_LIBRARIAN_SCREENSHOTS") {
                image::save_buffer(
                    std::path::Path::new(&dir).join(format!("{label}.png")),
                    &data,
                    512,
                    512,
                    image::ColorType::Rgba8,
                )
                .unwrap();
            }
            let background = &data[..4];
            let changed = data
                .chunks_exact(4)
                .filter(|pixel| *pixel != background)
                .count();
            assert!(
                changed > 100,
                "{path} rendered only {changed} non-background pixels"
            );
            drop(data);
        }
    }

    #[test]
    fn preview_camera_is_unmirrored_and_uses_reversed_depth() {
        let matrix = camera_matrix(Vec3::ZERO, 1., 1., 0., 0.);
        let projected = |p: Vec3| {
            let p = matrix * p.extend(1.);
            p.truncate() / p.w
        };
        assert!(projected(Vec3::X).x > 0.);
        assert!(projected(Vec3::new(0., 0., 2.)).z > projected(Vec3::new(0., 0., -2.)).z);
    }
}

fn load_hair(assets: &mut LibrarianAssets, request: &str) -> Result<ModelAsset, String> {
    use crate::modules::designer::catalog::{Class, Gender};
    let mut parts = request.splitn(4, ':');
    let class = parts
        .next()
        .and_then(|x| x.parse::<usize>().ok())
        .and_then(|x| Class::ALL.get(x))
        .copied()
        .ok_or("invalid hair class")?;
    let gender = match parts.next() {
        Some("f") => Gender::Female,
        Some("m") => Gender::Male,
        _ => return Err("invalid hair gender".into()),
    };
    if !class.allows(gender) {
        return Err("class and gender are incompatible".into());
    }
    let skin = parts
        .next()
        .filter(|x| !x.is_empty())
        .ok_or("missing hair skin")?;
    let texture = parts.next().unwrap_or("");
    let skeleton = class.face_asset(gender, 0, "bon");
    let mut asset = ModelAsset::load_static_skins_with(&skeleton, &[skin.to_owned()], |path| {
        assets.read_model_resource(path)
    })?;
    if !texture.is_empty() {
        asset.texture_overrides.insert((0, 0), texture.to_owned());
    }
    Ok(asset)
}

fn load_worn(assets: &mut LibrarianAssets, request: &str) -> Result<ModelAsset, String> {
    use crate::modules::designer::catalog::{Class, Gender};
    let (class, remainder) = request.split_once(':').ok_or("invalid equipment preview")?;
    let (gender, realname) = remainder
        .split_once(':')
        .ok_or("invalid equipment preview")?;
    let class = class
        .parse::<usize>()
        .ok()
        .and_then(|index| Class::ALL.get(index))
        .copied()
        .ok_or("invalid equipment class")?;
    let gender = if gender == "f" {
        Gender::Female
    } else {
        Gender::Male
    };
    if !class.allows(gender) {
        return Err("class and gender are incompatible".into());
    }
    let mut asset = ModelAsset::load_without_skins_with(&class.body_model(gender), |path| {
        assets.read_model_resource(path)
    })?;
    let path = class.equipment_skin(gender, realname, 0);
    let data = crate::skin::Skin::parse(&assets.read_model_resource(&path)?)
        .map_err(|error| format!("{path}: {error}"))?;
    asset
        .diffuse_alpha_meshes
        .extend((0..data.meshes.len()).map(|mesh| (0, mesh)));
    asset.model.skins.push(path.clone());
    asset
        .skins
        .push(crate::model_asset::SkinAsset { path, data });
    Ok(asset)
}
