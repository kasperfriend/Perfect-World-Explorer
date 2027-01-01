//! Upload authored model textures without applying an sRGB sampling conversion.
//! DDS keeps every supplied mip and fills missing tail levels; generated DXT
//! levels remain BC-compressed. Ordinary images such as TGA get a full RGBA8
//! mip chain. Material multiplication still operates in encoded color space.
//! This is a texture stage, not a complete model material shader.
use crate::model_dds::{Dds, Format};
use wgpu::util::DeviceExt;
#[derive(Clone, Copy)]
pub enum UploadMode {
    Auto,
    Decoded,
}

/// CPU-decoded texture payload. It contains no wgpu objects and can be built
/// on a loader thread, then uploaded by the render thread within its frame budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedFormat {
    Rgba8,
    Dxt1,
    Dxt3,
    Dxt5,
}

pub struct DecodedMip {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

pub struct DecodedTexture {
    pub width: u32,
    pub height: u32,
    pub format: DecodedFormat,
    pub mips: Vec<DecodedMip>,
    pub alpha_texture: bool,
}

impl DecodedTexture {
    /// Encoded host memory retained while this result waits for a GPU upload.
    pub fn cpu_bytes(&self) -> usize {
        self.mips.iter().map(|mip| mip.bytes.len()).sum()
    }

    /// Approximate GPU allocation charged against the per-frame upload budget.
    pub fn gpu_bytes(&self) -> u64 {
        match self.format {
            DecodedFormat::Rgba8 => rgba_mip_storage_bytes(self.width, self.height),
            DecodedFormat::Dxt1 => bc_mip_storage_bytes(self.width, self.height, 8),
            DecodedFormat::Dxt3 | DecodedFormat::Dxt5 => {
                bc_mip_storage_bytes(self.width, self.height, 16)
            }
        }
    }
}

/// Read-independent CPU decode stage. DDS block decode, mip generation and
/// optional BC re-encoding are performed here, so a streaming loader can run
/// all expensive texture preparation away from the render thread.
pub fn decode_for_gpu(
    bytes: &[u8],
    mode: UploadMode,
    supports_bc: bool,
    max_texture_dimension: u32,
) -> Result<DecodedTexture, String> {
    if bytes.starts_with(b"DDS ") {
        decode_dds_for_gpu(bytes, mode, supports_bc, max_texture_dimension)
    } else {
        decode_image_for_gpu(bytes, mode, supports_bc, max_texture_dimension)
    }
}

fn decode_dds_for_gpu(
    bytes: &[u8],
    mode: UploadMode,
    supports_bc: bool,
    max_texture_dimension: u32,
) -> Result<DecodedTexture, String> {
    let dds = Dds::parse(bytes)?;
    let first = dds.mips.first().ok_or("model DDS has no mip levels")?;
    if first.width.max(first.height) > max_texture_dimension {
        return Err("model DDS exceeds device texture dimensions".into());
    }
    let target_mips = full_mip_count(first.width, first.height) as usize;
    if dds.mips.len() > target_mips {
        return Err(format!(
            "model DDS declares {} mip levels for a {}x{} texture (maximum {})",
            dds.mips.len(),
            first.width,
            first.height,
            target_mips,
        ));
    }
    let native = matches!(mode, UploadMode::Auto)
        && !matches!(dds.format, Format::Uncompressed(_))
        && first.width % 4 == 0
        && first.height % 4 == 0
        && supports_bc;
    let mut mips = Vec::with_capacity(target_mips);
    let format = if native {
        let decoded_format = match dds.format {
            Format::Dxt1 => DecodedFormat::Dxt1,
            Format::Dxt3 => DecodedFormat::Dxt3,
            Format::Dxt5 => DecodedFormat::Dxt5,
            Format::Uncompressed(_) => unreachable!("uncompressed DDS is not native BC"),
        };
        for mip in &dds.mips {
            mips.push(DecodedMip {
                width: mip.width,
                height: mip.height,
                bytes: mip.bytes.to_vec(),
            });
        }
        if dds.mips.len() < target_mips {
            let last = dds.mips.last().unwrap();
            let mut current = Vec::new();
            append_mip(bytes, dds.format, last, &mut current)?;
            let (mut width, mut height) = (last.width, last.height);
            for _ in dds.mips.len()..target_mips {
                let (next_width, next_height, next_rgba) = rgba_mip_next(width, height, &current);
                let encoded = encode_dxt_mip(dds.format, next_width, next_height, &next_rgba);
                mips.push(DecodedMip {
                    width: next_width,
                    height: next_height,
                    bytes: encoded,
                });
                current = next_rgba;
                (width, height) = (next_width, next_height);
            }
        }
        decoded_format
    } else {
        let needs_generated_mips = dds.mips.len() < target_mips;
        let mut last_rgba: Option<(u32, u32, Vec<u8>)> = None;
        for (index, mip) in dds.mips.iter().enumerate() {
            let mut rgba = Vec::with_capacity(mip.width as usize * mip.height as usize * 4);
            append_mip(bytes, dds.format, mip, &mut rgba)?;
            mips.push(DecodedMip {
                width: mip.width,
                height: mip.height,
                bytes: rgba.clone(),
            });
            if needs_generated_mips && index + 1 == dds.mips.len() {
                last_rgba = Some((mip.width, mip.height, rgba));
            }
        }
        if let Some((mut width, mut height, mut current)) = last_rgba {
            for _ in dds.mips.len()..target_mips {
                let (next_width, next_height, next) = rgba_mip_next(width, height, &current);
                mips.push(DecodedMip {
                    width: next_width,
                    height: next_height,
                    bytes: next.clone(),
                });
                current = next;
                (width, height) = (next_width, next_height);
            }
        }
        DecodedFormat::Rgba8
    };
    Ok(DecodedTexture {
        width: first.width,
        height: first.height,
        format,
        mips,
        alpha_texture: dds.format.alpha_texture(),
    })
}

fn decode_image_for_gpu(
    bytes: &[u8],
    mode: UploadMode,
    supports_bc: bool,
    max_texture_dimension: u32,
) -> Result<DecodedTexture, String> {
    let (image, alpha_texture) = decode_rgba(bytes)?;
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err("model image has zero dimensions".into());
    }
    if width.max(height) > max_texture_dimension {
        return Err("model image exceeds device texture dimensions".into());
    }
    let native_bc =
        matches!(mode, UploadMode::Auto) && width % 4 == 0 && height % 4 == 0 && supports_bc;
    let mut current = image.into_raw();
    let (mut mip_width, mut mip_height) = (width, height);
    let mip_count = full_mip_count(width, height);
    let bc_format = native_bc.then(|| image_bc_format(&current));
    let mut mips = Vec::with_capacity(mip_count as usize);
    for level in 0..mip_count {
        let next = if level + 1 < mip_count {
            Some(rgba_mip_next(mip_width, mip_height, &current))
        } else {
            None
        };
        let data = match bc_format {
            Some(format) => encode_dxt_mip(format, mip_width, mip_height, &current),
            None => std::mem::take(&mut current),
        };
        mips.push(DecodedMip {
            width: mip_width,
            height: mip_height,
            bytes: data,
        });
        if let Some((next_width, next_height, next_rgba)) = next {
            current = next_rgba;
            (mip_width, mip_height) = (next_width, next_height);
        }
    }
    Ok(DecodedTexture {
        width,
        height,
        format: match bc_format {
            Some(Format::Dxt1) => DecodedFormat::Dxt1,
            Some(Format::Dxt5) => DecodedFormat::Dxt5,
            Some(Format::Dxt3) => DecodedFormat::Dxt3,
            Some(Format::Uncompressed(_)) => unreachable!("image BC encoder only selects BC"),
            None => DecodedFormat::Rgba8,
        },
        mips,
        alpha_texture,
    })
}

/// Upload a previously decoded texture. The caller owns the policy for when
/// this GPU allocation is admitted to a frame.
pub fn upload_decoded(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    decoded: DecodedTexture,
) -> Result<(TrackedTexture, bool), String> {
    if decoded.mips.is_empty() {
        return Err("decoded model texture has no mip levels".into());
    }
    if decoded.width.max(decoded.height) > device.limits().max_texture_dimension_2d {
        return Err("decoded model texture exceeds device texture dimensions".into());
    }
    let format = match decoded.format {
        DecodedFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        DecodedFormat::Dxt1 => wgpu::TextureFormat::Bc1RgbaUnorm,
        DecodedFormat::Dxt3 => wgpu::TextureFormat::Bc2RgbaUnorm,
        DecodedFormat::Dxt5 => wgpu::TextureFormat::Bc3RgbaUnorm,
    };
    if decoded.format != DecodedFormat::Rgba8
        && !device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return Err("decoded BC texture requires unsupported device compression".into());
    }
    let mip_count = decoded.mips.len() as u32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("worker-decoded model texture mip chain"),
        size: wgpu::Extent3d {
            width: decoded.width,
            height: decoded.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let allocation_bytes = decoded.gpu_bytes();
    let allocation = crate::mem_stats::Allocation::new(
        crate::mem_stats::Category::ModelTexture,
        allocation_bytes,
    );
    let bc_format = match decoded.format {
        DecodedFormat::Rgba8 => None,
        DecodedFormat::Dxt1 => Some(Format::Dxt1),
        DecodedFormat::Dxt3 => Some(Format::Dxt3),
        DecodedFormat::Dxt5 => Some(Format::Dxt5),
    };
    for (level, mip) in decoded.mips.iter().enumerate() {
        if let Some(bc_format) = bc_format {
            write_bc_mip(
                queue,
                &texture,
                level as u32,
                mip.width,
                mip.height,
                bc_format,
                &mip.bytes,
            );
        } else {
            write_rgba_mip(
                queue,
                &texture,
                level as u32,
                mip.width,
                mip.height,
                &mip.bytes,
            );
        }
    }
    Ok((
        TrackedTexture {
            texture,
            _allocation: allocation,
            copy_source: true,
        },
        decoded.alpha_texture,
    ))
}

fn append_mip(
    bytes: &[u8],
    format: Format,
    mip: &crate::model_dds::Mip<'_>,
    rgba: &mut Vec<u8>,
) -> Result<(), String> {
    // image's block decoder expects dimensions divisible by four. Decode the
    // complete stored blocks, then crop; tiny authored mips are not discarded.
    // An uncompressed surface needs no decoder: the archive stores exactly the
    // bytes a texture wants, so swap the two colour channels and hand it over.
    // Round-tripping it through the block decoder's synthetic header is what
    // used to fail, and a failure here becomes the draw's white placeholder.
    if let Format::Uncompressed(layout) = format {
        if layout.luminance {
            // One channel widened into R, G and B: a grey mask, which is what
            // `textures/water/caustic/` is. Inventing colour here would be
            // worse than the grey the author stored.
            if layout.bits == 8 {
                for &l in mip.bytes {
                    rgba.extend_from_slice(&[l, l, l, 255]);
                }
            } else {
                // 16-bit luminance keeps the sample in the low byte of each
                // word (masks `000000ff` / `0000ff00`), so the byte pair is the
                // sample and its zero.
                for pixel in mip.bytes.chunks_exact(2) {
                    let l = pixel[0];
                    rgba.extend_from_slice(&[l, l, l, 255]);
                }
            }
        } else if layout.bits == 16 {
            // RGB565: five or six bits per channel, expanded by replicating the
            // high bits into the low ones so full scale is 255 rather than 248.
            for pixel in mip.bytes.chunks_exact(2) {
                let v = u16::from_le_bytes([pixel[0], pixel[1]]);
                let r = ((v >> 11) & 0x1f) as u32;
                let g = ((v >> 5) & 0x3f) as u32;
                let b = (v & 0x1f) as u32;
                rgba.extend_from_slice(&[
                    ((r * 255 + 15) / 31) as u8,
                    ((g * 255 + 31) / 63) as u8,
                    ((b * 255 + 15) / 31) as u8,
                    255,
                ]);
            }
        } else if layout.bits == 24 {
            for pixel in mip.bytes.chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]);
            }
        } else {
            for pixel in mip.bytes.chunks_exact(4) {
                let a = if layout.has_alpha { pixel[3] } else { 255 };
                rgba.extend_from_slice(&[pixel[2], pixel[1], pixel[0], a]);
            }
        }
        return Ok(());
    }
    let width = (mip.width + 3) / 4 * 4;
    let height = (mip.height + 3) / 4 * 4;
    let mut single = Vec::with_capacity(128 + mip.bytes.len());
    single.extend_from_slice(&bytes[..128]);
    for (offset, value) in [
        (12, height),
        (16, width),
        (20, mip.bytes.len() as u32),
        (28, 1),
    ] {
        single[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    single.extend_from_slice(mip.bytes);
    let mut image = image::load_from_memory_with_format(&single, image::ImageFormat::Dds)
        .map_err(|e| format!("model DDS mip decode: {e}"))?
        .into_rgba8();
    // Some image decoder versions expose DXT1 as RGB, losing its one-bit alpha.
    // Restore that authored BC1 mode even when the decoded image is RGB-only.
    if format == Format::Dxt1 {
        let blocks_x = width / 4;
        for (block, data) in mip.bytes.chunks_exact(8).enumerate() {
            let c0 = u16::from_le_bytes([data[0], data[1]]);
            let c1 = u16::from_le_bytes([data[2], data[3]]);
            if c0 > c1 {
                continue;
            }
            let selectors = u32::from_le_bytes(data[4..8].try_into().unwrap());
            let x = (block as u32 % blocks_x) * 4;
            let y = (block as u32 / blocks_x) * 4;
            for p in 0..16 {
                if (selectors >> (p * 2)) & 3 == 3 {
                    image.get_pixel_mut(x + p % 4, y + p / 4).0[3] = 0;
                }
            }
        }
    }
    let pixels = image.as_raw();
    if width == mip.width {
        rgba.extend_from_slice(&pixels[..width as usize * mip.height as usize * 4]);
    } else {
        for row in pixels
            .chunks_exact(width as usize * 4)
            .take(mip.height as usize)
        {
            rgba.extend_from_slice(&row[..mip.width as usize * 4]);
        }
    }
    Ok(())
}

use std::ops::Deref;

pub struct TrackedTexture {
    texture: wgpu::Texture,
    _allocation: crate::mem_stats::Allocation,
    copy_source: bool,
}
impl TrackedTexture {
    /// Exact compatibility key for a D2 texture-array group. Only textures
    /// created by our uploader carry COPY_SRC and can be compacted into arrays.
    pub fn array_compatibility(&self) -> Option<(u32, u32, u32, wgpu::TextureFormat)> {
        if !self.copy_source {
            return None;
        }
        let size = self.texture.size();
        (size.depth_or_array_layers == 1).then_some((
            size.width,
            size.height,
            self.texture.mip_level_count(),
            self.texture.format(),
        ))
    }
    /// Create a one-layer D2Array view for textures that cannot share an array.
    pub fn single_layer_array_view(&self) -> wgpu::TextureView {
        self.texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(1),
            usage: None,
            ..Default::default()
        })
    }
    /// Adopt an existing GPU texture into the model-texture memory accounting.
    /// Used for fixed fallback textures that do not pass through the image decoder.
    pub fn track(texture: wgpu::Texture, bytes: u64, label: &str) -> Self {
        let size = texture.size();
        eprintln!(
            "[MEM] texture_alloc category=model_texture label={} extent={}x{}x{} bytes={}",
            label, size.width, size.height, size.depth_or_array_layers, bytes
        );
        Self {
            texture,
            _allocation: crate::mem_stats::Allocation::new(
                crate::mem_stats::Category::ModelTexture,
                bytes,
            ),
            copy_source: false,
        }
    }
}
impl Deref for TrackedTexture {
    type Target = wgpu::Texture;
    fn deref(&self) -> &Self::Target {
        &self.texture
    }
}
fn rgba_mip_storage_bytes(mut width: u32, mut height: u32) -> u64 {
    let mut bytes = 0u64;
    loop {
        bytes = bytes.saturating_add(width as u64 * height as u64 * 4);
        if width == 1 && height == 1 {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    bytes
}
fn bc_mip_storage_bytes(mut width: u32, mut height: u32, block_bytes: u32) -> u64 {
    let mut bytes = 0u64;
    loop {
        bytes = bytes.saturating_add(
            width.div_ceil(4) as u64 * height.div_ceil(4) as u64 * block_bytes as u64,
        );
        if width == 1 && height == 1 {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    bytes
}

fn decode_rgba(bytes: &[u8]) -> Result<(image::RgbaImage, bool), String> {
    let image = match image::load_from_memory(bytes) {
        Ok(image) => image,
        Err(generic) => {
            // TGA has no magic bytes, so image's generic format sniffing cannot
            // recognize valid client textures. Try the explicitly supported
            // decoder before rejecting the model part that references one.
            image::load_from_memory_with_format(bytes, image::ImageFormat::Tga)
                .map_err(|tga| format!("model image decode: {generic}; model TGA decode: {tga}"))?
        }
    };
    let alpha_texture = image.color().has_alpha();
    Ok((image.into_rgba8(), alpha_texture))
}

/// Build a complete mip chain from an RGBA8 base level. Odd dimensions are
/// filtered over their complete source footprint instead of dropping the last
/// row or column. RGB is averaged in premultiplied-alpha space to avoid fringes.
fn rgba_mip_next(src_width: u32, src_height: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let dst_width = (src_width / 2).max(1);
    let dst_height = (src_height / 2).max(1);
    let mut dst = vec![0u8; dst_width as usize * dst_height as usize * 4];
    for y in 0..dst_height {
        let y0 = (y * src_height) / dst_height;
        let y1 = (((y + 1) * src_height) / dst_height).max(y0 + 1);
        for x in 0..dst_width {
            let x0 = (x * src_width) / dst_width;
            let x1 = (((x + 1) * src_width) / dst_width).max(x0 + 1);
            let mut alpha_sum = 0u64;
            let mut premultiplied = [0u64; 3];
            let mut count = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let offset = ((sy * src_width + sx) * 4) as usize;
                    let alpha = src[offset + 3] as u64;
                    alpha_sum += alpha;
                    for channel in 0..3 {
                        premultiplied[channel] += src[offset + channel] as u64 * alpha;
                    }
                    count += 1;
                }
            }
            let offset = ((y * dst_width + x) * 4) as usize;
            if alpha_sum != 0 {
                for channel in 0..3 {
                    dst[offset + channel] =
                        ((premultiplied[channel] + alpha_sum / 2) / alpha_sum) as u8;
                }
            }
            dst[offset + 3] = ((alpha_sum + count / 2) / count) as u8;
        }
    }
    (dst_width, dst_height, dst)
}

/// Complete-chain helper retained for tests. Production uploads stream one
/// level at a time to avoid keeping the full chain.
fn rgba_mip_chain(width: u32, height: u32, base: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    let mut chain = vec![(width, height, base.to_vec())];
    let (mut src_width, mut src_height) = (width, height);
    while src_width > 1 || src_height > 1 {
        let (dst_width, dst_height, dst) =
            rgba_mip_next(src_width, src_height, &chain.last().unwrap().2);
        chain.push((dst_width, dst_height, dst));
        (src_width, src_height) = (dst_width, dst_height);
    }
    chain
}

fn write_rgba_mip(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    width: u32,
    height: u32,
    rgba: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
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
}

fn bc_block_bytes(format: Format) -> u32 {
    match format {
        Format::Dxt1 => 8,
        Format::Dxt3 | Format::Dxt5 => 16,
        Format::Uncompressed(_) => unreachable!("uncompressed DDS has no BC block size"),
    }
}

/// Upload one compressed mip directly from the source/encoder buffer. Match
/// the viewer terrain BC uploader: rows are block rows, and even 1x1/2x2
/// levels use a physical 4x4 block extent.
fn write_bc_mip(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    width: u32,
    height: u32,
    format: Format,
    blocks: &[u8],
) {
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let bytes_per_row = blocks_x * bc_block_bytes(format);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        blocks,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(blocks_y),
        },
        wgpu::Extent3d {
            width: blocks_x * 4,
            height: blocks_y * 4,
            depth_or_array_layers: 1,
        },
    );
}

#[inline]
fn pack_rgb565(pixel: [u8; 4]) -> u16 {
    let r = (pixel[0] as u32 * 31 + 127) / 255;
    let g = (pixel[1] as u32 * 63 + 127) / 255;
    let b = (pixel[2] as u32 * 31 + 127) / 255;
    ((r << 11) | (g << 5) | b) as u16
}

#[inline]
fn unpack_rgb565(value: u16) -> [u8; 3] {
    let r = ((value >> 11) & 31) as u32;
    let g = ((value >> 5) & 63) as u32;
    let b = (value & 31) as u32;
    [
        ((r * 255 + 15) / 31) as u8,
        ((g * 255 + 31) / 63) as u8,
        ((b * 255 + 15) / 31) as u8,
    ]
}

/// Encode one 4x4 BC1 colour block. BC1 transparency uses the three-colour
/// endpoint mode; BC2/BC3 colour blocks always use the four-colour mode.
fn encode_bc_colour_block(pixels: &[[u8; 4]; 16], allow_transparency: bool) -> [u8; 8] {
    let transparent = allow_transparency && pixels.iter().any(|p| p[3] < 128);
    let opaque: Vec<[u8; 4]> = pixels
        .iter()
        .copied()
        .filter(|p| !transparent || p[3] >= 128)
        .collect();
    let (mut c0, mut c1) = if opaque.is_empty() {
        (0u16, 1u16)
    } else {
        let mut best = (0usize, 0usize, -1i64);
        for i in 0..opaque.len() {
            for j in (i + 1)..opaque.len() {
                let mut distance = 0i64;
                for channel in 0..3 {
                    let delta = opaque[i][channel] as i64 - opaque[j][channel] as i64;
                    distance += delta * delta;
                }
                if distance > best.2 {
                    best = (i, j, distance);
                }
            }
        }
        (pack_rgb565(opaque[best.0]), pack_rgb565(opaque[best.1]))
    };

    if transparent {
        if c0 > c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        if c0 == c1 {
            if c1 < u16::MAX {
                c1 += 1;
            } else {
                c0 -= 1;
            }
        }
    } else {
        if c0 < c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        if c0 == c1 {
            if c0 < u16::MAX {
                c0 += 1;
            } else {
                c1 -= 1;
            }
        }
    }

    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    let mut palette = [[0u8; 3]; 4];
    palette[0] = p0;
    palette[1] = p1;
    if transparent {
        for channel in 0..3 {
            palette[2][channel] = ((p0[channel] as u16 + p1[channel] as u16) / 2) as u8;
        }
        palette[3] = [0; 3];
    } else {
        for channel in 0..3 {
            palette[2][channel] = ((2 * p0[channel] as u16 + p1[channel] as u16) / 3) as u8;
            palette[3][channel] = ((p0[channel] as u16 + 2 * p1[channel] as u16) / 3) as u8;
        }
    }

    let mut selectors = 0u32;
    for (i, pixel) in pixels.iter().enumerate() {
        let selector = if transparent && pixel[3] < 128 {
            3
        } else {
            let candidate_count = if transparent { 3 } else { 4 };
            let mut best_selector = 0usize;
            let mut best_error = u32::MAX;
            for (candidate, colour) in palette.iter().take(candidate_count).enumerate() {
                let mut error = 0u32;
                for channel in 0..3 {
                    let delta = pixel[channel] as i32 - colour[channel] as i32;
                    error += (delta * delta) as u32;
                }
                if error < best_error {
                    best_error = error;
                    best_selector = candidate;
                }
            }
            best_selector
        };
        selectors |= (selector as u32) << (i * 2);
    }

    let mut encoded = [0u8; 8];
    encoded[0..2].copy_from_slice(&c0.to_le_bytes());
    encoded[2..4].copy_from_slice(&c1.to_le_bytes());
    encoded[4..8].copy_from_slice(&selectors.to_le_bytes());
    encoded
}

fn block_pixels(rgba: &[u8], width: u32, height: u32, bx: u32, by: u32) -> [[u8; 4]; 16] {
    let mut pixels = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            let sx = (bx * 4 + x).min(width - 1);
            let sy = (by * 4 + y).min(height - 1);
            let offset = ((sy * width + sx) * 4) as usize;
            pixels[(y * 4 + x) as usize].copy_from_slice(&rgba[offset..offset + 4]);
        }
    }
    pixels
}

fn encode_bc_alpha_block(pixels: &[[u8; 4]; 16]) -> [u8; 8] {
    let a0 = pixels.iter().map(|p| p[3]).max().unwrap_or(255);
    let a1 = pixels.iter().map(|p| p[3]).min().unwrap_or(0);
    let mut palette = [0u8; 8];
    palette[0] = a0;
    palette[1] = a1;
    if a0 > a1 {
        for i in 1..7 {
            palette[i + 1] = (((7 - i) as u16 * a0 as u16 + i as u16 * a1 as u16) / 7) as u8;
        }
    } else {
        for i in 1..5 {
            palette[i + 1] = (((5 - i) as u16 * a0 as u16 + i as u16 * a1 as u16) / 5) as u8;
        }
        palette[6] = 0;
        palette[7] = 255;
    }
    let mut selectors = 0u64;
    for (i, pixel) in pixels.iter().enumerate() {
        let mut best = 0usize;
        let mut best_error = u16::MAX;
        for (candidate, alpha) in palette.iter().enumerate() {
            let error = pixel[3].abs_diff(*alpha) as u16;
            if error < best_error {
                best_error = error;
                best = candidate;
            }
        }
        selectors |= (best as u64) << (i * 3);
    }
    let bits = selectors.to_le_bytes();
    let mut encoded = [0u8; 8];
    encoded[0] = a0;
    encoded[1] = a1;
    encoded[2..8].copy_from_slice(&bits[..6]);
    encoded
}

/// Re-encode generated mip levels in the original BC family. This keeps a DDS
/// that omitted its mip chain compressed after upload instead of trading away
/// the memory saving just to generate lower-resolution levels.
fn encode_dxt_mip(format: Format, width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let block_bytes = match format {
        Format::Dxt1 => 8,
        Format::Dxt3 | Format::Dxt5 => 16,
        Format::Uncompressed(_) => unreachable!("only BC formats are encoded"),
    };
    let blocks_x = (width + 3) / 4;
    let blocks_y = (height + 3) / 4;
    let mut encoded = Vec::with_capacity(blocks_x as usize * blocks_y as usize * block_bytes);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let pixels = block_pixels(rgba, width, height, bx, by);
            match format {
                Format::Dxt1 => encoded.extend_from_slice(&encode_bc_colour_block(&pixels, true)),
                Format::Dxt3 => {
                    let mut alpha = 0u64;
                    for (i, pixel) in pixels.iter().enumerate() {
                        let nibble = (pixel[3] as u64 * 15 + 127) / 255;
                        alpha |= nibble << (i * 4);
                    }
                    encoded.extend_from_slice(&alpha.to_le_bytes());
                    encoded.extend_from_slice(&encode_bc_colour_block(&pixels, false));
                }
                Format::Dxt5 => {
                    encoded.extend_from_slice(&encode_bc_alpha_block(&pixels));
                    encoded.extend_from_slice(&encode_bc_colour_block(&pixels, false));
                }
                Format::Uncompressed(_) => unreachable!("only BC formats are encoded"),
            }
        }
    }
    encoded
}

fn full_mip_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).leading_zeros()
}

fn has_fractional_alpha(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4)
        .any(|pixel| pixel[3] != 0 && pixel[3] != u8::MAX)
}

fn image_bc_format(rgba: &[u8]) -> Format {
    if has_fractional_alpha(rgba) {
        Format::Dxt5
    } else {
        Format::Dxt1
    }
}

fn wgpu_image_bc_format(format: Format) -> wgpu::TextureFormat {
    match format {
        Format::Dxt1 => wgpu::TextureFormat::Bc1RgbaUnorm,
        Format::Dxt3 | Format::Dxt5 => wgpu::TextureFormat::Bc3RgbaUnorm,
        Format::Uncompressed(_) => {
            unreachable!("ordinary image BC encoder only selects BC formats")
        }
    }
}

fn upload_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    mode: UploadMode,
) -> Result<(TrackedTexture, bool), String> {
    let (image, alpha_texture) = decode_rgba(bytes)?;
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err("model image has zero dimensions".into());
    }
    if width.max(height) > device.limits().max_texture_dimension_2d {
        return Err("model image exceeds device texture dimensions".into());
    }
    let mip_count = full_mip_count(width, height);
    // Keep odd-sized images on the exact RGBA8 fallback path: wgpu's BC texture
    // base extent must be block aligned, and not every adapter enables BC.
    let bc_format = if matches!(mode, UploadMode::Auto)
        && width % 4 == 0
        && height % 4 == 0
        && device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        Some(image_bc_format(image.as_raw()))
    } else {
        None
    };
    let texture_format = bc_format
        .map(wgpu_image_bc_format)
        .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(match bc_format {
            Some(Format::Dxt1) => "model image BC1 mip chain",
            Some(Format::Dxt5) => "model image BC3 mip chain",
            Some(Format::Dxt3) => "model image BC3 mip chain",
            Some(Format::Uncompressed(_)) => unreachable!("image encoder only selects BC formats"),
            None => "model image RGBA8 mip chain",
        }),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texture_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let rgba_bytes = rgba_mip_storage_bytes(width, height);
    let gpu_bytes = match bc_format {
        Some(format) => bc_mip_storage_bytes(width, height, bc_block_bytes(format)),
        None => rgba_bytes,
    };
    let allocation =
        crate::mem_stats::Allocation::new(crate::mem_stats::Category::ModelTexture, gpu_bytes);
    // Move, do not clone, the decoded base level. Each next level replaces
    // its parent only after the queue has consumed the parent's bytes.
    let mut current = image.into_raw();
    let (mut mip_width, mut mip_height) = (width, height);
    if let Some(format) = bc_format {
        let encoded = encode_dxt_mip(format, mip_width, mip_height, &current);
        write_bc_mip(queue, &texture, 0, mip_width, mip_height, format, &encoded);
        for mip_level in 1..mip_count {
            let (next_width, next_height, next) = rgba_mip_next(mip_width, mip_height, &current);
            let encoded = encode_dxt_mip(format, next_width, next_height, &next);
            write_bc_mip(
                queue,
                &texture,
                mip_level,
                next_width,
                next_height,
                format,
                &encoded,
            );
            current = next;
            (mip_width, mip_height) = (next_width, next_height);
        }
    } else {
        eprintln!(
            "[MEM] model_texture class=RGBA8 fallback bytes_rgba8={rgba_bytes} bytes_gpu={gpu_bytes} saved=0 reason={}",
            if !matches!(mode, UploadMode::Auto) {
                "decoded-mode"
            } else if width % 4 != 0 || height % 4 != 0 {
                "unaligned-dimensions"
            } else {
                "BC-unsupported"
            }
        );
        write_rgba_mip(queue, &texture, 0, width, height, &current);
        for mip_level in 1..mip_count {
            let (next_width, next_height, next) = rgba_mip_next(mip_width, mip_height, &current);
            write_rgba_mip(queue, &texture, mip_level, next_width, next_height, &next);
            current = next;
            (mip_width, mip_height) = (next_width, next_height);
        }
    }
    if let Some(format) = bc_format {
        let class = if format == Format::Dxt1 { "BC1" } else { "BC3" };
        eprintln!(
            "[MEM] model_texture class={class} bytes_rgba8={rgba_bytes} bytes_gpu={gpu_bytes} saved={}",
            rgba_bytes.saturating_sub(gpu_bytes)
        );
    }
    Ok((
        TrackedTexture {
            texture,
            _allocation: allocation,
            copy_source: false,
        },
        alpha_texture,
    ))
}

/// Upload one model texture and retain the channel metadata used by native
/// model queue classification. DDS keeps its authored DXT alpha flag; an
/// ordinary image reports whether its decoded source has an alpha channel.
pub fn upload_with_alpha(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    mode: UploadMode,
) -> Result<(TrackedTexture, bool), String> {
    if bytes.starts_with(b"DDS ") {
        upload_dds(device, queue, bytes, mode)
    } else {
        upload_image(device, queue, bytes, mode)
    }
}

pub fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    mode: UploadMode,
) -> Result<TrackedTexture, String> {
    upload_with_alpha(device, queue, bytes, mode).map(|(texture, _)| texture)
}

/// Upload a 1x1 RGBA fallback without invoking the image decoder.
pub fn upload_solid_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: [u8; 4],
    label: &str,
) -> TrackedTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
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
    TrackedTexture::track(texture, 4, label)
}

/// Extract the dominant linear emissive RGB colour of an effect texture (DDS or
/// TGA/BMP/PNG) once at load time so white-tinted glowing effects (beams,
/// portals, rings, wandering lights) cast light matching their real texture hue.
/// Up to 3 dominant linear emissive RGB clusters extracted from an effect texture.
/// Each entry is `(linear_rgb, normalized_weight)`.
#[derive(Copy, Clone, Debug)]
pub struct EmissivePalette {
    pub colors: [([f32; 3], f32); 3],
    /// Weighted UV centroid offset per colour cluster, centered at `0.0` (range `-0.5..=0.5`).
    pub uv_offsets: [[f32; 2]; 3],
    pub len: u8,
}

impl EmissivePalette {
    pub const DEFAULT_WHITE: Self = Self {
        colors: [([1.0, 1.0, 1.0], 1.0), ([0.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 0.0], 0.0)],
        uv_offsets: [[0.0, 0.0]; 3],
        len: 1,
    };

    pub fn as_slice(&self) -> &[([f32; 3], f32)] {
        &self.colors[..self.len as usize]
    }

    pub fn uv_offset(&self, index: usize) -> [f32; 2] {
        if index < self.len as usize {
            self.uv_offsets[index]
        } else {
            [0.0, 0.0]
        }
    }

    pub fn primary(&self) -> [f32; 3] {
        if self.len > 0 {
            self.colors[0].0
        } else {
            [1.0, 1.0, 1.0]
        }
    }
}

fn palette_hue_bucket(r: f32, g: f32, b: f32) -> usize {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    // Low threshold (0.08) preserves soft pastel ice/rose/gold hues instead of collapsing to white.
    if max_c <= 1e-4 || delta / max_c < 0.08 {
        return 7;
    }
    let hue = if (max_c - r).abs() <= 1e-5 {
        ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() <= 1e-5 {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };
    ((hue * (7.0 / 6.0)).floor() as usize).clamp(0, 6)
}

/// Extracts up to 3 dominant linear emissive hue clusters from an effect texture
/// so multi-colour wings, portals, runes, and spells keep their real secondary hues.
pub fn sample_emissive_palette(bytes: &[u8]) -> EmissivePalette {
    let (w, h, rgba): (usize, usize, Vec<u8>) = if bytes.starts_with(b"DDS ") {
        let Ok(d) = Dds::parse(bytes) else {
            return EmissivePalette::DEFAULT_WHITE;
        };
        if d.mips.is_empty() {
            return EmissivePalette::DEFAULT_WHITE;
        }
        // Pick a compact mip (~16x16..64x64) for fast hue extraction without losing secondary colours.
        let mip = d
            .mips
            .iter()
            .rev()
            .find(|m| m.width >= 16 && m.height >= 16)
            .or_else(|| d.mips.iter().rev().find(|m| m.width >= 8 && m.height >= 8))
            .unwrap_or(&d.mips[0]);
        let mut out = Vec::with_capacity((mip.width as usize) * (mip.height as usize) * 4);
        if append_mip(bytes, d.format, mip, &mut out).is_err() {
            return EmissivePalette::DEFAULT_WHITE;
        }
        (mip.width as usize, mip.height as usize, out)
    } else {
        let Ok((img, _)) = decode_rgba(bytes) else {
            return EmissivePalette::DEFAULT_WHITE;
        };
        let (iw, ih) = img.dimensions();
        (iw as usize, ih as usize, img.into_raw())
    };
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return EmissivePalette::DEFAULT_WHITE;
    }
    let step_x = (w / 24).max(1);
    let step_y = (h / 24).max(1);
    let mut bins = [([0.0f32; 3], [0.0f32; 2], 0.0f32); 8];
    let mut total_w = 0.0f32;
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);
    let mut y = 0usize;
    while y < h {
        let v_off = (y as f32 + 0.5) * inv_h - 0.5;
        let mut x = 0usize;
        while x < w {
            let u_off = (x as f32 + 0.5) * inv_w - 0.5;
            let idx = (y * w + x) * 4;
            let sr = rgba[idx] as f32 / 255.0;
            let sg = rgba[idx + 1] as f32 / 255.0;
            let sb = rgba[idx + 2] as f32 / 255.0;
            let a = rgba[idx + 3] as f32 / 255.0;
            let r = sr * sr;
            let g = sg * sg;
            let b = sb * sb;
            let lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
            let weight = lum * a.max(lum);
            if weight > 1e-4 {
                let b_idx = palette_hue_bucket(r, g, b);
                bins[b_idx].0[0] += r * weight;
                bins[b_idx].0[1] += g * weight;
                bins[b_idx].0[2] += b * weight;
                bins[b_idx].1[0] += u_off * weight;
                bins[b_idx].1[1] += v_off * weight;
                bins[b_idx].2 += weight;
                total_w += weight;
            }
            x += step_x;
        }
        y += step_y;
    }
    if total_w <= 1e-5 {
        return EmissivePalette::DEFAULT_WHITE;
    }
    let mut ranked: Vec<([f32; 3], [f32; 2], f32)> = bins
        .iter()
        .filter(|(_, _, bw)| *bw > 1e-5)
        .map(|(sum, uv_sum, bw)| {
            let mut rgb = [sum[0] / bw, sum[1] / bw, sum[2] / bw];
            let peak = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-4);
            if peak > 1.0 {
                rgb[0] /= peak;
                rgb[1] /= peak;
                rgb[2] /= peak;
            } else if peak < 0.45 {
                let lift = (0.45 / peak).min(2.0);
                rgb[0] *= lift;
                rgb[1] *= lift;
                rgb[2] *= lift;
            }
            let uv_off = [
                (uv_sum[0] / bw).clamp(-0.45, 0.45),
                (uv_sum[1] / bw).clamp(-0.45, 0.45),
            ];
            (rgb, uv_off, *bw / total_w)
        })
        .collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut out = EmissivePalette {
        colors: [([0.0, 0.0, 0.0], 0.0); 3],
        uv_offsets: [[0.0, 0.0]; 3],
        len: 0,
    };
    let mut kept_w = 0.0f32;
    for (i, (rgb, uv_off, w_frac)) in ranked.into_iter().take(3).enumerate() {
        if i > 0 && w_frac < 0.12 {
            break;
        }
        out.colors[i] = (rgb, w_frac);
        out.uv_offsets[i] = uv_off;
        out.len += 1;
        kept_w += w_frac;
    }
    if out.len == 0 {
        return EmissivePalette::DEFAULT_WHITE;
    }
    if kept_w > 1e-5 {
        for i in 0..out.len as usize {
            out.colors[i].1 /= kept_w;
        }
    }
    out
}

pub fn sample_emissive_rgb(bytes: &[u8]) -> [f32; 3] {
    sample_emissive_palette(bytes).primary()
}

fn upload_dds(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    mode: UploadMode,
) -> Result<(TrackedTexture, bool), String> {
    let d = Dds::parse(bytes)?;
    let first = &d.mips[0];
    if first.width.max(first.height) > device.limits().max_texture_dimension_2d {
        return Err("model DDS exceeds device texture dimensions".into());
    }
    let target_mips = full_mip_count(first.width, first.height) as usize;
    if d.mips.len() > target_mips {
        return Err(format!(
            "model DDS declares {} mip levels for a {}x{} texture (maximum {})",
            d.mips.len(),
            first.width,
            first.height,
            target_mips,
        ));
    }

    // DXT1/3/5 stay in their authored BC family on capable adapters. Upload
    // each borrowed mip slice directly rather than concatenating a second copy
    // of the complete DDS payload in host memory.
    let native = matches!(mode, UploadMode::Auto)
        && !matches!(d.format, Format::Uncompressed(_))
        // wgpu 0.19 requires the base extent of a BC texture to be block-aligned.
        // Odd-sized client DDS files therefore use the decoded fallback.
        && first.width % 4 == 0
        && first.height % 4 == 0
        && device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let format = if native {
        match d.format {
            Format::Dxt1 => wgpu::TextureFormat::Bc1RgbaUnorm,
            Format::Dxt3 => wgpu::TextureFormat::Bc2RgbaUnorm,
            Format::Dxt5 => wgpu::TextureFormat::Bc3RgbaUnorm,
            Format::Uncompressed(_) => unreachable!("uncompressed DDS is never native BC"),
        }
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(if native {
            "authored BC DDS mip chain"
        } else {
            "decoded DDS mip chain"
        }),
        size: wgpu::Extent3d {
            width: first.width,
            height: first.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: target_mips as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let allocation_bytes = if native {
        bc_mip_storage_bytes(first.width, first.height, bc_block_bytes(d.format))
    } else {
        rgba_mip_storage_bytes(first.width, first.height)
    };
    let allocation = crate::mem_stats::Allocation::new(
        crate::mem_stats::Category::ModelTexture,
        allocation_bytes,
    );
    if native {
        for (mip_level, mip) in d.mips.iter().enumerate() {
            write_bc_mip(
                queue,
                &texture,
                mip_level as u32,
                mip.width,
                mip.height,
                d.format,
                mip.bytes,
            );
        }

        // Decode only the last authored mip. Generate, encode and upload each
        // missing level before releasing its parent; no full-chain staging
        // vector is retained.
        if d.mips.len() < target_mips {
            let last = d.mips.last().unwrap();
            let mut current = Vec::new();
            append_mip(bytes, d.format, last, &mut current)?;
            let (mut width, mut height) = (last.width, last.height);
            for mip_level in d.mips.len()..target_mips {
                let (next_width, next_height, next_rgba) = rgba_mip_next(width, height, &current);
                let encoded = encode_dxt_mip(d.format, next_width, next_height, &next_rgba);
                write_bc_mip(
                    queue,
                    &texture,
                    mip_level as u32,
                    next_width,
                    next_height,
                    d.format,
                    &encoded,
                );
                current = next_rgba;
                (width, height) = (next_width, next_height);
            }
        }
    } else {
        // Decode and upload one authored mip at a time. Preserve the decoded
        // final level only when more mips must be generated from it.
        let needs_generated_mips = d.mips.len() < target_mips;
        let mut last_rgba: Option<(u32, u32, Vec<u8>)> = None;
        for (mip_level, mip) in d.mips.iter().enumerate() {
            let mut rgba = Vec::with_capacity(mip.width as usize * mip.height as usize * 4);
            append_mip(bytes, d.format, mip, &mut rgba)?;
            write_rgba_mip(
                queue,
                &texture,
                mip_level as u32,
                mip.width,
                mip.height,
                &rgba,
            );
            if needs_generated_mips && mip_level + 1 == d.mips.len() {
                last_rgba = Some((mip.width, mip.height, rgba));
            }
        }

        if let Some((mut width, mut height, mut current)) = last_rgba {
            for mip_level in d.mips.len()..target_mips {
                let (next_width, next_height, next) = rgba_mip_next(width, height, &current);
                write_rgba_mip(
                    queue,
                    &texture,
                    mip_level as u32,
                    next_width,
                    next_height,
                    &next,
                );
                current = next;
                (width, height) = (next_width, next_height);
            }
        }
    }
    Ok((
        TrackedTexture {
            texture,
            _allocation: allocation,
            copy_source: false,
        },
        d.format.alpha_texture(),
    ))
}

#[cfg(test)]
mod tests {

    #[test]
    fn ordinary_image_bc_format_matches_fractional_alpha() {
        let opaque = [12, 34, 56, 255, 78, 90, 12, 255];
        let binary_alpha = [12, 34, 56, 0, 78, 90, 12, 255];
        let partial_alpha = [12, 34, 56, 127, 78, 90, 12, 255];
        assert_eq!(image_bc_format(&opaque), Format::Dxt1);
        assert_eq!(image_bc_format(&binary_alpha), Format::Dxt1);
        assert_eq!(image_bc_format(&partial_alpha), Format::Dxt5);
        assert_eq!(
            wgpu_image_bc_format(image_bc_format(&opaque)),
            wgpu::TextureFormat::Bc1RgbaUnorm
        );
        assert_eq!(
            wgpu_image_bc_format(image_bc_format(&binary_alpha)),
            wgpu::TextureFormat::Bc1RgbaUnorm
        );
        assert_eq!(
            wgpu_image_bc_format(image_bc_format(&partial_alpha)),
            wgpu::TextureFormat::Bc3RgbaUnorm
        );
    }

    #[test]
    fn streamed_mips_match_the_full_chain_byte_for_byte() {
        let mut base = vec![0u8; 9 * 5 * 4];
        for (i, pixel) in base.chunks_exact_mut(4).enumerate() {
            pixel.copy_from_slice(&[
                (i * 11) as u8,
                (i * 7) as u8,
                (255usize.saturating_sub(i * 5)) as u8,
                if i % 4 == 0 { 0 } else { 255 },
            ]);
        }
        let full = rgba_mip_chain(9, 5, &base);
        let (mut width, mut height) = (9, 5);
        let mut current = base;
        for (expected_width, expected_height, expected) in full.iter().skip(1) {
            let (next_width, next_height, next) = rgba_mip_next(width, height, &current);
            assert_eq!(
                (next_width, next_height),
                (*expected_width, *expected_height)
            );
            assert_eq!(&next, expected);
            current = next;
            (width, height) = (next_width, next_height);
        }
    }

    #[test]
    fn odd_sized_base_generates_a_complete_mip_chain() {
        let base = vec![255u8; 9 * 5 * 4];
        let chain = rgba_mip_chain(9, 5, &base);
        let dimensions: Vec<(u32, u32)> = chain
            .iter()
            .map(|(width, height, _)| (*width, *height))
            .collect();
        assert_eq!(dimensions, vec![(9, 5), (4, 2), (2, 1), (1, 1)]);
        assert_eq!(chain[0].2, base);
        assert_eq!(chain.last().unwrap().2.len(), 4);
    }

    #[test]
    fn generated_mips_encode_to_valid_bc_block_counts() {
        let mut base = vec![0u8; 9 * 5 * 4];
        for (i, pixel) in base.chunks_exact_mut(4).enumerate() {
            pixel.copy_from_slice(&[
                (i * 11) as u8,
                (i * 7) as u8,
                (255usize.saturating_sub(i * 5)) as u8,
                if i % 4 == 0 { 0 } else { 255 },
            ]);
        }
        let chain = rgba_mip_chain(9, 5, &base);
        for format in [Format::Dxt1, Format::Dxt3, Format::Dxt5] {
            for (width, height, rgba) in chain.iter().skip(1) {
                let encoded = encode_dxt_mip(format, *width, *height, rgba);
                let bytes_per_block = if format == Format::Dxt1 { 8 } else { 16 };
                let expected =
                    ((*width + 3) / 4) as usize * ((*height + 3) / 4) as usize * bytes_per_block;
                assert_eq!(encoded.len(), expected, "{format:?} {width}x{height}");
            }
        }
    }

    use super::*;

    fn tga(bits: u8, pixels: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0; 18];
        bytes[2] = 2; // uncompressed true-color image
        bytes[12..14].copy_from_slice(&1u16.to_le_bytes());
        bytes[14..16].copy_from_slice(&1u16.to_le_bytes());
        bytes[16] = bits;
        bytes[17] = if bits == 32 { 8 } else { 0 };
        bytes.extend_from_slice(pixels);
        bytes
    }

    #[test]
    fn tga_decodes_as_rgba_without_a_dds_header() {
        let mut with_footer = tga(32, &[3, 2, 1, 4]);
        with_footer.extend_from_slice(b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0");
        let (image, alpha) = decode_rgba(&with_footer).unwrap();
        assert!(alpha);
        assert_eq!(image.dimensions(), (1, 1));
        assert_eq!(image.into_raw(), [1, 2, 3, 4]);

        let (image, alpha) = decode_rgba(&tga(24, &[3, 2, 1])).unwrap();
        assert!(!alpha);
        assert_eq!(image.into_raw(), [1, 2, 3, 255]);
    }

    #[test]
    fn worker_decode_produces_complete_rgba_mip_chain_and_budget_size() {
        let image = image::RgbImage::from_pixel(9, 5, image::Rgb([20, 40, 60]));
        let mut encoded = Vec::new();
        image::DynamicImage::ImageRgb8(image)
            .write_to(
                &mut std::io::Cursor::new(&mut encoded),
                image::ImageFormat::Png,
            )
            .unwrap();
        let decoded = decode_for_gpu(&encoded, UploadMode::Decoded, false, 8192).unwrap();
        assert_eq!(decoded.format, DecodedFormat::Rgba8);
        assert_eq!(
            decoded
                .mips
                .iter()
                .map(|mip| (mip.width, mip.height))
                .collect::<Vec<_>>(),
            vec![(9, 5), (4, 2), (2, 1), (1, 1)]
        );
        assert_eq!(decoded.cpu_bytes(), 9 * 5 * 4 + 4 * 2 * 4 + 2 * 1 * 4 + 4);
        assert_eq!(decoded.gpu_bytes(), decoded.cpu_bytes() as u64);
        assert!(!decoded.alpha_texture);
    }

    #[test]
    fn tiny_bc1_alpha_mip_keeps_its_authored_transparency() {
        let mut bytes = vec![0; 128];
        bytes[..4].copy_from_slice(b"DDS ");
        for (o, v) in [
            (4, 124u32),
            (8, 0x81007),
            (12, 1),
            (16, 1),
            (20, 8),
            (76, 32),
            (80, 4),
            (108, 0x1000),
        ] {
            bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes[84..88].copy_from_slice(b"DXT1");
        bytes.extend_from_slice(&[0, 0, 0, 248, 255, 255, 255, 255]);
        let d = Dds::parse(&bytes).unwrap();
        let mut rgba = Vec::new();
        append_mip(&bytes, d.format, &d.mips[0], &mut rgba).unwrap();
        assert_eq!(rgba.len(), 4);
        assert_eq!(rgba[3], 0);
    }
}

#[cfg(test)]
mod emissive_color_tests {
    use super::sample_emissive_rgb;

    #[test]
    fn extracts_dominant_hue_from_colored_glow_on_black_background() {
        let mut img = image::RgbaImage::from_pixel(16, 16, image::Rgba([0, 0, 0, 0]));
        for y in 4..12 {
            for x in 4..12 {
                // Bright golden-orange ring/beam pixel on transparent black background.
                img.put_pixel(x, y, image::Rgba([255, 180, 40, 255]));
            }
        }
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        let rgb = sample_emissive_rgb(&bytes);
        assert!(
            rgb[0] > rgb[1] && rgb[1] > rgb[2],
            "expected warm gold hue, got {rgb:?}"
        );
        assert!(
            rgb[0] > 0.75 && rgb[2] < 0.25,
            "expected saturated gold, got {rgb:?}"
        );
    }
}
