//! Lossless authored terrain DDS uploads. DXT3's unused alpha plane is
//! removed for terrain (the terrain shader reads RGB only), while preserving
//! every decoded RGB value in its four-colour block palette.

use std::sync::atomic::{AtomicU32, Ordering};
static ANISOTROPY: AtomicU32 = AtomicU32::new(16);
pub fn set_anisotropy(level: u8) {
    let value = if [1, 2, 4, 8, 16].contains(&level) {
        level
    } else {
        16
    };
    ANISOTROPY.store(u32::from(value), Ordering::Relaxed);
}
pub fn anisotropy() -> u16 {
    ANISOTROPY.load(Ordering::Relaxed).clamp(1, 16) as u16
}

/// One reusable 64 MiB upload buffer for terrain texture copies. Rows are
/// padded to wgpu's 256-byte copy alignment, and batches are submitted before
/// the fixed staging budget would be exceeded.
pub struct TextureStager {
    buffer: crate::mem_stats::TrackedGpuBuffer,
    capacity: u64,
    offset: u64,
    /// Reused CPU row-padding storage; Queue::write_buffer copies it before
    /// returning, so the same allocation can stage the next upload immediately.
    scratch: Vec<u8>,
    encoder: Option<wgpu::CommandEncoder>,
}

impl TextureStager {
    pub const CAPACITY: u64 = 64 * 1024 * 1024;

    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("persistent terrain texture staging buffer"),
                    size: Self::CAPACITY,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            ),
            capacity: Self::CAPACITY,
            offset: 0,
            scratch: Vec::new(),
            encoder: None,
        }
    }

    /// Stage one tightly-packed payload and encode its texture copy. Row and
    /// row-count arguments are in texel-block units for compressed formats.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        data: &[u8],
        bytes_per_row: usize,
        rows_per_image: usize,
        mip_level: u32,
        origin: wgpu::Origin3d,
        extent: wgpu::Extent3d,
    ) -> Result<(), String> {
        if bytes_per_row == 0 || rows_per_image == 0 || extent.depth_or_array_layers == 0 {
            return Err("invalid terrain texture staging layout".into());
        }
        let depth = extent.depth_or_array_layers as usize;
        let source_layer = bytes_per_row
            .checked_mul(rows_per_image)
            .ok_or("terrain texture source row layout overflow")?;
        let source_size = source_layer
            .checked_mul(depth)
            .ok_or("terrain texture source size overflow")?;
        if data.len() != source_size {
            return Err(format!(
                "terrain texture source length mismatch: expected {source_size}, got {}",
                data.len()
            ));
        }

        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded_row = bytes_per_row
            .checked_add(alignment - 1)
            .ok_or("terrain texture row alignment overflow")?
            / alignment
            * alignment;
        let padded_layer = padded_row
            .checked_mul(rows_per_image)
            .ok_or("terrain texture padded layer overflow")?;
        let padded_size = padded_layer
            .checked_mul(depth)
            .ok_or("terrain texture padded size overflow")?;
        if padded_size as u64 > self.capacity {
            return Err(format!(
                "one terrain texture copy needs {:.1} MiB; staging limit is {:.1} MiB",
                padded_size as f64 / (1024. * 1024.),
                self.capacity as f64 / (1024. * 1024.)
            ));
        }
        if self.offset + padded_size as u64 > self.capacity {
            self.flush(device, queue);
        }

        let offset = self.offset;
        if padded_row == bytes_per_row {
            // Rows already satisfy wgpu's 256-byte alignment (true for all
            // standard 256/512/1024 BC1, BC2, and RGBA8 terrain textures).
            // Upload straight from the caller's slice with zero extra copy.
            queue.write_buffer(&self.buffer, offset, data);
        } else {
            const ZERO_PAD: [u8; wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize] =
                [0u8; wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize];
            if let Some(mut view) = wgpu::BufferSize::new(padded_size as u64)
                .and_then(|size| queue.write_buffer_with(&self.buffer, offset, size))
            {
                let mut dst = view.slice(..);
                for layer in 0..depth {
                    for row in 0..rows_per_image {
                        let source = layer * source_layer + row * bytes_per_row;
                        let destination = layer * padded_layer + row * padded_row;
                        let row_end = destination + bytes_per_row;
                        let padded_end = destination + padded_row;
                        dst.slice(destination..row_end)
                            .copy_from_slice(&data[source..source + bytes_per_row]);
                        dst.slice(row_end..padded_end)
                            .copy_from_slice(&ZERO_PAD[..padded_end - row_end]);
                    }
                }
            } else {
                self.scratch.resize(padded_size, 0);
                for layer in 0..depth {
                    for row in 0..rows_per_image {
                        let source = layer * source_layer + row * bytes_per_row;
                        let destination = layer * padded_layer + row * padded_row;
                        let row_end = destination + bytes_per_row;
                        let padded_end = destination + padded_row;
                        self.scratch[destination..row_end]
                            .copy_from_slice(&data[source..source + bytes_per_row]);
                        self.scratch[row_end..padded_end].fill(0);
                    }
                }
                queue.write_buffer(&self.buffer, offset, &self.scratch);
            }
        }
        let encoder = self.encoder.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain texture upload batch"),
            })
        });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(
                        u32::try_from(padded_row)
                            .map_err(|_| "terrain padded row exceeds wgpu limits")?,
                    ),
                    rows_per_image: Some(
                        u32::try_from(rows_per_image)
                            .map_err(|_| "terrain rows per image exceeds wgpu limits")?,
                    ),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            extent,
        );
        self.offset += padded_size as u64;
        Ok(())
    }

    /// Submit one staging batch. This deliberately does not poll or wait:
    /// a later batch may immediately reuse the same buffer, and queue ordering
    /// keeps its writes behind the submitted copies.
    pub fn flush(&mut self, _device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(encoder) = self.encoder.take() {
            queue.submit(Some(encoder.finish()));
            self.offset = 0;
        }
    }

    /// Finish a complete upload set. Batches may have been submitted by write
    /// as the 64 MiB staging budget filled; perform the only blocking poll after
    /// the final batch, never between those batches.
    pub fn finish(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.flush(device, queue);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }
}

/// Viewer colour layers tile without mirrored 2x2 motifs. Masks/lightmaps
/// deliberately use a separate clamped sampler; authored mips stay intact.
pub fn color_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: anisotropy(),
        ..Default::default()
    })
}

/// Native array groups: BC1 256/512/1024, then BC2 256/512/1024.
/// DXT3 sources are converted losslessly to BC1 because terrain samples only
/// RGB. Incomplete chains and non-square/other formats use the decoded fallback.
pub fn native_group(source: &[u8], enabled: bool) -> Option<usize> {
    if !enabled {
        return None;
    }
    let info = match crate::terrain_sampling::parse_terrain_dds(source) {
        Ok(info) => info,
        Err(error) => {
            // TGA and other loose image formats intentionally take the decoded
            // path. A file that advertises itself as DDS but cannot be parsed is
            // different: name the rejected native-upload fast path before the
            // caller falls back to the decoded image.
            if source.starts_with(b"DDS ") {
                eprintln!("[TerrainUpload] invalid terrain DDS; using decoded fallback: {error}");
            }
            return None;
        }
    };
    if info.width != info.height
        || ![256, 512, 1024].contains(&info.width)
        || info.authored_mips != info.width.ilog2() + 1
    {
        return None;
    }
    match info.format {
        crate::terrain_sampling::DxtFormat::Dxt1 | crate::terrain_sampling::DxtFormat::Dxt3 => {
            // DXT3's explicit alpha nibbles are unused by terrain_gpu.wgsl.
            // Its colour block is BC1's four-colour block with the same palette.
            Some(info.width.ilog2() as usize - 8)
        }
        _ => None,
    }
}

/// Convert one DXT3 colour block to a BC1 four-colour block without changing
/// the decoded RGB palette. DXT3 always decodes its colour block in four-colour
/// mode; BC1 requires c0 > c1 for the same mode.
fn dxt3_color_to_bc1(block: &[u8]) -> [u8; 8] {
    debug_assert_eq!(block.len(), 8);
    let mut c0 = u16::from_le_bytes([block[0], block[1]]);
    let mut c1 = u16::from_le_bytes([block[2], block[3]]);
    let mut selectors = u32::from_le_bytes(block[4..8].try_into().unwrap());

    if c0 == c1 {
        // All four DXT3 palette entries decode to this one endpoint colour.
        // Make a valid BC1 four-colour pair with the original value at one
        // endpoint, then select that endpoint for all 16 texels.
        if c0 == 0 {
            c0 = 1;
            c1 = 0;
            selectors = 0x5555_5555; // selector 1 -> c1 == original zero
        } else {
            c1 = c0 - 1;
            selectors = 0; // selector 0 -> c0 == original endpoint
        }
    } else if c0 < c1 {
        // Swapping endpoints reverses both interpolants: old selector 2 is
        // new selector 3 and vice versa. Endpoints 0/1 swap as well.
        std::mem::swap(&mut c0, &mut c1);
        let mut remapped = 0u32;
        for pixel in 0..16 {
            let old = (selectors >> (pixel * 2)) & 3;
            let new = match old {
                0 => 1,
                1 => 0,
                2 => 3,
                _ => 2,
            };
            remapped |= new << (pixel * 2);
        }
        selectors = remapped;
    }

    let mut output = [0u8; 8];
    output[..2].copy_from_slice(&c0.to_le_bytes());
    output[2..4].copy_from_slice(&c1.to_le_bytes());
    output[4..].copy_from_slice(&selectors.to_le_bytes());
    output
}

/// Convert the colour portion of every DXT3 block in every authored mip.
/// The eight explicit-alpha bytes per block are deliberately discarded.
pub fn convert_dxt3_payload(source: &[u8]) -> Result<Vec<u8>, String> {
    let info = crate::terrain_sampling::parse_terrain_dds(source)?;
    if info.format != crate::terrain_sampling::DxtFormat::Dxt3 {
        return Err("terrain DXT3-to-BC1 conversion requires a DXT3 source".into());
    }

    let mut total_blocks = 0usize;
    for mip in 0..info.authored_mips {
        let width = (info.width >> mip).max(1) as usize;
        let height = (info.height >> mip).max(1) as usize;
        let blocks = width.div_ceil(4) * height.div_ceil(4);
        total_blocks = total_blocks
            .checked_add(blocks)
            .ok_or("terrain DXT3 mip size overflow")?;
    }
    let out_len = total_blocks
        .checked_mul(8)
        .ok_or("terrain DXT3 payload size overflow")?;
    let mut src_offset = 128usize;
    let mut output = Vec::with_capacity(out_len);
    for mip in 0..info.authored_mips {
        let width = (info.width >> mip).max(1) as usize;
        let height = (info.height >> mip).max(1) as usize;
        let blocks = width.div_ceil(4) * height.div_ceil(4);
        let src_len = blocks
            .checked_mul(16)
            .ok_or("terrain DXT3 mip size overflow")?;
        let src_end = src_offset
            .checked_add(src_len)
            .ok_or("terrain DXT3 payload size overflow")?;
        let mip_bytes = source
            .get(src_offset..src_end)
            .ok_or_else(|| format!("truncated terrain DXT3 mip level {mip}"))?;
        for block in mip_bytes.chunks_exact(16) {
            output.extend_from_slice(&dxt3_color_to_bc1(&block[8..16]));
        }
        src_offset = src_end;
    }
    Ok(output)
}

pub fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stager: &mut TextureStager,
    texture: &wgpu::Texture,
    source: &[u8],
    index: u32,
) -> Result<(), String> {
    let info = crate::terrain_sampling::parse_terrain_dds(source)?;
    let converted;
    let (payload, block_bytes, mut offset) =
        if info.format == crate::terrain_sampling::DxtFormat::Dxt3 {
            converted = convert_dxt3_payload(source)?;
            (converted.as_slice(), 8usize, 0usize)
        } else {
            (source, info.format.block_bytes(), 128usize)
        };

    for mip in 0..info.authored_mips {
        let width = (info.width >> mip).max(1);
        let height = (info.height >> mip).max(1);
        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);
        let row = blocks_x as usize * block_bytes;
        let len = row
            .checked_mul(blocks_y as usize)
            .ok_or("terrain upload mip size overflow")?;
        let end = offset
            .checked_add(len)
            .ok_or("terrain upload offset overflow")?;
        let mip_bytes = payload
            .get(offset..end)
            .ok_or_else(|| format!("truncated terrain upload mip level {mip}"))?;
        stager.write(
            device,
            queue,
            texture,
            mip_bytes,
            row,
            blocks_y as usize,
            mip,
            wgpu::Origin3d {
                x: 0,
                y: 0,
                z: index,
            },
            wgpu::Extent3d {
                // BC copies use physical block extents even for 2x2/1x1 mips.
                width: blocks_x * 4,
                height: blocks_y * 4,
                depth_or_array_layers: 1,
            },
        )?;
        offset = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(side: u32, mips: u32, format: &[u8; 4]) -> Vec<u8> {
        let mut bytes = vec![0u8; 128];
        bytes[..4].copy_from_slice(b"DDS ");
        for (offset, value) in [
            (4, 124u32),
            (12, side),
            (16, side),
            (28, mips),
            (76, 32),
            (80, 4),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[84..88].copy_from_slice(format);
        let block_bytes = if format == b"DXT1" { 8 } else { 16 };
        for mip in 0..mips {
            let blocks = (side >> mip).max(1).div_ceil(4) as usize;
            bytes.resize(bytes.len() + blocks * blocks * block_bytes, 0);
        }
        bytes
    }

    fn decode_565(value: u16) -> [u8; 3] {
        let r = u32::from((value >> 11) & 31);
        let g = u32::from((value >> 5) & 63);
        let b = u32::from(value & 31);
        [
            ((r * 255 + 15) / 31) as u8,
            ((g * 255 + 31) / 63) as u8,
            ((b * 255 + 15) / 31) as u8,
        ]
    }

    /// DXT3 colour decoding always uses the four-colour palette, even when
    /// its stored endpoints are in ascending order.
    fn decode_four_colour(block: &[u8; 8]) -> [[u8; 3]; 16] {
        let c0 = u16::from_le_bytes([block[0], block[1]]);
        let c1 = u16::from_le_bytes([block[2], block[3]]);
        let a = decode_565(c0);
        let b = decode_565(c1);
        let mut palette = [a, b, [0; 3], [0; 3]];
        for channel in 0..3 {
            palette[2][channel] = ((2 * u16::from(a[channel]) + u16::from(b[channel])) / 3) as u8;
            palette[3][channel] = ((u16::from(a[channel]) + 2 * u16::from(b[channel])) / 3) as u8;
        }
        let selectors = u32::from_le_bytes(block[4..8].try_into().unwrap());
        std::array::from_fn(|pixel| palette[((selectors >> (pixel * 2)) & 3) as usize])
    }

    fn decode_bc1_four_colour(block: &[u8; 8]) -> [[u8; 3]; 16] {
        let c0 = u16::from_le_bytes([block[0], block[1]]);
        let c1 = u16::from_le_bytes([block[2], block[3]]);
        assert!(c0 > c1, "converted BC1 block must stay in four-colour mode");
        decode_four_colour(block)
    }

    fn deterministic_bytes(seed: &mut u32) -> u8 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed >> 11) as u8
    }

    #[test]
    fn groups_convert_dxt3_to_bc1_and_preserve_native_dimensions_and_mips() {
        for (size_index, side) in [256u32, 512, 1024].into_iter().enumerate() {
            let full_mips = side.ilog2() + 1;
            assert_eq!(
                native_group(&source(side, full_mips, b"DXT1"), true),
                Some(size_index)
            );
            assert_eq!(
                native_group(&source(side, full_mips, b"DXT3"), true),
                Some(size_index)
            );
        }
        assert_eq!(native_group(&source(256, 1, b"DXT1"), true), None);
        assert_eq!(native_group(&source(256, 9, b"DXT5"), true), None);
        assert_eq!(native_group(&source(256, 8, b"DXT3"), true), None);
        assert_eq!(native_group(&source(256, 9, b"DXT3"), false), None);
        assert_eq!(native_group(&[], true), None);
    }

    #[test]
    fn conversion_preserves_every_rgb_selector_for_both_endpoint_orders() {
        let mut seed = 0x5eed_142u32;
        for _ in 0..4096 {
            let mut original = [0u8; 8];
            for value in &mut original {
                *value = deterministic_bytes(&mut seed);
            }
            // Force coverage of equal, ascending, and descending endpoint pairs.
            let mode = seed % 3;
            let mut c0 = u16::from_le_bytes([original[0], original[1]]);
            let mut c1 = u16::from_le_bytes([original[2], original[3]]);
            if mode == 0 {
                c1 = c0;
            } else if mode == 1 && c0 > c1 {
                std::mem::swap(&mut c0, &mut c1);
            } else if mode == 2 && c0 < c1 {
                std::mem::swap(&mut c0, &mut c1);
            }
            original[..2].copy_from_slice(&c0.to_le_bytes());
            original[2..4].copy_from_slice(&c1.to_le_bytes());

            let converted = dxt3_color_to_bc1(&original);
            assert_eq!(
                decode_four_colour(&original),
                decode_bc1_four_colour(&converted)
            );
        }
    }

    #[test]
    fn equal_endpoint_extremes_remain_exact_in_bc1_four_colour_mode() {
        for endpoint in [0u16, 1, 0x1234, u16::MAX] {
            let mut original = [0u8; 8];
            original[..2].copy_from_slice(&endpoint.to_le_bytes());
            original[2..4].copy_from_slice(&endpoint.to_le_bytes());
            original[4..].copy_from_slice(&0xe4e4_e4e4u32.to_le_bytes());
            let converted = dxt3_color_to_bc1(&original);
            assert_eq!(
                decode_four_colour(&original),
                decode_bc1_four_colour(&converted)
            );
        }
    }

    #[test]
    fn full_dxt3_mip_chain_discards_only_alpha_blocks() {
        let side = 256u32;
        let mip_count = side.ilog2() + 1;
        let mut dds = source(side, mip_count, b"DXT3");
        let mut seed = 0x1420_26u32;
        let mut src_offset = 128usize;
        // Populate every authored mip before converting the chain.
        for mip in 0..mip_count {
            let width = (side >> mip).max(1) as usize;
            let blocks = width.div_ceil(4) * width.div_ceil(4);
            for _ in 0..blocks {
                for byte in &mut dds[src_offset..src_offset + 16] {
                    *byte = deterministic_bytes(&mut seed);
                }
                src_offset += 16;
            }
        }
        let converted = convert_dxt3_payload(&dds).unwrap();
        src_offset = 128;
        let mut dst_offset = 0usize;
        for mip in 0..mip_count {
            let width = (side >> mip).max(1) as usize;
            let blocks = width.div_ceil(4) * width.div_ceil(4);
            for _ in 0..blocks {
                let before: [u8; 8] = dds[src_offset + 8..src_offset + 16].try_into().unwrap();
                let after: [u8; 8] = converted[dst_offset..dst_offset + 8].try_into().unwrap();
                assert_eq!(decode_four_colour(&before), decode_bc1_four_colour(&after));
                src_offset += 16;
                dst_offset += 8;
            }
        }
        assert_eq!(dst_offset, converted.len());
    }

    #[test]
    fn non_dxt3_payloads_are_not_accepted_by_the_converter() {
        assert!(convert_dxt3_payload(&source(256, 1, b"DXT1")).is_err());
    }
}
