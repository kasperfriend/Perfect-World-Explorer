#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasFormat {
    Bc1,
    Bc3,
}
impl AtlasFormat {
    pub fn bytes_per_block(self) -> usize {
        match self {
            Self::Bc1 => 8,
            Self::Bc3 => 16,
        }
    }
}
#[derive(Clone, Debug)]
pub struct CompressedAtlas {
    pub format: AtlasFormat,
    pub levels: Vec<Vec<u8>>,
    pub total_bytes: usize,
}
fn pack565(c: [u8; 4]) -> u16 {
    let r = (u32::from(c[0]) * 31 + 127) / 255;
    let g = (u32::from(c[1]) * 63 + 127) / 255;
    let b = (u32::from(c[2]) * 31 + 127) / 255;
    ((r << 11) | (g << 5) | b) as u16
}
fn unpack565(v: u16) -> [u8; 3] {
    let r = u32::from((v >> 11) & 31);
    let g = u32::from((v >> 5) & 63);
    let b = u32::from(v & 31);
    [
        ((r * 255 + 15) / 31) as u8,
        ((g * 255 + 31) / 63) as u8,
        ((b * 255 + 15) / 31) as u8,
    ]
}
fn color_block(pixels: &[[u8; 4]; 16], punch: bool) -> [u8; 8] {
    // Exact fast path for uniform/solid 4x4 blocks: skips the scalar covariance
    // matrix and 4-iteration power method with identical BC1 endpoints.
    let first = pixels[0];
    if pixels[1..].iter().all(|&p| {
        p[0] == first[0]
            && p[1] == first[1]
            && p[2] == first[2]
            && (!punch || (p[3] < 128) == (first[3] < 128))
            && (punch || (p[3] == 0) == (first[3] == 0))
    }) {
        let mut c0 = pack565(first);
        let mut c1 = c0;
        let has_transparent = punch && first[3] < 128;
        if has_transparent {
            if c0 == c1 {
                if c1 < u16::MAX {
                    c1 += 1;
                } else {
                    c0 -= 1;
                }
            }
            let mut out = [0u8; 8];
            out[0..2].copy_from_slice(&c0.to_le_bytes());
            out[2..4].copy_from_slice(&c1.to_le_bytes());
            out[4..8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
            return out;
        }
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&c0.to_le_bytes());
        out[2..4].copy_from_slice(&c1.to_le_bytes());
        return out;
    }
    // Principal-component endpoints follow the RGB variation of this 4x4
    // block, avoiding the severe hue collapse of a luminance-only range.
    let mut mean = [0.0f32; 3];
    let mut samples = [[0.0f32; 3]; 16];
    let mut count = 0usize;
    for (i, &pixel) in pixels.iter().enumerate() {
        if (punch && pixel[3] < 128) || (!punch && pixel[3] == 0) {
            continue;
        }
        samples[i] = [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32];
        for c in 0..3 {
            mean[c] += samples[i][c];
        }
        count += 1;
    }
    if count == 0 {
        mean = [0.0; 3];
    } else {
        for c in 0..3 {
            mean[c] /= count as f32;
        }
    }
    let mut covariance = [[0.0f32; 3]; 3];
    for (i, &pixel) in pixels.iter().enumerate() {
        if (punch && pixel[3] < 128) || (!punch && pixel[3] == 0) {
            continue;
        }
        for r in 0..3 {
            for c in 0..3 {
                covariance[r][c] += (samples[i][r] - mean[r]) * (samples[i][c] - mean[c]);
            }
        }
    }
    let mut axis = [0.57735026f32; 3];
    for _ in 0..4 {
        let next = [
            covariance[0][0] * axis[0] + covariance[0][1] * axis[1] + covariance[0][2] * axis[2],
            covariance[1][0] * axis[0] + covariance[1][1] * axis[1] + covariance[1][2] * axis[2],
            covariance[2][0] * axis[0] + covariance[2][1] * axis[1] + covariance[2][2] * axis[2],
        ];
        let length = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2]).sqrt();
        if length > 1.0e-5 {
            axis = [next[0] / length, next[1] / length, next[2] / length];
        } else {
            axis = [1.0, 0.0, 0.0];
            break;
        }
    }
    let (mut lo, mut hi) = ([0u8; 4], [0u8; 4]);
    let (mut lo_projection, mut hi_projection) = (f32::INFINITY, f32::NEG_INFINITY);
    for &pixel in pixels {
        if (punch && pixel[3] < 128) || (!punch && pixel[3] == 0) {
            continue;
        }
        let projection = f32::from(pixel[0]) * axis[0]
            + f32::from(pixel[1]) * axis[1]
            + f32::from(pixel[2]) * axis[2];
        if projection < lo_projection {
            lo_projection = projection;
            lo = pixel;
        }
        if projection > hi_projection {
            hi_projection = projection;
            hi = pixel;
        }
    }
    if count == 0 {
        lo = [0, 0, 0, 255];
        hi = lo;
    }
    let (mut c0, mut c1) = (pack565(hi), pack565(lo));
    if punch {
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
            if c0 > 0 {
                c1 = c0 - 1;
            } else {
                c0 = 1;
            }
        }
    }
    let p0 = unpack565(c0);
    let p1 = unpack565(c1);
    let mut palette = [[0u8; 3]; 4];
    palette[0] = p0;
    palette[1] = p1;
    for c in 0..3 {
        if punch {
            palette[2][c] = ((u16::from(p0[c]) + u16::from(p1[c])) / 2) as u8;
        } else {
            palette[2][c] = ((2 * u16::from(p0[c]) + u16::from(p1[c])) / 3) as u8;
            palette[3][c] = ((u16::from(p0[c]) + 2 * u16::from(p1[c])) / 3) as u8;
        }
    }
    let mut selectors = 0u32;
    for (i, p) in pixels.iter().enumerate() {
        let selected = if punch && p[3] < 128 {
            3
        } else {
            let limit = if punch { 3 } else { 4 };
            let mut best = 0usize;
            let mut error_best = u32::MAX;
            for (n, q) in palette.iter().enumerate().take(limit) {
                let dr = i32::from(p[0]) - i32::from(q[0]);
                let dg = i32::from(p[1]) - i32::from(q[1]);
                let db = i32::from(p[2]) - i32::from(q[2]);
                let error = (dr * dr + dg * dg + db * db) as u32;
                if error < error_best {
                    error_best = error;
                    best = n;
                }
            }
            best as u32
        };
        selectors |= selected << (2 * i);
    }
    let mut out = [0u8; 8];
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..].copy_from_slice(&selectors.to_le_bytes());
    out
}
fn alpha_block(pixels: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut a0 = 0u8;
    let mut a1 = 255u8;
    for p in pixels {
        a0 = a0.max(p[3]);
        a1 = a1.min(p[3]);
    }
    let mut palette = [0u8; 8];
    palette[0] = a0;
    palette[1] = a1;
    if a0 > a1 {
        for i in 1..=6 {
            palette[i + 1] =
                (((7 - i) as u16 * u16::from(a0) + i as u16 * u16::from(a1)) / 7) as u8;
        }
    } else {
        for i in 1..=4 {
            palette[i + 1] =
                (((5 - i) as u16 * u16::from(a0) + i as u16 * u16::from(a1)) / 5) as u8;
        }
        palette[6] = 0;
        palette[7] = 255;
    }
    let mut selectors = 0u64;
    for (i, p) in pixels.iter().enumerate() {
        let mut best = 0usize;
        let mut error_best = u16::MAX;
        for (n, &v) in palette.iter().enumerate() {
            let error = u16::from(p[3].abs_diff(v));
            if error < error_best {
                error_best = error;
                best = n;
            }
        }
        selectors |= (best as u64) << (3 * i);
    }
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    for i in 0..6 {
        out[i + 2] = (selectors >> (8 * i)) as u8;
    }
    out
}
fn encode_block(
    src: &[u8],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    format: AtlasFormat,
    out: &mut [u8],
) {
    let mut pixels = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            let sx = (bx * 4 + x).min(width - 1);
            let sy = (by * 4 + y).min(height - 1);
            let offset = (sy * width + sx) * 4;
            pixels[y * 4 + x].copy_from_slice(&src[offset..offset + 4]);
        }
    }
    match format {
        AtlasFormat::Bc1 => {
            let punch = pixels.iter().any(|p| p[3] < 128);
            out[..8].copy_from_slice(&color_block(&pixels, punch));
        }
        AtlasFormat::Bc3 => {
            out[..8].copy_from_slice(&alpha_block(&pixels));
            out[8..16].copy_from_slice(&color_block(&pixels, false));
        }
    }
}
/// Encode both supported atlas formats with one parallel block-row worker
/// team. Tile dedup needs both hashes, so launching a second team per mip only
/// adds scheduling overhead without exposing more parallel work.
fn encode_level_pair(width: u32, height: u32, rgba: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("scenery atlas mip size overflow")?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(format!(
            "invalid scenery atlas mip {}x{} ({} bytes, expected {expected})",
            width,
            height,
            rgba.len()
        ));
    }

    let blocks_x = (width as usize).div_ceil(4);
    let blocks_y = (height as usize).div_ceil(4);
    let row_bytes_bc1 = blocks_x * AtlasFormat::Bc1.bytes_per_block();
    let row_bytes_bc3 = blocks_x * AtlasFormat::Bc3.bytes_per_block();
    let mut bc1 = vec![0u8; row_bytes_bc1 * blocks_y];
    let mut bc3 = vec![0u8; row_bytes_bc3 * blocks_y];
    let workers = if serial_encode_active() || blocks_y < 16 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .saturating_sub(1)
            .clamp(1, 8)
            .min(blocks_y)
    };
    let rows_per_worker = blocks_y.div_ceil(workers);

    std::thread::scope(|scope| {
        let bc1_chunks = bc1.chunks_mut(row_bytes_bc1 * rows_per_worker);
        let bc3_chunks = bc3.chunks_mut(row_bytes_bc3 * rows_per_worker);
        for (chunk_index, (bc1_chunk, bc3_chunk)) in bc1_chunks.zip(bc3_chunks).enumerate() {
            let first_row = chunk_index * rows_per_worker;
            scope.spawn(move || {
                for (local_row, (bc1_row, bc3_row)) in bc1_chunk
                    .chunks_mut(row_bytes_bc1)
                    .zip(bc3_chunk.chunks_mut(row_bytes_bc3))
                    .enumerate()
                {
                    let by = first_row + local_row;
                    for bx in 0..blocks_x {
                        let bc1_start = bx * AtlasFormat::Bc1.bytes_per_block();
                        let bc3_start = bx * AtlasFormat::Bc3.bytes_per_block();
                        encode_block(
                            rgba,
                            width as usize,
                            height as usize,
                            bx,
                            by,
                            AtlasFormat::Bc1,
                            &mut bc1_row[bc1_start..bc1_start + 8],
                        );
                        encode_block(
                            rgba,
                            width as usize,
                            height as usize,
                            bx,
                            by,
                            AtlasFormat::Bc3,
                            &mut bc3_row[bc3_start..bc3_start + 16],
                        );
                    }
                }
            });
        }
    });

    Ok((bc1, bc3))
}

fn encode_level(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: AtlasFormat,
) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("scenery atlas mip size overflow")?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(format!(
            "invalid scenery atlas mip {}x{} ({} bytes, expected {expected})",
            width,
            height,
            rgba.len()
        ));
    }
    let blocks_x = (width as usize).div_ceil(4);
    let blocks_y = (height as usize).div_ceil(4);
    let block_bytes = format.bytes_per_block();
    let row_bytes = blocks_x * block_bytes;
    let mut output = vec![0u8; row_bytes * blocks_y];
    let workers = if serial_encode_active() || blocks_y < 16 {
        1
    } else {
        // Bounded per-level team avoids oversubscription under the ordered
        // parallel page finalizer pool while keeping single-page encodes fast.
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .saturating_sub(1)
            .clamp(1, 4)
            .min(blocks_y)
    };
    let rows_per_worker = blocks_y.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in output.chunks_mut(row_bytes * rows_per_worker).enumerate() {
            let first_row = chunk_index * rows_per_worker;
            scope.spawn(move || {
                for (local_row, row) in chunk.chunks_mut(row_bytes).enumerate() {
                    for bx in 0..blocks_x {
                        let start = bx * block_bytes;
                        encode_block(
                            rgba,
                            width as usize,
                            height as usize,
                            bx,
                            first_row + local_row,
                            format,
                            &mut row[start..start + block_bytes],
                        );
                    }
                }
            });
        }
    });
    Ok(output)
}
pub fn choose_format(levels: &[(u32, u32, &[u8])]) -> Result<AtlasFormat, String> {
    if levels.is_empty() {
        return Err("scenery atlas has no mip levels".into());
    }
    for &(width, height, bytes) in levels {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or("scenery atlas mip size overflow")?;
        if bytes.len() != expected {
            return Err(format!(
                "invalid scenery atlas mip {}x{} ({} bytes, expected {expected})",
                width,
                height,
                bytes.len()
            ));
        }
        if bytes[3..].iter().step_by(4).any(|a| *a != 0 && *a != 255) {
            return Ok(AtlasFormat::Bc3);
        }
    }
    Ok(AtlasFormat::Bc1)
}
std::thread_local! {
    static SERIAL_ENCODE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn serial_encode_active() -> bool {
    SERIAL_ENCODE_DEPTH.with(|d| d.get() > 0)
}

/// Run `f` with nested BC row-team spawning suppressed so outer parallel page
/// finalizer pools saturate cores cleanly without L3 thrashing.
pub fn with_serial_encode<T>(f: impl FnOnce() -> T) -> T {
    SERIAL_ENCODE_DEPTH.with(|d| d.set(d.get() + 1));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SERIAL_ENCODE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    let _reset = Reset;
    f()
}

pub fn encode_levels(levels: &[(u32, u32, &[u8])]) -> Result<CompressedAtlas, String> {
    let format = choose_format(levels)?;
    let mut encoded = Vec::with_capacity(levels.len());
    let mut total_bytes = 0usize;
    for &(width, height, rgba) in levels {
        let mip = encode_level(width, height, rgba, format)?;
        total_bytes = total_bytes
            .checked_add(mip.len())
            .ok_or("compressed scenery atlas size overflow")?;
        encoded.push(mip);
    }
    Ok(CompressedAtlas {
        format,
        levels: encoded,
        total_bytes,
    })
}
/// Fast content hash of a large power-of-two atlas tile's source RGBA pixels.
///
/// Because `encode_level_pair` and the 2x2 rounded box reduction are pure
/// deterministic functions of the RGBA source, identical source hashes guarantee
/// identical BC1/BC3 encodings and mip chains without paying for a discarded
/// dual-format full-mip-chain encode during atlas packing.
pub fn source_tile_hash(rgba: &[u8], width: u32, height: u32) -> Result<[u8; 32], String> {
    use sha2::{Digest, Sha256};

    if width < 512 || height < 512 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(format!(
            "BC tile dimensions must be powers of two >= 512, got {width}x{height}"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("BC tile byte length overflow")?;
    if rgba.len() != expected {
        return Err(format!(
            "BC tile has {} bytes, expected {expected}",
            rgba.len()
        ));
    }
    let mut source_hash = Sha256::new();
    source_hash.update(b"PWE-source-atlas-tile-v1");
    source_hash.update(width.to_le_bytes());
    source_hash.update(height.to_le_bytes());
    source_hash.update(rgba);
    Ok(source_hash.finalize().into())
}

/// Hash a large atlas tile after encoding its full mip chain in both BC formats.
///
/// Keep only the previous mip while producing the next one. A 4096² RGBA tile
/// can be 64 MiB; retaining a clone of the source plus all seven reductions
/// needlessly multiplies the peak temporary memory during the background build.
pub fn encoded_tile_hashes(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<([u8; 32], [u8; 32], [u8; 32]), String> {
    use sha2::{Digest, Sha256};

    if width < 512 || height < 512 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(format!(
            "BC tile dimensions must be powers of two >= 512, got {width}x{height}"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("BC tile byte length overflow")?;
    if rgba.len() != expected {
        return Err(format!(
            "BC tile has {} bytes, expected {expected}",
            rgba.len()
        ));
    }

    // Raster BC equality alone is insufficient: RT material extraction samples
    // the original RGBA atlas. Preserve that source identity as well, so BC
    // quantization cannot merge tiles with different CPU-side albedo or alpha.
    let mut source_hash = Sha256::new();
    source_hash.update(b"PWE-source-atlas-tile-v1");
    source_hash.update(width.to_le_bytes());
    source_hash.update(height.to_le_bytes());
    source_hash.update(rgba);
    let mut bc1_hash = Sha256::new();
    let mut bc3_hash = Sha256::new();
    for (hash, format) in [
        (&mut bc1_hash, AtlasFormat::Bc1),
        (&mut bc3_hash, AtlasFormat::Bc3),
    ] {
        hash.update(b"PWE-encoded-atlas-tile-v1");
        hash.update(width.to_le_bytes());
        hash.update(height.to_le_bytes());
        hash.update([match format {
            AtlasFormat::Bc1 => 1,
            AtlasFormat::Bc3 => 3,
        }]);
    }

    let (mut mip_width, mut mip_height) = (width as usize, height as usize);
    let mut owned_mip: Option<Vec<u8>> = None;
    for level in 0..8 {
        let pixels = owned_mip.as_deref().unwrap_or(rgba);
        let (level_width, level_height) = (mip_width as u32, mip_height as u32);
        let (bc1, bc3) = encode_level_pair(level_width, level_height, pixels)?;
        for (hash, encoded) in [(&mut bc1_hash, bc1), (&mut bc3_hash, bc3)] {
            hash.update(level_width.to_le_bytes());
            hash.update(level_height.to_le_bytes());
            hash.update(encoded);
        }

        if level == 7 {
            break;
        }

        // Match Page::finish's exact 2x2 rounded box reduction. The tile's
        // 512-byte block alignment ensures the independently generated mip
        // chain cannot straddle another tile's pixels at any supported level.
        let (next_width, next_height) = (mip_width / 2, mip_height / 2);
        let mut next = vec![0u8; next_width * next_height * 4];
        for y in 0..next_height {
            for x in 0..next_width {
                let a = (2 * y * mip_width + 2 * x) * 4;
                let b = a + mip_width * 4;
                let dst = (y * next_width + x) * 4;
                for c in 0..4 {
                    next[dst + c] = ((pixels[a + c] as u32
                        + pixels[a + 4 + c] as u32
                        + pixels[b + c] as u32
                        + pixels[b + 4 + c] as u32
                        + 2)
                        >> 2) as u8;
                }
            }
        }
        owned_mip = Some(next);
        mip_width = next_width;
        mip_height = next_height;
    }

    Ok((
        source_hash.finalize().into(),
        bc1_hash.finalize().into(),
        bc3_hash.finalize().into(),
    ))
}

pub fn estimated_bytes(width: u32, height: u32, mip_count: u32, format: AtlasFormat) -> usize {
    (0..mip_count)
        .map(|level| {
            let w = (width >> level).max(1);
            let h = (height >> level).max(1);
            w.div_ceil(4) as usize * h.div_ceil(4) as usize * format.bytes_per_block()
        })
        .sum()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opaque_and_binary_alpha_atlases_use_bc1() {
        let opaque = vec![55u8, 105, 170, 255].repeat(16);
        assert_eq!(choose_format(&[(4, 4, &opaque)]).unwrap(), AtlasFormat::Bc1);
        let mut cutout = opaque.clone();
        cutout[3] = 0;
        assert_eq!(choose_format(&[(4, 4, &cutout)]).unwrap(), AtlasFormat::Bc1);
    }
    #[test]
    fn fractional_mip_alpha_selects_bc3() {
        let mut mip = vec![55u8, 105, 170, 255].repeat(16);
        mip[3] = 128;
        assert_eq!(choose_format(&[(4, 4, &mip)]).unwrap(), AtlasFormat::Bc3);
    }
    #[test]
    fn block_sizes_match_four_and_eight_bits_per_pixel() {
        let opaque = vec![80u8, 120, 180, 255].repeat(16);
        let bc1 = encode_levels(&[(4, 4, &opaque)]).unwrap();
        assert_eq!(bc1.format, AtlasFormat::Bc1);
        assert_eq!(bc1.total_bytes, 8);
        let mut fractional = opaque;
        fractional[3] = 128;
        let bc3 = encode_levels(&[(4, 4, &fractional)]).unwrap();
        assert_eq!(bc3.format, AtlasFormat::Bc3);
        assert_eq!(bc3.total_bytes, 16);
    }

    #[test]
    fn streamed_tile_hashes_match_full_bc1_and_bc3_mip_encoding() {
        use sha2::{Digest, Sha256};

        let (width, height) = (512usize, 512usize);
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                rgba.extend_from_slice(&[
                    ((x * 3 + y * 7) & 255) as u8,
                    ((x * 11 + y * 5) & 255) as u8,
                    ((x * 13 + y * 17) & 255) as u8,
                    [0, 64, 128, 192, 255][(x + y) % 5],
                ]);
            }
        }

        // Independent reference: retain the full authored mip chain just as the
        // previous implementation did, then hash each encoding in level order.
        let mut levels = vec![(width as u32, height as u32, rgba.clone())];
        let (mut w, mut h) = (width, height);
        for _ in 1..8 {
            let (nw, nh) = (w / 2, h / 2);
            let previous = &levels.last().unwrap().2;
            let mut next = vec![0u8; nw * nh * 4];
            for y in 0..nh {
                for x in 0..nw {
                    let a = (2 * y * w + 2 * x) * 4;
                    let b = a + w * 4;
                    let dst = (y * nw + x) * 4;
                    for c in 0..4 {
                        next[dst + c] = ((previous[a + c] as u32
                            + previous[a + 4 + c] as u32
                            + previous[b + c] as u32
                            + previous[b + 4 + c] as u32
                            + 2)
                            >> 2) as u8;
                    }
                }
            }
            levels.push((nw as u32, nh as u32, next));
            w = nw;
            h = nh;
        }

        let reference_hash = |format: AtlasFormat| -> [u8; 32] {
            let mut hash = Sha256::new();
            hash.update(b"PWE-encoded-atlas-tile-v1");
            hash.update((width as u32).to_le_bytes());
            hash.update((height as u32).to_le_bytes());
            hash.update([match format {
                AtlasFormat::Bc1 => 1,
                AtlasFormat::Bc3 => 3,
            }]);
            for (lw, lh, pixels) in &levels {
                hash.update(lw.to_le_bytes());
                hash.update(lh.to_le_bytes());
                hash.update(encode_level(*lw, *lh, pixels, format).unwrap());
            }
            hash.finalize().into()
        };

        let actual = encoded_tile_hashes(&rgba, width as u32, height as u32).unwrap();
        assert_eq!(actual.1, reference_hash(AtlasFormat::Bc1));
        assert_eq!(actual.2, reference_hash(AtlasFormat::Bc3));
    }

    #[test]
    fn source_hash_distinguishes_rgba_that_quantizes_to_identical_bc() {
        // These colours fall into the same RGB565 bucket, so their BC mip
        // chains match even though the original pixels are not interchangeable.
        let first = vec![100u8, 100, 100, 255].repeat(512 * 512);
        let second = vec![101u8, 101, 101, 255].repeat(512 * 512);
        let first_hashes = encoded_tile_hashes(&first, 512, 512).unwrap();
        let second_hashes = encoded_tile_hashes(&second, 512, 512).unwrap();
        assert_ne!(first_hashes.0, second_hashes.0);
        assert_eq!(first_hashes.1, second_hashes.1);
        assert_eq!(first_hashes.2, second_hashes.2);
    }
}
