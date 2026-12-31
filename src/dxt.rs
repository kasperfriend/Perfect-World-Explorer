//! Decoder for the terrain source formats the client can create.
//!
//! `A3DTexture::CreateDXTTexture` (`0x7f7d83`) forwards the authored FourCC to the
//! device and accepts exactly DXT1..DXT5 (`0x7f7e4e..0x7f7e71`); `0x7f7ef1`
//! passes the authored mip count through unchanged. The viewer therefore has to
//! read every one of those block formats itself and, just as importantly, hand
//! each authored level to the matching mip slot instead of dropping the chain and
//! rebuilding it with a box filter.
//!
//! Decoding to RGBA8 does not change what a sample returns: the device bilinearly
//! filters *decoded* texels for block-compressed textures, and the decode below is
//! the same block decode the device performs, so filtering the result is
//! equivalent. The archive census behind this file (`Findings/`, P2.07) found only
//! DXT1 and DXT3 among the 363 terrain sources, but DXT2/4/5 are decoded too
//! because the client's accepted set includes them.

/// Bytes per 4x4 block for each accepted FourCC.
const BLOCK1: u32 = 0x3154_5844; // "DXT1"
const BLOCK2: u32 = 0x3254_5844; // "DXT2"
const BLOCK3: u32 = 0x3354_5844; // "DXT3"
const BLOCK4: u32 = 0x3454_5844; // "DXT4"
const BLOCK5: u32 = 0x3554_5844; // "DXT5"

/// One decoded mip level, RGBA8, tightly packed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

fn u16le(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}
fn u32le(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}

/// Expand a 5:6:5 colour to 8:8:8 the way D3D does (bit replication).
fn rgb565(c: u16) -> [u8; 3] {
    let r = (c >> 11) & 0x1f;
    let g = (c >> 5) & 0x3f;
    let b = c & 0x1f;
    [
        ((r << 3) | (r >> 2)) as u8,
        ((g << 2) | (g >> 4)) as u8,
        ((b << 3) | (b >> 2)) as u8,
    ]
}

/// The four-colour (DXT1) / eight-colour palette of one block.
///
/// `c0 > c1` selects the four-colour mode with two interpolated colours; the
/// opposite order selects the three-colour mode whose fourth entry is transparent
/// black. The archive's DXT3 blocks carry an explicit alpha plane instead, so only
/// DXT1 uses the transparent entry.
fn palette(c0: u16, c1: u16, punch_through: bool) -> ([[u8; 3]; 4], [u8; 4]) {
    let a = rgb565(c0);
    let b = rgb565(c1);
    let mut p = [[0u8; 3]; 4];
    p[0] = a;
    p[1] = b;
    let mut alpha = [255u8; 4];
    if !punch_through || c0 > c1 {
        for k in 0..3 {
            p[2][k] = ((2 * a[k] as u16 + b[k] as u16) / 3) as u8;
            p[3][k] = ((a[k] as u16 + 2 * b[k] as u16) / 3) as u8;
        }
    } else {
        for k in 0..3 {
            p[2][k] = ((a[k] as u16 + b[k] as u16) / 2) as u8;
        }
        p[3] = [0, 0, 0];
        alpha[3] = 0;
    }
    (p, alpha)
}

/// Explicit 4-bit alpha plane used by DXT2/DXT3: sixteen nibbles, one per texel,
/// packed into the first eight bytes of the block.
fn explicit_alpha(block: &[u8]) -> [u8; 16] {
    let mut a = [0u8; 16];
    for (i, byte) in block[..8].iter().enumerate() {
        a[2 * i] = (byte & 0x0f) * 17;
        a[2 * i + 1] = (byte >> 4) * 17;
    }
    a
}

/// Interpolated alpha palette used by DXT4/DXT5.
fn interpolated_alpha(block: &[u8]) -> ([u8; 8], u64) {
    let a0 = block[0];
    let a1 = block[1];
    let mut table = [0u8; 8];
    table[0] = a0;
    table[1] = a1;
    if a0 > a1 {
        for i in 0..6u16 {
            table[2 + i as usize] =
                (((6 - i) as u16 * a0 as u16 + (1 + i) as u16 * a1 as u16) / 7) as u8;
        }
    } else {
        for i in 0..4u16 {
            table[2 + i as usize] =
                (((4 - i) as u16 * a0 as u16 + (1 + i) as u16 * a1 as u16) / 5) as u8;
        }
        table[6] = 0;
        table[7] = 255;
    }
    let mut bits = 0u64;
    for k in 0..6 {
        bits |= (block[2 + k] as u64) << (8 * k);
    }
    (table, bits)
}

fn alpha_of(table: &[u8; 8], bits: u64, x: u32, y: u32) -> u8 {
    let shift = 3 * (y * 4 + x);
    table[((bits >> shift) & 7) as usize]
}

/// Decode one mip level of `fourcc` from `src`.
///
/// Returns the decoded RGBA8 image and the number of source bytes consumed, so the
/// caller can walk the authored chain level by level without recomputing sizes.
pub fn decode_level(
    fourcc: u32,
    src: &[u8],
    width: u32,
    height: u32,
) -> Result<(Level, usize), String> {
    let block = match fourcc {
        BLOCK1 => 8,
        BLOCK2 | BLOCK3 | BLOCK4 | BLOCK5 => 16,
        other => return Err(format!("unsupported DXT FourCC 0x{other:08x}")),
    };
    if width == 0 || height == 0 {
        return Err("zero-sized DXT level".into());
    }
    let bw = width.div_ceil(4) as usize;
    let bh = height.div_ceil(4) as usize;
    let need = bw
        .checked_mul(bh)
        .and_then(|n| n.checked_mul(block))
        .ok_or("DXT level size overflow")?;
    if src.len() < need {
        return Err(format!(
            "truncated DXT level: need {need} bytes for {width}x{height}, have {}",
            src.len()
        ));
    }
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    let colour_at = if matches!(fourcc, BLOCK2 | BLOCK3 | BLOCK4 | BLOCK5) {
        8
    } else {
        0
    };
    for by in 0..bh {
        for bx in 0..bw {
            let base = (by * bw + bx) * block;
            let blk = &src[base..base + block];
            let c0 = u16le(blk, colour_at);
            let c1 = u16le(blk, colour_at + 2);
            let idx = u32le(blk, colour_at + 4);
            let (pal, pal_alpha) = palette(c0, c1, fourcc == BLOCK1);
            // Alpha plane: explicit 4-bit for DXT2/3, interpolated for DXT4/5.
            let alpha_for = |x: u32, y: u32| -> u8 {
                match fourcc {
                    BLOCK2 | BLOCK3 => {
                        let a = explicit_alpha(blk);
                        a[(y * 4 + x) as usize]
                    }
                    BLOCK4 | BLOCK5 => {
                        let (table, bits) = interpolated_alpha(blk);
                        alpha_of(&table, bits, x, y)
                    }
                    _ => pal_alpha[((idx >> (2 * (y * 4 + x))) & 3) as usize],
                }
            };
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let px = bx as u32 * 4 + x;
                    let py = by as u32 * 4 + y;
                    if px >= width || py >= height {
                        continue;
                    }
                    let sel = ((idx >> (2 * (y * 4 + x))) & 3) as usize;
                    let o = ((py * width + px) * 4) as usize;
                    rgba[o..o + 3].copy_from_slice(&pal[sel]);
                    rgba[o + 3] = alpha_for(x, y);
                }
            }
        }
    }
    Ok((
        Level {
            width,
            height,
            rgba,
        },
        need,
    ))
}

/// Decode a whole authored chain, preserving each level exactly.
///
/// This is the rule P2.07 requires: the archive's 363 terrain sources all carry a
/// complete chain (256 -> 9 levels, 512 -> 10, 1024 -> 11), so nothing here is
/// ever resampled or regenerated.
pub fn decode_chain(
    fourcc: u32,
    src: &[u8],
    width: u32,
    height: u32,
    levels: u32,
) -> Result<Vec<Level>, String> {
    let mut out = Vec::with_capacity(levels as usize);
    let mut off = 0usize;
    for level in 0..levels {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let (image, used) = decode_level(fourcc, &src[off..], w, h)?;
        out.push(image);
        off += used;
    }
    if off != src.len() {
        return Err(format!(
            "authored chain left {} unused bytes after {levels} levels",
            src.len() - off
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A DXT1 block whose two endpoints bracket a known interpolation, in
    /// four-colour mode.
    fn dxt1_block() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&0xffffu16.to_le_bytes()); // white
        b.extend_from_slice(&0x0000u16.to_le_bytes()); // black
                                                       // 0,1,2,3 repeated: one row each of the four palette entries.
        let mut idx = 0u32;
        for i in 0..16u32 {
            idx |= (i % 4) << (2 * i);
        }
        b.extend_from_slice(&idx.to_le_bytes());
        b
    }

    #[test]
    fn dxt1_four_colour_mode_interpolates_and_stays_opaque() {
        let src = dxt1_block();
        let (lvl, used) = decode_level(BLOCK1, &src, 4, 4).unwrap();
        assert_eq!(used, 8);
        // Row 0 walks the palette: white, black, 2/3, 1/3.
        assert_eq!(&lvl.rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&lvl.rgba[4..8], &[0, 0, 0, 255]);
        assert_eq!(&lvl.rgba[8..12], &[170, 170, 170, 255]);
        assert_eq!(&lvl.rgba[12..16], &[85, 85, 85, 255]);
        // DXT1 has no alpha plane, so every texel is opaque.
        assert!(lvl.rgba.chunks(4).all(|p| p[3] == 255));
    }

    #[test]
    fn dxt1_three_colour_mode_makes_the_fourth_entry_transparent() {
        // c0 <= c1 selects the punch-through mode.
        let mut src = Vec::new();
        src.extend_from_slice(&0x0000u16.to_le_bytes());
        src.extend_from_slice(&0xffffu16.to_le_bytes());
        let mut idx = 0u32;
        for i in 0..16u32 {
            idx |= 3 << (2 * i);
        }
        src.extend_from_slice(&idx.to_le_bytes());
        let (lvl, _) = decode_level(BLOCK1, &src, 4, 4).unwrap();
        assert_eq!(&lvl.rgba[0..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn dxt3_uses_the_explicit_alpha_plane() {
        // Nibble order is low-nibble first: byte 0 = 0x10 gives texel 0 alpha 0
        // and texel 1 alpha 0x11*... = 17, which no colour channel can produce.
        let mut src = vec![0x10u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        src.extend_from_slice(&0xffffu16.to_le_bytes());
        src.extend_from_slice(&0x0000u16.to_le_bytes());
        src.extend_from_slice(&0u32.to_le_bytes());
        let (lvl, used) = decode_level(BLOCK3, &src, 4, 4).unwrap();
        assert_eq!(used, 16);
        assert_eq!(lvl.rgba[3], 0, "texel 0 takes the low nibble of byte 0");
        assert_eq!(lvl.rgba[7], 17, "texel 1 takes the high nibble of byte 0");
        assert_eq!(lvl.rgba[11], 0, "byte 1 is zero");
        // Colour comes from palette entry 0 for every texel.
        assert_eq!(&lvl.rgba[0..3], &[255, 255, 255]);
    }

    fn dxt5_interpolates_alpha_and_keeps_the_endpoints() {
        let mut src = vec![255u8, 0u8, 0, 0, 0, 0, 0, 0];
        src.extend_from_slice(&0xffffu16.to_le_bytes());
        src.extend_from_slice(&0x0000u16.to_le_bytes());
        src.extend_from_slice(&0u32.to_le_bytes());
        let (lvl, _) = decode_level(BLOCK5, &src, 4, 4).unwrap();
        // a0=255 > a1=0, so entry 0 is opaque and every index is 0.
        assert!(lvl.rgba.chunks(4).all(|p| p[3] == 255));
    }

    #[test]
    fn a_truncated_block_is_an_explicit_error() {
        let src = dxt1_block();
        let err = decode_level(BLOCK1, &src[..7], 4, 4).unwrap_err();
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn an_unknown_fourcc_is_an_explicit_error() {
        let err = decode_level(0x5334_5441, &[0; 64], 4, 4).unwrap_err();
        assert!(err.contains("unsupported"), "{err}");
    }

    #[test]
    fn the_chain_walk_consumes_exactly_the_authored_bytes() {
        // A 8x8 DXT1 image: 4 blocks at level 0 (32 bytes) + 1 at level 1 (8).
        let src = [
            dxt1_block(),
            dxt1_block(),
            dxt1_block(),
            dxt1_block(),
            dxt1_block(),
        ]
        .concat();
        let chain = decode_chain(BLOCK1, &src, 8, 8, 2).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!((chain[0].width, chain[0].height), (8, 8));
        assert_eq!((chain[1].width, chain[1].height), (4, 4));
        // A chain that does not account for every authored byte is an error, never
        // a silent truncation.
        assert!(decode_chain(BLOCK1, &src[..39], 8, 8, 2).is_err());
    }

    #[test]
    fn non_multiple_of_four_levels_still_cover_every_texel() {
        // 6x6 needs a 2x2 block grid; the 4x4 edge blocks are clipped, not wrapped.
        let src = vec![dxt1_block(); 4].concat();
        let (lvl, used) = decode_level(BLOCK1, &src, 6, 6).unwrap();
        assert_eq!(used, 32);
        assert_eq!(lvl.rgba.len(), 6 * 6 * 4);
    }
}

/// Real archive textures, cross-checked against an independent decoder.
///
/// Each case below is level 0 of a DDS taken from `textures.pck` (the archive the
/// client ships), covering both terrain formats and every source dimension the
/// archive contains: 256x256, 512x512, 256x512 and 1024x1024. `expect` is the
/// SHA-256 of the decoded RGBA8 image produced by a separate Python implementation
/// of the same block rules, so this pins the Rust decoder to an outside reference
/// rather than to itself.
///
/// Regenerate with `tools/terrain-format-survey.py --emit-test-vectors`.
#[cfg(test)]
mod archive_vectors {
    use super::*;

    struct Case {
        name: &'static str,
        fourcc: u32,
        width: u32,
        height: u32,
        expect: &'static str,
        src: &'static [u8],
    }

    static SRC_dxt1256x256: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt1256x256.bin");

    static SRC_dxt1512x512: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt1512x512.bin");

    static SRC_dxt3256x256: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt3256x256.bin");

    static SRC_dxt3512x512: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt3512x512.bin");

    static SRC_dxt3256x512: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt3256x512.bin");

    static SRC_dxt31024x1024: &[u8] = include_bytes!("../tests/fixtures/dxt/dxt31024x1024.bin");

    fn cases() -> Vec<Case> {
        vec![
            Case {
                name: "textures/maps/detail.dds",
                fourcc: 0x31545844,
                width: 256,
                height: 256,
                expect: "1f51f499cafdc57afb48669da129e11aaffb2a24447c133f94638f905ceb8b41",
                src: &SRC_dxt1256x256,
            },
            Case {
                name: "textures/maps/detail1.dds",
                fourcc: 0x31545844,
                width: 512,
                height: 512,
                expect: "d6ad04fa6f805732153e968259f0b550d15802092adabd5566b87c2c9d468516",
                src: &SRC_dxt1512x512,
            },
            Case {
                name: "textures/maps/dds地面贴图/土壤/沙土/小绿杂草棕沙.dds",
                fourcc: 0x33545844,
                width: 256,
                height: 256,
                expect: "7419d3080c50600526d51f783405c7100e82aecb9b4a5388cac8f967e95a5736",
                src: &SRC_dxt3256x256,
            },
            Case {
                name: "textures/maps/dds地面贴图/土壤/沙土/大沙子.dds",
                fourcc: 0x33545844,
                width: 512,
                height: 512,
                expect: "6a080e60e17714275df2873f06b2c5da7b21f18c7b1e720374f742ed0be94777",
                src: &SRC_dxt3512x512,
            },
            Case {
                name: "textures/maps/dds地面贴图/岩石/人工石头地面/石头地02.dds",
                fourcc: 0x33545844,
                width: 256,
                height: 512,
                expect: "59f7cbd08536f1a4a8ce3df854da405a09b072165fb879e357bb215e0be993c1",
                src: &SRC_dxt3256x512,
            },
            Case {
                name: "textures/maps/dds地面贴图/岩石/山体岩石/冬季山体岩.dds",
                fourcc: 0x33545844,
                width: 1024,
                height: 1024,
                expect: "b2d858a81980f51b97011b8d3de11213773a1fe882c96508cfb8b696cdd176a3",
                src: &SRC_dxt31024x1024,
            },
        ]
    }

    #[test]
    fn archive_terrain_textures_decode_to_the_reference_pixels() {
        for case in cases() {
            let (lvl, _) = decode_level(case.fourcc, case.src, case.width, case.height)
                .unwrap_or_else(|e| panic!("{}: {e}", case.name));
            assert_eq!(
                (lvl.width, lvl.height),
                (case.width, case.height),
                "{}",
                case.name
            );
            assert_eq!(lvl.rgba.len(), (case.width * case.height * 4) as usize);
            let digest = sha256_hex(&lvl.rgba);
            assert_eq!(digest, case.expect, "{} decoded to {digest}", case.name);
        }
    }

    /// Minimal SHA-256 so the test needs no external crate (the suite is built with
    /// bare `rustc` by the core check).
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut msg = data.to_vec();
        let bit_len = (data.len() as u64) * 8;
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
                (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (i, v) in [a, b, c, d, e, f, g, hh].iter().enumerate() {
                h[i] = h[i].wrapping_add(*v);
            }
        }
        h.iter().map(|v| format!("{v:08x}")).collect()
    }

    #[test]
    fn the_reference_hashes_differ_between_formats() {
        // Guards against a decode that accidentally ignores the format word.
        let cs = cases();
        let dxt1 = cs.iter().find(|c| c.fourcc == 0x3154_5844).unwrap();
        let dxt3 = cs.iter().find(|c| c.fourcc == 0x3354_5844).unwrap();
        assert_ne!(dxt1.expect, dxt3.expect);
        // Every case must have a distinct expectation, or the vectors prove nothing.
        let mut sees: Vec<&str> = cs.iter().map(|c| c.expect).collect();
        sees.sort();
        sees.dedup();
        assert_eq!(sees.len(), cs.len());
    }
}
