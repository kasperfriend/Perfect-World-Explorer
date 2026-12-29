// GPU compute shader for fast BC1 and BC3 block compression.
// Each thread encodes one 4x4 texel block from an RGBA8 input buffer
// (packed as u32 per pixel, R in low byte, A in high byte).

struct Params {
    width: u32,
    height: u32,
    blocks_x: u32,
    punch_alpha: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_blocks: array<u32>;

fn unpack_rgba(packed: u32) -> vec4<u32> {
    return vec4<u32>(
        packed & 255u,
        (packed >> 8u) & 255u,
        (packed >> 16u) & 255u,
        (packed >> 24u) & 255u,
    );
}

fn pack_rgb565(rgb: vec3<u32>) -> u32 {
    let r = (rgb.x * 31u + 127u) / 255u;
    let g = (rgb.y * 63u + 127u) / 255u;
    let b = (rgb.z * 31u + 127u) / 255u;
    return (r << 11u) | (g << 5u) | b;
}

fn unpack_rgb565(c: u32) -> vec3<f32> {
    let r = (c >> 11u) & 31u;
    let g = (c >> 5u) & 63u;
    let b = c & 31u;
    return vec3<f32>(
        f32((r << 3u) | (r >> 2u)),
        f32((g << 2u) | (g >> 4u)),
        f32((b << 3u) | (b >> 2u)),
    );
}

fn dist2(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = a - b;
    return dot(d, d);
}

fn encode_color_block(block_pixels: array<vec4<u32>, 16>, punch: bool) -> vec2<u32> {
    let first = block_pixels[0];
    var uniform_block = true;
    var min_rgb = vec3<u32>(255u, 255u, 255u);
    var max_rgb = vec3<u32>(0u, 0u, 0u);
    var has_transparent = false;
    var has_opaque = false;

    for (var i = 0u; i < 16u; i = i + 1u) {
        let p = block_pixels[i];
        if (any(p != first)) {
            uniform_block = false;
        }
        if (punch && p.w < 128u) {
            has_transparent = true;
        } else {
            has_opaque = true;
            min_rgb = min(min_rgb, p.xyz);
            max_rgb = max(max_rgb, p.xyz);
        }
    }

    if (uniform_block) {
        if (punch && first.w < 128u) {
            return vec2<u32>(0u, 0xffffffffu);
        }
        let c = pack_rgb565(first.xyz);
        let endpoints = c | (c << 16u);
        return vec2<u32>(endpoints, 0u);
    }

    if (punch && !has_opaque) {
        return vec2<u32>(0u, 0xffffffffu);
    }

    var c0 = pack_rgb565(max_rgb);
    var c1 = pack_rgb565(min_rgb);
    if (punch && has_transparent) {
        if (c0 > c1) {
            let tmp = c0;
            c0 = c1;
            c1 = tmp;
        }
    } else if (c0 < c1) {
        let tmp = c0;
        c0 = c1;
        c1 = tmp;
    }

    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    var indices = 0u;

    if (punch && has_transparent) {
        let p2 = (p0 + p1) * 0.5;
        for (var i = 0u; i < 16u; i = i + 1u) {
            let px = block_pixels[i];
            var idx = 3u;
            if (px.w >= 128u) {
                let rgb = vec3<f32>(px.xyz);
                let d0 = dist2(rgb, p0);
                let d1 = dist2(rgb, p1);
                let d2 = dist2(rgb, p2);
                idx = 0u;
                var best = d0;
                if (d1 < best) { best = d1; idx = 1u; }
                if (d2 < best) { idx = 2u; }
            }
            indices = indices | (idx << (i * 2u));
        }
    } else {
        let p2 = (p0 * 2.0 + p1) / 3.0;
        let p3 = (p0 + p1 * 2.0) / 3.0;
        for (var i = 0u; i < 16u; i = i + 1u) {
            let rgb = vec3<f32>(block_pixels[i].xyz);
            let d0 = dist2(rgb, p0);
            let d1 = dist2(rgb, p1);
            let d2 = dist2(rgb, p2);
            let d3 = dist2(rgb, p3);
            var idx = 0u;
            var best = d0;
            if (d1 < best) { best = d1; idx = 1u; }
            if (d2 < best) { best = d2; idx = 2u; }
            if (d3 < best) { idx = 3u; }
            indices = indices | (idx << (i * 2u));
        }
    }

    return vec2<u32>(c0 | (c1 << 16u), indices);
}

fn encode_alpha_block(block_pixels: array<vec4<u32>, 16>) -> vec2<u32> {
    var a_min = 255u;
    var a_max = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let a = block_pixels[i].w;
        a_min = min(a_min, a);
        a_max = max(a_max, a);
    }
    if (a_min == a_max) {
        return vec2<u32>(a_max | (a_min << 8u), 0u);
    }
    var palette: array<f32, 8>;
    palette[0] = f32(a_max);
    palette[1] = f32(a_min);
    for (var k = 1u; k <= 6u; k = k + 1u) {
        palette[k + 1u] = ((7.0 - f32(k)) * f32(a_max) + f32(k) * f32(a_min)) / 7.0;
    }
    var word0 = a_max | (a_min << 8u);
    var word1 = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let a = f32(block_pixels[i].w);
        var best_idx = 0u;
        var best_err = abs(a - palette[0]);
        for (var k = 1u; k < 8u; k = k + 1u) {
            let err = abs(a - palette[k]);
            if (err < best_err) {
                best_err = err;
                best_idx = k;
            }
        }
        let bit = 16u + i * 3u;
        if (bit < 32u) {
            word0 = word0 | (best_idx << bit);
            if (bit + 3u > 32u) {
                word1 = word1 | (best_idx >> (32u - bit));
            }
        } else {
            word1 = word1 | (best_idx << (bit - 32u));
        }
    }
    return vec2<u32>(word0, word1);
}

fn load_block(bx: u32, by: u32) -> array<vec4<u32>, 16> {
    var pixels: array<vec4<u32>, 16>;
    for (var y = 0u; y < 4u; y = y + 1u) {
        let sy = min(by * 4u + y, params.height - 1u);
        for (var x = 0u; x < 4u; x = x + 1u) {
            let sx = min(bx * 4u + x, params.width - 1u);
            pixels[y * 4u + x] = unpack_rgba(src_rgba[sy * params.width + sx]);
        }
    }
    return pixels;
}

@compute @workgroup_size(8, 8, 1)
fn encode_bc1_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blocks_y = (params.height + 3u) / 4u;
    if (gid.x >= params.blocks_x || gid.y >= blocks_y) {
        return;
    }
    let pixels = load_block(gid.x, gid.y);
    let color = encode_color_block(pixels, params.punch_alpha != 0u);
    let dst = (gid.y * params.blocks_x + gid.x) * 2u;
    dst_blocks[dst] = color.x;
    dst_blocks[dst + 1u] = color.y;
}

@compute @workgroup_size(8, 8, 1)
fn encode_bc3_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blocks_y = (params.height + 3u) / 4u;
    if (gid.x >= params.blocks_x || gid.y >= blocks_y) {
        return;
    }
    let pixels = load_block(gid.x, gid.y);
    let alpha = encode_alpha_block(pixels);
    let color = encode_color_block(pixels, false);
    let dst = (gid.y * params.blocks_x + gid.x) * 4u;
    dst_blocks[dst] = alpha.x;
    dst_blocks[dst + 1u] = alpha.y;
    dst_blocks[dst + 2u] = color.x;
    dst_blocks[dst + 3u] = color.y;
}
