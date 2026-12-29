#!/usr/bin/env bash
# Offline compiler and test runner for the gfx runtime modules.
#
# crates.io is unreachable from this workspace, so `cargo` cannot resolve the
# dependency graph and the only full build normally available is CI, at roughly
# five minutes a cycle. This script assembles a compiler from parts that *are*
# reachable -- npm for the Rust toolchain, GitHub for the two crates the runtime
# actually needs -- and type-checks and runs the twelve modules whose logic needs
# no GPU in seconds: `animation`, `client_weather`, `ecmodel`, `gfx_color_track`,
# `gfx_decal`, `gfx_file`, `gfx_light`, `gfx_owner`, `gfx_player`, `scene`,
# `scene_lights`, `sky_transition` and `view_settings`. That is the ECWLD
# record layout under test as well as the effect runtime. What
# stays CI-only is anything that touches wgpu, egui or winit: the renderer, the
# world, the effect draw object and the walker.
#
#   tools/offline_harness.sh setup    install toolchain and build dependencies
#   tools/offline_harness.sh check    type-check the closure (no test code)
#   tools/offline_harness.sh test     build and run every #[cfg(test)] in it
#   tools/offline_harness.sh fmt      rustfmt --check the modules CI formats
#   tools/offline_harness.sh client   build+test the client_detect closure
#   tools/offline_harness.sh content  read the files INSIDE every staged pack
#                                     against the REAL goblin/flate2/sha2
#   tools/offline_harness.sh water    build+test `src/water.rs` against the REAL
#                                     flate2 (BSData records are zlib-framed)
#   tools/offline_harness.sh gfx      build+test the GFX containers (file, decal,
#                                     light) and the `pck` they read from
#   tools/offline_harness.sh player   build+test `src/gfx_player.rs` and the model
#                                     stack it links, so an edit to the player is
#                                     compiled outside CI too
#   tools/offline_harness.sh precinct what a `precinct.clt` really holds: zones, tracks,
#                                     ambience paths, malformed blocks
#   tools/offline_harness.sh music    build+test `src/music.rs` (precinct zones and
#                                     the teleport fallback points)
#   tools/offline_harness.sh material build+test the terrain material set and the
#                                     missing-texture placeholder the client paints#
#   tools/offline_harness.sh scene    run the real `src/scene.rs` reader over every
#                                     ECWLD in a directory, so cross-version map
#                                     coverage is measured rather than assumed
#   tools/offline_harness.sh scene-census <world.ecwld> [world.ecbsd]
#                                     print every authored tree type and effect
#                                     root from one map using the production reader
#   tools/offline_harness.sh pck      read every entry of every `.pck` in a
#                                     directory with the real `src/pck.rs`, so a
#                                     reader change is checked against retail
#                                     packs and not only synthetic ones
#   tools/offline_harness.sh matrix   report every staged client side by side:
#                                     executable, data versions, package versions,
#                                     scenery and water, so cross-version coverage
#                                     is one table instead of several probes
# Everything lands in target/offline/, which .gitignore already excludes.
#
# The real `flate2`, `goblin` and a correct SHA-256 are built here from pinned
# sources with plain `rustc`; only `encoding_rs` is a stand-in (its default
# build pulls multiversion/simdutf8/core_detect, and the GBK table generated
# from Python's `gbk` codec covers every double-byte sequence the client's text
# files use).
#
# Earlier revisions of this script used stand-ins for `goblin` and `sha2` too,
# and claimed flate2 could not be built offline. Both were wrong, and the
# consequence was real: the `goblin` shim invented a `resource_directory` field
# that goblin 0.8.2 does not have, so `cargo check --bins` in CI was the first
# thing to notice. Build recipes worth remembering:
#
#   rustc --crate-type rlib -C opt-level=1 --sysroot <sysroot> -L <out> \
#         [--cfg 'feature="…"'] -o libcrate.rlib <crate>/src/lib.rs
#
#   miniz_oxide  --cfg feature="with-alloc"      (it lives in miniz_oxide/ of
#                                                 the miniz/miniz_oxide clone)
#   flate2       --cfg feature="any_impl" --cfg feature="rust_backend"
#                --cfg feature="miniz_oxide"
#   scroll       --cfg feature="std" --cfg feature="derive"  (needs the
#                proc-macro chain: unicode_ident, proc_macro2, quote, syn)
#   goblin       --cfg feature="std"/"alloc"/"endian_fd"/"pe32"/"pe64"/"archive"
#
# `-L <out>` is required for a crate to find its own dependencies; the original
# E0463/E0460 failures came from omitting it, not from the sysroot.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/target/offline"
RT="$OUT/rt"
SYSROOT="$OUT/sysroot"
DEP="$OUT/dep"
TRIPLE=x86_64-unknown-linux-gnu
RUSTC_VERSION=1.88.0

mkdir -p "$OUT"

toolchain() {
    # rust-cache can restore the namespace directory while omitting or
    # partially restoring its npm package payload. Validate the actual files,
    # not merely node_modules/@rustbin, before treating the cache as complete.
    local rustc_package="$RT/node_modules/@rustbin/rustc-$RUSTC_VERSION-$TRIPLE"
    local std_package="$RT/node_modules/@rustbin/rust-std-$RUSTC_VERSION-$TRIPLE"
    local fmt_package="$RT/node_modules/@rustbin/rustfmt-$RUSTC_VERSION-$TRIPLE"
    local rustc_bin="$rustc_package/rustc/bin/rustc"
    local stdlib_dir="$std_package/rust-std-$TRIPLE/lib/rustlib/$TRIPLE/lib"
    local rustfmt_bin="$fmt_package/rustfmt-preview/bin/rustfmt"

    if [ ! -x "$rustc_bin" ] || [ ! -d "$stdlib_dir" ] || [ ! -x "$rustfmt_bin" ]; then
        mkdir -p "$RT"
        (cd "$RT" && npm install --silent --no-audit --no-fund \
            "@rustbin/rustc-$RUSTC_VERSION-$TRIPLE@$RUSTC_VERSION" \
            "@rustbin/rust-std-$RUSTC_VERSION-$TRIPLE@$RUSTC_VERSION" \
            "@rustbin/rustfmt-$RUSTC_VERSION-$TRIPLE@1.8.0")
    fi

    RUSTC="$rustc_bin"
    export LD_LIBRARY_PATH="$rustc_package/rustc/lib"
    PATH="$fmt_package/rustfmt-preview/bin:$PATH"
    export PATH
    [ -x "$RUSTC" ] || { echo "rustc missing after toolchain install: $RUSTC" >&2; exit 1; }
    [ -d "$stdlib_dir" ] || { echo "Rust standard library missing after toolchain install: $stdlib_dir" >&2; exit 1; }
    [ -x "$rustfmt_bin" ] || { echo "rustfmt missing after toolchain install: $rustfmt_bin" >&2; exit 1; }
}

sysroot() {
    if [ ! -f "$SYSROOT/lib/rustlib/$TRIPLE/lib/libstd-"*.rlib ] 2>/dev/null ||
        ! ls "$SYSROOT/lib/rustlib/$TRIPLE/lib/"libstd-*.rlib >/dev/null 2>&1; then
        mkdir -p "$SYSROOT/lib/rustlib/$TRIPLE/lib"
        cp "$RT/node_modules/@rustbin/rustc-$RUSTC_VERSION-$TRIPLE/rustc/lib/"*.so "$SYSROOT/lib/"
        cp "$RT/node_modules/@rustbin/rust-std-$RUSTC_VERSION-$TRIPLE/rust-std-$TRIPLE/lib/rustlib/$TRIPLE/lib/"*.rlib \
            "$SYSROOT/lib/rustlib/$TRIPLE/lib/"
    fi
}

gbk_table() {
    [ -f "$OUT/gbk_table.rs" ] && return 0
    python3 - "$OUT/gbk_table.rs" <<'PY'
import sys
rows, ok = [], 0
for lead in range(0x81, 0xFF):
    for trail in range(0x40, 0xFF):
        if trail == 0x7F:
            rows.append(0); continue
        try:
            ch = bytes([lead, trail]).decode('gbk')
        except Exception:
            rows.append(0); continue
        if len(ch) == 1:
            rows.append(ord(ch)); ok += 1
        else:
            rows.append(0)
with open(sys.argv[1], 'w') as f:
    f.write("// Generated from Python's gbk codec; %d mapped sequences.\n" % ok)
    f.write("pub const TABLE: [u32; %d] = [\n" % len(rows))
    line = []
    for v in rows:
        line.append(str(v))
        if len(line) == 20:
            f.write(",".join(line) + ",\n"); line = []
    if line:
        f.write(",".join(line) + ",\n")
    f.write("];\n")
PY
}

# The real `goblin`, `flate2` and `sha2`, built from source with rustc (there is
# no Cargo here). Stand-ins are what let a `client_detect` type error through to
# CI: the first version of the offline shim invented a `resource_directory`
# field that goblin 0.8.2 does not have, and only `cargo check --bins` noticed.
# Mirroring the real crates is therefore the point of this function.
# The `image` API surface the offline module set names, as a stub: this
# toolchain has no `image` crate, and these binaries only need the types to
# type-check. Built here rather than inside one target, so a stub that gains an
# item is not left stale for every other target that never rebuilds it.
image_stub() {
    # Rebuild on every invocation so additions to the compile-only API cannot
    # be hidden by an older cached rlib from a previous harness run.
    # `bins` can run before `water` has ever created this directory.
    mkdir -p "$OUT/water"
    cat > "$OUT/water/image.rs" <<'EOF'
//! The few `image` items `src/water.rs` names outside the decode path.
#[derive(Clone)]
pub struct RgbaImage { pub w: u32, pub h: u32, pub pixels: Vec<u8> }
impl RgbaImage {
    pub fn from_raw(w: u32, h: u32, pixels: Vec<u8>) -> Option<Self> {
        if pixels.len() != (w as usize) * (h as usize) * 4 { return None; }
        Some(Self { w, h, pixels })
    }
    pub fn dimensions(&self) -> (u32, u32) { (self.w, self.h) }
    pub fn get_pixel(&self, x: u32, y: u32) -> ([u8; 4], ()) {
        let i = ((y * self.w + x) * 4) as usize;
        let p = &self.pixels[i..i + 4];
        ([p[0], p[1], p[2], p[3]], ())
    }
}
impl RgbaImage {
    pub fn width(&self) -> u32 { self.w }
    pub fn height(&self) -> u32 { self.h }
    pub fn pixels(&self) -> std::slice::Iter<'_, u8> { self.pixels.iter() }
    pub fn as_raw(&self) -> &Vec<u8> { &self.pixels }
    pub fn into_raw(self) -> Vec<u8> { self.pixels }
    pub fn new(w: u32, h: u32) -> Self {
        Self { w, h, pixels: vec![0; (w as usize) * (h as usize) * 4] }
    }
    pub fn from_pixel(w: u32, h: u32, p: Rgba<u8>) -> Self {
        Self { w, h, pixels: p.0.iter().copied().cycle().take((w as usize) * (h as usize) * 4).collect() }
    }
    /// Needed by `src/launcher_ui.rs`, which recolours the artwork it embeds.
    pub fn enumerate_pixels_mut(&mut self) -> PixIterMut<'_> {
        PixIterMut { w: self.w, next: 0, buf: &mut self.pixels }
    }
}
impl std::ops::Deref for RgbaImage {
    type Target = [u8];
    fn deref(&self) -> &Self::Target { &self.pixels }
}
impl std::ops::DerefMut for RgbaImage {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.pixels }
}
pub struct PixIterMut<'a> { w: u32, next: u32, buf: &'a mut [u8] }
impl<'a> Iterator for PixIterMut<'a> {
    type Item = (u32, u32, &'a mut Rgba<u8>);
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.next;
        if i >= self.w * (self.buf.len() as u32 / 4 / self.w.max(1)) { return None; }
        let at = (i as usize) * 4;
        let px = &mut self.buf[at..at + 4];
        let rgba = unsafe { &mut *(px.as_mut_ptr() as *mut Rgba<u8>) };
        self.next += 1;
        Some((i % self.w.max(1), i / self.w.max(1), rgba))
    }
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Rgba<T>(pub [T; 4]);
impl Rgba<u8> {
    pub fn channels(&self) -> [u8; 4] { self.0 }
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Rgb<T>(pub [T; 3]);
pub struct RgbImage { pub w: u32, pub h: u32, pub pixels: Vec<u8> }
impl RgbImage {
    pub fn new(w: u32, h: u32) -> Self {
        Self { w, h, pixels: vec![0; (w as usize) * (h as usize) * 3] }
    }
    pub fn enumerate_pixels_mut(&mut self) -> RgbPixIterMut<'_> {
        RgbPixIterMut { w: self.w, h: self.h, next: 0, buf: &mut self.pixels }
    }
}
pub struct RgbPixIterMut<'a> { w: u32, h: u32, next: u32, buf: &'a mut [u8] }
impl<'a> Iterator for RgbPixIterMut<'a> {
    type Item = (u32, u32, &'a mut Rgb<u8>);
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.next;
        if i >= self.w * self.h { return None; }
        let at = (i as usize) * 3;
        let px = &mut self.buf[at..at + 3];
        let rgb = unsafe { &mut *(px.as_mut_ptr() as *mut Rgb<u8>) };
        self.next += 1;
        Some((i % self.w.max(1), i / self.w.max(1), rgb))
    }
}
pub mod codecs {
    pub mod jpeg {
        pub struct JpegEncoder<W: std::io::Write> { _writer: W }
        impl<W: std::io::Write> JpegEncoder<W> {
            pub fn new_with_quality(writer: W, _quality: u8) -> Self {
                Self { _writer: writer }
            }
            pub fn encode_image(&mut self, _image: &crate::RgbImage) -> Result<(), std::io::Error> {
                Ok(())
            }
        }
    }
}
pub struct DynamicImage;
impl DynamicImage {
    pub fn to_rgba8(&self) -> RgbaImage { RgbaImage { w: 0, h: 0, pixels: Vec::new() } }
    pub fn into_rgba8(self) -> RgbaImage { RgbaImage { w: 0, h: 0, pixels: Vec::new() } }
    pub fn width(&self) -> u32 { 0 }
    pub fn height(&self) -> u32 { 0 }
}
pub enum ImageFormat { Dds, Png, Tga }
pub fn load_from_memory_with_format(_b: &[u8], _f: ImageFormat) -> Result<DynamicImage, String> {
    Err("stub".into())
}
pub fn load_from_memory(_b: &[u8]) -> Result<DynamicImage, String> { Err("stub".into()) }
pub fn open(_p: impl AsRef<std::path::Path>) -> Result<DynamicImage, String> { Err("stub".into()) }
pub fn save_buffer(_p: impl AsRef<std::path::Path>, _b: &[u8], _w: u32, _h: u32, _c: ()) -> Result<(), String> {
    Err("stub".into())
}

pub mod imageops {
    use super::RgbaImage;
    pub fn resize(img: &RgbaImage, w: u32, h: u32, _f: FilterType) -> RgbaImage {
        RgbaImage { w, h, pixels: img.pixels.clone() }
    }
    pub fn grayscale(_img: &RgbaImage) -> RgbaImage { RgbaImage { w: 0, h: 0, pixels: Vec::new() } }
    pub fn flip_vertical(_img: &RgbaImage) -> RgbaImage { RgbaImage { w: 0, h: 0, pixels: Vec::new() } }
    pub enum FilterType { Nearest, Triangle }
    pub fn resize_exact(img: &RgbaImage, w: u32, h: u32, _f: FilterType) -> RgbaImage {
        RgbaImage { w, h, pixels: img.pixels.clone() }
    }
    pub fn replace(_dst: &mut RgbaImage, _src: &RgbaImage, _x: i64, _y: i64) {}
    pub fn crop_imm(_img: &RgbaImage, _x: u32, _y: u32, _w: u32, _h: u32) -> Crop { Crop }
    pub struct Crop;
    impl Crop {
        pub fn to_image(self) -> RgbaImage { RgbaImage { w: 0, h: 0, pixels: Vec::new() } }
    }
}
#[allow(dead_code)]
fn _uses(_: DynamicImage) {}
EOF
    "$RUSTC" --crate-type rlib --crate-name image --edition 2021 \
        --sysroot "$SYSROOT" -C opt-level=0 "$OUT/water/image.rs" \
        -o "$OUT/libimage_stub.rlib"
}

# Compile-only PNG API for `loading-screen-check`; this harness does not claim
# to encode or validate PNG output. The binary is type-checked, never run here.
png_stub() {
    [ -f "$OUT/libpng_stub.rlib" ] && return 0
    mkdir -p "$OUT/png"
    cat > "$OUT/png/png.rs" <<'EOF'
use std::io::{self, Write};
pub enum ColorType { Rgba }
pub enum BitDepth { Eight }
pub struct Encoder<W: Write> { _writer: W }
impl<W: Write> Encoder<W> {
    pub fn new(writer: W, _width: u32, _height: u32) -> Self {
        Self { _writer: writer }
    }
    pub fn set_color(&mut self, _color: ColorType) {}
    pub fn set_depth(&mut self, _depth: BitDepth) {}
    pub fn write_header(self) -> Result<Writer<W>, io::Error> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "PNG codec unavailable in offline harness"))
    }
}
pub struct Writer<W: Write> { _writer: W }
impl<W: Write> Writer<W> {
    pub fn write_image_data(&mut self, _data: &[u8]) -> Result<(), io::Error> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "PNG codec unavailable in offline harness"))
    }
    pub fn finish(self) -> Result<(), io::Error> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "PNG codec unavailable in offline harness"))
    }
}
EOF
    "$RUSTC" --crate-type rlib --crate-name png --edition 2021 \
        --sysroot "$SYSROOT" -C opt-level=0 "$OUT/png/png.rs" \
        -o "$OUT/libpng_stub.rlib"
}

real_deps() {
    # Cache restores can leave a directory without its checkout contents.
    # Validate every source consumed below, and rebuild the whole proc-macro
    # dependency set if any one of those checkouts is incomplete.
    if [ ! -f "$DEP/goblin/src/lib.rs" ] ||
        [ ! -f "$DEP/scroll/src/lib.rs" ] ||
        [ ! -f "$DEP/log/src/lib.rs" ] ||
        [ ! -f "$DEP/syn/src/lib.rs" ] ||
        [ ! -f "$DEP/quote/src/lib.rs" ] ||
        [ ! -f "$DEP/proc_macro2/src/lib.rs" ] ||
        [ ! -f "$DEP/unicode_ident/src/lib.rs" ]; then
        mkdir -p "$DEP"
        rm -rf "$DEP/goblin" "$DEP/scroll" "$DEP/log" "$DEP/syn" "$DEP/quote" "$DEP/proc_macro2" "$DEP/unicode_ident"
        git clone -q --depth 1 --branch 0.8.2 https://github.com/m4b/goblin "$DEP/goblin"
        git clone -q --depth 1 https://github.com/m4b/scroll "$DEP/scroll"
        git clone -q --depth 1 https://github.com/rust-lang/log "$DEP/log"
        git clone -q --depth 1 https://github.com/dtolnay/syn "$DEP/syn"
        git clone -q --depth 1 https://github.com/dtolnay/quote "$DEP/quote"
        git clone -q --depth 1 https://github.com/dtolnay/proc-macro2 "$DEP/proc_macro2"
        git clone -q --depth 1 https://github.com/dtolnay/unicode-ident "$DEP/unicode_ident"
    fi
    # proc-macro chain, needed because goblin's `scroll` derives with them.
    [ -f "$OUT/libunicode_ident.rlib" ] || "$RUSTC" --crate-type rlib \
        --crate-name unicode_ident --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        "$DEP/unicode_ident/src/lib.rs" -o "$OUT/libunicode_ident.rlib"
    [ -f "$OUT/libproc_macro2.rlib" ] || "$RUSTC" --crate-type rlib \
        --crate-name proc_macro2 --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        --cfg 'feature="proc-macro"' --extern unicode_ident="$OUT/libunicode_ident.rlib" \
        "$DEP/proc_macro2/src/lib.rs" -o "$OUT/libproc_macro2.rlib"
    [ -f "$OUT/libquote.rlib" ] || "$RUSTC" --crate-type rlib \
        --crate-name quote --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        --cfg 'feature="proc-macro"' -L "$OUT" \
        --extern proc_macro2="$OUT/libproc_macro2.rlib" \
        "$DEP/quote/src/lib.rs" -o "$OUT/libquote.rlib"
    [ -f "$OUT/libsyn.rlib" ] || "$RUSTC" --crate-type rlib \
        --crate-name syn --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        --cfg 'feature="derive"' --cfg 'feature="parsing"' --cfg 'feature="printing"' \
        --cfg 'feature="clone-impls"' --cfg 'feature="proc-macro"' -L "$OUT" \
        --extern proc_macro2="$OUT/libproc_macro2.rlib" --extern quote="$OUT/libquote.rlib" \
        --extern unicode_ident="$OUT/libunicode_ident.rlib" \
        "$DEP/syn/src/lib.rs" -o "$OUT/libsyn.rlib"
    [ -f "$OUT/libscroll_derive.so" ] || "$RUSTC" --crate-type proc-macro \
        --crate-name scroll_derive --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        -L "$OUT" --extern proc_macro2="$OUT/libproc_macro2.rlib" \
        --extern quote="$OUT/libquote.rlib" --extern syn="$OUT/libsyn.rlib" \
        "$DEP/scroll/scroll_derive/src/lib.rs" -o "$OUT/libscroll_derive.so"
    [ -f "$OUT/libscroll.rlib" ] || "$RUSTC" --crate-type rlib --crate-name scroll \
        --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        --cfg 'feature="std"' --cfg 'feature="derive"' -L "$OUT" \
        --extern scroll_derive="$OUT/libscroll_derive.so" \
        "$DEP/scroll/src/lib.rs" -o "$OUT/libscroll.rlib"
    [ -f "$OUT/liblog.rlib" ] || "$RUSTC" --crate-type rlib --crate-name log \
        --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 --cfg 'feature="std"' \
        "$DEP/log/src/lib.rs" -o "$OUT/liblog.rlib"
    [ -f "$OUT/libgoblin.rlib" ] || "$RUSTC" --crate-type rlib --crate-name goblin \
        --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
        --cfg 'feature="std"' --cfg 'feature="alloc"' --cfg 'feature="endian_fd"' \
        --cfg 'feature="pe32"' --cfg 'feature="pe64"' --cfg 'feature="archive"' \
        -L "$OUT" --extern scroll="$OUT/libscroll.rlib" --extern log="$OUT/liblog.rlib" \
        "$DEP/goblin/src/lib.rs" -o "$OUT/libgoblin.rlib"
    # `flate2` is what `pck` and `angelica_pck` actually use, and the water
    # BSData reader needs it too (`stored, raw, zlib` records). It was claimed
    # below but never built, so every `client` run failed on a missing extern.
    if [ ! -f "$OUT/libflate2.rlib" ]; then
        if [ ! -f "$DEP/flate2/src/lib.rs" ] ||
            [ ! -f "$DEP/miniz_oxide/miniz_oxide/src/lib.rs" ] ||
            [ ! -f "$DEP/adler2/src/lib.rs" ] ||
            [ ! -f "$DEP/crc32fast/src/lib.rs" ] ||
            [ ! -f "$DEP/cfg_if/src/lib.rs" ]; then
            mkdir -p "$DEP"
            rm -rf "$DEP/flate2" "$DEP/miniz_oxide" "$DEP/adler2" "$DEP/crc32fast" "$DEP/cfg_if"
            git clone -q --depth 1 https://github.com/rust-lang/flate2-rs "$DEP/flate2"
            git clone -q --depth 1 https://github.com/Frommi/miniz_oxide "$DEP/miniz_oxide"
            git clone -q --depth 1 https://github.com/oyvindln/adler2 "$DEP/adler2"
            git clone -q --depth 1 https://github.com/srijs/rust-crc32fast "$DEP/crc32fast"
            git clone -q --depth 1 https://github.com/rust-lang/cfg-if "$DEP/cfg_if"
        fi
        [ -f "$OUT/libadler2.rlib" ] || "$RUSTC" --crate-type rlib \
            --crate-name adler2 --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
            "$DEP/adler2/src/lib.rs" -o "$OUT/libadler2.rlib"
        [ -f "$OUT/libminiz_oxide.rlib" ] || "$RUSTC" --crate-type rlib \
            --crate-name miniz_oxide --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
            --cfg 'feature="with-alloc"' -L "$OUT" --extern adler2="$OUT/libadler2.rlib" \
            "$DEP/miniz_oxide/miniz_oxide/src/lib.rs" -o "$OUT/libminiz_oxide.rlib"
        [ -f "$OUT/libcfg_if.rlib" ] || "$RUSTC" --crate-type rlib \
            --crate-name cfg_if --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
            "$DEP/cfg_if/src/lib.rs" -o "$OUT/libcfg_if.rlib"
        [ -f "$OUT/libcrc32fast.rlib" ] || "$RUSTC" --crate-type rlib \
            --crate-name crc32fast --edition 2021 --sysroot "$SYSROOT" -C opt-level=1 \
            --cfg 'feature="std"' -L "$OUT" --extern cfg_if="$OUT/libcfg_if.rlib" \
            "$DEP/crc32fast/src/lib.rs" -o "$OUT/libcrc32fast.rlib"
        "$RUSTC" --crate-type rlib --crate-name flate2 --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 --cfg 'feature="any_impl"' --cfg 'feature="rust_backend"' \
            --cfg 'feature="miniz_oxide"' -L "$OUT" \
            --extern miniz_oxide="$OUT/libminiz_oxide.rlib" \
            --extern crc32fast="$OUT/libcrc32fast.rlib" \
            "$DEP/flate2/src/lib.rs" -o "$OUT/libflate2.rlib"
    fi    # `sha2` compresses through `digest`/`generic-array`, a lot of transitive
    # surface for one known-answer test; the stand-in is a correct SHA-256
    # instead (below), so `hash_reference` stays meaningful.
    if [ ! -f "$OUT/libsha2.rlib" ]; then
        cat > "$OUT/sha256_shim.rs" <<'EOF'
//! `sha2`'s surface for `client_detect`, with a correct SHA-256 underneath, so
//! the known-answer test is a real check. The shipped build links the crate.
use std::fmt;

pub trait Digest {
    type Output: fmt::LowerHex;
    fn digest(data: &[u8]) -> Self::Output;
}

#[derive(Clone, Default)]
pub struct Sha256 {
    buffer: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Output([u8; 32]);

impl Output {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::LowerHex for Output {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Digest for Sha256 {
    type Output = Output;
    fn digest(data: &[u8]) -> Output {
        let mut state: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut message = data.to_vec();
        let bits = (data.len() as u64) * 8;
        message.push(0x80);
        while message.len() % 64 != 56 {
            message.push(0);
        }
        message.extend_from_slice(&bits.to_be_bytes());
        for block in message.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    block[i * 4],
                    block[i * 4 + 1],
                    block[i * 4 + 2],
                    block[i * 4 + 3],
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
            let mut v = state;
            for i in 0..64 {
                let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
                let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
                let t1 = v[7]
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
                let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
                let t2 = s0.wrapping_add(maj);
                v[7] = v[6];
                v[6] = v[5];
                v[5] = v[4];
                v[4] = v[3].wrapping_add(t1);
                v[3] = v[2];
                v[2] = v[1];
                v[1] = v[0];
                v[0] = t1.wrapping_add(t2);
            }
            for i in 0..8 {
                state[i] = state[i].wrapping_add(v[i]);
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        Output(out)
    }
}

/// The streaming surface `terrain_store` uses (`Sha256::new`, `update`,
/// `finalize`), not only the one-shot `digest` the detector needs. Buffering the
/// input and hashing it at `finalize` is enough here: the shim exists to make
/// the module *compile and run its tests* offline, and the value it produces is
/// still a real SHA-256 of the whole input.
impl Sha256 {
    pub fn new() -> Self {
        Self::default()
    }
    /// Takes anything that dereferences to bytes, as the real `sha2` does: the
    /// module feeds both `&[u8]` and `[u8; 8]`.
    pub fn update<D: AsRef<[u8]>>(&mut self, data: D) {
        self.buffer.extend_from_slice(data.as_ref());
    }
    pub fn finalize(self) -> Output {
        <Sha256 as Digest>::digest(&self.buffer)
    }
}

impl From<Output> for [u8; 32] {
    fn from(output: Output) -> Self {
        output.0
    }
}

impl std::ops::Deref for Output {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}
EOF
        "$RUSTC" --crate-type rlib --crate-name sha2 --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 "$OUT/sha256_shim.rs" -o "$OUT/libsha2.rlib"
    fi
    # The client-detection closure: `client_detect` calls the real `pck` and
    # `angelica_pck`, so this suite now tests them instead of a stub.
    mkdir -p "$OUT/cd"
    cat > "$OUT/cd/harness.rs" <<EOF
#[path = "$REPO/src/client_detect.rs"]
pub mod client_detect;
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
EOF
}

deps() {
    gbk_table
    # A restored cache can contain an empty/truncated directory. Check
    # the actual source file and discard incomplete checkouts before cloning.
    if [ ! -f "$DEP/glam/src/lib.rs" ]; then
        mkdir -p "$DEP"
        rm -rf "$DEP/glam"
        # glam's tags carry no `v` prefix.
        git clone -q --depth 1 --branch 0.27.0 https://github.com/bitshifter/glam-rs "$DEP/glam"
    fi
    if [ ! -f "$OUT/libglam.rlib" ]; then
        # rustc does not apply Cargo's default features, so `std` must be passed
        # by hand or glam builds as no_std and every f32 intrinsic disappears.
        "$RUSTC" --crate-type rlib --crate-name glam --edition 2021 --sysroot "$SYSROOT" \
            --cfg 'feature="std"' -C opt-level=1 "$DEP/glam/src/lib.rs" -o "$OUT/libglam.rlib"
    fi
    if [ ! -f "$OUT/libencoding_rs.rlib" ]; then
        cat > "$OUT/gbk_shim.rs" <<EOF
//! Local stand-in for \`encoding_rs\`, harness only; the shipped build links the
//! real crate. WHATWG GBK, from a table generated by Python's \`gbk\` codec.
use std::borrow::Cow;

mod table {
    include!("$OUT/gbk_table.rs");
}

pub struct Encoding {
    pub name: &'static str,
}

pub static GBK: Encoding = Encoding { name: "GBK" };

impl Encoding {
    pub fn decode<'a>(&self, bytes: &'a [u8]) -> (Cow<'a, str>, &'static Encoding, bool) {
        if bytes.is_ascii() {
            let text = std::str::from_utf8(bytes).expect("ascii is utf-8");
            return (Cow::Borrowed(text), &GBK, false);
        }
        let mut out = String::with_capacity(bytes.len());
        let mut errors = false;
        let mut i = 0;
        while i < bytes.len() {
            let lead = bytes[i];
            if lead < 0x80 {
                out.push(lead as char);
                i += 1;
                continue;
            }
            if lead == 0x80 {
                out.push('\u{20ac}');
                i += 1;
                continue;
            }
            if i + 1 < bytes.len() {
                let trail = bytes[i + 1];
                if (0x40..=0xFE).contains(&trail) && trail != 0x7F && lead <= 0xFE {
                    let cp = table::TABLE[(lead as usize - 0x81) * 191 + (trail as usize - 0x40)];
                    if cp != 0 {
                        if let Some(c) = char::from_u32(cp) {
                            out.push(c);
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            errors = true;
            out.push('\u{fffd}');
            i += 1;
        }
        (Cow::Owned(out), &GBK, errors)
    }

    /// Reverse mapping, for \`ecmodel\`'s GBK encode path.
    pub fn encode<'a>(&self, src: &'a str) -> (Cow<'a, [u8]>, &'static Encoding, bool) {
        if src.is_ascii() {
            return (Cow::Borrowed(src.as_bytes()), &GBK, false);
        }
        static REV: std::sync::OnceLock<std::collections::HashMap<u32, (u8, u8)>> =
            std::sync::OnceLock::new();
        let rev = REV.get_or_init(|| {
            let mut m = std::collections::HashMap::new();
            for (i, cp) in table::TABLE.iter().enumerate() {
                if *cp != 0 {
                    m.entry(*cp)
                        .or_insert(((i / 191 + 0x81) as u8, (i % 191 + 0x40) as u8));
                }
            }
            m
        });
        let mut out = Vec::with_capacity(src.len() * 2);
        let mut unmappable = false;
        for c in src.chars() {
            let cp = c as u32;
            if cp < 0x80 {
                out.push(cp as u8);
            } else if cp == 0x20ac {
                out.push(0x80);
            } else {
                match rev.get(&cp) {
                    Some(&(lead, trail)) => {
                        out.push(lead);
                        out.push(trail);
                    }
                    None => {
                        unmappable = true;
                        out.push(b'?');
                    }
                }
            }
        }
        (Cow::Owned(out), &GBK, unmappable)
    }
}
EOF
        "$RUSTC" --crate-type rlib --crate-name encoding_rs --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 "$OUT/gbk_shim.rs" -o "$OUT/libencoding_rs.rlib"
    fi
    real_deps
    cat > "$OUT/pck_stub.rs" <<'EOF'
//! Offline stand-in for `crate::pck`; see the note at the top of the script.
use std::fs::File;

/// The real `pck::inflate`, against the real `flate2`. `angelica_pck` decodes
/// its payloads through this, so a stand-in that refuses made its own test fail
/// for a reason that had nothing to do with it.
pub(crate) fn inflate(raw: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    use flate2::{Decompress, FlushDecompress};
    let mut out = vec![0u8; expected];
    let mut decomp = Decompress::new(true);
    decomp
        .decompress(raw, &mut out, FlushDecompress::Finish)
        .map_err(|e| e.to_string())?;
    out.truncate(decomp.total_out() as usize);
    Ok(out)
}

/// The shared ordinary-package trailer description, mirrored from `pck` so the
/// real `angelica_pck` compiles against this stand-in unchanged. Only the fields
/// it reads are carried.
#[derive(Clone, Copy)]
pub(crate) struct Revision {
    pub(crate) version: u32,
    pub(crate) header: usize,
    /// Kept in step with the real `pck::Revision`: `angelica_pck` now reads the
    /// record geometry from here instead of hard-coding 276.
    pub(crate) entry: usize,
    pub(crate) offset_at: usize,
    pub(crate) offset_width: usize,
    pub(crate) size_at: usize,
    pub(crate) compressed_at: usize,
    pub(crate) guard_byte1: usize,
}

/// Mirrors `pck::ENTRY_LIMIT` so the real `angelica_pck` compiles here.
pub(crate) const ENTRY_LIMIT: usize = 1_000_000;

/// Mirrors `pck::ANGELICA_GUARD_0/1`: 1.5.2's guard pair.
pub(crate) const ANGELICA_GUARD_0: u32 = 0xa508bdc4;
pub(crate) const ANGELICA_GUARD_1: u32 = 0x853567c8;

pub(crate) const GUARD_0: u32 = 0xfdfdfeee;
pub(crate) const GUARD_1: u32 = 0xf00dbeef;

pub(crate) fn angelica_revision(version: u32) -> Option<Revision> {
    match version {
        0x0002_0001 | 0x0002_0002 => Some(Revision {
            version: 0x0002_0002,
            header: 272,
            entry: 276,
            offset_at: 260,
            offset_width: 4,
            size_at: 264,
            compressed_at: 268,
            guard_byte1: 268,
        }),
        0x0002_0003 => Some(Revision {
            version: 0x0002_0003,
            header: 280,
            entry: 288,
            offset_at: 264,
            offset_width: 8,
            size_at: 272,
            compressed_at: 276,
            guard_byte1: 272,
        }),
        _ => None,
    }
}

/// Mirrors the counted skip in the real `pck`: the offline stand-in must not be
/// quieter than the thing it stands in for, or an offline run reports a corpus
/// test as a pass when it looked at nothing. (Same defect as the bare
/// `return;` guards in the tests: item 82 of the PART 3 list.)
static SKIPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn corpus_absent(what: &str) {
    SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    eprintln!("SKIPPED: no {what} on this machine; this test proves nothing about the shipped data");
}

/// Mirrors the real helper in `pck`: a `#[test]` that `return`s over a missing
/// staged client *passes*, so the count is what keeps that honest.
pub fn corpus_file_absent(path: &std::path::Path) {
    SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "SKIPPED: no {} on this machine; this test proves nothing about the shipped data",
        path.display()
    );
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// Offset from the start of the package, not of one file; a package may be
    /// longer than 4 GiB.
    pub offset: u64,
    pub size: u32,
    pub compressed: u32,
}

/// Minimal owner API used by `world_models`; this harness only exercises its
/// missing-package error path, while archive parsing is covered by `pck` modes.
pub struct Package {
    file: File,
}
impl Package {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        Ok(Self {
            file: File::open(path).map_err(|e| e.to_string())?,
        })
    }
    pub fn directory(&mut self) -> Result<Vec<Entry>, String> {
        directory(&mut self.file)
    }
    pub fn read(&mut self, entry: &Entry) -> Result<Vec<u8>, String> {
        read_entry(&mut self.file, entry)
    }
}

pub fn directory(_f: &mut File) -> Result<Vec<Entry>, String> {
    Err("offline harness: no zlib backend".to_string())
}

pub fn read_entry(f: &mut File, e: &Entry) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    f.seek(SeekFrom::Start(e.offset)).map_err(|x| x.to_string())?;
    let mut raw = vec![0u8; e.compressed as usize];
    f.read_exact(&mut raw).map_err(|x| x.to_string())?;
    if e.compressed < e.size {
        inflate(&raw, e.size as usize)
    } else {
        Ok(raw)
    }
}
EOF
    cat > "$OUT/lib.rs" <<EOF
//! Local type-check/test harness mirroring the crate's module set for the
//! dependency-free closure around gfx_player. Not part of the shipped build.
#[path = "$REPO/src/animation.rs"]
pub mod animation;
#[path = "$REPO/src/client_weather.rs"]
pub mod client_weather;
#[path = "$REPO/src/ecmodel.rs"]
pub mod ecmodel;
#[path = "$REPO/src/gfx_color_track.rs"]
pub mod gfx_color_track;
#[path = "$REPO/src/gfx_decal.rs"]
pub mod gfx_decal;
#[path = "$REPO/src/gfx_file.rs"]
pub mod gfx_file;
#[path = "$REPO/src/gfx_light.rs"]
pub mod gfx_light;
#[path = "$REPO/src/model_material.rs"]
pub mod model_material;
#[path = "$REPO/src/skeleton_pose.rs"]
pub mod skeleton_pose;
#[path = "$REPO/src/skin_pose.rs"]
pub mod skin_pose;
#[path = "$REPO/src/model_asset.rs"]
pub mod model_asset;
#[path = "$REPO/src/skeleton.rs"]
pub mod skeleton;
#[path = "$REPO/src/skin.rs"]
pub mod skin;
#[path = "$REPO/src/model_dds.rs"]
pub mod model_dds;
#[path = "$REPO/src/scene.rs"]
pub mod scene;
#[path = "$REPO/src/scene_lights.rs"]
pub mod scene_lights;
#[path = "$REPO/src/sky_transition.rs"]
pub mod sky_transition;
// \`gfx_owner\` and \`client_weather\` reach for \`crate::diag_keyed!\` and
// \`crate::diagnostics\`, and the macro is exported from the crate root, so the
// real module has to be in the set -- without it \`check\` failed with 44
// "could not find \`diag_keyed\` in the crate root" errors and could not be used.
#[path = "$REPO/src/model_playback.rs"]
pub mod model_playback;
// The world-model module builds SceneModel in its own tests, so a field added
// to that struct breaks it -- which is exactly what the CI binary check caught
// while this module set did not contain this module at all.
#[path = "$REPO/src/world_models.rs"]
pub mod world_models;
#[path = "$REPO/src/load_status.rs"]
pub mod load_status;
#[path = "$REPO/src/world_catalog.rs"]
pub mod world_catalog;
#[path = "$OUT/pck_stub.rs"]
pub mod pck;
// The zone-name table: its own tests, and its data must keep matching the
// shapes it claims.
#[path = "$REPO/src/world_place_names.rs"]
pub mod world_place_names;
// \`model_playback\`'s tests build their asset from the same fixture the
// shipped binary mounts under \`#[cfg(test)]\`; without it this suite stopped at
// "could not find \`model_draw_fixture\` in the crate root" before running a
// single test.
#[cfg(test)]
#[path = "$REPO/tools/fixtures/model_draw.rs"]
pub mod model_draw_fixture;
// \`client_detect\` dispatches to the Angelica reader for the config and shader
// packs, so the harness needs it or the whole set fails to type-check.
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
// The precinct reader. Its tests are the only proof that a version-7
// \`precinct.clt\`'s playlists and ambience are read at all, and they were not
// running: this module set did not contain the module, so \`test\` reported
// "174 passed" whether or not the parser worked.
#[path = "$REPO/src/music.rs"]
pub mod music;
// The T2BK/TRN2 header decoders. \`terrain_block\` names the versions it reads
// and the TRN2 reader is where "an instance map has no world transform" is
// proved, so both belong in the suite that runs without a GPU.
#[path = "$REPO/src/terrain_block.rs"]
pub mod terrain_block;
// The effect activation census. \`world_models_gpu\` needs a GPU, so the decision
// lives in its own module and is tested here: the status line claims its four
// refusal counts add up, and that is only true if the buckets partition.
#[path = "$REPO/src/effect_census.rs"]
pub mod effect_census;
// How an authored sound path becomes an \`sfx.pck\` key. Both record types that
// name a sound -- \`configs/sound.txt\` and a GFX element-170 element -- go
// through it, and \`world_audio\` is not compiled by any mode, so the rule is its
// own module and is tested here.
#[path = "$REPO/src/sound_key.rs"]
pub mod sound_key;
EOF
}

EXT="--extern glam=$OUT/libglam.rlib --extern encoding_rs=$OUT/libencoding_rs.rlib"

case "${1:-test}" in
    setup) toolchain; sysroot; deps; echo "harness ready in $OUT" ;;
    arms)  # Every mode label this script dispatches, one per line.
        # A shell `case` takes its first match, so a duplicated label silently
        # makes the later arm dead code. That happened: two arms were labelled
        # `music`, and for as long as it lasted `music` ran a probe binary and
        # the 27-test precinct suite behind it never ran at all. `tools/check-harness.py`
        # reads this list and fails on a duplicate.
        sed -n 's/^    \([a-z][a-z_|-]*\)) .*/\1/p' "$0" | tr '|' '\n' ;;
    check) toolchain; sysroot; deps; real_deps
        # A duplicated `case` label is silent: the shell takes the first match and
        # every arm after it is dead code. Two arms were once both labelled
        # `music`, so that mode ran a probe and the 27-test precinct suite behind
        # it never ran -- a whole suite reported as passing because nothing
        # executed it. This gate is what would have caught it.
        python3 "$REPO/tools/check-harness.py" "$0"
        # Type-check the modules that only need the dependencies this offline
        # toolchain has. `gfx_player`, `gfx_owner`, `view_settings` and
        # `diagnostics` are left out because they reach for `egui` and the fps
        # settings types the gui crate defines; pulling them in made this mode
        # report 44 resolution errors that were never about the code, so it
        # could not be used to check anything. Their own suites cover them.
        "$RUSTC" --crate-type lib --crate-name harness --edition 2021 --sysroot "$SYSROOT" \
            $EXT -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            -C opt-level=0 "$OUT/lib.rs" -o "$OUT/libharness.rlib"
        echo "type-check clean" ;;
    bins)  toolchain; sysroot; deps; real_deps; image_stub; png_stub
        # Type-check the `src/bin` targets whose whole dependency set exists
        # offline, in their test configuration, which is how CI builds them.
        #
        # `check` only covers the library module set, so a bug in a binary -- or
        # in the `#[test]` block of a `#[path]`-included module, which the binary
        # compiles -- reached CI unseen. `unwrap_err()` on a type without `Debug`
        # did exactly that. The window and GPU binaries need
        # `wgpu`/`egui`/`winit` and stay CI's job.
        mkdir -p "$OUT/bins"
        total=0
        failed=0
        for path in "$REPO"/src/bin/*.rs; do
            name="$(basename "$path" .rs)"
            # Skip a binary that names a crate this toolchain does not have.
            if grep -qE '(^|[^A-Za-z_])(wgpu|bytemuck|egui|egui_wgpu|egui_winit|winit)::' "$path"; then
                continue
            fi
            # A binary that reaches a `#[path]` module needing `Digest::new`:
            # the sorted `sha2` here is a stub without it.
            if grep -q "sha2::" "$path" || grep -rqs "Sha256::new" "$REPO/src/terrain_store.rs"; then
                case "$name" in terrain-memory-check|navigation-survey) continue ;; esac
            fi
            total=$((total + 1))
            if ! "$RUSTC" --crate-name "b_$(echo "$name" | tr '-' '_')" --edition 2021 \
                --test --sysroot "$SYSROOT" -L "$OUT" \
                $EXT --extern flate2="$OUT/libflate2.rlib" \
                --extern encoding_rs="$OUT/libencoding_rs.rlib" \
                --extern image="$OUT/libimage_stub.rlib" \
                --extern png="$OUT/libpng_stub.rlib" \
                --extern goblin="$OUT/libgoblin.rlib" \
                --extern sha2="$OUT/libsha2.rlib" \
                -o "$OUT/bins/$name" "$path" 2>"$OUT/bins/$name.log"; then
                failed=$((failed + 1))
                echo "FAIL $name"
                grep -E "^error" -A4 "$OUT/bins/$name.log" | head -10
            fi
        done
        # The binaries above that name `wgpu` are skipped here because the
        # offline toolchain has no `wgpu` -- but they still have a module list,
        # and `cargo check --bins` in CI compiles it. A `#[path]` module that
        # reaches `crate::effect_census` without declaring it is not a `wgpu`
        # problem: it is a missing line in the binary, and it took a failing CI
        # run to find one. This closes the dependency closure of every binary's
        # declared modules and names any `src/*.rs` module it reaches but does
        # not declare, so the window and GPU targets get the same check the
        # type-checked ones just had.
        holes=0
        for path in "$REPO"/src/bin/*.rs; do
            name="$(basename "$path" .rs)"
            missing="$(python3 "$REPO"/tools/binary-module-closure.py "$path")" || {
                failed=$((failed + 1)); holes=$((holes + 1)); continue; }
            if [ -n "$missing" ]; then
                echo "FAIL $name: declares no module for: $missing"
                holes=$((holes + 1))
            fi
            # And the other half of the same blind spot: a field added to a
            # shared struct is a latent compile error in every hand-built
            # fixture here, and `Trees::off_reason` stopped two GPU targets
            # without this mode seeing it.
            short="$(python3 "$REPO"/tools/binary-field-closure.py "$path")" || {
                failed=$((failed + 1)); holes=$((holes + 1)); continue; }
            if [ -n "$short" ]; then
                echo "$short" | sed "s|^|FAIL $name: |"
                holes=$((holes + 1))
            fi
        done
        echo "bins: $((total - failed))/$total type-check clean, $holes closure finding(s)"
        [ "$failed" -eq 0 ] && [ "$holes" -eq 0 ] ;;
    test)  toolchain; sysroot; deps; real_deps
        # `angelica_pck` is in the closure and it really decompresses, so the
        # real `flate2` is required here; without it the whole suite failed to
        # build on a missing crate rather than on its own code.
        #
        # The run is captured so the corpus skip count can be reported under the
        # summary. A corpus test that skips for a missing archive prints
        # `SKIPPED:` and returns Ok, so libtest counts it as a pass; "282 passed"
        # then reads the same whether or not the tests that check shipped data
        # actually ran. Only the exit status is propagated.
        "$RUSTC" --test --crate-name harness --edition 2021 --sysroot "$SYSROOT" \
            $EXT -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            -C opt-level=1 "$OUT/lib.rs" -o "$OUT/gfxtest"
        shift || true
        ( cd "$REPO" && "$OUT/gfxtest" "$@" ) > "$OUT/test.log" 2>&1
        status=$?
        grep -v '^SKIPPED:' "$OUT/test.log" || true
        skipped=$(grep -c '^SKIPPED:' "$OUT/test.log" || true)
        if [ "$skipped" -gt 0 ]; then
            printf '\n%d corpus test(s) SKIPPED for a missing archive; those prove nothing about the shipped data.\n' "$skipped"
            printf 'Stage the archive (see tools/pck_lib.py) or set PWE_CORPUS=require to make a skip a failure.\n'
        fi
        exit "$status" ;;
    client) toolchain; sysroot; deps
        shift || true
        "$RUSTC" --test --crate-name cdtest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" \
            --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern sha2="$OUT/libsha2.rlib" \
            --extern goblin="$OUT/libgoblin.rlib" \
            "$OUT/cd/harness.rs" -o "$OUT/cdtest"
        (cd "$REPO" && exec "$OUT/cdtest" "$@") ;;
    water) toolchain; sysroot; deps
        # `water` needs flate2 (BSData records are zlib-framed). The parse path
        # now also names `image` for the simple-water frames, so the shim
        # `bins` builds has to exist here too.
        real_deps; image_stub
        mkdir -p "$OUT/water"
        # The reader reports its per-record failures through `crate::diag!`, so
        # the shim has to carry it: a stub that dropped the lines would make the
        # harness disagree with the viewer about which records load. It goes in
        # its own quoted heredoc, because the macro's `$` is not shell input and
        # the outer heredoc is unquoted.
        cat > "$OUT/water/diag_shim.rs" <<'EOF'
pub mod diagnostics {
    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    pub enum Channel {
        SceneWater,
    }
    pub fn enabled(_channel: Channel) -> bool {
        false
    }
    pub fn emit(_channel: Channel, _line: String) {}
}
#[macro_export]
macro_rules! diag {
    ($channel:ident, $($arg:tt)*) => {{ let _ = format!($($arg)*); }};
}
EOF
        cat > "$OUT/water/lib.rs" <<EOF
#[path = "$OUT/water/diag_shim.rs"]
#[macro_use]
mod diag_shim;
pub use diag_shim::diagnostics;
pub mod scene {
    pub struct WaterRef { pub export_id: u32, pub offset: u32 }
    pub struct Block { pub water: Vec<WaterRef> }
    pub struct Scene { pub blocks: Vec<Block> }
    /// The real identity check, so the harness refuses what the viewer refuses.
    /// The water reader never looks below the revision word, so the revision is
    /// accepted whatever it is -- the same contract as the viewer's.
    pub const ECBSD_IDENTITY: (u32, u32) = (0x42584f4d, 0x42534446);
    pub fn ecbsd_header(b: &[u8]) -> Result<u32, String> {
        let at = |p: usize| -> Result<u32, String> {
            b.get(p..p + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                .ok_or_else(|| "truncated EC-BSD header".to_string())
        };
        let identity = (at(0)?, at(4)?);
        if identity != ECBSD_IDENTITY {
            return Err(format!(
                "this is not an EC-BSD file: it starts with {:#010x} {:#010x}",
                identity.0, identity.1
            ));
        }
        at(8)
    }
}
#[path = "$OUT/water/pck.rs"]
pub mod pck;
#[path = "$REPO/src/water.rs"]
pub mod water;
EOF
        cat > "$OUT/water/pck.rs" <<'EOF'
//! `inflate` from the shipped `pck`, so record framing is tested for real.
pub(crate) fn inflate(raw: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    use flate2::{Decompress, FlushDecompress, Status};
    let mut decomp = Decompress::new(true);
    let cap = expected.checked_add(1).ok_or("zlib size overflow")?;
    let mut out = Vec::with_capacity(cap);
    let status = decomp
        .decompress_vec(raw, &mut out, FlushDecompress::Finish)
        .map_err(|e| e.to_string())?;
    if out.len() != expected {
        return Err(format!("bad decompressed size: {} != {expected}", out.len()));
    }
    if status != Status::StreamEnd {
        return Err("truncated zlib stream".into());
    }
    Ok(out)
}
pub struct Entry { pub name: String, pub offset: u32, pub size: u32, pub compressed: u32 }
pub fn directory(_f: &mut std::fs::File) -> Result<Vec<Entry>, String> { Err("stub".into()) }
pub fn read_entry(_f: &mut std::fs::File, _e: &Entry) -> Result<Vec<u8>, String> { Err("stub".into()) }
EOF
        "$RUSTC" --test --crate-name watertest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            "$OUT/water/lib.rs" -o "$OUT/watertest"
        shift || true
        (cd "$REPO" && exec "$OUT/watertest" "$@") ;;
    water-record-survey) toolchain; sysroot; deps; real_deps; image_stub
        # The water reference classifier, built from the real readers. Its
        # `--classify` mode buckets every water reference under a client's
        # `element/maps` and exits non-zero if the buckets do not add up, which
        # is what keeps "148 references, 3 areas" an answered question.
        mkdir -p "$OUT/survey"
        "$RUSTC" --edition 2021 --crate-name wrsurvey --sysroot "$SYSROOT" \
            -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            -o "$OUT/survey/water-record-survey" \
            "$REPO/src/bin/water-record-survey.rs"
        shift || true
        [ $# -gt 0 ] || set -- "$REPO/google_drive"
        (cd "$REPO" && exec "$OUT/survey/water-record-survey" "$@") ;;
    precinct) toolchain; sysroot; deps; real_deps
        # The program lives in `src/bin/precinct-check.rs`, not in a heredoc
        # here: CI runs it with `cargo run --locked --bin precinct-check`, and a
        # copy of the same program in this script would be a second thing to
        # keep in step. That is the mistake this branch keeps finding -- a
        # hand-kept list standing in for the thing itself.
        "$RUSTC" --edition 2021 --crate-name precinctcheck --sysroot "$SYSROOT" \
            -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            -o "$OUT/precinct" "$REPO/src/bin/precinct-check.rs"
        shift || true
        [ $# -gt 0 ] || set -- "$REPO/google_drive"
        (cd "$REPO" && exec "$OUT/precinct" "$@") ;;
    music-probe) toolchain; sysroot; deps; real_deps
        # Probe: read every `precinct.clt` under the given roots with the real
        # reader. The map's music, its stereo ambience and its teleport list all
        # come from this one UTF-16 file, and one unreadable zone used to cost
        # the whole file. Prints per file: zones, playlist tracks, zones with an
        # ambience path, and the version word.
        #
        # This is `music-probe`, not `music`. Both arms used to be labelled
        # `music`; a shell `case` takes the first match, so the test arm below
        # was dead and `music` ran this probe instead of the suite. The suite it
        # hid is the only thing that exercises the version-7 precinct reader.
        cat > "$OUT/music_probe.rs" <<EOF
#[path = "$REPO/src/pck.rs"]
mod pck;
#[path = "$REPO/src/music.rs"]
mod music;
fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() { walk(&p, out); }
        else if p.file_name().and_then(|n| n.to_str()).map(|n| n.eq_ignore_ascii_case("precinct.clt")).unwrap_or(false) { out.push(p); }
    }
}
fn main() {
    let mut files = Vec::new();
    for root in std::env::args().skip(1) { walk(std::path::Path::new(&root), &mut files); }
    if files.is_empty() { eprintln!("no precinct.clt under the given roots"); std::process::exit(2); }
    println!("{:<58} {:>7} {:>7} {:>7} {:>7}", "file", "version", "zones", "tracks", "amb");
    let mut bad = 0;
    for f in &files {
        let version = std::fs::read(f).ok()
            .map(|b| b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect::<Vec<_>>())
            .and_then(|w| String::from_utf16(&w).ok())
            .and_then(|t| t.lines().find(|l| l.trim().starts_with("version"))
                .and_then(|l| l.split_whitespace().nth(1).map(str::to_owned)))
            .unwrap_or_else(|| "?".into());
        match music::Zones::open(f) {
            Ok(z) => {
                let tracks: usize = z.zones.iter().map(|x| x.tracks.len()).sum();
                let amb = z.zones.iter().filter(|x| !x.ambience_day.is_empty() || !x.ambience_night.is_empty()).count();
                println!("{:<58} {:>7} {:>7} {:>7} {:>7}", f.display().to_string(), version, z.zones.len(), tracks, amb);
            }
            Err(e) => { println!("{:<58} {:>7} FAILED: {e}", f.display().to_string(), version); bad += 1; }
        }
    }
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
EOF
        "$RUSTC" --edition 2021 --crate-name musicprobe --sysroot "$SYSROOT" \
            -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            -o "$OUT/music-probe" "$OUT/music_probe.rs"
        shift || true
        [ $# -gt 0 ] || set -- "$REPO/google_drive"
        (cd "$REPO" && exec "$OUT/music-probe" "$@") ;;
    gfx)   toolchain; sysroot; deps; real_deps
        # The GFX containers on their own: `gfx_file`, `gfx_decal`, `gfx_light`
        # and the `pck` they read from, without the renderer or the `main.rs`
        # macros the full harness cannot resolve. Version-gate changes live here.
        mkdir -p "$OUT/gfx"
        cat > "$OUT/gfx/lib.rs" <<EOF
#[path = "$REPO/src/animation.rs"]
pub mod animation;
#[path = "$REPO/src/ecmodel.rs"]
pub mod ecmodel;
#[path = "$REPO/src/gfx_color_track.rs"]
pub mod gfx_color_track;
#[path = "$REPO/src/gfx_decal.rs"]
pub mod gfx_decal;
#[path = "$REPO/src/gfx_file.rs"]
pub mod gfx_file;
#[path = "$REPO/src/gfx_light.rs"]
pub mod gfx_light;
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/scene_lights.rs"]
pub mod scene_lights;
EOF
        "$RUSTC" --test --crate-name gfxver --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern glam="$OUT/libglam.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern flate2="$OUT/libflate2.rlib" \
            "$OUT/gfx/lib.rs" -o "$OUT/gfxver"
        shift || true
        (cd "$REPO" && exec "$OUT/gfxver" "$@") ;;
    player) toolchain; sysroot; deps; real_deps
        # `src/gfx_player.rs` and the modules it links against.
        #
        # This exists because `check` cannot compile the player: it reaches for
        # `egui` through `diagnostics` and for the model stack, so it was left
        # out of the type-check set and *nothing* outside CI compiled it. A
        # three-line edit to the colour-ramp arm — adding a field to
        # `ControlData::ColorRamp` and reading it in the `Process` match — then
        # shipped two type errors that `check`, `gfx` and `test` all passed over,
        # because none of them build this file. The stubs below are the smallest
        # set that lets the real parser, player and their suites compile:
        # `diagnostics` as a no-op, the diag macros as no-ops.
        mkdir -p "$OUT/player"
        # The two macros carry `$`, which the unquoted heredoc below would try
        # to expand, so they get their own quoted heredoc.
        cat > "$OUT/player/macros.rs" <<'EOF'
#[macro_export]
macro_rules! diag { ($($t:tt)*) => {}; }
#[macro_export]
macro_rules! diag_keyed { ($($t:tt)*) => {}; }
EOF
        cat > "$OUT/player/lib.rs" <<EOF
#[path = "$OUT/player/macros.rs"]
#[macro_use]
mod macros;
pub mod diagnostics {
    #[derive(Clone, Copy)]
    pub enum Channel {
        EffectCards,
        EffectElements,
        EffectFrames,
        EffectUv,
    }
    pub fn enabled(_channel: Channel) -> bool { false }
    pub fn any() -> bool { false }
}
#[path = "$REPO/src/animation.rs"]
pub mod animation;
#[path = "$REPO/src/ecmodel.rs"]
pub mod ecmodel;
#[path = "$REPO/src/gfx_color_track.rs"]
pub mod gfx_color_track;
#[path = "$REPO/src/gfx_decal.rs"]
pub mod gfx_decal;
#[path = "$REPO/src/gfx_file.rs"]
pub mod gfx_file;
#[path = "$REPO/src/gfx_player.rs"]
pub mod gfx_player;
#[path = "$REPO/src/model_asset.rs"]
pub mod model_asset;
#[path = "$REPO/src/model_dds.rs"]
pub mod model_dds;
#[path = "$REPO/tools/fixtures/model_draw.rs"]
pub mod model_draw_fixture;
#[path = "$REPO/src/model_material.rs"]
pub mod model_material;
#[path = "$REPO/src/model_playback.rs"]
pub mod model_playback;
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/skeleton.rs"]
pub mod skeleton;
#[path = "$REPO/src/skeleton_pose.rs"]
pub mod skeleton_pose;
#[path = "$REPO/src/skin.rs"]
pub mod skin;
#[path = "$REPO/src/skin_pose.rs"]
pub mod skin_pose;
// The walker's audio module is compiled only by the viewer binary in CI, so
// its tests never ran anywhere: one of them had been asserting the wrong event
// id since it was written, and nothing said so. It needs music, pck and the
// class catalog, all of which this gate already has.
#[path = "$REPO/src/music.rs"]
pub mod music;
pub mod modules {
    pub mod designer {
        #[path = "$REPO/src/modules/designer/catalog.rs"]
        pub mod catalog;
    }
    pub mod walker {
        #[path = "$REPO/src/modules/walker/audio.rs"]
        pub mod audio;
    }
}
EOF
        "$RUSTC" --test --crate-name playertest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern glam="$OUT/libglam.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern flate2="$OUT/libflate2.rlib" \
            "$OUT/player/lib.rs" -o "$OUT/playertest"
        shift || true
        # Same skip reporting as `test`: see the note there.
        ( cd "$REPO" && "$OUT/playertest" "$@" ) > "$OUT/player.log" 2>&1
        status=$?
        grep -v '^SKIPPED:' "$OUT/player.log" || true
        skipped=$(grep -c '^SKIPPED:' "$OUT/player.log" || true)
        if [ "$skipped" -gt 0 ]; then
            printf '\n%d corpus test(s) SKIPPED for a missing archive; those prove nothing about the shipped data.\n' "$skipped"
            printf 'Stage the archive (see tools/pck_lib.py) or set PWE_CORPUS=require to make a skip a failure.\n'
        fi
        exit "$status" ;;
    music) toolchain; sysroot; deps; real_deps
        # `src/music.rs` alone: precinct parsing and the zone fallback points the
        # teleport list uses when a map ships no `world_targets.txt`.
        mkdir -p "$OUT/music"
        cat > "$OUT/music/lib.rs" <<EOF
#[path = "$OUT/pck_stub.rs"]
pub mod pck;
#[path = "$REPO/src/music.rs"]
pub mod music;
// The T2BK/TRN2 header decoders. \`terrain_block\` names the versions it reads
// and the TRN2 reader is where "an instance map has no world transform" is
// proved, so both belong in the suite that runs without a GPU.
#[path = "$REPO/src/terrain_block.rs"]
pub mod terrain_block;
EOF
        "$RUSTC" --test --crate-name musictest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern flate2="$OUT/libflate2.rlib" \
            "$OUT/music/lib.rs" -o "$OUT/musictest"
        shift || true
        (cd "$REPO" && exec "$OUT/musictest" "$@") ;;
    settings) toolchain; sysroot; deps
        # `src/view_settings.rs`'s 33 tests, which are the whole of P8.07 --
        # "all settings are persistent, have clear defaults and apply
        # consistently". They only ever ran inside the viewer binary in CI,
        # because the module names `FrameGenMethod`, `FrameMultiplier`,
        # `LatencyMode`, `UpscaleMethod` and `UpscaleQuality`, which live in
        # `main.rs`, and names `egui` through the GUI. Both are stubbed here at
        # the persist boundary: the enums are copied with their `token`/`parse`
        # spellings (that spelling IS the file format), and no `egui` type is
        # touched by the tests.
        #
        # The stubs are a second copy of those five enums, which is a thing to be
        # suspicious of -- so the test below asserts that every variant the real
        # `main.rs` declares also exists in the stub's `ALL`, by parsing
        # `main.rs`. If a variant is added upstream and not here, this mode says
        # so instead of quietly passing over a spelling it never saw.
        mkdir -p "$OUT/settings"
        python3 "tools/stub-upscale-enums.py" "$REPO/src/main.rs" \
            "$REPO/tools/fixtures/fps_enums.rs" --check
        cp "$REPO/tools/fixtures/fps_enums.rs" "$OUT/settings/fps.rs"
        cat > "$OUT/settings/lib.rs" <<EOF
#[path = "$OUT/settings/fps.rs"]
pub mod fps;
pub use fps::{FrameGenMethod, FrameMultiplier, LatencyMode, UpscaleMethod, UpscaleQuality};
#[path = "$OUT/pck_stub.rs"]
pub mod pck;
#[path = "$REPO/src/client_weather.rs"]
pub mod client_weather;
#[path = "$REPO/src/sky_transition.rs"]
pub mod sky_transition;
// The provider x quality matrix, which is where the sanitise step gets its
// answer from. Including the real module is the point: a stubbed clamp would
// make the round-trip test pass while the real one did something else.
#[path = "$REPO/src/modes.rs"]
pub mod modes;
pub use modes::{internal_factor, nearest_available, quality_available};
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
#[path = "$REPO/src/world_place_names.rs"]
pub mod world_place_names;
#[path = "$REPO/src/load_status.rs"]
pub mod load_status;
#[path = "$REPO/src/world_catalog.rs"]
pub mod world_catalog;
/// The one piece of main.rs that the settings file depends on and that is not
/// in a module: it folds an illegal provider/quality/frame-generation choice to
/// the nearest legal one instead of trusting the file. Copied, not inferred --
/// the pairing table is asserted against main.rs's own.
pub mod sanitise_impl {
    use crate::{FrameGenMethod, UpscaleMethod, UpscaleQuality};
    pub fn pairing_supported(upscale: UpscaleMethod, fg: FrameGenMethod) -> bool {
        match fg {
            FrameGenMethod::Off | FrameGenMethod::Dlss | FrameGenMethod::Fsr => true,
            FrameGenMethod::Xess => {
                matches!(upscale, UpscaleMethod::Off | UpscaleMethod::Xess)
            }
        }
    }
    pub fn sanitise(
        upscale: UpscaleMethod,
        quality: UpscaleQuality,
        frame_generation: FrameGenMethod,
    ) -> (UpscaleMethod, UpscaleQuality, FrameGenMethod) {
        let quality = crate::nearest_available(upscale, quality);
        let frame_generation = if pairing_supported(upscale, frame_generation) {
            frame_generation
        } else {
            FrameGenMethod::Off
        };
        (upscale, quality, frame_generation)
    }
}
pub use sanitise_impl::sanitise;
// view_settings re-exports EffectShaft from gfx_player, so the enum is copied
// here rather than pulling in a 4,500-line module that needs glam.
pub mod gfx_player {
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub enum EffectShaft {
        #[default]
        Client,
        RootDir,
        WorldUp,
        Horizontal,
    }
    impl EffectShaft {
        pub const ALL: [Self; 4] = [Self::Client, Self::RootDir, Self::WorldUp, Self::Horizontal];
        pub fn label(self) -> &'static str {
            match self {
                Self::Client => "Client (placement Z)",
                Self::RootDir => "Root direction",
                Self::WorldUp => "World up",
                Self::Horizontal => "Horizontal",
            }
        }
        pub fn token(self) -> &'static str {
            match self {
                Self::Client => "client",
                Self::RootDir => "root",
                Self::WorldUp => "up",
                Self::Horizontal => "flat",
            }
        }
        pub(crate) fn parse(text: &str) -> Option<Self> {
            match text {
                "client" => Some(Self::Client),
                "root" => Some(Self::RootDir),
                "up" => Some(Self::WorldUp),
                "flat" => Some(Self::Horizontal),
                _ => None,
            }
        }
    }
}
#[path = "$REPO/src/app_paths.rs"]
pub mod app_paths;
#[path = "$REPO/src/view_settings.rs"]
pub mod view_settings;
EOF
        "$RUSTC" --test --crate-name settingstest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern flate2="$OUT/libflate2.rlib" \
            "$OUT/settings/lib.rs" -o "$OUT/settingstest"
        shift || true
        (cd "$REPO" && exec "$OUT/settingstest" "$@") ;;
    bmd-baked) toolchain; sysroot
        # `src/bmd_baked.rs` has no dependencies at all -- no glam, no pck, no
        # egui -- and twelve tests, and none of them had ever run except inside
        # the six GPU binaries that `#[path]`-include it. That is the same shape
        # as the walker's audio suite and the settings suite: a module whose
        # tests live only inside a target the offline harness cannot build. This
        # one needs nothing but `rustc`, so there is no excuse for it.
        #
        # CI does reach them (`cargo test --bin perfect-world-explorer` builds
        # every module `main.rs` declares, and `bmd_baked` is one), but nothing
        # in this harness did, and a rule about draw state should not need a
        # runner to be checked.
        "$RUSTC" --test --crate-name bmdbakedtest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 "$REPO/src/bmd_baked.rs" -o "$OUT/bmdbakedtest"
        shift || true
        (cd "$REPO" && exec "$OUT/bmdbakedtest" "$@") ;;
    objects) toolchain; sysroot; deps; real_deps; image_stub
        # `src/objects.rs` -- the decoded-texture cache, its byte-budgeted LRU
        # and the world's model list -- with the modules it reaches. It has 64
        # tests, including the eviction test P3.08 cites as its residency proof
        # (`lru_eviction_keeps_residency_inside_the_byte_budget`), and no gate in
        # this harness compiled it: like `bmd_baked`, its tests were reachable
        # only from the viewer target and the GPU binaries.
        if [ ! -f "$OUT/libahash.rlib" ]; then
            cat > "$OUT/ahash_shim.rs" <<'EOF'
pub use std::collections::{HashMap as AHashMap, HashSet as AHashSet};
EOF
            "$RUSTC" --crate-type rlib --crate-name ahash --edition 2021 --sysroot "$SYSROOT" \
                -C opt-level=1 "$OUT/ahash_shim.rs" -o "$OUT/libahash.rlib"
        fi
        if [ ! -f "$OUT/libzstd.rlib" ]; then
            cat > "$OUT/zstd_shim.rs" <<'EOF'
pub mod bulk {
    use flate2::read::DeflateDecoder;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use std::io::{self, Read, Write};
    pub fn compress(data: &[u8], _level: i32) -> io::Result<Vec<u8>> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(data)?;
        enc.finish()
    }
    pub fn decompress(data: &[u8], capacity: usize) -> io::Result<Vec<u8>> {
        let mut dec = DeflateDecoder::new(data);
        let mut out = Vec::with_capacity(capacity);
        dec.read_to_end(&mut out)?;
        Ok(out)
    }
    pub struct Compressor<'a>(std::marker::PhantomData<&'a ()>, i32);
    impl<'a> Compressor<'a> {
        pub fn new(level: i32) -> io::Result<Self> {
            Ok(Self(std::marker::PhantomData, level))
        }
        pub fn compress(&mut self, data: &[u8]) -> io::Result<Vec<u8>> {
            compress(data, self.1)
        }
    }
    pub struct Decompressor<'a>(std::marker::PhantomData<&'a ()>);
    impl<'a> Decompressor<'a> {
        pub fn new() -> io::Result<Self> {
            Ok(Self(std::marker::PhantomData))
        }
        pub fn decompress(&mut self, data: &[u8], capacity: usize) -> io::Result<Vec<u8>> {
            decompress(data, capacity)
        }
    }
}
EOF
            "$RUSTC" --crate-type rlib --crate-name zstd --edition 2021 --sysroot "$SYSROOT" \
                -C opt-level=1 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
                "$OUT/zstd_shim.rs" -o "$OUT/libzstd.rlib"
        fi
        mkdir -p "$OUT/objects"
        cat > "$OUT/objects/lib.rs" <<EOF
#[path = "$REPO/src/app_paths.rs"]
pub mod app_paths;
#[path = "$REPO/src/asset_disk_cache.rs"]
pub mod asset_disk_cache;
#[path = "$REPO/src/bmd.rs"]
pub mod bmd;
#[path = "$REPO/src/cooked_archive.rs"]
pub mod cooked_archive;
#[path = "$REPO/src/direct_storage.rs"]
pub mod direct_storage;
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
#[path = "$REPO/src/scene.rs"]
pub mod scene;
#[path = "$REPO/src/texture_resolution.rs"]
pub mod texture_resolution;
#[path = "$REPO/src/objects.rs"]
pub mod objects;
EOF
        "$RUSTC" --test --crate-name objectstest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            --extern sha2="$OUT/libsha2.rlib" \
            --extern ahash="$OUT/libahash.rlib" \
            --extern zstd="$OUT/libzstd.rlib" \
            "$OUT/objects/lib.rs" -o "$OUT/objectstest"
        shift || true
        (cd "$REPO" && exec "$OUT/objectstest" "$@") ;;
    navigation) toolchain; sysroot; deps; real_deps; image_stub
        # `src/navigation.rs` -- the destination list the "still in Chinese"
        # report was about -- with the modules it reaches. Nothing in this
        # harness compiled it, so its tests ran only under
        # `cargo test --bin perfect-world-explorer`; that is how a change here
        # shipped a broken build and was caught by CI instead of by a gate.
        mkdir -p "$OUT/navigation"
        cat > "$OUT/navigation/lib.rs" <<EOF
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/terrain_store.rs"]
pub mod terrain_store;
#[path = "$REPO/src/world_place_names.rs"]
pub mod world_place_names;
#[path = "$REPO/src/navigation.rs"]
pub mod navigation;
EOF
        "$RUSTC" --test --crate-name navigationtest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            --extern sha2="$OUT/libsha2.rlib" \
            "$OUT/navigation/lib.rs" -o "$OUT/navigationtest"
        shift || true
        (cd "$REPO" && exec "$OUT/navigationtest" "$@") ;;
    launcher) toolchain; sysroot; deps; image_stub
        # `src/launcher_ui.rs` is `#[cfg(windows)]`, and the two things that make
        # it untestable here are the Win32 `#[link]` attributes and nothing else:
        # the drawing code is all `extern` declarations that never run in a test.
        # Strip the link attributes into a copy under `$OUT` and the module's own
        # tests compile and run on any host. Without this the launcher had *no*
        # test anywhere on Linux, and its settings persistence was assert-by-
        # inspection -- which is how "not demonstrated persisted" stayed true.
        mkdir -p "$OUT/launcher"
        sed -e '/#\[link(name = "user32")\]/d' -e '/#\[link(name = "gdi32")\]/d' \
            "$REPO/src/launcher_ui.rs" > "$OUT/launcher/launcher_ui.rs"
        printf '\n#[path = "%s/src/app_paths.rs"]\nmod app_paths;\n' "$REPO" >> "$OUT/launcher/launcher_ui.rs"
        # The artwork path is relative to `src/`, so it has to be re-anchored.
        sed -i "s|include_bytes!(\"../tools/launcher-art.jpg\")|include_bytes!(\"$REPO/tools/launcher-art.jpg\")|" \
            "$OUT/launcher/launcher_ui.rs"
        "$RUSTC" --test --crate-name launchertest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern image="$OUT/libimage_stub.rlib" \
            "$OUT/launcher/launcher_ui.rs" -o "$OUT/launchertest"
        shift || true
        (cd "$REPO" && exec "$OUT/launchertest" "$@") ;;
    diagnostics) toolchain; sysroot; deps
        # `src/diagnostics.rs` on its own, against `tools/fixtures/egui_stub.rs`.
        # Its 18 tests had never run anywhere: the module has no GPU dependency,
        # but it calls a dozen `egui` builder methods from the settings page, so
        # the harness stubbed the whole module out and the tests inside it went
        # with it. Two of them are load-bearing — one requires `Channel::ALL` to be
        # in discriminant order because the discriminant is the mask bit, and one
        # checks the report's channel count. Both failed immediately on a new
        # channel, which is exactly what they are for.
        "$RUSTC" --crate-type lib --crate-name egui --edition 2021 --sysroot "$SYSROOT" \
            "$REPO/tools/fixtures/egui_stub.rs" -o "$OUT/libegui_stub.rlib"
        "$RUSTC" --test --crate-name diagtest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 --extern egui="$OUT/libegui_stub.rlib" \
            "$REPO/src/diagnostics.rs" -o "$OUT/diagtest"
        shift || true
        (cd "$REPO" && exec "$OUT/diagtest" "$@") ;;
    material) toolchain; sysroot; deps; real_deps
        # The terrain material set: the missing-texture placeholder the client
        # substitutes must be a DDS the sampler and the DXT decoder both accept.
        mkdir -p "$OUT/mat"
        cat > "$OUT/mat/lib.rs" <<EOF
#[path = "$OUT/pck_stub.rs"]
pub mod pck;
#[path = "$REPO/src/dxt.rs"]
pub mod dxt;
#[path = "$REPO/src/terrain_sampling.rs"]
pub mod terrain_sampling;
#[path = "$REPO/src/material.rs"]
pub mod material;

pub fn u32at(b: &[u8], p: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        b.get(p..p + 4).ok_or("truncated")?.try_into().map_err(|_| "truncated")?,
    ))
}
pub fn f32at(b: &[u8], p: usize) -> Result<f32, String> {
    Ok(f32::from_bits(u32at(b, p)?))
}
EOF
        "$RUSTC" --test --crate-name mattest --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=1 -L "$OUT" --extern glam="$OUT/libglam.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern flate2="$OUT/libflate2.rlib" \
            "$OUT/mat/lib.rs" -o "$OUT/mattest"
        shift || true
        (cd "$REPO" && exec "$OUT/mattest" "$@") ;;    fmt)   toolchain
        # Every `.rs` under `src`, tracked or not, which is what `cargo fmt --all`
        # in CI checks. This used to be a hand-kept list of twenty modules, and it
        # drifted: three files were unformatted in CI while this mode said clean,
        # because they had never been on the list. A list of files to format is
        # the wrong shape of check -- the thing to format is the tree. `find` and
        # not `git ls-files` for the same reason: a file added this session is
        # exactly the one nobody has formatted yet.
        ( cd "$REPO" && find src -name '*.rs' -print0 \
            | xargs -0 rustfmt --check --edition 2021 --config skip_children=true ) ;;
    scene) toolchain; sysroot; deps
        # Sweep real `.ecwld` files with the real reader. Map files are the only
        # scenery input, and the body layouts they carry differ by client
        # version, so a directory of them is the honest test corpus.
        mkdir -p "$OUT/scene"
        cat > "$OUT/scene/sweep.rs" <<EOF
#[path = "$REPO/src/scene.rs"]
pub mod scene;
use std::path::Path;
fn main() {
    let dir = std::env::args().nth(1).expect("ecwld directory");
    let mut files: Vec<_> = std::fs::read_dir(Path::new(&dir))
        .expect("read directory").flatten().map(|e| e.path()).collect();
    files.sort();
    let (mut ok, mut failed) = (0u32, 0u32);
    for p in files {
        if p.extension().and_then(|e| e.to_str()) != Some("ecwld") { continue; }
        let data = std::fs::read(&p).expect("read ecwld");
        let version = data.get(4..8)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .unwrap_or(0);
        match scene::Scene::parse(&data) {
            Ok(s) => {
                ok += 1;
                let mut n = [0usize; 10];
                for b in &s.blocks {
                    n[0]+=b.trees.len(); n[1]+=b.water.len(); n[2]+=b.grass.len();
                    n[3]+=b.ornaments.len(); n[4]+=b.boxes.len(); n[5]+=b.effects.len();
                    n[6]+=b.models.len(); n[7]+=b.critters.len(); n[8]+=b.beziers.len();
                    n[9]+=b.sounds.len();
                }
                println!("ok   {:24} v{:<3} blocks={:<6} {}x{} bs={:.0} types={}/{} trees={} water={} grass={} orn={} boxes={} fx={} models={} critters={} bez={} snd={}",
                    p.file_name().unwrap().to_string_lossy(), version, s.blocks.len(),
                    s.rows, s.cols, s.block_size, s.tree_types.len(), s.grass_types.len(),
                    n[0],n[1],n[2],n[3],n[4],n[5],n[6],n[7],n[8],n[9]);
            }
            Err(error) => {
                failed += 1;
                println!("FAIL {:24} v{:<3} {error}",
                    p.file_name().unwrap().to_string_lossy(), version);
            }
        }
    }
    println!("ecwld: {ok} ok, {failed} failed");
    if failed > 0 { std::process::exit(1); }
}
EOF
        "$RUSTC" --crate-name scenesweep --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=2 -L "$OUT" --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            "$OUT/scene/sweep.rs" -o "$OUT/scenesweep"
        shift || true
        exec "$OUT/scenesweep" "${1:-$REPO/google_drive/scenecorpus}" ;;
    scene-census) toolchain; sysroot; deps
        "$RUSTC" --edition 2021 --crate-name scenecensus --sysroot "$SYSROOT" \
            -C opt-level=2 -L "$OUT" --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            -o "$OUT/scene-tree-effect-census" "$REPO/src/bin/scene-tree-effect-census.rs"
        shift || true
        [ $# -gt 0 ] || set -- "$REPO/google_drive/world.ecwld"
        (cd "$REPO" && exec "$OUT/scene-tree-effect-census" "$@") ;;
    pck) toolchain; sysroot; deps
        # Decode every entry of every pack in the directory. A directory listing
        # alone would pass while a record walk silently desynchronised, so the
        # check is that each entry decompresses to the length its record claims.
        mkdir -p "$OUT/pck"
        cat > "$OUT/pck/sweep.rs" <<EOF
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
use std::path::Path;
fn main() {
    let dir = std::env::args().nth(1).expect("pck directory");
    let mut files: Vec<_> = std::fs::read_dir(Path::new(&dir))
        .expect("read directory").flatten().map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("pck"))
        .collect();
    files.sort();
    let (mut good, mut bad) = (0u32, 0u32);
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let mut file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) => { println!("FAIL {name}: {e}"); bad += 1; continue; }
        };
        // Two containers share the v2 prefix and the flag byte, and the client
        // tells them apart by their guard pair: the older \`0xa508bdc4\` /
        // \`0x853567c8\` Angelica packs and the newer \`0xfdfdfeee\` / \`0xf00dbeef\`
        // ones. Try both, the way \`client_detect::scan_archive\` does, so a pack
        // the Angelica reader handles is not reported as a failure here.
        let (source, entries) = match pck::directory(&mut file) {
            Ok(entries) => ("pck", Ok(entries)),
            Err(error) => ("angelica", angelica_pck::directory(&mut file).map_err(|inner| {
                format!("{error}; {inner}")
            })),
        };
        match entries {
            Ok(entries) => {
                let mut wrong = 0usize;
                let mut first = String::new();
                for e in &entries {
                    // Both containers carry absolute entry offsets in the same
                    // Entry shape, so one reader serves them.
                    let read = pck::read_entry(&mut file, e);
                    match read {
                        Ok(b) if b.len() == e.size as usize => {}
                        Ok(b) => {
                            wrong += 1;
                            if first.is_empty() {
                                first = format!("{} decoded to {} not {}", e.name, b.len(), e.size);
                            }
                        }
                        Err(err) => {
                            wrong += 1;
                            if first.is_empty() { first = format!("{}: {err}", e.name); }
                        }
                    }
                }
                if wrong == 0 {
                    good += 1;
                    println!("ok   {name:<22} {} entries ({source})", entries.len());
                } else {
                    bad += 1;
                    println!("FAIL {name:<22} {} entries, {wrong} unreadable ({first})", entries.len());
                }
            }
            Err(error) => { bad += 1; println!("FAIL {name:<22} {error}"); }
        }
    }
    println!("pck: {good} ok, {bad} failed");
    if bad > 0 { std::process::exit(1); }
}
EOF
        "$RUSTC" --crate-name pcksweep --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=2 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            "$OUT/pck/sweep.rs" -o "$OUT/pcksweep"
        shift || true
        exec "$OUT/pcksweep" "${1:-$REPO/google_drive/packs}" ;;
    content) toolchain; sysroot; deps
        # Read the files *inside* the packages, not just their directories. A
        # pack whose directory parses but whose payloads do not is not readable,
        # and `pck` above cannot tell the difference. Each extension is checked
        # with the reader that owns it, or with its magic where no reader exists
        # (`.mox`, `.spt`) so an unread format is counted rather than claimed.
        mkdir -p "$OUT/content"
        cat > "$OUT/content/sweep.rs" <<EOF
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
#[path = "$REPO/src/gfx_file.rs"]
pub mod gfx_file;
#[path = "$REPO/src/pck.rs"]
pub mod pck;

use std::collections::BTreeMap;
use std::fs::File;

struct Tally { ok: u64, failed: u64, first: Vec<String> }
impl Tally {
    fn new() -> Self { Tally { ok: 0, failed: 0, first: Vec::new() } }
    fn record(&mut self, name: &str, r: Result<(), String>) {
        match r {
            Ok(()) => self.ok += 1,
            Err(e) => {
                self.failed += 1;
                if self.first.len() < 2 { self.first.push(format!("{name}: {e}")); }
            }
        }
    }
}

fn main() {
    let dir = std::env::args().nth(1).expect("pack directory");
    let mut paths: Vec<_> = std::fs::read_dir(&dir).expect("read dir").flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("pck"))
        .collect();
    paths.sort();
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for path in &paths {
        let mut f = File::open(path).expect("open pack");
        let entries = match pck::directory(&mut f) {
            Ok(e) => e,
            Err(_) => match angelica_pck::directory(&mut f) { Ok(e) => e, Err(_) => continue },
        };
        for e in &entries {
            let ext = e.name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            if !matches!(ext.as_str(),
                "gfx" | "gfx_err" | "sdr" | "ski" | "bon" | "mox" | "spt"
                | "dds" | "tga" | "bmp" | "jpg" | "ttf") {
                continue;
            }
            let payload = match pck::read_entry(&mut f, e) {
                Ok(p) => p,
                Err(err) => {
                    tallies.entry(ext).or_insert_with(Tally::new)
                        .record(&e.name, Err(format!("decode: {err}")));
                    continue;
                }
            };
            let t = tallies.entry(ext.clone()).or_insert_with(Tally::new);
            match ext.as_str() {
                "gfx" | "gfx_err" => {
                    // GFX containers are GBK, never UTF-8.
                    let (text, damaged) = gfx_file::decode(&payload);
                    let r = gfx_file::parse(&text).map(|_| ()).map_err(|err| {
                        if damaged { format!("{err} (and the text had GBK damage)") } else { err }
                    });
                    t.record(&e.name, r);
                }
                "sdr" => {
                    let (text, _) = gfx_file::decode(&payload);
                    let ok = text.trim_start().starts_with("//") || text.contains("void main")
                        || text.contains("technique") || text.contains("sampler");
                    t.record(&e.name, if ok { Ok(()) } else {
                        Err(format!("not shader text: {:?}", text.chars().take(40).collect::<String>()))
                    });
                }
                "ski" | "bon" => {
                    t.record(&e.name, if payload.len() >= 8 { Ok(()) } else { Err("too short".into()) });
                }
                "mox" => {
                    // Recognised, but this project has no reader for it.
                    t.record(&e.name, if payload.starts_with(b"MOXBFRAME:") { Ok(()) } else {
                        Err(format!("not MOXBFRAME: {:?}", String::from_utf8_lossy(&payload[..payload.len().min(20)])))
                    });
                }
                "spt" => {
                    // SpeedTree source; the magic sits at offset 8 behind a
                    // small header every staged file shares.
                    let at = payload.windows(10).position(|w| w == b"__IdvSpt_0");
                    t.record(&e.name, if at.is_some() { Ok(()) } else {
                        Err(format!("no __IdvSpt_ magic in {} bytes", payload.len()))
                    });
                }
                // Images are the largest group here (226 MB of DDS alone) and
                // the offline toolchain has only a stub \`image\`, so the header
                // is validated rather than the pixels. A truncated file still
                // fails, which is the failure that actually happens.
                "dds" => {
                    let r = (|| -> Result<(), String> {
                        if payload.len() < 128 { return Err(format!("{} bytes, header is 128", payload.len())); }
                        if &payload[..4] != b"DDS " { return Err("no DDS magic".into()); }
                        let hdr = u32::from_le_bytes(payload[4..8].try_into().unwrap());
                        if hdr != 124 { return Err(format!("DDS_HEADER size {hdr}, expected 124")); }
                        let h = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                        let w = u32::from_le_bytes(payload[16..20].try_into().unwrap());
                        if w == 0 || h == 0 || w > 8192 || h > 8192 {
                            return Err(format!("implausible {w}x{h}"));
                        }
                        Ok(())
                    })();
                    t.record(&e.name, r);
                }
                "tga" => {
                    // No magic: the type field at offset 2 is the only signal.
                    let r = (|| -> Result<(), String> {
                        if payload.len() < 19 { return Err(format!("{} bytes", payload.len())); }
                        let kind = payload[2];
                        if !matches!(kind, 0 | 1 | 2 | 3 | 9 | 10 | 11) {
                            return Err(format!("TGA image type {kind}"));
                        }
                        Ok(())
                    })();
                    t.record(&e.name, r);
                }
                "bmp" => {
                    t.record(&e.name, if payload.len() >= 26 && &payload[..2] == b"BM" { Ok(()) }
                        else { Err(format!("{} bytes, not BM", payload.len())) });
                }
                "jpg" => {
                    t.record(&e.name,
                        if payload.len() >= 4 && payload[..2] == [0xff, 0xd8] { Ok(()) }
                        else { Err(format!("{} bytes, not FFD8", payload.len())) });
                }
                "ttf" => {
                    // TrueType outlines start 00 01 00 00, CFF-based OTTO, and
                    // a collection ttcf. Reading the glyphs needs a font
                    // library this project does not carry.
                    let r = (|| -> Result<(), String> {
                        if payload.len() < 12 { return Err(format!("{} bytes", payload.len())); }
                        match &payload[..4] {
                            b"\x00\x01\x00\x00" | b"OTTO" | b"true" | b"ttcf" => Ok(()),
                            other => Err(format!("not a font sfnt: {other:02x?}")),
                        }
                    })();
                    t.record(&e.name, r);
                }
                _ => {}
            }
        }
    }
    let (mut ok, mut failed) = (0u64, 0u64);
    println!("{:<10} {:>7} {:>7}", "ext", "ok", "failed");
    for (ext, t) in &tallies {
        ok += t.ok; failed += t.failed;
        println!("{:<10} {:>7} {:>7}", ext, t.ok, t.failed);
        for line in &t.first { println!("        - {line}"); }
    }
    println!("\ncontent: {ok} read, {failed} failed");
    // Both retail gfx.pck builds ship one authored stub -- four bytes, "MOXT"
    // -- so a reader cannot parse it and that is the archive's content, not a
    // failure. It is reported above and excluded from the exit status; any
    // other failure fails the run.
    // Likewise \`interfaces/iconlist_guild.dds\` in the 1.5.2 interfaces pack:
    // 1158 entries, 0 overlapping spans, and this one member is x86 code with
    // runs of '$' and three embedded, bogus "DDS " strings. 3020 of the 3021
    // staged .dds members carry a valid header, so this is the archive's
    // content, not a misread offset. Named here so it is not mistaken for one.
    let mut unexpected = 0u64;
    for (ext, t) in &tallies {
        for line in &t.first {
            if ext == "gfx" && line.contains("holds no fields, only \"MOXT\"") { continue; }
            if ext == "dds" && line.contains("iconlist_guild.dds") { continue; }
            unexpected += 1;
        }
    }
    if unexpected > 0 { std::process::exit(1); }
}
EOF
        "$RUSTC" --crate-name contentsweep --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=2 -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern glam="$OUT/libglam.rlib" \
            "$OUT/content/sweep.rs" -o "$OUT/contentsweep"
        shift || true
        exec "$OUT/contentsweep" "${1:-$REPO/google_drive/packs}" ;;
    matrix) toolchain; sysroot; deps; real_deps
        # One row per staged client. Everything here is produced by the real
        # readers; nothing is asserted about a version that is not present.
        mkdir -p "$OUT/matrix"
        # `water.rs` reports through `crate::diag!`, so the stub the player gate
        # uses has to exist here too; without it this gate stops compiling the
        # moment `water.rs` gains a diagnostic, which is not a fact about any
        # client.
        # The expansion has to be an expression, not an empty statement:
        # `water.rs` calls `diag!` in an `Err(..) =>` arm, where `{}` is a type
        # error but `() ` is the unit value the arm needs.
        cat > "$OUT/matrix/macros.rs" <<'EOF'
#[macro_export]
macro_rules! diag { ($($t:tt)*) => { () }; }
#[macro_export]
macro_rules! diag_keyed { ($($t:tt)*) => { () }; }
EOF
        cat > "$OUT/matrix/run.rs" <<EOF
#[path = "$OUT/matrix/macros.rs"]
mod macros;
#[path = "$REPO/src/client_detect.rs"]
pub mod client_detect;
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
#[path = "$REPO/src/scene.rs"]
pub mod scene;
#[path = "$OUT/water/image.rs"]
pub mod image;
#[path = "$REPO/src/water.rs"]
pub mod water;
use std::path::Path;
fn main() {
    let root = std::env::args().nth(1).expect("clients dir");
    let mut dirs: Vec<_> = std::fs::read_dir(&root).expect("read clients dir")
        .flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for dir in dirs {
        println!("\n################ {} ################", dir.display());
        let pick = if dir.join("element").is_dir() { dir.join("element") } else { dir.clone() };
        let scan = client_detect::scan(&pick);
        println!("element     : {}", scan.element.display());
        println!("readable_map: {:?}", scan.readable_map);
        println!("loadable    : {}", scan.loadable());
        for e in &scan.errors { println!("ERROR       : {e}"); }
        for n in &scan.notes { println!("NOTE        : {n}"); }
        if let Some(exe) = &scan.executable {
            println!("exe         : {} | pe32={} known={:?} filever={:?}",
                exe.label(), exe.pe32, exe.known, exe.file_version);
        }
        println!("game_version: {}", scan.game_version());
        println!("data_version: {}", scan.data_version_summary());
        for a in &scan.archives {
            println!("archive     : {:22} kind={:?} v={:?} entries={:?} problem={:?}",
                a.name, a.kind, a.version, a.entries, a.problem);
        }
        for d in &scan.data_files {
            println!("datafile    : {:22} version={:?} problem={:?}", d.name, d.version, d.problem);
        }
        for line in scenery(&pick) { println!("{line}"); }
        for line in water_areas(&pick) { println!("{line}"); }
    }
}
fn scenery(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root.join("maps")) else { return out };
    let mut files: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    files.sort();
    for map in files.iter().filter(|p| p.is_dir()) {
        let Ok(rd) = std::fs::read_dir(map) else { continue };
        for f in rd.flatten() {
            let p = f.path();
            if p.extension().and_then(|e| e.to_str()) != Some("ecwld") { continue; }
            let data = match std::fs::read(&p) { Ok(d) => d, Err(_) => continue };
            match scene::Scene::parse(&data) {
                Ok(s) => {
                    let mut n = [0usize; 10];
                    for b in &s.blocks {
                        n[0]+=b.trees.len(); n[1]+=b.water.len(); n[2]+=b.grass.len();
                        n[3]+=b.ornaments.len(); n[4]+=b.boxes.len(); n[5]+=b.effects.len();
                        n[6]+=b.models.len(); n[7]+=b.critters.len(); n[8]+=b.beziers.len();
                        n[9]+=b.sounds.len();
                    }
                    out.push(format!("scene       : {:20} ok  blocks={} {}x{} types={}/{} trees={} water={} grass={} orn={} boxes={} fx={} models={} critters={} bez={} snd={}",
                        p.file_name().unwrap().to_string_lossy(), s.blocks.len(), s.rows, s.cols,
                        s.tree_types.len(), s.grass_types.len(),
                        n[0],n[1],n[2],n[3],n[4],n[5],n[6],n[7],n[8],n[9]));
                }
                Err(e) => out.push(format!("scene       : {:20} FAILED {e}",
                    p.file_name().unwrap().to_string_lossy())),
            }
        }
    }
    out
}
fn water_areas(root: &Path) -> Vec<String> {
    // Water lives in \`maps/<id>/<id>.ecbsd\` (a manifest of \`bsdata/*.dat\`
    // paths and per-ref record indices) and the areas themselves are inside
    // those \`.dat\` files. \`water::load\` is the reader that already knows that
    // shape, so drive it rather than re-deriving the framing here: an earlier
    // version of this report treated the last dword of the \`.ecbsd\` as a record
    // count and printed \`records=0\` for every map.
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root.join("maps")) else { return out };
    let mut dirs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for map in dirs {
        let name = map.file_name().unwrap().to_string_lossy().to_string();
        let wld = map.join(format!("{name}.ecwld"));
        let Ok(data) = std::fs::read(&wld) else { continue };
        let Ok(scene) = scene::Scene::parse(&data) else { continue };
        let refs: usize = scene.blocks.iter().map(|b| b.water.len()).sum();
        let unique = {
            let mut set = std::collections::BTreeSet::new();
            for b in &scene.blocks { for w in &b.water { set.insert((w.export_id, w.offset)); } }
            set.len()
        };
        match water::load(&scene, &map) {
            Ok(areas) => out.push(format!(
                "water       : {:20} refs={} unique={} areas={}",
                format!("{name}.ecbsd"), refs, unique, areas.len())),
            Err(error) => out.push(format!(
                "water       : {:20} refs={} unique={} FAILED {error}",
                format!("{name}.ecbsd"), refs, unique)),
        }
    }
    out
}
EOF
        "$RUSTC" --crate-name matrix --edition 2021 --sysroot "$SYSROOT" \
            -C opt-level=2 -L "$OUT" \
            --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern sha2="$OUT/libsha2.rlib" \
            --extern goblin="$OUT/libgoblin.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            "$OUT/matrix/run.rs" -o "$OUT/matrixrun"
        shift || true
        exec "$OUT/matrixrun" "${1:-$REPO/google_drive/clients}" ;;
    instance) toolchain; sysroot; deps; real_deps
        # Run every instance folder under a client the way the viewer does, and
        # print one line per map: the ECWLD, its TRN2 extent, and the precinct
        # zones with their English names. This is the "does an instance map load
        # end to end" gate: the map file, the terrain header beside it, the
        # precinct file, the name table, and the zone centres the teleport list
        # needs.
        mkdir -p "$OUT/inst"
        cat > "$OUT/inst/run.rs" <<EOF
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/scene.rs"]
pub mod scene;
#[path = "$REPO/src/music.rs"]
pub mod music;
#[path = "$REPO/src/terrain_block.rs"]
pub mod terrain_block;
#[path = "$REPO/src/angelica_pck.rs"]
pub mod angelica_pck;
#[path = "$REPO/src/load_status.rs"]
pub mod load_status;
#[path = "$REPO/src/world_catalog.rs"]
pub mod world_catalog;
#[path = "$REPO/src/world_place_names.rs"]
pub mod world_place_names;
use std::path::{Path, PathBuf};
fn main() {
    let root = std::path::PathBuf::from(std::env::args().nth(1).expect("client root (maps/)"));
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root).expect("read maps dir")
        .flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let (mut maps, mut bad) = (0, 0);
    println!("{:<6} {:<7} {:>7} {:>9} {:>7} {:>7} {:>6} {:>8}  {}", "map", "ecwld", "blocks", "extent", "zones", "centres", "tracks", "outside", "english names");
    for dir in dirs {
        let id = dir.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        let row = |what: &str, message: String| {
            println!("{id:<6} {what:<7} {message}");
        };
        let ecwld = dir.join(format!("{id}.ecwld"));
        let trn2 = dir.join(format!("{id}.trn2"));
        if !ecwld.is_file() { continue; }
        let scene = match scene::Scene::load(&ecwld) {
            Ok(s) => s,
            Err(e) => { row("FAIL", format!("ECWLD: {e}")); bad += 1; continue; }
        };
        maps += 1;
        let blocks = scene.blocks.len();
        let extent = match std::fs::read(&trn2).ok().and_then(|b| terrain_block::trn2_header(&b).ok()) {
            Some(h) => format!("{:.0}x{:.0}", h.width, h.length),
            None => "no trn2".to_string(),
        };
        // Zone centres against the map's own extent, in the centred frame. This
        // is the check that would have caught the corner-anchored
        // \`contains_world_point\`: a precinct file and its world describing
        // different frames shows up here as centres outside the box.
        let header = std::fs::read(&trn2).ok().and_then(|b| terrain_block::trn2_header(&b).ok());
        let (zones, centres, tracks, outside, names) = match music::Zones::open(&dir.join("precinct.clt")) {
            Ok(z) => {
                let centres = z.zones.iter().filter(|z| z.center.is_some()).count();
                // Anchored zones only: a polygon centroid is a derived value, and
                // a derived point outside the box would be this reader's fault
                // rather than the map's.
                // No trn2 means the extent test cannot be run at all, which is
                // not the same as "0 outside". A world map ships no trn2 and
                // used to print "outside 0" beside "extent no trn2" -- a pass
                // for a check that never happened.
                let outside = match &header {
                    Some(h) => z.zones.iter()
                        .filter(|z| z.center.is_some())
                        .filter_map(|z| z.fallback_position())
                        .filter(|p| !terrain_block::contains_world_point(h, p[0], p[2]))
                        .count(),
                    None => 0,
                };
                let tracks: usize = z.zones.iter().map(|z| z.tracks.len()).sum();
                // Two distinct English names are enough to show the table
                // answered; printing all of them would bury the row.
                let mut english = Vec::new();
                for zone in &z.zones {
                    let name = world_place_names::english(zone.name.trim());
                    if !english.iter().any(|n: &String| n == name) {
                        english.push(name.to_string());
                    }
                }
                english.truncate(2);
                (z.zones.len(), centres, tracks, outside, english.join(" / "))
            }
            Err(e) => (0, 0, 0, 0, format!("precinct FAILED: {e}")),
        };
        // The outside column prints "--" when there is no extent to measure
        // against, so it never claims a check that did not run.
        let outside = if header.is_some() { outside.to_string() } else { "--".to_string() };
        println!("{id:<6} {:<7} {blocks:>7} {extent:>9} {zones:>7} {centres:>7} {tracks:>6} {outside:>8}  {names}",
            if blocks == 0 { "empty" } else { "v" });
    }
    eprintln!("{maps} instance map(s) read, {bad} failed");
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
EOF
        "$RUSTC" --edition 2021 --crate-name instancecheck --sysroot "$SYSROOT" \
            -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            -o "$OUT/instance-check" "$OUT/inst/run.rs"
        shift || true
        (cd "$REPO" && exec "$OUT/instance-check" "${1:-$REPO/google_drive/clients/element/maps}") ;;
    matrix-maps) toolchain; sysroot; deps; real_deps
        # One line per map per client, which is what
        # `docs/cross-version-matrix.md` records. Same reader as the viewer; a
        # map that fails prints the error and the exit status is non-zero.
        mkdir -p "$OUT/mm"
        cat > "$OUT/mm/run.rs" <<EOF
#[path = "$REPO/src/pck.rs"]
pub mod pck;
#[path = "$REPO/src/scene.rs"]
pub mod scene;
#[path = "$REPO/src/music.rs"]
pub mod music;
#[path = "$REPO/src/terrain_block.rs"]
pub mod terrain_block;
use std::path::PathBuf;
fn main() {
    let root = std::path::PathBuf::from(std::env::args().nth(1).expect("clients dir"));
    let mut clients: Vec<PathBuf> = std::fs::read_dir(&root).expect("read clients dir")
        .flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    clients.sort();
    println!("| client | map | blocks | grid | tree types | trees | water refs | grass | ornaments | effects | models | sounds | precinct |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut failed = 0;
    for client in &clients {
        let name = client.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        let element = if client.join("element").is_dir() { client.join("element") } else { client.clone() };
        let maps = element.join("maps");
        let mut dirs: Vec<PathBuf> = match std::fs::read_dir(&maps) {
            Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect(),
            Err(_) => continue,
        };
        dirs.sort();
        for dir in dirs {
            let id = dir.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
            let path = dir.join(format!("{id}.ecwld"));
            if !path.is_file() { continue; }
            match scene::Scene::load(&path) {
                Ok(s) => {
                    let blocks = s.blocks.len();
                    let grid = s.blocks.first().map(|_| format!("{}x{}", s.rows, s.cols)).unwrap_or_default();
                    let sum = |f: &dyn Fn(&scene::Block) -> usize| s.blocks.iter().map(f).sum::<usize>();
                    // A precinct file beside a map must describe that map. A
                    // whole-world precinct copied into an instance folder
                    // parses perfectly and reports the world's zone count --
                    // that is exactly how \`a37\` came to be listed with 383
                    // zones instead of 29. Check every anchored centre against
                    // the map's own centred extent and report the outliers.
                    let header = std::fs::read(dir.join(format!("{id}.trn2"))).ok()
                        .and_then(|b| terrain_block::trn2_header(&b).ok());
                    let precinct = match music::Zones::open(&dir.join("precinct.clt")) {
                        Ok(z) => {
                            let outside = match &header {
                                Some(h) => z.zones.iter()
                                    .filter(|z| z.center.is_some())
                                    .filter_map(|z| z.fallback_position())
                                    .filter(|p| !terrain_block::contains_world_point(h, p[0], p[2]))
                                    .count(),
                                None => 0,
                            };
                            if outside > 0 {
                                format!("{} zones, {outside} OUTSIDE the map", z.zones.len())
                            } else {
                                format!("{} zones", z.zones.len())
                            }
                        }
                        Err(e) => format!("FAILED: {e}"),
                    };
                    println!("| {name} | {id} | {blocks} | {grid} | {} | {} | {} | {} | {} | {} | {} | {} | {precinct} |",
                        s.tree_types.len(),
                        sum(&|b| b.trees.len()),
                        sum(&|b| b.water.len()),
                        sum(&|b| b.grass.len()),
                        sum(&|b| b.ornaments.len()),
                        sum(&|b| b.effects.len()),
                        sum(&|b| b.models.len()),
                        sum(&|b| b.sounds.len()));
                }
                Err(e) => { println!("| {name} | {id} | FAILED: {e} | | | | | | | | | | |"); failed += 1; }
            }
        }
    }
    std::process::exit(if failed == 0 { 0 } else { 1 });
}
EOF
        "$RUSTC" --edition 2021 --crate-name matrixmaps --sysroot "$SYSROOT" \
            -L "$OUT" --extern flate2="$OUT/libflate2.rlib" \
            --extern encoding_rs="$OUT/libencoding_rs.rlib" \
            --extern image="$OUT/libimage_stub.rlib" \
            -o "$OUT/matrix-maps" "$OUT/mm/run.rs"
        shift || true
        (cd "$REPO" && exec "$OUT/matrix-maps" "${1:-$REPO/google_drive/clients}") ;;
    *) echo "usage: $0 {setup|check|test|fmt|client|water|music|music-probe|precinct|settings|bmd-baked|objects|navigation|launcher|gfx|player|bins|diagnostics|material|scene|scene-census|pck|content|matrix|matrix-maps|instance}" >&2; exit 2 ;;esac
