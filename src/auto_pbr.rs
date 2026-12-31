//! Shared automatic PBR shader helpers, lossless parameter packing, and
//! compute-bake shader definitions for derived PBR atlas maps.
//!
//! When Graphics -> Auto PBR is disabled (the default), `lod.z` / `water_fog.w`
//! is `0.0` and every world pass executes its exact legacy lighting path.
//! When enabled, `lod.z` (world/terrain/tree shaders) and `water_fog.w` (dynamic
//! model shaders) carry a lossless 4x6-bit exact integer `f32` encoding
//! `(intensity, relief, specular, wetness)` with zero uniform layout changes.

pub const WGSL: &str = include_str!("shaders/auto_pbr.wgsl");

/// Compute shader baking 3x3 Sobel normal XY, roughness, and metallic/AO into RGBA8.
pub const BAKE_WGSL: &str = include_str!("shaders/auto_pbr_bake.wgsl");

/// Stable disk-cache key for a texture's derived PBR material map (for `asset_disk_cache`).
pub fn derived_cache_key(texture_hash: u64) -> String {
    format!("auto_pbr_v4_sculpt_{texture_hash:016x}")
}

/// Curated presets for Auto PBR in Graphics settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AutoPbrPreset {
    Faithful,
    #[default]
    Balanced,
    Cinematic,
}

impl AutoPbrPreset {
    pub const ALL: [Self; 3] = [Self::Faithful, Self::Balanced, Self::Cinematic];

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::Faithful,
            2 => Self::Cinematic,
            _ => Self::Balanced,
        }
    }

    pub fn id(self) -> u8 {
        match self {
            Self::Faithful => 0,
            Self::Balanced => 1,
            Self::Cinematic => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Faithful => "Faithful (subtle)",
            Self::Balanced => "Balanced",
            Self::Cinematic => "Cinematic (rich)",
        }
    }

    /// Returns `(intensity, relief, specular, wetness)`.
    pub fn values(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Faithful => (0.65, 0.80, 0.22, 0.25),
            Self::Balanced => (0.90, 1.15, 0.28, 0.35),
            Self::Cinematic => (1.00, 1.45, 0.38, 0.50),
        }
    }
}

/// Packs `(intensity, relief, specular, wetness)` into a single exact integer
/// IEEE-754 `f32` (4 x 6-bit lanes, range `1.0 ..= 16_777_215.0`).
/// Returns `0.0` when `enabled` is false or `intensity <= 0.0`.
pub fn pack_params(
    enabled: bool,
    intensity: f32,
    relief: f32,
    specular: f32,
    wetness: f32,
) -> f32 {
    if !enabled || intensity <= 0.0 {
        return 0.0;
    }
    let qi = ((intensity.clamp(0.0, 1.5) / 1.5) * 63.0).round() as u32;
    let qr = ((relief.clamp(0.0, 1.5) / 1.5) * 63.0).round() as u32;
    let qs = ((specular.clamp(0.0, 1.5) / 1.5) * 63.0).round() as u32;
    let qw = (wetness.clamp(0.0, 1.0) * 63.0).round() as u32;
    let packed = (qi.max(1) << 18) | (qr << 12) | (qs << 6) | qw;
    packed as f32
}

/// Prepends the shared Auto PBR helper library to a WGSL module source.
pub fn compose(shader: &str) -> String {
    let mut out = String::with_capacity(WGSL.len() + 1 + shader.len());
    out.push_str(WGSL);
    out.push('\n');
    out.push_str(shader);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack_params(packed: f32) -> (f32, f32, f32, f32) {
        let p = (packed.max(0.0) + 0.5) as u32;
        let qi = ((p >> 18) & 63) as f32 / 63.0 * 1.5;
        let qr = ((p >> 12) & 63) as f32 / 63.0 * 1.5;
        let qs = ((p >> 6) & 63) as f32 / 63.0 * 1.5;
        let qw = (p & 63) as f32 / 63.0;
        (qi, qr, qs, qw)
    }

    #[test]
    fn pack_params_is_exact_and_zero_when_disabled() {
        assert_eq!(pack_params(false, 0.8, 0.7, 0.75, 0.65), 0.0);
        assert_eq!(pack_params(true, 0.0, 0.7, 0.75, 0.65), 0.0);
        for preset in AutoPbrPreset::ALL {
            let (i, r, s, w) = preset.values();
            let packed = pack_params(true, i, r, s, w);
            assert!(packed >= 1.0 && packed <= 16_777_215.0);
            assert!(packed.is_finite());
            let (ui, ur, us, uw) = unpack_params(packed);
            assert!((ui - i).abs() < 0.03);
            assert!((ur - r).abs() < 0.03);
            assert!((us - s).abs() < 0.03);
            assert!((uw - w).abs() < 0.02);
        }
    }

    #[test]
    fn derived_cache_key_is_stable_and_versioned() {
        assert_eq!(
            derived_cache_key(0x0123_4567_89ab_cdef),
            "auto_pbr_v4_sculpt_0123456789abcdef"
        );
    }

    fn assert_valid_wgsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed WGSL parse:\n{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed WGSL validation:\n{e:?}"));
    }

    #[test]
    fn auto_pbr_wgsl_and_bake_compute_validate() {
        assert_valid_wgsl("auto_pbr.wgsl", WGSL);
        assert_valid_wgsl("auto_pbr_bake.wgsl", BAKE_WGSL);
    }

    #[test]
    fn composed_world_shaders_parse_and_validate() {
        assert_valid_wgsl("gpu::SHADER", &compose(crate::gpu::SHADER));
        assert_valid_wgsl("terrain_gpu::SHADER", &compose(crate::terrain_gpu::SHADER));
        assert_valid_wgsl(
            "far_trees_gpu::SHADER",
            &compose(crate::far_trees_gpu::SHADER),
        );
        let model_src = format!(
            "{}\n{}\n{}\n{}",
            WGSL,
            crate::model_light::WGSL,
            crate::model_frame_gpu::CLUSTER_LIGHTING_WGSL,
            crate::model_receiver_gpu::WGSL
        );
        assert_valid_wgsl("model_receiver_gpu::WGSL", &model_src);
    }
}
