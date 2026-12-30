//! Shared automatic PBR shader helpers.
//!
//! When Graphics -> Auto PBR is disabled (the default), every world pass
//! executes its exact legacy lighting path. When enabled, `lod.z` (world/terrain/
//! tree shaders) and `water_fog.w` (dynamic model shaders) carry `1.0` and each
//! fragment shader augments its authored lighting using `apbr_shade(...)`.

pub const WGSL: &str = include_str!("shaders/auto_pbr.wgsl");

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
    fn auto_pbr_wgsl_parses_and_validates() {
        assert_valid_wgsl("auto_pbr.wgsl", WGSL);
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
