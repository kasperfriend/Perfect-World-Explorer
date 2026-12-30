//! Shared PBR shader source and parser check.
#[allow(dead_code)]
pub const WGSL: &str = include_str!("pbr.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pbr_wgsl_parses() {
        naga::front::wgsl::parse_str(WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(WGSL)));
    }

    #[test]
    fn ordinary_model_receiver_uses_the_persisted_pbr_tuning_block() {
        let shader = crate::model_receiver_gpu::WGSL;
        assert!(shader.contains("pbr:vec4<f32>"));
        assert!(shader.contains("pbr_roughness_from_power(p.lighting.x)*p.pbr.y"));
        assert!(shader.contains("pbr_auto_metalness(rgb)*clamp(p.pbr.z"));
        assert!(shader.contains("material_specular=pbr_specular"));
        assert!(shader.contains("pbr_diffuse_energy"));
        let terrain = include_str!("terrain_gpu.rs");
        let trees = include_str!("far_trees_gpu.rs");
        let grass = include_str!("grass_instances.rs");
        for source in [terrain, trees, grass] {
            assert!(source.contains("camera.pbr.y"), "PBR specular intensity must reach every world material path");
            assert!(source.contains("camera.pbr.z"), "PBR roughness scale must reach every world material path");
            assert!(source.contains("camera.pbr.w"), "PBR metalness strength must reach every world material path");
        }
    }

    #[test]
    fn auto_material_policy_is_conservative() {
        assert!(WGSL.contains("grey stone and silver paint stay dielectric"));
        assert!(WGSL.contains("base = 0.975"));
        assert!(WGSL.contains("pbr_distribution_ggx"));
        assert!(WGSL.contains("pbr_fresnel_schlick"));
        assert!(WGSL.contains("pbr_diffuse_energy"));
    }
}
