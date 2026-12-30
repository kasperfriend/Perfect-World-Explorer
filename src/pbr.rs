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
    fn auto_material_policy_is_conservative() {
        assert!(WGSL.contains("grey stone and silver paint stay dielectric"));
        assert!(WGSL.contains("base = 0.975"));
        assert!(WGSL.contains("pbr_distribution_ggx"));
        assert!(WGSL.contains("pbr_fresnel_schlick"));
        assert!(WGSL.contains("pbr_diffuse_energy"));
    }
}
