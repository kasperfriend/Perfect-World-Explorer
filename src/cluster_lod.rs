//! CPU reference for the GPU cluster selection pass.
//! Keep this formula in sync with shaders/cluster_select.wgsl.

use std::f32::consts::PI;

pub const DEFAULT_ERROR_THRESHOLD_PIXELS: f32 = 0.5;
const MIN_DISTANCE: f32 = 1.0e-3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionNode {
    pub center: [f32; 3],
    pub radius: f32,
    pub error: f32,
    pub first_child: u32,
    pub child_count: u32,
    pub leaf: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionResult {
    pub emitted: Vec<u32>,
    pub overflow: u32,
}

/// Perspective projection of a node's geometric error, in screen pixels.
pub fn projected_error(
    node: &SelectionNode,
    camera_position: [f32; 3],
    screen_height: f32,
    vertical_fov_radians: f32,
) -> f32 {
    let delta = [
        node.center[0] - camera_position[0],
        node.center[1] - camera_position[1],
        node.center[2] - camera_position[2],
    ];
    let distance = (delta.iter().map(|v| v * v).sum::<f32>().sqrt() - node.radius)
        .max(MIN_DISTANCE);
    let fov = vertical_fov_radians.clamp(1.0e-4, PI - 1.0e-4);
    node.error.max(0.0) * screen_height.max(1.0)
        / (2.0 * distance * (fov * 0.5).tan())
}

/// CPU mirror of the explicit-stack shader traversal. Capacity overflows count
/// candidate clusters not written to the output list.
pub fn select_clusters(
    nodes: &[SelectionNode],
    roots: &[u32],
    camera_position: [f32; 3],
    screen_height: f32,
    vertical_fov_radians: f32,
    threshold_pixels: f32,
    capacity: usize,
) -> SelectionResult {
    let threshold = threshold_pixels.max(0.0);
    let mut result = SelectionResult {
        emitted: Vec::with_capacity(capacity.min(nodes.len())),
        overflow: 0,
    };
    let mut stack = Vec::new();
    for &root in roots {
        stack.push(root);
        while let Some(id) = stack.pop() {
            let Some(node) = nodes.get(id as usize) else {
                continue;
            };
            if node.leaf
                || projected_error(node, camera_position, screen_height, vertical_fov_radians)
                    < threshold
            {
                if result.emitted.len() < capacity {
                    result.emitted.push(id);
                } else {
                    result.overflow = result.overflow.saturating_add(1);
                }
                continue;
            }
            let start = node.first_child;
            let end = start.saturating_add(node.child_count);
            if end as usize > nodes.len() || node.child_count == 0 {
                continue;
            }
            // Reverse push preserves the natural left-to-right child order.
            for child in (start..end).rev() {
                stack.push(child);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<SelectionNode> {
        vec![
            SelectionNode {
                center: [0.0, 0.0, 0.0],
                radius: 1.0,
                error: 10.0,
                first_child: 1,
                child_count: 2,
                leaf: false,
            },
            SelectionNode {
                center: [-1.0, 0.0, 0.0],
                radius: 1.0,
                error: 0.0,
                first_child: 0,
                child_count: 0,
                leaf: true,
            },
            SelectionNode {
                center: [1.0, 0.0, 0.0],
                radius: 1.0,
                error: 0.0,
                first_child: 0,
                child_count: 0,
                leaf: true,
            },
        ]
    }

    #[test]
    fn near_camera_descends_and_emits_leaf_nodes() {
        let nodes = fixture();
        let result = select_clusters(
            &nodes, &[0], [0.0, 0.0, 100.0], 1080.0, PI * 0.5,
            DEFAULT_ERROR_THRESHOLD_PIXELS, 8,
        );
        assert_eq!(result.emitted, vec![1, 2]);
        assert_eq!(result.overflow, 0);
    }

    #[test]
    fn far_camera_keeps_the_root_node() {
        let nodes = fixture();
        let result = select_clusters(
            &nodes, &[0], [0.0, 0.0, 20_000.0], 1080.0, PI * 0.5,
            DEFAULT_ERROR_THRESHOLD_PIXELS, 8,
        );
        assert_eq!(result.emitted, vec![0]);
    }

    #[test]
    fn output_capacity_counts_dropped_clusters() {
        let nodes = fixture();
        let result = select_clusters(
            &nodes, &[0], [0.0, 0.0, 100.0], 1080.0, PI * 0.5,
            DEFAULT_ERROR_THRESHOLD_PIXELS, 1,
        );
        assert_eq!(result.emitted, vec![1]);
        assert_eq!(result.overflow, 1);
    }

    #[test]
    fn projected_error_uses_near_sphere_distance() {
        let node = SelectionNode {
            center: [0.0, 0.0, 10.0],
            radius: 9.0,
            error: 1.0,
            first_child: 0,
            child_count: 0,
            leaf: true,
        };
        assert!(projected_error(&node, [0.0; 3], 1080.0, PI * 0.5) > 500.0);
    }
}
