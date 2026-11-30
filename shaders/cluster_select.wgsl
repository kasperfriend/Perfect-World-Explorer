// Cluster LOD selection. One invocation walks one hierarchy root.
// Bindings are packed in 16-byte lanes to match a simple repr(C) upload.
struct Node {
    bounds: vec4<f32>,       // xyz = sphere center, w = radius
    data: vec4<u32>,         // firstTriangle, triangleCount, firstChild, childCount
    error: f32,
    leaf: u32,
    _padding: vec2<u32>,
};
struct Params {
    camera_and_height: vec4<f32>, // camera.xyz, screen height in pixels
    fov_threshold: vec4<f32>,     // vertical FOV radians, pixel threshold, unused, unused
    counts: vec4<u32>,            // node count, root count, output capacity, unused
};
struct Counters {
    emitted: atomic<u32>,
    overflow: atomic<u32>,
};
@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> roots: array<u32>;
@group(0) @binding(2) var<storage, read_write> selected: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: Counters;
@group(0) @binding(4) var<uniform> params: Params;

const STACK_CAPACITY: u32 = 256u;
const MIN_DISTANCE: f32 = 1.0e-3;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let root_slot = invocation.x;
    if (root_slot >= params.counts.y) {
        return;
    }

    var stack: array<u32, 256>;
    var stack_size = 1u;
    stack[0] = roots[root_slot];

    loop {
        if (stack_size == 0u) {
            break;
        }
        stack_size -= 1u;
        let node_id = stack[stack_size];
        if (node_id >= params.counts.x) {
            continue;
        }
        let node = nodes[node_id];
        let distance = max(
            length(node.bounds.xyz - params.camera_and_height.xyz) - node.bounds.w,
            MIN_DISTANCE
        );
        let fov = clamp(params.fov_threshold.x, 1.0e-4, 3.1414926);
        let projected_error = node.error * params.camera_and_height.w
            / (2.0 * distance * tan(fov * 0.5));

        if (node.leaf != 0u || projected_error < params.fov_threshold.y) {
            let slot = atomicAdd(&counters.emitted, 1u);
            if (slot < params.counts.z) {
                selected[slot] = node_id;
            } else {
                atomicAdd(&counters.overflow, 1u);
            }
        } else {
            let child_start = node.data.z;
            let child_count = node.data.w;
            if (child_count == 0u || child_start + child_count > params.counts.x) {
                continue;
            }
            var child = child_start + child_count;
            loop {
                if (child <= child_start) {
                    break;
                }
                child -= 1u;
                if (stack_size < STACK_CAPACITY) {
                    stack[stack_size] = child;
                    stack_size += 1u;
                } else {
                    atomicAdd(&counters.overflow, 1u);
                }
            }
        }
    }
}
