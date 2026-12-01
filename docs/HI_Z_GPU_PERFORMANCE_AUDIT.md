# Hi-Z visibility, static BMD meshlets and LOD audit

**Scope:** PR #68, branch `feat/gdeflate-gpu-culling-nrd` in
`kasperfriend/Perfect-World-Explorer`. This document describes the current
implementation in this branch, not a general proposal. The base branch is not
modified and this PR is not merged.

## Reversed-Z depth and single-dispatch hierarchy

- The renderer's scene depth targets are single-sampled `Depth32Float`, clear
  to **0.0**, and use reversed-Z comparisons (`Greater` / `GreaterEqual`).
- `src/hiz.rs` creates a half-resolution `R32Float` hierarchy for world
  placement culling. The base layer takes the minimum of each source 2x2
  footprint; later levels use floor-halved extents, with the final texel on
  every odd edge absorbing the remaining source row or column.
- A single compute dispatch writes every hierarchy level into a separate
  array layer. Each output texel reduces its complete region directly from the
  current depth texture. This avoids cross-workgroup synchronization and
  guarantees each destination texel has one writer. Clear depth, NaN and
  out-of-range depth become zero, so uncertainty propagates conservatively.
- This is a genuine one-dispatch hierarchy build. It is not yet the optimized
  tiled/shared-memory, atomic-counter form of SPD: directly reducing each
  level from source depth trades implementation simplicity and race freedom
  for redundant depth reads. Profile before describing it as a performance
  win or replacing it with a more complex SPD implementation.
- `src/bin/hiz-gpu-check.rs` covers full- and half-resolution outputs,
  array-layer indexing, Depth32Float input, and odd-edge clear-hole
  propagation. The PR workflow invokes it on software Vulkan.

## World placement visibility and temporal history

The `draw_opaque` path renders terrain first, then culls whole-world
placements against the *previous completed main-view frame's* Hi-Z hierarchy.
It does not sample the depth attachment while that attachment is being written.
After the opaque scenery and world-page pass finishes, the renderer builds a
new hierarchy from the completed main-view depth and publishes it for the next
frame. Camera cuts, world-list replacement, and render-target resize invalidate
the hierarchy before it can be reused.

**Occluder boundary:** the previous-frame hierarchy includes terrain and opaque
world-page placements that wrote depth in that frame. It can therefore reject
a placement hidden by terrain or another opaque BMD placement. Transparent
SDR curtains, water, particles, and dynamic receiving-model effects are not
treated as occluders. Clear-depth holes and uncertain projections fail open.

- Main/Fog use the previous main-view hierarchy. Reflection, refraction, and
  map views use their own persistent culling-history slots but currently take
  the frustum/LOD route; a main-view depth hierarchy is never reused with a
  different view-projection matrix. Minimap/full-map also use frustum-only
  culling.
- Candidate world-space AABBs are transformed with the active view-projection
  matrix. Bounds crossing the near plane, invalid/non-finite projections,
  invalid depth values and uncertain rectangles fail open.
- The projected rectangle is padded in base-layer pixels. The culler selects a
  hierarchy level whose rectangle covers at most a small set of cells and
  rejects only if **every** sampled minimum depth is strictly nearer than the
  candidate's nearest reversed-Z depth plus a conservative bias.
- Persistent visibility history is indexed by stable view identity rather
  than the ordinal order in which optional passes happen to execute. Separate
  slots are assigned to main, underwater refraction, above-water refraction,
  reflection, and map views. History is tri-state: outside/not-yet-seen,
  drawn, or in-frustum-but-occluded. A newly frustum-visible placement is
  drawn for one grace frame; then an occluded placement stays hidden while
  current Hi-Z is retested each frame. It therefore does not flicker between
  grace draws and culls, and disocclusion is detected immediately.
- GPU compute/indirect submission is used for lists with at least 64 commands
  and within adapter buffer/workgroup limits. Smaller lists, buffer/pipeline
  creation failures, and unsupported limits retain the CPU frustum/LOD path.
  Runtime device-loss recovery after a submitted compute pass is not added.

## Meshoptimizer integration for static BMD geometry

`src/world_objects.rs` runs meshoptimizer during static BMD page construction:

- Opaque static meshes use spatial meshlet partitioning with a maximum of
  64 unique vertices and 124 triangles per meshlet.
- Textured alpha-sensitive meshes use spatial meshlet partitioning and keep
  the full source triangle set; no simplification is applied, protecting
  cutout silhouettes and material coverage. Their mask/depth-writing pass is
  order-independent, so spatial clustering does not alter blended ordering.
- Blended SDR curtains (the `2.02` / `2.12` kinds) keep their source index
  range and submission order and bypass meshlet/simplification processing.
- Animated/skinned models use the separate model queue and do not enter the
  static baked-BMD optimizer.
- Opaque meshlets attempt 50% and 25% triangle targets. Simplification uses
  transformed positions plus normals and day/night vertex diffuse attributes.
  The resulting relative error is scaled by the cluster's world-space
  diagonal and stored with each LOD range. A missing/invalid simplified range
  aliases the closest valid LOD instead of producing an empty draw.

Meshlets become individual placement draw records, so existing per-placement
AABB culling and indirect submission operate at meshlet granularity without
requiring mesh shaders (which are not exposed by the pinned `wgpu 0.19` API).

## Projected-error LOD selection

Both GPU and CPU fallback cull paths use the active view-projection matrix and
full render-target extent. The world-space geometric deviation is projected
through a conservative two-axis bound on the perspective projection Jacobian,
including the perspective-divide term and the AABB's nearest clip-space
`w`. The Frobenius norm upper-bounds the largest singular value, so off-axis
projection is not underestimated. A lower-detail range is selected only when
its projected geometric error is **at most 1 pixel**; uncertain bounds or
near-plane crossings stay at LOD0. The renderer passes the actual world depth
target width and height, not the swapchain's nominal or UI resolution.

The page-cache format was bumped to version 13 and now serializes/validates
both LOD index ranges and finite non-negative geometric errors. This prevents
older cache layouts from being interpreted as the expanded page representation.

## Verification and known limits

- The branch includes CPU tests for odd-edge reversed-Z reduction, clear-hole
  conservatism, meshlet triangle coverage, alpha-cutout non-simplification,
  animation/blend policy, LOD cache round-trip, and the exact 1-pixel threshold.
- The headless `hiz-gpu-check` validates the actual production WGSL on
  software Vulkan, including half-resolution odd edges.
- The PR's `PR checks and Windows build` workflow is the authoritative compile,
  unit-test, GPU-regression and Windows-build check. At the time this
  document was updated, that workflow had started but had not completed.
- No performance claim is made. In particular, the direct-source single
  dispatch may have higher depth bandwidth than a tiled SPD implementation,
  and terrain-only occlusion limits which placements can be rejected.
- This change deliberately preserves existing CPU fallbacks, blended curtain
  order, alpha-sensitive topology, animated model handling, and native-derived
  scenery distance/reflect/refract gates.
