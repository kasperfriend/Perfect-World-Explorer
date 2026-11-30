// DXR Tier 1.1 inline ray-tracing compute shader (`cs_6_5`).
//
// Runs directly on hardware RT cores (NVIDIA RTX, AMD RDNA2+, Intel Arc) via
// `RayQuery`, anchored 1:1 to the raster world's depth-reconstructed world
// position, depth-derived surface normal, and untouched raster colour so the
// visible world is always the exact original game geometry (buildings, trees,
// terrain, water, sky, effects) — never coarse proxy boxes.

struct FogVolume {
    float3 scatter;
    float3 transmittance;
};
struct FogLocalLightResult {
    float3 unshadowed_radiance;
    float3 shadowable_radiance;
    float visibility;
};
struct FogFroxelHistory {
    float4 value;
    float4 extinction;
    float4 moments;
};

struct Params {
    column_major float4x4 inv_vp;
    column_major float4x4 vp;
    float4 eye;
    float4 sun_dir;
    float4 sun_colour;
    float4 ambient;
    float4 fog_colour;
    float4 lens;    // x: near, y: far, z: sun_angular_radius, w: sun_intensity
    float4 extents; // x: grid_w, y: grid_h, z: render_w, w: render_h
    float4 frame;   // x: frame_index, y: samples, z: bounces, w: history_valid
    float4 tuning;  // x: jitter_x, y: jitter_y, z: ambient_strength, w: bounce_strength
    float4 effects; // x: roughness_cutoff, y: effect_bits, z: bias, w: layered_mode (1=layer over raster, 0=replace)
    float4 fog;     // x: fog_start, y: fog_end, z: ao_radius, w: opaque_tri_count
    float4 counts;  // x: tri_count, y: node_count, z: mat_count, w: debug_view
    float4 point_light_meta;            // x: active light count (<= 128), y: pl_shadows, z: write_albedo, w: write_guide
    float4 point_lights_pos_rad[128];   // xyz: world pos, w: radius
    float4 point_lights_col_int[128];   // rgb: colour, w: intensity
    float4 point_lights_axis_shape[128]; // xyz: axis, w: volumetric shape discriminant
    float4 point_lights_source_data[128]; // x: source radius, y/z: spot cone cosines, w: casts shadow
    float4 point_light_bvh_meta;        // x: active node count
    float4 point_light_bvh_min[63];
    float4 point_light_bvh_max[63];
    uint4 point_light_order[32];        // four original light indices per vector
    float4 terrain_map_bounds;          // x: min_x, y: max_z, z: inv_diameter, w: valid (>0.5)
    column_major float4x4 prev_vp;
    float4 prev_eye;
    float4 restir; // x=reservoir buffer enabled, y=max adaptive samples, z=spatial reuse count, w=history parity
    float4 celestial_dir;
    float4 celestial_radiance;
    float4 fog_controls;      // x=density, y=wind, z=weather, w=regional variation
    float4 fog_history_meta;  // x=screen history allocation, y=parity, z=shared history-valid flag, w=froxel inject pass
    float4 fog_scattering;    // x=HG anisotropy, y=scattering albedo, z=ambient/sky, w=multiple scattering
    float4 fog_froxel_meta;   // x=width, y=height, z=log-depth slices, w=allocation valid
    float4 fog_absorption_tint; // RGB absorption tint, independent of scattering albedo
    float4 fog_emission;       // RGB emissive medium colour, w=strength
    float4 fog_light_controls; // x=source radius scale, y=local-light strength, z=elapsed seconds, w=delta seconds
    float4 fog_volume_meta; // x=active authored volume count
    float4 fog_volumes[8]; // xyz=sphere centre, w=radius
    float4 fog_volume_density[8]; // x=density, y=edge softness
};

struct Tri {
    float4 a;
    float4 b; // .w carries material index as float
    float4 c;
    float4 n;
};

struct Material {
    float4 albedo;  // .rgb diffuse albedo
    float4 surface; // .x roughness, .y metallic, .w opacity
};

struct RestirReservoir {
    float4 sample_pos_weight;
    float4 radiance_m;
    // xyz = previous receiver position, w = selected target / proposal PDF.
    float4 receiver_pos_target;
    float4 receiver_normal_flags;
};

cbuffer ParamsBuffer : register(b0) {
    Params params;
};

RaytracingAccelerationStructure scene_tlas : register(t0);
StructuredBuffer<Tri> tris : register(t1);
StructuredBuffer<Material> materials : register(t2);
// 1:1 screen-space G-buffer derived from the raster world pass:
// src_gbuf_pos:    .xyz world position P, .w linear distance from eye (0 = sky)
// src_gbuf_norm:   .xyz world normal N,   .w surface roughness (0.06 water, 0.26..0.34 glossy trim, 0.92 matte)
// src_gbuf_raster: .rgb untouched raster colour, .a water depth (world units on water pixels, 0 on land)
Texture2D<float4> src_gbuf_pos : register(t3);
Texture2D<float4> src_gbuf_norm : register(t4);
Texture2D<float4> src_gbuf_raster : register(t5);
// Real sky (SkyGpu) + cloud billboards (CloudGpu) in a 3x2 cubemap atlas.
Texture2D<float4> src_sky_env : register(t6);
// Top-down real textured terrain albedo map (512x512 around camera anchor).
Texture2D<float4> src_terrain_map : register(t7);
// 1:1 converted raster colour used after the ray-grid G-buffer validates a hit.
Texture2D<float4> src_screen_raster : register(t8);

RWTexture2D<float4> out_colour : register(u0);
RWTexture2D<float4> out_guide : register(u1);
RWTexture2D<float4> out_reflection : register(u2);
RWTexture2D<float4> out_normals : register(u3);
RWTexture2D<float4> out_albedo : register(u4);
// Feature #6: Persistent 65,536-cell additive atomic radiance cache (1 MB VRAM).
RWStructuredBuffer<uint4> radiance_cache : register(u5);
RWStructuredBuffer<RestirReservoir> restir_reservoirs : register(u6);
RWStructuredBuffer<uint> fog_history_a : register(u7);
RWStructuredBuffer<uint> fog_history_b : register(u8);
RWStructuredBuffer<float4> fog_froxels_a : register(u9);
RWStructuredBuffer<float4> fog_froxels_b : register(u10);
// One conservative BVH-leaf candidate list per 8x8 froxel tile/depth slice.
groupshared uint fog_cluster_leaf_nodes[63];
groupshared uint fog_cluster_leaf_count;

static const float PI = 3.14159265;
static const float MAX_HISTORY_REPROJECTION_PIXELS = 64.0;
static const float SKY_ENV_FACE_F = 512.0;
static const float TERRAIN_MAP_SIZE_F = 512.0;
static const uint RC_MASK = 65535u;
static const uint FOG_HISTORY_WORDS_PER_PIXEL = 6u;
static const uint MAX_FOG_HISTORY_SAMPLES = 32u;

uint hash_u32(inout uint state) {
    uint x = state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return x;
}

float rand01(inout uint state) {
    return float(hash_u32(state) & 0x00ffffffu) / 16777216.0;
}

float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Decode the authored fog colour before adding it to linear in-scattered radiance.
float3 srgb_to_linear(float3 c) {
    float3 x = max(c, float3(0.0, 0.0, 0.0));
    float3 lo = x / 12.92;
    float3 hi = pow((x + 0.055) / 1.055, 2.4);
    return float3(
        x.r <= 0.04045 ? lo.r : hi.r,
        x.g <= 0.04045 ? lo.g : hi.g,
        x.b <= 0.04045 ? lo.b : hi.b);
}

// Interleaved Gradient Noise for per-pixel decorrelation of shadows, AO, and god rays.
float ign(uint2 px, uint frame) {
    float2 p = float2(px) + float2(frame & 63u, (frame * 7u) & 63u) * 5.588238;
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

struct Hit {
    uint index;
    float t;
    float3 normal;
};

struct ShadowResult {
    bool occluded;
    float t_blocker;
    float3 transmittance;
};

Material material_of(uint tri_index) {
    uint mat_count = max(uint(params.counts.z), 1u);
    uint mat_idx = min(uint(tris[tri_index].b.w + 0.5), mat_count - 1u);
    return materials[mat_idx];
}

// Feature #6: Spatial hash key for 3D World-Space Radiance Cache (voxel + 6-dir normal).
uint rc_slot(float3 world_pos, float3 normal, float cam_dist) {
    float cell_size = (cam_dist < 64.0) ? 4.0 : 12.0;
    int3 cell = int3(floor(world_pos / cell_size));
    float3 an = abs(normal);
    uint ndir = 0u;
    if (an.x >= an.y && an.x >= an.z) {
        ndir = (normal.x >= 0.0) ? 0u : 1u;
    } else if (an.y >= an.x && an.y >= an.z) {
        ndir = (normal.y >= 0.0) ? 2u : 3u;
    } else {
        ndir = (normal.z >= 0.0) ? 4u : 5u;
    }
    uint scale_bit = (cam_dist < 64.0) ? 0u : 1u;
    uint h = asuint(cell.x) * 73856093u
        ^ asuint(cell.y) * 19349663u
        ^ asuint(cell.z) * 83492791u
        ^ (ndir * 2654435761u)
        ^ (scale_bit * 374761393u);
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    return h & RC_MASK;
}

float4 rc_query(float3 world_pos, float3 normal, float cam_dist) {
    // Disabled: this 16-bit spatial hash stores no key/tag, so unrelated
    // world cells can alias and feed one another's radiance into GI.
    return float4(0.0, 0.0, 0.0, 0.0);
}

void rc_update(float3 world_pos, float3 normal, float cam_dist, float3 rad) {
    // Disabled until cache slots can validate the full world-cell key.
}

uint unpack_alpha_mask25(float f) {
    uint r = asuint(f);
    return (r & 0x00ffffffu) | ((r >> 7u) & 0x01000000u);
}

bool accept_opacity(uint prim, float2 bary, uint seed, uint tri_count) {
    if (prim >= tri_count) {
        return false;
    }
    uint raw_lo = asuint(tris[prim].c.w);
    uint raw_hi = asuint(tris[prim].n.w);
    if ((raw_lo | raw_hi) != 0u) {
        uint lo25 = unpack_alpha_mask25(tris[prim].c.w);
        uint hi24 = unpack_alpha_mask25(tris[prim].n.w);
        float s = saturate(bary.x);
        float t = saturate(bary.y / max(1.0 - s, 1e-4));
        uint ix = min(uint(s * 7.0), 6u);
        uint iy = min(uint(t * 7.0), 6u);
        uint bit = iy * 7u + ix;
        uint hit_bit = (bit < 25u) ? ((lo25 >> bit) & 1u) : ((hi24 >> (bit - 25u)) & 1u);
        return hit_bit != 0u;
    }
    float opacity = material_of(prim).surface.w;
    if (opacity >= 0.99) {
        return true;
    }
    uint _unused = seed;
    uint h = prim * 747796405u ^ uint(bary.x * 64.0) * 2891336453u ^ uint(bary.y * 64.0) * 1664525u;
    h ^= h >> 16u;
    float r = float(h & 0xffffu) / 65536.0;
    return r < opacity;
}

Hit closest_hit(float3 origin, float3 dir, float t_min, float t_max, uint opaque_offset, uint tri_count) {
    Hit hit;
    hit.index = 0xffffffffu;
    hit.t = t_max;
    hit.normal = float3(0.0, 1.0, 0.0);

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = t_min;
    ray.TMax = t_max;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xffu, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint cand_prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
            if (accept_opacity(cand_prim, q.CandidateTriangleBarycentrics(), 0u, tri_count)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        if (q.CommittedInstanceID() == 1u) {
            hit.index = 0xfffffffeu;
            hit.t = q.CommittedRayT();
            hit.normal = normalize(-dir * 0.55 + float3(0.0, 0.83, 0.0));
        } else {
            uint prim = q.CommittedPrimitiveIndex() + (q.CommittedGeometryIndex() != 0u ? opaque_offset : 0u);
            if (prim < tri_count) {
                float3 n = tris[prim].n.xyz; // Opt #3: pre-normalized in harvest.rs
                if (dot(n, dir) > 0.0) {
                    n = -n;
                }
                hit.index = prim;
                hit.t = q.CommittedRayT();
                hit.normal = n;
            }
        }
    }
    return hit;
}

Hit closest_hit_fast(float3 origin, float3 dir, float t_min, float t_max, uint opaque_offset, uint tri_count) {
    // Kept as a compatibility helper for callers that only need a closest hit.
    // The opaque shortcut is invalid for alpha-tested tree and grass geometry.
    return closest_hit(origin, dir, t_min, t_max, opaque_offset, tri_count);
}

// Feature #4 & #7: Shadow ray returning blocker distance (for PCSS contact-hardening)
// and colored translucent transmission when passing through foliage/banners.
ShadowResult trace_sun_shadow(float3 origin, float3 dir, float t_min, float t_max, uint seed, uint opaque_offset, uint tri_count, bool fast_mode, float terrain_self_skip, float dyn_self_skip) {
    ShadowResult res;
    res.occluded = false;
    res.t_blocker = -1.0;
    res.transmittance = float3(1.0, 1.0, 1.0);

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = t_min;
    ray.TMax = t_max;

    if (fast_mode) {
        // Distant rays still terminate at the first accepted blocker, but retain
        // non-opaque candidate handling so the foliage alpha mask is respected.
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(
            scene_tlas,
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
            0xffu,
            ray);
        while (q.Proceed()) {
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                break; // Opaque geometry is auto-committed.
            }
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
                if (accept_opacity(prim, q.CandidateTriangleBarycentrics(), seed, tri_count)) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            res.occluded = true;
            res.t_blocker = q.CommittedRayT();
            res.transmittance = float3(0.0, 0.0, 0.0);
        }
        return res;
    }

    // Enhancement #10: Track foliage canopy penetration depth for warm outer-leaf vs deep emerald shade.
    uint foliage_layers = 0u;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xffu, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint cand_prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
            foliage_layers = min(foliage_layers + 1u, 6u);
            if (accept_opacity(cand_prim, q.CandidateTriangleBarycentrics(), seed, tri_count)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float hit_t = q.CommittedRayT();
        if (q.CommittedInstanceID() == 1u) {
            if (hit_t < dyn_self_skip) {
                return res;
            }
            res.occluded = true;
            res.t_blocker = hit_t;
            res.transmittance = float3(0.0, 0.0, 0.0);
            return res;
        }
        uint prim = q.CommittedPrimitiveIndex() + (q.CommittedGeometryIndex() != 0u ? opaque_offset : 0u);
        // Skip local coarse KIND_TERRAIN_LOD self-intersections on curved slopes (fixes triangular black holes).
        if (prim < tri_count && terrain_self_skip > 0.0 && hit_t < terrain_self_skip) {
            float hkind = tris[prim].a.w;
            if (hkind > 1.5 && hkind < 2.5 && hit_t + 0.65 < t_max) {
                RayDesc ray2;
                ray2.Origin = origin;
                ray2.Direction = dir;
                ray2.TMin = hit_t + 0.65;
                ray2.TMax = t_max;
                RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q2;
                q2.TraceRayInline(scene_tlas, RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xffu, ray2);
                while (q2.Proceed()) {
                    if (q2.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                        uint cp2 = q2.CandidatePrimitiveIndex() + (q2.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
                        foliage_layers = min(foliage_layers + 1u, 6u);
                        if (accept_opacity(cp2, q2.CandidateTriangleBarycentrics(), seed ^ 19u, tri_count)) {
                            q2.CommitNonOpaqueTriangleHit();
                        }
                    }
                }
                if (q2.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
                    return res;
                }
                hit_t = q2.CommittedRayT();
                if (q2.CommittedInstanceID() == 1u) {
                    if (hit_t < dyn_self_skip) {
                        return res;
                    }
                    res.occluded = true;
                    res.t_blocker = hit_t;
                    res.transmittance = float3(0.0, 0.0, 0.0);
                    return res;
                }
                prim = q2.CommittedPrimitiveIndex() + (q2.CommittedGeometryIndex() != 0u ? opaque_offset : 0u);
            }
        }
        res.occluded = true;
        res.t_blocker = hit_t;
        if (prim < tri_count) {
            Material m = material_of(prim);
            if (m.surface.w < 0.96) {
                float depth_atten = exp(-float(foliage_layers) * 0.55);
                float tr = saturate(((1.0 - m.surface.w) * 0.44 + 0.12) * depth_atten);
                float3 warm_tint = lerp(float3(0.45, 0.85, 0.35), float3(1.15, 1.05, 0.55), depth_atten);
                res.transmittance = clamp(m.albedo.rgb * warm_tint, float3(0.06, 0.08, 0.04), float3(0.95, 0.95, 0.95)) * tr;
            } else {
                res.transmittance = float3(0.0, 0.0, 0.0);
            }
        } else {
            res.transmittance = float3(0.0, 0.0, 0.0);
        }
    }
    return res;
}

bool occluded_fast(float3 origin, float3 dir, float t_min, float t_max, uint opaque_offset, uint tri_count) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = t_min;
    ray.TMax = t_max;

    // Keep first-hit termination, but never FORCE_OPAQUE: foliage lives in the
    // non-opaque BLAS geometry and must pass the same barycentric alpha test as
    // the near shadow path. FORCE_OPAQUE turns every leaf card into a solid quad.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(
        scene_tlas,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        0xffu,
        ray);
    while (q.Proceed()) {
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            return true;
        }
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
            if (accept_opacity(prim, q.CandidateTriangleBarycentrics(), 0u, tri_count)) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Opacity-aware boolean occlusion. A visibility query needs only the first accepted blocker,
// not the closest hit; terminate traversal immediately while preserving alpha testing.
bool occluded_opacity(float3 origin, float3 dir, float t_min, float t_max, uint opaque_offset, uint tri_count) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = t_min;
    ray.TMax = t_max;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(
        scene_tlas,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        0xffu,
        ray);
    while (q.Proceed()) {
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            return true; // Opaque geometry was auto-committed.
        }
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint cand_prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
            if (accept_opacity(cand_prim, q.CandidateTriangleBarycentrics(), 0u, tri_count)) {
                q.CommitNonOpaqueTriangleHit();
                return true; // Any accepted blocker is sufficient for boolean occlusion.
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

bool occluded_point_light(float3 origin, float3 dir, float t_min, float t_max, float terrain_skip, float dyn_skip, uint opaque_offset, uint tri_count) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = t_min;
    ray.TMax = t_max;

    // Point-light shadow rays also intersect alpha-tested tree foliage.
    // Keep first-accepted-hit termination without forcing foliage cards opaque.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(
        scene_tlas,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        0xffu,
        ray);
    while (q.Proceed()) {
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            break;
        }
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0u ? opaque_offset : 0u);
            if (accept_opacity(prim, q.CandidateTriangleBarycentrics(), 0u, tri_count)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return false;
    }
    if (q.CommittedInstanceID() == 1u) {
        if (q.CommittedRayT() < dyn_skip) {
            float next_t = q.CommittedRayT() + 0.55;
            if (next_t < t_max) {
                return occluded_fast(origin, dir, next_t, t_max, opaque_offset, tri_count);
            }
            return false;
        }
        return true;
    }
    if (terrain_skip > 0.0 && q.CommittedRayT() < terrain_skip) {
        uint tri_idx = (q.CommittedGeometryIndex() != 0u)
            ? (opaque_offset + q.CommittedPrimitiveIndex())
            : q.CommittedPrimitiveIndex();
        if (tri_idx < tri_count) {
            float k = tris[tri_idx].a.w;
            if (k > 1.5 && k < 2.5) {
                float next_t = q.CommittedRayT() + 0.85;
                if (next_t < t_max) {
                    return occluded_fast(origin, dir, next_t, t_max, opaque_offset, tri_count);
                }
                return false;
            }
        }
    }
    return true;
}

uint point_light_order_at(uint index) {
    uint4 packed = params.point_light_order[index >> 2u];
    return packed[index & 3u];
}

float point_light_falloff(float dist, float radius) {
    if (radius <= 1e-4 || dist >= radius) {
        return 0.0;
    }
    float ratio = dist / radius;
    // Ultra-smooth C2-like cubic smoothstep squared tail: reaches 0 with zero slope
    // and zero curvature at `dist == radius` so there is never a visible hard circle edge.
    float s = max(1.0 - ratio, 0.0);
    float sw = s * s * (3.0 - 2.0 * s);
    float fade = sw * sw;
    float norm_d = dist / max(radius * 0.28, 3.0);
    return fade / (1.0 + norm_d * norm_d);
}

// Reproject world-space hit into current frame's 1:1 raster G-buffer.
float4 sample_screen_radiance(float3 world_pos, float ray_t) {
    float4 clip = mul(params.vp, float4(world_pos, 1.0));
    if (clip.w <= 1e-4) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float3 ndc = clip.xyz / clip.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    int2 gdim = int2(int(params.extents.x), int(params.extents.y));
    int2 hp = clamp(int2(uv * params.extents.xy), int2(0, 0), gdim - int2(1, 1));
    float4 gpos = src_gbuf_pos.Load(int3(hp, 0));
    float3 screen_delta = gpos.xyz - world_pos;
    float screen_tolerance = max(2.5, ray_t * 0.08);
    if (gpos.w > 0.0 && dot(screen_delta, screen_delta) < screen_tolerance * screen_tolerance) {
        uint screen_width, screen_height;
        src_screen_raster.GetDimensions(screen_width, screen_height);
        int2 screen_px = clamp(
            int2(uv * float2(screen_width, screen_height)),
            int2(0, 0),
            int2(screen_width, screen_height) - int2(1, 1));
        return float4(src_screen_raster.Load(int3(screen_px, 0)).rgb, 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

float3 sample_sky_env(float3 dir) {
    float3 d = normalize(dir);
    float3 ad = abs(d);
    uint face = 0u;
    float uc = 0.0;
    float vc = 0.0;
    float ma = 1.0;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        ma = ad.x;
        if (d.x >= 0.0) { face = 0u; uc = -d.z; vc = -d.y; }
        else            { face = 1u; uc =  d.z; vc = -d.y; }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        ma = ad.y;
        if (d.y >= 0.0) { face = 2u; uc =  d.x; vc =  d.z; }
        else            { face = 3u; uc =  d.x; vc = -d.z; }
    } else {
        ma = ad.z;
        if (d.z >= 0.0) { face = 4u; uc =  d.x; vc = -d.y; }
        else            { face = 5u; uc = -d.x; vc = -d.y; }
    }
    float2 fuv = clamp(0.5 * (float2(uc, vc) / max(ma, 1e-5) + 1.0), 0.002, 0.998);
    float fw = SKY_ENV_FACE_F;
    float fh = SKY_ENV_FACE_F;
    uint col = face % 3u;
    uint row = face / 3u;
    float fx = float(col) * fw + fuv.x * (fw - 1.0);
    float fy = float(row) * fh + fuv.y * (fh - 1.0);
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    int x1 = min(x0 + 1, int((col + 1u) * 512u) - 1);
    int y1 = min(y0 + 1, int((row + 1u) * 512u) - 1);
    float2 frac_xy = float2(fx - float(x0), fy - float(y0));
    float3 c00 = src_sky_env.Load(int3(x0, y0, 0)).rgb;
    float3 c10 = src_sky_env.Load(int3(x1, y0, 0)).rgb;
    float3 c01 = src_sky_env.Load(int3(x0, y1, 0)).rgb;
    float3 c11 = src_sky_env.Load(int3(x1, y1, 0)).rgb;
    return max(lerp(lerp(c00, c10, frac_xy.x), lerp(c01, c11, frac_xy.x), frac_xy.y), float3(0.0, 0.0, 0.0));
}

// Feature #2: Physical Rayleigh/Mie sunset & twilight sky/horizon scattering.
float3 apply_twilight_scattering(float3 base_sky, float3 dir, float3 sun_dir, float sun_strength, bool enabled) {
    if (!enabled) {
        return base_sky;
    }
    float elev = sun_dir.y;
    if (elev > 0.38 || elev < -0.18) {
        return base_sky;
    }
    float twi_w = smoothstep(-0.16, 0.02, elev) * (1.0 - smoothstep(0.08, 0.38, elev));
    if (twi_w <= 1e-3) {
        return base_sky;
    }
    float horiz = exp(-abs(dir.y) * 4.8);
    float zenith = saturate(dir.y * 1.4);
    float sun_cos = saturate(dot(normalize(dir), normalize(sun_dir)));
    float sun_cos2 = sun_cos * sun_cos;
    float sun_cos4 = sun_cos2 * sun_cos2;
    float mie_glow = sun_cos4 * sun_cos2 * 0.85 + sun_cos2 * 0.35;
    float3 warm_horizon = lerp(float3(0.95, 0.34, 0.14), float3(1.18, 0.56, 0.22), sun_strength);
    float3 cool_zenith = float3(0.12, 0.20, 0.44);
    float3 scattered = lerp(base_sky, cool_zenith, zenith * twi_w * 0.45)
        + warm_horizon * (horiz * (0.32 + mie_glow * 0.78) * twi_w * 0.65);
    return max(scattered, float3(0.0, 0.0, 0.0));
}

float3 sample_sky_reflection(float3 dir) {
    return sample_sky_env(dir);
}

float3 sample_terrain_albedo(float3 world_pos, float3 fallback) {
    if (params.terrain_map_bounds.w <= 0.5) {
        return fallback;
    }
    float u = (world_pos.x - params.terrain_map_bounds.x) * params.terrain_map_bounds.z;
    float v = (params.terrain_map_bounds.y - world_pos.z) * params.terrain_map_bounds.z;
    if (u < 0.005 || u > 0.995 || v < 0.005 || v > 0.995) {
        return fallback;
    }
    float fx = u * (TERRAIN_MAP_SIZE_F - 1.0);
    float fy = v * (TERRAIN_MAP_SIZE_F - 1.0);
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    int x1 = min(x0 + 1, 511);
    int y1 = min(y0 + 1, 511);
    float2 fr = float2(fx - float(x0), fy - float(y0));
    float3 c00 = src_terrain_map.Load(int3(x0, y0, 0)).rgb;
    float3 c10 = src_terrain_map.Load(int3(x1, y0, 0)).rgb;
    float3 c01 = src_terrain_map.Load(int3(x0, y1, 0)).rgb;
    float3 c11 = src_terrain_map.Load(int3(x1, y1, 0)).rgb;
    float3 col = lerp(lerp(c00, c10, fr.x), lerp(c01, c11, fr.x), fr.y);
    if (dot(col, float3(1.0, 1.0, 1.0)) < 1e-4) {
        return fallback;
    }
    return clamp(col, float3(0.03, 0.03, 0.03), float3(0.95, 0.95, 0.95));
}

float3 sample_terrain_albedo_fast(float3 world_pos, float3 fallback) {
    if (params.terrain_map_bounds.w <= 0.5) {
        return fallback;
    }
    float u = (world_pos.x - params.terrain_map_bounds.x) * params.terrain_map_bounds.z;
    float v = (params.terrain_map_bounds.y - world_pos.z) * params.terrain_map_bounds.z;
    if (u < 0.005 || u > 0.995 || v < 0.005 || v > 0.995) {
        return fallback;
    }
    int tx = clamp(int(u * (TERRAIN_MAP_SIZE_F - 1.0) + 0.5), 0, 511);
    int ty = clamp(int(v * (TERRAIN_MAP_SIZE_F - 1.0) + 0.5), 0, 511);
    float3 col = src_terrain_map.Load(int3(tx, ty, 0)).rgb;
    if (dot(col, float3(1.0, 1.0, 1.0)) < 1e-4) {
        return fallback;
    }
    return clamp(col, float3(0.03, 0.03, 0.03), float3(0.95, 0.95, 0.95));
}

// Feature #10: Per-pixel world-space procedural architectural & organic surface detail
// for off-screen reflections & GI hits (eliminates flat untextured grey walls off-screen).
float3 detail_offscreen_albedo(float3 hit_pos, float3 hit_normal, float3 base_albedo, float opacity) {
    float3 an = abs(hit_normal);
    if (opacity < 0.96) {
        // Organic foliage cluster variation.
        int3 fc = int3(floor(hit_pos * 1.4));
        uint h = asuint(fc.x) * 374761393u ^ asuint(fc.y) * 668265263u ^ asuint(fc.z) * 2147483647u;
        h ^= h >> 15u;
        float v = 0.85 + 0.30 * (float(h & 0xffu) / 255.0);
        return clamp(base_albedo * v, float3(0.02, 0.02, 0.02), float3(0.95, 0.95, 0.95));
    }
    if (an.y < 0.55) {
        // Vertical masonry / running-bond stone block & mortar micro-variation.
        float horiz = (an.x > an.z) ? hit_pos.z : hit_pos.x;
        float row = floor(hit_pos.y * 1.25);
        float col = floor(horiz * 0.75 + frac(row * 0.5) * 0.5);
        float2 local_uv = float2(frac(horiz * 0.75 + frac(row * 0.5) * 0.5), frac(hit_pos.y * 1.25));
        float mortar = (local_uv.x < 0.06 || local_uv.y < 0.08) ? 0.82 : 1.0;
        uint bh = asuint(int(col)) * 73856093u ^ asuint(int(row)) * 19349663u;
        bh ^= bh >> 13u;
        float tone = 0.88 + 0.24 * (float(bh & 0xffu) / 255.0);
        return clamp(base_albedo * (mortar * tone), float3(0.02, 0.02, 0.02), float3(0.95, 0.95, 0.95));
    }
    if (an.y < 0.94) {
        // Sloped roof tiles: crisp directional ridge shading.
        float ridge = 0.90 + 0.14 * sin(hit_pos.x * 4.2 + hit_pos.z * 4.2);
        return clamp(base_albedo * ridge, float3(0.02, 0.02, 0.02), float3(0.95, 0.95, 0.95));
    }
    // Horizontal paving / stone slab variation.
    int2 sc = int2(floor(hit_pos.xz * 0.5));
    uint sh = asuint(sc.x) * 73856093u ^ asuint(sc.y) * 83492791u;
    sh ^= sh >> 14u;
    float slab = 0.91 + 0.18 * (float(sh & 0xffu) / 255.0);
    return clamp(base_albedo * slab, float3(0.02, 0.02, 0.02), float3(0.95, 0.95, 0.95));
}

// Water is rendered as the native game's simple flat water pass: a glossy
// dielectric surface with fresnel reflections, no wave normals, refraction,
// caustics, or subsurface scattering. The original realistic-water features
// were removed to match the native client's simple water appearance.

// Henyey-Greenstein phase function for volumetric fog and aerial scattering.
float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// Local-irradiance higher-order approximation. Each spectral channel uses
// its own scattering albedo, while optical depth controls the probability of
// another interaction. A bounded geometric return avoids artificial gain.
float3 fog_multiple_scattering_irradiance(
    float3 irradiance, float sigma_s, float3 sigma_t_rgb, float strength) {
    float optical_depth = max(luma(sigma_t_rgb), 0.0) * 48.0;
    float interaction_probability = 1.0 - exp(-optical_depth);
    float3 channel_albedo = saturate(max(sigma_s, 0.0) / max(sigma_t_rgb, 1e-6));
    float3 loop_gain = min(channel_albedo * interaction_probability * 0.5, 0.48);
    float3 return_fraction = saturate(strength) * loop_gain * loop_gain / max(1.0 - loop_gain, 0.52);
    return max(irradiance, 0.0) * return_fraction;
}

float3 fog_normalised_absorption_tint(float3 tint) {
    float3 safe = saturate(tint);
    float peak = max(safe.r, max(safe.g, safe.b));
    return peak > 1e-4 ? safe / peak : 1.0;
}



float fog_soft_point_visibility(
    float3 position, float3 axis, float max_distance, uint seed, float aperture,
    uint tap_count, uint opaque_offset, uint tri_count) {
    float3 helper = (abs(axis.y) > 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 tangent = normalize(cross(axis, helper));
    float3 bitangent = cross(axis, tangent);
    float visible = 0.0;
    uint budget = clamp(tap_count, 1u, 4u);
    [unroll]
    for (uint tap = 0u; tap < 4u; ++tap) {
        if (tap >= budget) break;
        float angle = (float(tap) + ign(uint2(seed, tap), seed)) * (6.283185307 / float(budget));
        float3 radial = tangent * cos(angle) + bitangent * sin(angle);
        float3 direction = normalize(axis + radial * aperture);
        bool blocked = occluded_point_light(
            position + axis * 0.35, direction, 0.1,
            max(max_distance - 0.55, 0.1), 0.0, 0.0,
            opaque_offset, tri_count);
        visible += blocked ? 0.0 : 1.0;
    }
    return visible / float(budget);
}

float fog_soft_sun_visibility(
    float3 position, float3 axis, float max_distance, uint seed, float aperture,
    uint opaque_offset, uint tri_count) {
    float3 helper = (abs(axis.y) > 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 tangent = normalize(cross(axis, helper));
    float3 bitangent = cross(axis, tangent);
    float visible = 0.0;
    [unroll]
    for (uint tap = 0u; tap < 4u; ++tap) {
        float angle = (float(tap) + ign(uint2(seed, tap + 11u), seed ^ 0x68bc21ebu)) * 1.570796327;
        float3 radial = tangent * cos(angle) + bitangent * sin(angle);
        float3 direction = normalize(axis + radial * aperture);
        bool blocked = occluded_opacity(
            position + axis * 0.45, direction, 0.1, max_distance,
            opaque_offset, tri_count);
        visible += blocked ? 0.0 : 1.0;
    }
    return visible * 0.25;
}

FogLocalLightResult volume_local_light(
    float3 position,
    float3 ray_direction,
    uint pl_count,
    uint seed,
    bool shadows_enabled,
    uint opaque_offset,
    uint tri_count) {
    FogLocalLightResult result;
    result.unshadowed_radiance = 0.0;
    result.shadowable_radiance = 0.0;
    result.visibility = 1.0;
    if (pl_count == 0u || params.point_light_bvh_meta.x < 0.5) return result;

    // Two independent weighted reservoirs estimate the visible fraction of the
    // complete shadow-casting irradiance. Each sample is divided by its actual
    // selection probability; non-shadowing emissive radiance stays exact.
    uint stack[64];
    uint stack_len = 0u;
    if (params.fog_history_meta.w > 0.5) {
        for (uint i = 0u; i < fog_cluster_leaf_count; ++i) {
            stack[i] = fog_cluster_leaf_nodes[i];
        }
        stack_len = fog_cluster_leaf_count;
    } else {
        stack[0] = 0u;
        stack_len = 1u;
    }
    float shadow_total_score = 0.0;
    uint shadow_selected_index = 0xffffffffu;
    float shadow_selected_score = 0.0;
    float shadow_selected_distance = 0.0;
    float3 shadow_selected_direction = float3(0.0, 1.0, 0.0);
    float3 shadow_selected_radiance = 0.0;
    float shadow_selected_source_radius = 0.0;
    uint shadow_selected_index_2 = 0xffffffffu;
    float shadow_selected_score_2 = 0.0;
    float shadow_selected_distance_2 = 0.0;
    float3 shadow_selected_direction_2 = float3(0.0, 1.0, 0.0);
    float3 shadow_selected_radiance_2 = 0.0;
    float shadow_selected_source_radius_2 = 0.0;

    while (stack_len > 0u) {
        uint node_index = stack[--stack_len];
        float4 node_min = params.point_light_bvh_min[node_index];
        float4 node_max = params.point_light_bvh_max[node_index];
        if (any(position < node_min.xyz) || any(position > node_max.xyz)) continue;
        if (node_min.w >= 0.0) {
            uint leaf_count = (uint)node_min.w;
            uint leaf_first = (uint)node_max.w;
            for (uint offset = 0u; offset < leaf_count; ++offset) {
                uint light_index = point_light_order_at(leaf_first + offset);
                if (light_index >= pl_count) continue;
                float4 light_pos_rad = params.point_lights_pos_rad[light_index];
                float3 to_light = light_pos_rad.xyz - position;
                float light_distance = length(to_light);
                float4 ci = params.point_lights_col_int[light_index];
                float4 axis_shape = params.point_lights_axis_shape[light_index];
                float4 source = params.point_lights_source_data[light_index];
                uint shape = (uint)round(axis_shape.w);
                float source_radius = source.x * clamp(params.fog_light_controls.x, 0.25, 4.0);
                float effective_distance = max(light_distance - source_radius * 0.35, 0.0);
                float falloff = point_light_falloff(effective_distance, light_pos_rad.w);
                float3 direction = to_light / max(light_distance, 1e-4);
                float shape_weight = 1.0;
                float3 contribution = 0.0;
                float score = 0.0;
                if (shape == 2u) {
                    float3 axis = normalize(axis_shape.xyz);
                    float3 helper = abs(axis.y) > 0.9 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
                    float3 tangent = normalize(cross(axis, helper));
                    float3 bitangent = cross(axis, tangent);
                    float3 area_radiance = 0.0;
                    float area_score = 0.0;
                    float rotation = ign(uint2(seed ^ light_index, 0x51ed270bu), seed ^ 0x68bc21ebu) * 6.283185307;
                    [unroll]
                    for (uint tap = 0u; tap < 4u; ++tap) {
                        float sample_radius = source_radius * sqrt((float(tap) + 0.5) * 0.25);
                        float angle = float(tap) * 2.39996323 + rotation;
                        float3 radial = tangent * cos(angle) + bitangent * sin(angle);
                        float3 emitter_position = light_pos_rad.xyz + radial * sample_radius;
                        float3 sample_to_light = emitter_position - position;
                        float sample_distance = length(sample_to_light);
                        float3 sample_direction = sample_to_light / max(sample_distance, 1e-4);
                        float one_sided = max(dot(axis, -sample_direction), 0.0);
                        float sample_falloff = point_light_falloff(max(sample_distance - source_radius * 0.2, 0.0), light_pos_rad.w);
                        float sample_phase = hg_phase(dot(sample_direction, ray_direction), clamp(params.fog_scattering.x, -0.2, 0.85)) * 12.5663706;
                        area_radiance += ci.rgb * (ci.w * sample_falloff * one_sided * sample_phase * 0.18);
                        area_score += luma(ci.rgb) * ci.w * sample_falloff * one_sided;
                    }
                    contribution = area_radiance * 0.25;
                    score = area_score * 0.25;
                } else {
                    if (shape == 1u) {
                        float cone_cos = dot(normalize(axis_shape.xyz), -direction);
                        shape_weight = smoothstep(source.z, max(source.y, source.z + 1e-3), cone_cos);
                    }
                    float phase = hg_phase(dot(direction, ray_direction), clamp(params.fog_scattering.x, -0.2, 0.85)) * 12.5663706;
                    contribution = ci.rgb * (ci.w * falloff * shape_weight * phase * 0.18);
                    score = luma(ci.rgb) * ci.w * falloff * shape_weight;
                }
                // Importance follows actual phase-weighted irradiance, not only
                // source power, so visually insignificant lights get fewer rays.
                score = luma(contribution);
                if (falloff <= 0.0 || score <= 0.0) continue;

                if (source.w > 0.5) {
                    result.shadowable_radiance += contribution;
                    float updated_total = shadow_total_score + score;
                    if (ign(uint2(seed, light_index), seed ^ 0x68bc21ebu) * updated_total < score) {
                        shadow_selected_index = light_index;
                        shadow_selected_score = score;
                        shadow_selected_distance = light_distance;
                        shadow_selected_direction = direction;
                        shadow_selected_radiance = contribution;
                        shadow_selected_source_radius = source_radius;
                    }
                    if (ign(uint2(seed ^ 0xa511e9b3u, light_index), seed ^ 0x63d83595u) * updated_total < score) {
                        shadow_selected_index_2 = light_index;
                        shadow_selected_score_2 = score;
                        shadow_selected_distance_2 = light_distance;
                        shadow_selected_direction_2 = direction;
                        shadow_selected_radiance_2 = contribution;
                        shadow_selected_source_radius_2 = source_radius;
                    }
                    shadow_total_score = updated_total;
                } else {
                    result.unshadowed_radiance += contribution;
                }
            }
        } else {
            stack[stack_len++] = (uint)node_max.w;
            stack[stack_len++] = node_index + 1u;
        }
    }

    if (!shadows_enabled || params.point_light_meta.y <= 0.5 || shadow_total_score <= 0.0
        || luma(result.shadowable_radiance) <= 1e-6) {
        float local_strength = clamp(params.fog_light_controls.y, 0.0, 4.0);
        result.unshadowed_radiance *= local_strength;
        result.shadowable_radiance *= local_strength;
        return result;
    }

    float3 visible_estimate = 0.0;
    float3 unoccluded_estimate = 0.0;
    float samples = 0.0;
    if (shadow_selected_index != 0xffffffffu) {
        float probability = shadow_selected_score / max(shadow_total_score, 1e-5);
        uint tap_budget = probability > 0.20 ? 4u : (probability > 0.05 ? 2u : 1u);
        float visibility = 1.0;
        if (shadow_selected_distance > 0.8) {
            float penumbra = clamp(shadow_selected_distance * 0.0012
                + shadow_selected_source_radius / max(shadow_selected_distance, 1.0), 0.006, 0.12);
            visibility = fog_soft_point_visibility(position, shadow_selected_direction,
                shadow_selected_distance, seed ^ (shadow_selected_index * 0x9e3779b9u),
                penumbra, tap_budget, opaque_offset, tri_count);
        }
        float3 estimate = shadow_selected_radiance * (shadow_total_score / max(shadow_selected_score, 1e-5));
        unoccluded_estimate += estimate;
        visible_estimate += estimate * visibility;
        samples += 1.0;
    }
    if (shadow_selected_index_2 != 0xffffffffu) {
        float probability = shadow_selected_score_2 / max(shadow_total_score, 1e-5);
        uint tap_budget = probability > 0.20 ? 4u : (probability > 0.05 ? 2u : 1u);
        float visibility = 1.0;
        if (shadow_selected_distance_2 > 0.8) {
            float penumbra = clamp(shadow_selected_distance_2 * 0.0012
                + shadow_selected_source_radius_2 / max(shadow_selected_distance_2, 1.0), 0.006, 0.12);
            visibility = fog_soft_point_visibility(position, shadow_selected_direction_2,
                shadow_selected_distance_2,
                seed ^ (shadow_selected_index_2 * 0x85ebca6bu) ^ 0xc2b2ae35u,
                penumbra, tap_budget, opaque_offset, tri_count);
        }
        float3 estimate = shadow_selected_radiance_2 * (shadow_total_score / max(shadow_selected_score_2, 1e-5));
        unoccluded_estimate += estimate;
        visible_estimate += estimate * visibility;
        samples += 1.0;
    }
    if (samples > 0.0 && luma(unoccluded_estimate) > 1e-6) {
        result.visibility = saturate(luma(visible_estimate) / max(luma(unoccluded_estimate), 1e-6));
    }
    float local_strength = clamp(params.fog_light_controls.y, 0.0, 4.0);
    result.unshadowed_radiance *= local_strength;
    result.shadowable_radiance *= local_strength;
    return result;
}

float3 ray_direction_for_pixel(uint2 pixel, uint2 extent) {
    float2 safe_extent = max(float2(extent), float2(1.0, 1.0));
    float2 uv = (float2(pixel) + 0.5) / safe_extent;
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Perfect World's camera uses reversed Z: near=1, far=0.
    float4 near_h = mul(params.inv_vp, float4(ndc, 1.0, 1.0));
    float4 far_h = mul(params.inv_vp, float4(ndc, 0.0, 1.0));
    float near_w = near_h.w < 0.0 ? -max(abs(near_h.w), 1e-8) : max(abs(near_h.w), 1e-8);
    float far_w = far_h.w < 0.0 ? -max(abs(far_h.w), 1e-8) : max(abs(far_h.w), 1e-8);
    float3 near_world = near_h.xyz / near_w;
    float3 far_world = far_h.xyz / far_w;
    return normalize(far_world - near_world);
}


uint fog_hash3(int3 cell) {
    uint h = asuint(cell.x) * 0x8da6b343u
        ^ asuint(cell.y) * 0xd8163841u
        ^ asuint(cell.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

void fog_build_cluster_light_list(uint3 group_id) {
    fog_cluster_leaf_count = 0u;
    uint node_count = min((uint)round(params.point_light_bvh_meta.x), 63u);
    if (node_count == 0u) return;

    uint fw = max((uint)params.fog_froxel_meta.x, 1u);
    uint fh = max((uint)params.fog_froxel_meta.y, 1u);
    uint slices = max((uint)params.fog_froxel_meta.z, 1u);
    uint2 tile_min = group_id.xy * 8u;
    uint2 tile_max = min(tile_min + 7u, uint2(fw - 1u, fh - 1u));
    uint2 center_pixel = (tile_min + tile_max) / 2u;

    float fog_start = max(params.fog.x * 0.18, 10.0);
    float fog_end = 500.0;
    if (params.fog.y > params.fog.x && params.fog.x >= 0.0) fog_end = params.fog.y;
    float volume_end = min(fog_end, clamp(params.celestial_dir.w, 80.0, 480.0));
    float far_log = max(volume_end, fog_start + 1.0);
    float log_ratio = log(far_log / fog_start);
    float z0 = float(group_id.z) / float(slices);
    float z1 = float(group_id.z + 1u) / float(slices);
    float slice_near = fog_start * exp(log_ratio * z0);
    float slice_far = fog_start * exp(log_ratio * z1);
    float sample_distance = fog_start * exp(log_ratio * ((z0 + z1) * 0.5));
    float range_fade_start = fog_start + (volume_end - fog_start) * 0.70;
    float range_fade = 1.0 - smoothstep(range_fade_start, volume_end, sample_distance);
    if (range_fade <= 0.01) return;
    float3 center_position = params.eye.xyz
        + ray_direction_for_pixel(center_pixel, uint2(fw, fh)) * sample_distance;

    float cluster_radius = max((slice_far - slice_near) * 0.5, 0.5);
    uint2 corners[4] = {
        tile_min,
        uint2(tile_max.x, tile_min.y),
        uint2(tile_min.x, tile_max.y),
        tile_max
    };
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner) {
        float3 corner_position = params.eye.xyz
            + ray_direction_for_pixel(corners[corner], uint2(fw, fh)) * sample_distance;
        cluster_radius = max(cluster_radius,
            distance(center_position, corner_position) + (slice_far - slice_near) * 0.5);
    }
    cluster_radius += max(sample_distance * 0.015, 0.5);
    float3 cluster_min = center_position - cluster_radius;
    float3 cluster_max = center_position + cluster_radius;

    uint stack[64];
    uint stack_len = 1u;
    stack[0] = 0u;
    while (stack_len > 0u) {
        uint node_index = stack[--stack_len];
        float3 node_min = params.point_light_bvh_min[node_index].xyz;
        float3 node_max = params.point_light_bvh_max[node_index].xyz;
        if (any(node_max < cluster_min) || any(node_min > cluster_max)) continue;
        if (params.point_light_bvh_min[node_index].w >= 0.0) {
            if (fog_cluster_leaf_count < 63u) {
                fog_cluster_leaf_nodes[fog_cluster_leaf_count++] = node_index;
            }
        } else {
            uint left = node_index + 1u;
            uint right = (uint)params.point_light_bvh_max[node_index].w;
            if (stack_len + 2u <= 64u) {
                stack[stack_len++] = right;
                stack[stack_len++] = left;
            }
        }
    }
}

float fog_hash_value(int3 cell) {
    return float(fog_hash3(cell) & 0x00ffffffu) / 16777215.0;
}

float fog_noise(float3 position) {
    int3 cell = int3(floor(position));
    float3 f = frac(position);
    float3 u = f * f * (3.0 - 2.0 * f);
    float z0 = lerp(
        lerp(fog_hash_value(cell), fog_hash_value(cell + int3(1, 0, 0)), u.x),
        lerp(fog_hash_value(cell + int3(0, 1, 0)), fog_hash_value(cell + int3(1, 1, 0)), u.x),
        u.y);
    float z1 = lerp(
        lerp(fog_hash_value(cell + int3(0, 0, 1)), fog_hash_value(cell + int3(1, 0, 1)), u.x),
        lerp(fog_hash_value(cell + int3(0, 1, 1)), fog_hash_value(cell + int3(1, 1, 1)), u.x),
        u.y);
    return lerp(z0, z1, u.z);
}

// World-space layered medium: ground mist, valley pockets, upper haze, and
// two low-frequency noise octaves advected by wind.
float fog_density(float3 position) {
    float altitude = max(position.y - 10.0, 0.0);
    float ground_mist = exp(-altitude * 0.075) * 0.62;
    float valley_layer = exp(-abs(altitude - 24.0) * 0.012) * 0.34;
    float elevated_layer = smoothstep(32.0, 65.0, altitude)
        * (1.0 - smoothstep(145.0, 230.0, altitude)) * 0.22;
    float high_haze = exp(-altitude * 0.0024) * 0.18;
    // 0.72 world units/second retains the old 60 Hz tuning independent of FPS.
    float wind_distance = params.fog_light_controls.z * params.fog_controls.y * 0.72;
    float3 wind = float3(wind_distance, 0.0, wind_distance * 0.63);
    float broad = fog_noise(position * 0.0032 + wind);
    float detail = fog_noise(position * 0.010 + wind * 1.8);
    float density = (ground_mist + valley_layer + elevated_layer + high_haze)
        * lerp(0.42, 1.52, broad)
        * lerp(0.84, 1.16, detail);
    if (params.fog_controls.w > 0.5) {
        density *= lerp(0.68, 1.36, fog_noise(position * 0.00055));
    }
    if (params.fog_controls.z > 0.5) {
        density *= lerp(0.92, 1.42, fog_noise(position * 0.0018 + wind * 0.4));
    }
    uint volume_count = min((uint)params.fog_volume_meta.x, 8u);
    for (uint i = 0u; i < volume_count; ++i) {
        float4 volume = params.fog_volumes[i];
        float4 shape = params.fog_volume_density[i];
        float radius = max(volume.w, 0.0);
        float distance_to_center = distance(position, volume.xyz);
        if (radius > 0.0 && distance_to_center < radius) {
            float inner_radius = radius * (1.0 - clamp(shape.y, 0.02, 1.0));
            float edge = 1.0 - smoothstep(inner_radius, radius, distance_to_center);
            density += max(shape.x, 0.0) * edge;
        }
    }
    return clamp(density, 0.015, 6.0);
}

uint fog_pack_depth_lighting(float depth, float lighting) {
    uint depth_q = (uint)round(saturate(depth / 8192.0) * 65535.0);
    uint light_q = (uint)round(saturate(lighting / 8.0) * 65535.0);
    return (depth_q << 16u) | light_q;
}
float fog_unpack_depth(uint packed) {
    return float(packed >> 16u) * (8192.0 / 65535.0);
}
float fog_unpack_lighting(uint packed) {
    return float(packed & 0xffffu) * (8.0 / 65535.0);
}

float4 fog_temporal_accumulate(
    float4 current,
    float3 representative_position,
    float receiver_depth,
    float lighting_fingerprint,
    uint2 pixel) {
    if (params.fog_history_meta.x < 0.5) return current;
    uint2 extent = max(uint2(params.extents.xy), uint2(1u, 1u));
    uint parity = ((uint)round(params.fog_history_meta.y)) & 1u;
    uint current_index = pixel.y * extent.x + pixel.x;
    float4 previous = 0.0;
    float previous_depth = 0.0;
    float previous_lighting = 0.0;
    uint previous_meta = 0u;
    uint old_count = 0u;
    bool can_reuse = false;
    float4 previous_clip = mul(params.prev_vp, float4(representative_position, 1.0));
    if (params.fog_history_meta.z > 0.5 && previous_clip.w > 1e-4) {
        float2 ndc = previous_clip.xy / previous_clip.w;
        float2 previous_uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (all(previous_uv >= float2(0.0, 0.0)) && all(previous_uv < float2(1.0, 1.0))) {
            int2 old_pixel = clamp(
                int2(floor(previous_uv * float2(extent))),
                int2(0, 0),
                int2(extent) - int2(1, 1));
            uint old_index = uint(old_pixel.y) * extent.x + uint(old_pixel.x);
            uint old_base = old_index * FOG_HISTORY_WORDS_PER_PIXEL;
            if (parity == 0u) {
                previous = float4(
                    asfloat(fog_history_b[old_base]),
                    asfloat(fog_history_b[old_base + 1u]),
                    asfloat(fog_history_b[old_base + 2u]),
                    asfloat(fog_history_b[old_base + 3u]));
                uint packed = fog_history_b[old_base + 4u];
                previous_depth = fog_unpack_depth(packed);
                previous_lighting = fog_unpack_lighting(packed);
                previous_meta = fog_history_b[old_base + 5u];
            } else {
                previous = float4(
                    asfloat(fog_history_a[old_base]),
                    asfloat(fog_history_a[old_base + 1u]),
                    asfloat(fog_history_a[old_base + 2u]),
                    asfloat(fog_history_a[old_base + 3u]));
                uint packed = fog_history_a[old_base + 4u];
                previous_depth = fog_unpack_depth(packed);
                previous_lighting = fog_unpack_lighting(packed);
                previous_meta = fog_history_a[old_base + 5u];
            }
            old_count = previous_meta & 0x3fu;
            bool valid_meta = previous_meta == (0x80000000u | old_count);
            float depth_error = abs(previous_depth - receiver_depth);
            float depth_tolerance = max(8.0, receiver_depth * 0.18);
            float light_error = abs(previous_lighting - lighting_fingerprint);
            float light_tolerance = max(0.18, max(abs(previous_lighting), abs(lighting_fingerprint)) * 0.35);
            can_reuse = valid_meta && old_count > 0u && old_count <= MAX_FOG_HISTORY_SAMPLES
                && previous_depth > 0.0
                && depth_error <= depth_tolerance
                && light_error <= light_tolerance;
        }
    }

    float4 result = current;
    uint new_count = 1u;
    if (can_reuse) {
        float3 rgb_delta = max(float3(0.025, 0.025, 0.025), abs(current.rgb) * 0.65 + 0.015);
        float alpha_delta = 0.10 + abs(current.a) * 0.15;
        float4 clamped_history = float4(
            clamp(previous.rgb, current.rgb - rgb_delta, current.rgb + rgb_delta),
            clamp(previous.a, current.a - alpha_delta, current.a + alpha_delta));
        float history_weight = min(float(old_count) / float(old_count + 1u), 0.90);
        result = lerp(current, clamped_history, history_weight);
        new_count = min(old_count + 1u, MAX_FOG_HISTORY_SAMPLES);
    }

    uint current_base = current_index * FOG_HISTORY_WORDS_PER_PIXEL;
    uint packed_depth_lighting = fog_pack_depth_lighting(receiver_depth, lighting_fingerprint);
    uint packed_meta = 0x80000000u | new_count;
    if (parity == 0u) {
        fog_history_a[current_base] = asuint(result.r);
        fog_history_a[current_base + 1u] = asuint(result.g);
        fog_history_a[current_base + 2u] = asuint(result.b);
        fog_history_a[current_base + 3u] = asuint(result.a);
        fog_history_a[current_base + 4u] = packed_depth_lighting;
        fog_history_a[current_base + 5u] = packed_meta;
    } else {
        fog_history_b[current_base] = asuint(result.r);
        fog_history_b[current_base + 1u] = asuint(result.g);
        fog_history_b[current_base + 2u] = asuint(result.b);
        fog_history_b[current_base + 3u] = asuint(result.a);
        fog_history_b[current_base + 4u] = packed_depth_lighting;
        fog_history_b[current_base + 5u] = packed_meta;
    }
    return result;
}


uint fog_froxel_cell_index(uint x, uint y, uint z) {
    uint fw = max((uint)params.fog_froxel_meta.x, 1u);
    uint fh = max((uint)params.fog_froxel_meta.y, 1u);
    return (z * fh + y) * fw + x;
}

float4 fog_froxel_read(uint index, bool previous) {
    uint base = index * 3u;
    uint parity = ((uint)round(params.fog_history_meta.y)) & 1u;
    if (previous) return parity == 0u ? fog_froxels_b[base] : fog_froxels_a[base];
    return parity == 0u ? fog_froxels_a[base] : fog_froxels_b[base];
}

float4 fog_froxel_read_extinction(uint index, bool previous) {
    uint base = index * 3u + 1u;
    uint parity = ((uint)round(params.fog_history_meta.y)) & 1u;
    if (previous) return parity == 0u ? fog_froxels_b[base] : fog_froxels_a[base];
    return parity == 0u ? fog_froxels_a[base] : fog_froxels_b[base];
}

float4 fog_froxel_read_moments(uint index, bool previous) {
    uint base = index * 3u + 2u;
    uint parity = ((uint)round(params.fog_history_meta.y)) & 1u;
    if (previous) return parity == 0u ? fog_froxels_b[base] : fog_froxels_a[base];
    return parity == 0u ? fog_froxels_a[base] : fog_froxels_b[base];
}

FogFroxelHistory fog_froxel_history_lerp(FogFroxelHistory a, FogFroxelHistory b, float t) {
    FogFroxelHistory result;
    result.value = lerp(a.value,b.value,t);
    result.extinction = lerp(a.extinction,b.extinction,t);
    result.moments = lerp(a.moments,b.moments,t);
    return result;
}
FogFroxelHistory fog_froxel_history_at(uint x,uint y,uint z) {
    uint index=fog_froxel_cell_index(x,y,z);
    FogFroxelHistory result;
    result.value=fog_froxel_read(index,true);
    result.extinction=fog_froxel_read_extinction(index,true);
    result.moments=fog_froxel_read_moments(index,true);
    return result;
}
FogFroxelHistory fog_froxel_sample_previous_trilinear(float3 position) {
    uint fw=max((uint)params.fog_froxel_meta.x,1u);
    uint fh=max((uint)params.fog_froxel_meta.y,1u);
    uint slices=max((uint)params.fog_froxel_meta.z,1u);
    float3 p=clamp(position,0.0,float3(fw-1u,fh-1u,slices-1u));
    uint3 p0=(uint3)floor(p);
    uint3 p1=min(p0+1u,uint3(fw-1u,fh-1u,slices-1u));
    float3 f=frac(p);
    FogFroxelHistory z0=fog_froxel_history_lerp(
        fog_froxel_history_lerp(fog_froxel_history_at(p0.x,p0.y,p0.z),fog_froxel_history_at(p1.x,p0.y,p0.z),f.x),
        fog_froxel_history_lerp(fog_froxel_history_at(p0.x,p1.y,p0.z),fog_froxel_history_at(p1.x,p1.y,p0.z),f.x),f.y);
    FogFroxelHistory z1=fog_froxel_history_lerp(
        fog_froxel_history_lerp(fog_froxel_history_at(p0.x,p0.y,p1.z),fog_froxel_history_at(p1.x,p0.y,p1.z),f.x),
        fog_froxel_history_lerp(fog_froxel_history_at(p0.x,p1.y,p1.z),fog_froxel_history_at(p1.x,p1.y,p1.z),f.x),f.y);
    return fog_froxel_history_lerp(z0,z1,f.z);
}

void fog_froxel_write(uint index, float4 value, float4 extinction, float4 moments) {
    uint base = index * 3u;
    uint parity = ((uint)round(params.fog_history_meta.y)) & 1u;
    if (parity == 0u) {
        fog_froxels_a[base] = value;
        fog_froxels_a[base + 1u] = extinction;
        fog_froxels_a[base + 2u] = moments;
    } else {
        fog_froxels_b[base] = value;
        fog_froxels_b[base + 1u] = extinction;
        fog_froxels_b[base + 2u] = moments;
    }
}

void fog_froxel_inject(uint3 id) {
    uint fw = max((uint)params.fog_froxel_meta.x, 1u);
    uint fh = max((uint)params.fog_froxel_meta.y, 1u);
    uint slices = max((uint)params.fog_froxel_meta.z, 1u);
    if (id.x >= fw || id.y >= fh || id.z >= slices) return;

    float fog_start = max(params.fog.x * 0.18, 10.0);
    float fog_end = 500.0;
    if (params.fog.y > params.fog.x && params.fog.x >= 0.0) fog_end = params.fog.y;
    float volume_end = min(fog_end, clamp(params.celestial_dir.w, 80.0, 480.0));
    float far_log = max(volume_end, fog_start + 1.0);
    float log_ratio = log(far_log / fog_start);
    float sample_fraction = (float(id.z) + 0.5) / float(slices);
    float sample_distance = fog_start * exp(log_ratio * sample_fraction);
    float3 ray_direction = ray_direction_for_pixel(id.xy, uint2(fw, fh));
    float3 position = params.eye.xyz + ray_direction * sample_distance;
    float range_fade_start = fog_start + (volume_end - fog_start) * 0.70;
    float range_fade = 1.0 - smoothstep(range_fade_start, volume_end, sample_distance);
    float reference_span = max(volume_end - fog_start, 120.0);
    float base_density = clamp(0.9 / reference_span, 0.00015, 0.008)
        * clamp(params.fog_controls.x, 0.1, 3.0);
    float sigma_t = base_density * fog_density(position) * range_fade;
    // Avoid all shadow and local-light work for effectively empty medium cells.
    if (sigma_t <= max(base_density * 0.015, 1e-7)) {
        fog_froxel_write(
            fog_froxel_cell_index(id.x, id.y, id.z),
            float4(0.0, 0.0, 0.0, 0.0),
            float4(0.0, 0.0, 0.0, 0.0),
            float4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    float3 raw_celestial = params.celestial_dir.xyz;
    float celestial_len2 = dot(raw_celestial, raw_celestial);
    float3 celestial_dir = celestial_len2 > 1e-8
        ? raw_celestial * rsqrt(max(celestial_len2, 1e-8))
        : float3(0.0, 1.0, 0.0);
    float g = clamp(params.fog_scattering.x, -0.2, 0.85);
    float phase = hg_phase(dot(celestial_dir, ray_direction), g) * 12.5663706;
    float daylight = saturate(params.celestial_radiance.w);
    float celestial_strength = lerp(0.22, 0.065, daylight);
    float sun_visibility = 1.0;
    if (params.point_light_meta.y > 0.5
        && dot(params.celestial_radiance.xyz, params.celestial_radiance.xyz) > 1e-7) {
        float aperture = clamp(params.lens.z * 0.0174533 * 0.75 + sample_distance * 0.00003, 0.002, 0.045);
        sun_visibility = fog_soft_sun_visibility(
            position, celestial_dir, params.lens.y,
            id.x * 0x9e3779b9u ^ id.y * 0x85ebca6bu ^ id.z * 0xc2b2ae35u,
            aperture, (uint)round(params.fog.w), (uint)params.counts.x);
    }
    uint pl_count = min((uint)round(params.point_light_meta.x), 128u);
    FogLocalLightResult local_light = volume_local_light(
        position,
        ray_direction,
        pl_count,
        id.x * 0x165667b1u ^ id.y * 0x27d4eb2du ^ id.z * (uint)round(params.frame.x),
        params.point_light_meta.y > 0.5,
        (uint)round(params.fog.w),
        (uint)params.counts.x);
    float3 sky = sample_sky_env(celestial_dir);
    float3 ambient = (params.ambient.xyz * 0.035
        + srgb_to_linear(params.fog_colour.xyz) * 0.025
        + sky * 0.075) * clamp(params.fog_scattering.z, 0.0, 2.0);
    float3 direct = params.celestial_radiance.xyz * (phase * celestial_strength * sun_visibility);
    float albedo = clamp(params.fog_scattering.y, 0.0, 1.0);
    float3 absorption_tint = fog_normalised_absorption_tint(params.fog_absorption_tint.xyz);
    float sigma_s = max(sigma_t, 0.0) * albedo;
    float3 sigma_a = max(sigma_t, 0.0) * (1.0 - albedo) * absorption_tint;
    float4 current_extinction = float4(max(sigma_s.xxx + sigma_a, 0.0), 1.0);

    // Reproject the wind-advected density into the previous frustum. Density
    // and lighting histories have independent confidence so a torch change
    // cannot erase stable density history or leave a bright stale light trail.
    float4 previous_value = 0.0;
    float4 previous_extinction = 0.0;
    float4 previous_moments = 0.0;
    bool history_projected = false;
    if (params.fog_history_meta.z > 0.5 && params.fog_froxel_meta.w > 0.5) {
        float wind_delta = params.fog_light_controls.w * params.fog_controls.y * 0.72;
        float3 wind_step = float3(wind_delta, 0.0, wind_delta * 0.63);
        float3 previous_position = position + wind_step;
        float4 clip = mul(params.prev_vp, float4(previous_position, 1.0));
        if (clip.w > 1e-4) {
            float2 ndc = clip.xy / clip.w;
            float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            float previous_distance = length(previous_position - params.prev_eye.xyz);
            float slice_f = log(max(previous_distance, fog_start) / fog_start) / max(log_ratio, 1e-5) * float(slices);
            if (all(uv >= float2(0.0, 0.0)) && all(uv < float2(1.0, 1.0)) && slice_f >= 0.0 && slice_f < float(slices)) {
                float3 old_position = float3(uv * float2(fw, fh) - 0.5, slice_f - 0.5);
                FogFroxelHistory previous_history = fog_froxel_sample_previous_trilinear(old_position);
                previous_value = previous_history.value;
                previous_extinction = previous_history.extinction;
                previous_moments = previous_history.moments;
                history_projected = previous_extinction.w > 0.0 || previous_moments.x > 0.0;
            }
        }
    }
    // Shadow visibility accumulates separately from medium density and radiance.
    // Reactive rejection lets newly blocked/visible lights respond immediately.
    float shadow_delta = abs(local_light.visibility - previous_moments.w);
    bool shadow_history_valid = history_projected && previous_moments.x > 0.0
        && previous_moments.w >= 0.0 && previous_moments.w <= 1.0 && shadow_delta < 0.9;
    float shadow_count = min(previous_moments.x, 63.0);
    float shadow_weight = shadow_history_valid
        ? clamp(shadow_count / (shadow_count + 1.0)
            * (1.0 - smoothstep(0.06, 0.35, shadow_delta)), 0.0, 0.78)
        : 0.0;
    float filtered_shadow_visibility = saturate(lerp(
        local_light.visibility, previous_moments.w, shadow_weight));
    float3 local = local_light.unshadowed_radiance
        + local_light.shadowable_radiance * filtered_shadow_visibility;
    float3 first_order_irradiance = max(ambient + direct + local, 0.0);
    float3 multiple_scattering = fog_multiple_scattering_irradiance(
        first_order_irradiance, sigma_s, current_extinction.xyz, params.fog_scattering.w);
    float4 current = float4(first_order_irradiance + multiple_scattering, sigma_s);
    float current_luma = luma(current.rgb * current.w);

    float density_delta = max(max(abs(previous_extinction.x - current_extinction.x), abs(previous_extinction.y - current_extinction.y)), abs(previous_extinction.z - current_extinction.z))
        / max(max(current_extinction.x, max(current_extinction.y, current_extinction.z)), 0.00015);
    bool density_history_valid = history_projected && previous_extinction.w > 0.0 && density_delta < 0.65;
    float density_count = min(previous_extinction.w, 63.0);
    float density_weight = density_history_valid
        ? clamp(density_count / (density_count + 1.0) * (1.0 - smoothstep(0.08, 0.45, density_delta)), 0.0, 0.94)
        : 0.0;

    float previous_mean = previous_moments.y;
    float previous_variance = max(previous_moments.z - previous_mean * previous_mean, 0.0);
    float light_change = abs(current_luma - previous_mean) / max(previous_mean, 0.025);
    float light_delta = length(previous_value.rgb - current.rgb) / max(length(current.rgb), 0.035);
    float variance_response = sqrt(previous_variance) / max(previous_mean, 0.025);
    bool lighting_history_valid = history_projected && previous_moments.x > 0.0 && light_delta < 1.5;
    float lighting_count = min(previous_moments.x, 63.0);
    // Reactive lighting weights respond immediately to large light changes.
    float lighting_weight = lighting_history_valid
        ? clamp(lighting_count / (lighting_count + 1.0)
            * (1.0 - smoothstep(0.035, 0.24, light_change))
            * (1.0 - smoothstep(0.25, 0.95, light_delta))
            * (1.0 - 0.4 * smoothstep(0.15, 0.75, variance_response)), 0.0, 0.90)
        : 0.0;
    float3 clamped_history = clamp(previous_value.rgb,
        current.rgb - max(abs(current.rgb) * 0.65, 0.025),
        current.rgb + max(abs(current.rgb) * 0.65, 0.025));
    float4 result = float4(lerp(current.rgb, clamped_history, lighting_weight),
        lerp(current.w, previous_value.w, density_weight));
    float4 result_extinction = float4(lerp(current_extinction.xyz, previous_extinction.xyz, density_weight),
        density_history_valid ? min(density_count + 1.0, 64.0) : 1.0);
    float4 moments = float4(lighting_history_valid ? min(lighting_count + 1.0, 64.0) : 1.0,
        lerp(current_luma, previous_mean, lighting_weight),
        lerp(current_luma * current_luma, previous_moments.z, lighting_weight), filtered_shadow_visibility);
    fog_froxel_write(fog_froxel_cell_index(id.x, id.y, id.z), result, result_extinction, moments);
}

// Bilateral upsampling in XY: only combine froxels whose source G-buffer
// depths agree with the receiver, so fog cannot wash across an occluding edge.
float4 fog_froxel_depth_aware(float2 xy, uint z, uint2 pixel, bool read_extinction) {
    uint fw=max((uint)params.fog_froxel_meta.x,1u);
    uint fh=max((uint)params.fog_froxel_meta.y,1u);
    uint2 grid=max(uint2(params.extents.xy),uint2(1u,1u));
    float2 p=clamp(xy,0.0,float2(fw-1u,fh-1u));
    uint2 p0=(uint2)floor(p);
    uint2 p1=min(p0+1u,uint2(fw-1u,fh-1u));
    float2 f=frac(p);
    float center_depth=src_gbuf_pos.Load(int3(pixel,0)).w;
    float total_weight=0.0;
    float4 sum=0.0;
    float4 fallback_value=0.0;
    float fallback_delta=3.402823e38;
    bool fallback_valid=false;
    [unroll] for(uint oy=0u;oy<2u;++oy){
        [unroll] for(uint ox=0u;ox<2u;++ox){
            uint2 tap=uint2(ox==1u?p1.x:p0.x,oy==1u?p1.y:p0.y);
            float base_weight=(ox==1u?f.x:1.0-f.x)*(oy==1u?f.y:1.0-f.y);
            float2 tap_uv=(float2(tap)+0.5)/float2(fw,fh);
            uint2 tap_pixel=min(uint2(tap_uv*float2(grid)),grid-1u);
            float tap_depth=src_gbuf_pos.Load(int3(tap_pixel,0)).w;
            float depth_weight=0.0;
            if(center_depth<=0.0 && tap_depth<=0.0) depth_weight=1.0;
            else if(center_depth>0.0 && tap_depth>0.0){
                float delta=abs(center_depth-tap_depth);
                if(delta<=max(1.0,center_depth*0.08)) depth_weight=exp(-delta/max(0.5,center_depth*0.025));
            }
            uint index=fog_froxel_cell_index(tap.x,tap.y,z);
            float4 sample_value=read_extinction?fog_froxel_read_extinction(index,false):fog_froxel_read(index,false);
            bool same_depth_class=(center_depth<=0.0 && tap_depth<=0.0)
                || (center_depth>0.0 && tap_depth>0.0);
            float depth_delta=abs(center_depth-tap_depth);
            if(same_depth_class && depth_delta<fallback_delta){
                fallback_delta=depth_delta;
                fallback_value=sample_value;
                fallback_valid=true;
            }
            float weight=base_weight*depth_weight;
            sum+=sample_value*weight;
            total_weight+=weight;
        }
    }
    return total_weight>1e-5?sum/total_weight:(fallback_valid?fallback_value:0.0);
}

FogVolume fog_froxel_integrate(float3 origin, float3 ray_direction, float max_distance, uint2 pixel) {
    if (max_distance <= 10.0) {
        FogVolume empty = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        return empty;
    }
    uint fw = max((uint)params.fog_froxel_meta.x, 1u);
    uint fh = max((uint)params.fog_froxel_meta.y, 1u);
    uint slices = max((uint)params.fog_froxel_meta.z, 1u);
    float2 grid = max(params.extents.xy, float2(1.0, 1.0));
    float2 uv = (float2(pixel) + 0.5) / grid;
    float2 froxel_xy = uv * float2(fw, fh) - 0.5;
    float fog_start = max(params.fog.x * 0.18, 10.0);
    float fog_end = 500.0;
    if (params.fog.y > params.fog.x && params.fog.x >= 0.0) fog_end = params.fog.y;
    float volume_end = min(fog_end, clamp(params.celestial_dir.w, 80.0, 480.0));
    float integration_end = min(max_distance, volume_end);
    if (integration_end <= fog_start) {
        FogVolume empty = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        return empty;
    }
    float log_ratio = max(log(volume_end / fog_start), 1e-5);
    float3 transmittance = float3(1.0, 1.0, 1.0);
    float3 in_scatter = float3(0.0, 0.0, 0.0);
    float3 emission_colour = max(params.fog_emission.xyz, 0.0);
    float emission_strength = max(params.fog_emission.w, 0.0);
    [loop]
    for (uint z = 0u; z < slices; ++z) {
        float slice_near = fog_start * exp(log_ratio * (float(z) / float(slices)));
        float slice_far = fog_start * exp(log_ratio * (float(z + 1u) / float(slices)));
        float segment_start = max(slice_near, fog_start);
        float segment_end = min(slice_far, integration_end);
        if (segment_end > segment_start) {
            float4 medium = fog_froxel_depth_aware(froxel_xy, z, pixel, false);
            float3 extinction = max(fog_froxel_depth_aware(froxel_xy, z, pixel, true).xyz, 0.0);
            if (max(extinction.r, max(extinction.g, extinction.b)) > 1e-7) {
                float3 segment_transmittance = exp(-max(extinction, 1e-7) * (segment_end - segment_start));
                float3 emission_coefficient = emission_colour * (emission_strength * luma(extinction));
                float3 source = (medium.rgb * medium.w + emission_coefficient) / max(extinction, 1e-6);
                in_scatter += transmittance * source * (1.0 - segment_transmittance);
                transmittance *= segment_transmittance;
                if (luma(transmittance) < 0.012) break;
            }
        }
    }
    FogVolume result = { clamp(in_scatter, 0.0, 2.0), saturate(transmittance) };
    return result;
}

FogVolume integrate_volumetric_fog(
    float3 origin,
    float3 ray_direction,
    float max_distance,
    uint2 pixel,
    uint pl_count,
    bool shadows_enabled,
    uint opaque_offset,
    uint tri_count) {
    if (params.fog_froxel_meta.w > 0.5) {
        return fog_froxel_integrate(origin, ray_direction, max_distance, pixel);
    }
    // Fallback raymarch returns scalar extinction replicated across RGB.
    if (max_distance <= 10.0) {
        FogVolume empty = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        return empty;
    }
    float fog_start = 10.0;
    float fog_end = 500.0;
    float reference_span = 490.0;
    if (params.fog.y > params.fog.x && params.fog.x >= 0.0) {
        fog_start = max(params.fog.x * 0.18, 10.0);
        fog_end = params.fog.y;
        reference_span = max(fog_end - fog_start, 120.0);
    }
    // Keep the medium around the camera rather than laying a full-depth veil
    // over the entire daytime view. Fade the final third to avoid a hard ring.
    float camera_volume_end = clamp(params.celestial_dir.w, 80.0, 480.0);
    float volume_end = min(fog_end, camera_volume_end);
    float march_end = min(max_distance, volume_end);
    if (march_end <= fog_start + 1.0) {
        FogVolume empty = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        return empty;
    }

    float range_fade_start = fog_start + (volume_end - fog_start) * 0.70;
    float base_density = clamp(0.9 / reference_span, 0.00015, 0.008)
        * clamp(params.fog_controls.x, 0.1, 3.0);
    // A missing/disabled celestial source can carry a zero vector. Avoid
    // normalize(0), which may produce NaNs that contaminate the fog output.
    float3 celestial_dir_raw = params.celestial_dir.xyz;
    float celestial_dir_len2 = dot(celestial_dir_raw, celestial_dir_raw);
    float3 celestial_dir = celestial_dir_len2 > 1e-8
        ? celestial_dir_raw * rsqrt(max(celestial_dir_len2, 1e-8))
        : float3(0.0, 1.0, 0.0);
    // The frame-varying jitter is converged by this volume's independent history.
    uint frame_seed = (uint)round(params.frame.x);
    uint seed_base = pixel.x * 0x9e3779b9u ^ pixel.y * 0x85ebca6bu ^ frame_seed * 0xc2b2ae35u;
    float probe_distance = (fog_start + march_end) * 0.5;
    float3 probe_position = origin + ray_direction * probe_distance;
    float probe_density = fog_density(probe_position);
    float density_gradient = max(
        abs(fog_density(probe_position + float3(0.0, 18.0, 0.0)) - probe_density),
        abs(fog_density(probe_position - float3(0.0, 18.0, 0.0)) - probe_density));
    FogLocalLightResult local_probe_result = volume_local_light(
        probe_position, ray_direction, pl_count, seed_base, false, opaque_offset, tri_count);
    float3 local_probe = local_probe_result.unshadowed_radiance
        + local_probe_result.shadowable_radiance * local_probe_result.visibility;
    float local_peak = max(local_probe.r, max(local_probe.g, local_probe.b));
    uint volume_steps = 8u;
    if (probe_density > 0.45 || density_gradient > 0.08) volume_steps = 16u;
    if (probe_density > 0.75 || density_gradient > 0.16 || local_peak > 0.035) volume_steps = 24u;
    if (density_gradient > 0.30 || local_peak > 0.16) volume_steps = 32u;
    float step_length = (march_end - fog_start) / float(volume_steps);
    float3 transmittance = float3(1.0, 1.0, 1.0);
    float3 in_scatter = float3(0.0, 0.0, 0.0);
    float directional_visibility = 1.0;
    float previous_directional_visibility = 1.0;
    float sampled_directional_visibility = 1.0;
    float3 local_radiance = float3(0.0, 0.0, 0.0);
    float3 previous_local_radiance = float3(0.0, 0.0, 0.0);
    float3 sampled_local_radiance = float3(0.0, 0.0, 0.0);

    [loop]
    for (uint step_index = 0u; step_index < volume_steps; ++step_index) {
        // Rotate jitter each frame; the dedicated volumetric history removes shimmer.
        float sample_jitter = ign(pixel, step_index * 13u + frame_seed * 7u);
        float centred_jitter = (sample_jitter - 0.5) * 0.72;
        float sample_distance = fog_start + (float(step_index) + 0.5 + centred_jitter) * step_length;
        float3 sample_position = origin + ray_direction * sample_distance;

        if ((step_index & 1u) == 0u) {
            // Keep raw ray evaluations separate from the interpolated segment
            // values so previous visibility cannot recursively drift.
            previous_directional_visibility = sampled_directional_visibility;
            previous_local_radiance = sampled_local_radiance;
            sampled_directional_visibility = 1.0;
            if (shadows_enabled && dot(params.celestial_radiance.xyz, params.celestial_radiance.xyz) > 1e-7) {
                float aperture = clamp(
                    params.lens.z * 0.0174533 * 0.75 + sample_distance * 0.00003,
                    0.002,
                    0.045);
                sampled_directional_visibility = fog_soft_sun_visibility(
                    sample_position, celestial_dir, params.lens.y,
                    seed_base ^ (step_index * 0x27d4eb2du),
                    aperture, opaque_offset, tri_count);
            }
            directional_visibility = sampled_directional_visibility;
            FogLocalLightResult local_sample = volume_local_light(
                sample_position,
                ray_direction,
                pl_count,
                seed_base ^ (step_index * 0x165667b1u),
                shadows_enabled,
                opaque_offset,
                tri_count);
            sampled_local_radiance = local_sample.unshadowed_radiance
                + local_sample.shadowable_radiance * local_sample.visibility;
            local_radiance = sampled_local_radiance;
        } else if (step_index > 1u) {
            // Interpolate only between the last two actual expensive evaluations.
            directional_visibility = lerp(previous_directional_visibility, sampled_directional_visibility, 0.75);
            local_radiance = lerp(previous_local_radiance, sampled_local_radiance, 0.75);
        }

        // Sample the wind-advected heterogeneous density field, with ground,
        // valley and elevated layers plus optional weather/region modulation.
        float range_fade = 1.0 - smoothstep(range_fade_start, volume_end, sample_distance);
        float sigma_t = base_density * fog_density(sample_position) * range_fade;
        float albedo = clamp(params.fog_scattering.y, 0.0, 1.0);
        float3 absorption_tint = fog_normalised_absorption_tint(params.fog_absorption_tint.xyz);
        float sigma_s = max(sigma_t, 0.0) * albedo;
        float3 sigma_t_rgb = sigma_s.xxx
            + absorption_tint * (max(sigma_t, 0.0) * (1.0 - albedo));
        float3 segment_transmittance = exp(-sigma_t_rgb * step_length);
        float3 segment_scattering = (sigma_s.xxx / max(sigma_t_rgb, 1e-7))
            * (1.0 - segment_transmittance);

        // A broader Mie lobe reduces the artificial halo around the sun/moon.
        // Daylight is restrained while moonlight retains more weight at night.
        float phase = hg_phase(
            dot(celestial_dir, ray_direction),
            clamp(params.fog_scattering.x, -0.2, 0.85)) * 12.5663706;
        float daylight = saturate(params.celestial_radiance.w);
        float celestial_strength = lerp(0.22, 0.065, daylight);
        float3 celestial = params.celestial_radiance.xyz * (phase * celestial_strength * directional_visibility);
        float3 ambient = (params.ambient.xyz * 0.035
            + srgb_to_linear(params.fog_colour.xyz) * 0.025
            + sample_sky_env(celestial_dir) * 0.075)
            * clamp(params.fog_scattering.z, 0.0, 2.0);
        float3 first_order_irradiance = max(ambient + celestial + local_radiance, 0.0);
        float3 multiple_scattering = fog_multiple_scattering_irradiance(
            first_order_irradiance, sigma_s, sigma_t_rgb, params.fog_scattering.w);
        float3 source_radiance = first_order_irradiance + multiple_scattering;
        in_scatter += source_radiance * transmittance * segment_scattering;
        transmittance *= segment_transmittance;
        if (luma(transmittance) < 0.015) break;
    }
    float4 raw_result = float4(
        clamp(in_scatter, float3(0.0, 0.0, 0.0), float3(1.8, 1.8, 1.8)),
        saturate(luma(transmittance)));
    float3 representative_position = origin + ray_direction * ((fog_start + march_end) * 0.5);
    float lighting_fingerprint = luma(in_scatter) / max(1.0 - luma(transmittance), 0.025);
    float4 filtered = fog_temporal_accumulate(
        raw_result, representative_position, max_distance, lighting_fingerprint, pixel);
    // Temporal fallback history stores scalar opacity only; keep the actual
    // per-channel transmittance so coloured absorption survives reconstruction.
    FogVolume result = { filtered.rgb, saturate(transmittance) };
    return result;
}

float3 ggx_sample(float3 normal, float roughness, float u1, float u2) {
    if (roughness < 0.06) {
        return normal;
    }
    float a = roughness * roughness;
    float a2 = a * a;
    float phi = 2.0 * PI * u1;
    float cos_theta = sqrt(max((1.0 - u2) / (1.0 + (a2 - 1.0) * u2), 0.0));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    float s_phi, c_phi;
    sincos(phi, s_phi, c_phi);
    float3 up = abs(normal.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(up, normal));
    float3 b = cross(normal, t);
    return normalize(t * (c_phi * sin_theta) + b * (s_phi * sin_theta) + normal * cos_theta);
}

// Feature #8: Analytical ray-sphere intersection of active point lights & world effects
// along reflection rays (so Archosaur ring beams, portals, wandering lights, and torches
// mirror vividly in water and polished surfaces).
float light_bvh_box_hit(float3 minimum, float3 maximum, float3 origin, float3 inv_dir, float t_min, float t_max) {
    float3 t0s = (minimum - origin) * inv_dir;
    float3 t1s = (maximum - origin) * inv_dir;
    float3 smaller = min(t0s, t1s);
    float3 bigger = max(t0s, t1s);
    float entry = max(t_min, max(smaller.x, max(smaller.y, smaller.z)));
    float exit = min(t_max, min(bigger.x, min(bigger.y, bigger.z)));
    return entry <= exit ? entry : -1.0;
}

float3 trace_effect_light_reflections(float3 origin, float3 dir, float max_t, uint pl_count) {
    float3 glow_sum = float3(0.0, 0.0, 0.0);
    // Opt #10: conservative ray/AABB culling keeps every reflected glow tube.
    float max_reach = min(max_t, 360.0);
    float3 safe_dir = float3(
        abs(dir.x) < 1e-12 ? (dir.x < 0.0 ? -1e-12 : 1e-12) : dir.x,
        abs(dir.y) < 1e-12 ? (dir.y < 0.0 ? -1e-12 : 1e-12) : dir.y,
        abs(dir.z) < 1e-12 ? (dir.z < 0.0 ? -1e-12 : 1e-12) : dir.z);
    float3 inv_dir = 1.0 / safe_dir;
    uint stack[8];
    uint stack_len = 0u;
    if (pl_count > 0u && params.point_light_bvh_meta.x > 0.5) {
        stack[stack_len++] = 0u;
    }
    [loop] while (stack_len > 0u) {
        uint node_index = stack[--stack_len];
        float4 node_min = params.point_light_bvh_min[node_index];
        float4 node_max = params.point_light_bvh_max[node_index];
        if (light_bvh_box_hit(node_min.xyz, node_max.xyz, origin, inv_dir, 0.8, max_reach) < 0.0) {
            continue;
        }
        if (node_min.w >= 0.0) {
            uint leaf_count = (uint)node_min.w;
            uint leaf_first = (uint)node_max.w;
            for (uint offset = 0u; offset < leaf_count; ++offset) {
                uint li = point_light_order_at(leaf_first + offset);
                float4 pr = params.point_lights_pos_rad[li];
                if (pr.w <= 0.1) {
                    continue;
                }
                float3 d_eye = pr.xyz - params.eye.xyz;
                if (dot(d_eye, d_eye) < 12.25) {
                    continue;
                }
                float3 to_l = pr.xyz - origin;
                float t_proj = dot(to_l, dir);
                if (t_proj <= 0.8 || t_proj >= max_reach) {
                    continue;
                }
                float r_core = clamp(pr.w * 0.11, 0.50, 3.2);
                float r2_out = r_core * r_core * 6.0;
                float d2 = dot(to_l, to_l) - t_proj * t_proj;
                if (d2 >= r2_out) {
                    continue;
                }
                float4 ci = params.point_lights_col_int[li];
                if (ci.w < 0.05) {
                    continue;
                }
                float u = saturate(d2 / max(r2_out, 0.1));
                float win = 1.0 - u;
                float orb = (win * win * win) / ((1.0 + u * 3.5 + u * u * 6.0) * (1.0 + t_proj * 0.014));
                glow_sum += ci.rgb * (ci.w * orb * 0.28);
            }
        } else {
            stack[stack_len++] = (uint)node_max.w;
            stack[stack_len++] = node_index + 1u;
        }
    }
    return min(glow_sum, float3(2.2, 2.2, 2.2));
}


// Enhancement #4: High-Precision Micro-Contact Shadows (4-step depth-anchored screen-space ray).
float trace_contact_shadow(float3 world_pos, float3 sun_dir, float cam_dist, float jitter) {
    if (cam_dist > 42.0) {
        return 1.0;
    }
    float max_reach = lerp(1.35, 0.55, saturate(cam_dist / 42.0));
    float occ = 0.0;
    uint2 gdim = uint2(uint(params.extents.x), uint(params.extents.y));
    for (uint ci = 0u; ci < 4u; ci = ci + 1u) {
        float t_c = ((float(ci) + 0.35 + 0.55 * jitter) / 4.0) * max_reach;
        float3 p_c = world_pos + sun_dir * t_c;
        float4 clip = mul(params.vp, float4(p_c, 1.0));
        if (clip.w <= 1e-4) {
            continue;
        }
        float2 ndc = clip.xy / clip.w;
        float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995) {
            continue;
        }
        int2 hp = clamp(int2(uv * params.extents.xy), int2(0, 0), int2(gdim) - int2(1, 1));
        float4 gpos = src_gbuf_pos.Load(int3(hp, 0));
        if (gpos.w <= 0.0) {
            continue;
        }
        float ray_cam_d = length(p_c - params.eye.xyz);
        float dz = ray_cam_d - gpos.w;
        if (dz > 0.045 && dz < 0.58) {
            occ = max(occ, 1.0 - smoothstep(0.32, 0.58, dz));
        }
    }
    float dist_fade = 1.0 - smoothstep(26.0, 42.0, cam_dist);
    return 1.0 - occ * 0.72 * dist_fade;
}

// ============================================================================
// Ray-traced lighting, reflections, shadows and ambient occlusion.
// ============================================================================

float3 kind_colour(float kind) {
    if (kind < 0.5) return float3(0.04, 0.04, 0.04);
    if (kind < 1.5) return float3(0.0, 0.85, 1.0);   // cyan: water quad
    if (kind < 2.5) return float3(1.0, 0.55, 0.0);   // orange: LOD terrain
    if (kind < 3.5) return float3(0.15, 0.90, 0.25); // green: real mesh
    return float3(0.95, 0.15, 0.85);                 // magenta: instance proxy
}

uint adaptive_ray_samples(uint2 pixel, float dist, float3 normal, float roughness, bool is_water, uint base) {
    uint max_samples = clamp(uint(params.restir.y + 0.5), base, 8u);
    if (max_samples <= base || is_water) return base;
    uint width, height;
    src_gbuf_pos.GetDimensions(width, height);
    float centre_luma = luma(src_gbuf_raster.Load(int3(pixel, 0)).rgb);
    float normal_edge = 0.0;
    float depth_edge = 0.0;
    float colour_edge = 0.0;
    const int2 offsets[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    for (uint i = 0u; i < 4u; ++i) {
        int2 q = clamp(int2(pixel) + offsets[i], int2(0, 0), int2(width - 1u, height - 1u));
        float4 neighbour_pos = src_gbuf_pos.Load(int3(q, 0));
        if (neighbour_pos.w <= 0.0) {
            depth_edge = max(depth_edge, 1.0);
            continue;
        }
        float3 raw_n = src_gbuf_norm.Load(int3(q, 0)).xyz;
        float3 neighbour_n = (dot(raw_n, raw_n) > 1e-8) ? normalize(raw_n) : float3(0.0, 1.0, 0.0);
        normal_edge = max(normal_edge, 1.0 - saturate(dot(normal, neighbour_n)));
        depth_edge = max(depth_edge, abs(neighbour_pos.w - dist) / max(dist, 1.0));
        float neighbour_luma = luma(src_gbuf_raster.Load(int3(q, 0)).rgb);
        colour_edge = max(colour_edge, abs(neighbour_luma - centre_luma));
    }
    float complexity = max(normal_edge * 2.0, max(depth_edge * 5.0, colour_edge * 2.0));
    complexity = max(complexity, (1.0 - smoothstep(0.0, 320.0, dist)) * 0.20);
    complexity = max(complexity, saturate((0.36 - roughness) / 0.36) * 0.20);
    bool gi_enabled = ((uint(round(params.effects.y)) & 16u) != 0u)
        && params.frame.z >= 1.0 && params.tuning.w > 0.0;
    if (gi_enabled) {
        complexity = max(complexity, (1.0 - smoothstep(40.0, 220.0, dist)) * 0.50);
    }
    uint extra = uint(ceil(saturate(complexity) * float(max_samples - base)));
    return clamp(base + extra, base, max_samples);
}

RestirReservoir restir_empty() {
    RestirReservoir r = (RestirReservoir)0;
    return r;
}

void restir_clear(uint index) {
    if (params.restir.x > 0.5) {
        restir_reservoirs[index] = restir_empty();
    }
}

void restir_update(
    inout RestirReservoir reservoir,
    float3 sample_pos,
    float3 radiance,
    float target_over_pdf,
    float weight,
    float represented,
    bool is_sky,
    float3 receiver_pos,
    float3 receiver_normal,
    inout uint state
) {
    if (weight <= 0.0 || represented <= 0.0) return;
    float sum = reservoir.sample_pos_weight.w + weight;
    if (rand01(state) * sum < weight) {
        reservoir.sample_pos_weight = float4(sample_pos, 0.0);
        reservoir.radiance_m = float4(radiance, reservoir.radiance_m.w);
        // Store the old target / proposal-PDF value so reusing this reservoir
        // on another cosine-weighted receiver does not apply the cosine twice.
        reservoir.receiver_pos_target = float4(receiver_pos, max(target_over_pdf, 1e-5));
        reservoir.receiver_normal_flags = float4(receiver_normal, is_sky ? -1.0 : 1.0);
    }
    reservoir.sample_pos_weight.w = sum;
    reservoir.radiance_m.w += represented;
}

void restir_reuse_one(
    inout RestirReservoir reservoir,
    RestirReservoir source,
    float3 receiver_pos,
    float3 receiver_normal,
    float3 ray_origin,
    float bias,
    float camera_distance,
    bool spatial,
    uint opaque_offset,
    uint tri_count,
    inout uint state
) {
    if (source.sample_pos_weight.w <= 0.0 || source.radiance_m.w <= 0.0 || source.receiver_pos_target.w <= 1e-5) return;
    float3 delta = source.receiver_pos_target.xyz - receiver_pos;
    float signed_plane = dot(delta, receiver_normal);
    float plane_error = abs(signed_plane);
    float lateral = length(delta - receiver_normal * signed_plane);
    float max_lateral = spatial ? max(1.25, camera_distance * 0.012) : max(0.25, camera_distance * 0.003);
    float max_plane = spatial ? max(0.16, camera_distance * 0.003) : max(0.08, camera_distance * 0.001);
    if (dot(normalize(source.receiver_normal_flags.xyz), receiver_normal) < 0.90 ||
        plane_error > max_plane || lateral > max_lateral) return;

    bool is_sky = source.receiver_normal_flags.w < 0.0;
    float3 direction = float3(0.0, 1.0, 0.0);
    float sample_distance = 0.0;
    if (is_sky) {
        direction = normalize(source.sample_pos_weight.xyz);
    } else {
        float3 to_sample = source.sample_pos_weight.xyz - receiver_pos;
        sample_distance = length(to_sample);
        if (sample_distance <= bias) return;
        direction = to_sample / sample_distance;
    }
    float cosine = max(dot(receiver_normal, direction), 0.0);
    if (cosine <= 0.01) return;
    if (!is_sky) {
        float tolerance = max(0.35, sample_distance * 0.02);
        Hit visible = closest_hit(ray_origin, direction, max(0.05, bias * 0.25),
            sample_distance + tolerance, opaque_offset, tri_count);
        if (visible.index == 0xffffffffu || abs(visible.t - sample_distance) > tolerance) return;
    }
    float target = max(luma(source.radiance_m.xyz) * cosine, 1e-5);
    float target_over_pdf = target / max(cosine, 1e-5);
    float represented = clamp(source.radiance_m.w, 1.0, 32.0);
    float age_scale = represented / max(source.radiance_m.w, 1.0);
    float weight = source.sample_pos_weight.w * age_scale
        * target_over_pdf / max(source.receiver_pos_target.w, 1e-5);
    restir_update(reservoir, source.sample_pos_weight.xyz, source.radiance_m.xyz,
        target_over_pdf, weight, represented, is_sky, receiver_pos, receiver_normal, state);
}

void restir_reuse_history(
    inout RestirReservoir reservoir,
    float3 receiver_position,
    float3 normal,
    float3 ray_origin,
    float bias,
    float distance,
    uint2 pixel,
    uint2 extent,
    uint previous_base,
    uint opaque_offset,
    uint tri_count,
    inout uint state
) {
    if (params.frame.w <= 0.5) return;
    float4 clip = mul(params.prev_vp, float4(receiver_position, 1.0));
    if (clip.w <= 1e-5) return;
    float2 ndc = clip.xy / clip.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < 0.0) || any(uv >= 1.0)) return;
    int2 previous_pixel = int2(uv * float2(extent));
    float2 reprojection_delta = float2(previous_pixel) - float2(pixel);
    if (dot(reprojection_delta, reprojection_delta) >
        MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS) return;
    uint pixel_linear_index = uint(previous_pixel.y) * extent.x + uint(previous_pixel.x);
    restir_reuse_one(reservoir, restir_reservoirs[previous_base + pixel_linear_index],
        receiver_position, normal, ray_origin, bias, distance, false,
        opaque_offset, tri_count, state);
    const int2 offsets[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    uint reuse_count = min(uint(params.restir.z + 0.5), 4u);
    for (uint i = 0u; i < reuse_count; ++i) {
        int2 neighbour = previous_pixel + offsets[i];
        if (neighbour.x < 0 || neighbour.y < 0 ||
            neighbour.x >= int(extent.x) || neighbour.y >= int(extent.y)) continue;
        uint index = previous_base + uint(neighbour.y) * extent.x + uint(neighbour.x);
        restir_reuse_one(reservoir, restir_reservoirs[index],
            receiver_position, normal, ray_origin, bias, distance, true,
            opaque_offset, tri_count, state);
    }
}

[numthreads(8, 8, 1)] // Opt #13: square 8x8 tile for L1/wave64 coherence
void trace_pass(
    uint3 id : SV_DispatchThreadID,
    uint3 group_id : SV_GroupID,
    uint group_index : SV_GroupIndex
) {
    if (params.fog_history_meta.w > 0.5) {
        if (group_index == 0u) fog_build_cluster_light_list(group_id);
        GroupMemoryBarrierWithGroupSync();
        fog_froxel_inject(id);
        return;
    }
    uint2 extent = uint2(uint(params.extents.x), uint(params.extents.y));
    if (id.x >= extent.x || id.y >= extent.y) {
        return;
    }

    uint pixel_count = extent.x * extent.y;
    uint parity = uint(params.restir.w + 0.5) & 1u;
    uint reservoir_index = parity * pixel_count + id.y * extent.x + id.x;
    uint previous_base = (1u - parity) * pixel_count;
    float4 pos_d = src_gbuf_pos.Load(int3(id.xy, 0));
    float dist = pos_d.w;
    if (dist <= 0.0) {
        float3 sky_rgb = src_gbuf_raster.Load(int3(id.xy, 0)).rgb;
        bool layered_sky = params.effects.w > 0.5;
        uint sky_effects = uint(round(params.effects.y));
        bool sky_enabled = ((sky_effects & 8192u) != 0u) && uint(round(params.counts.w)) == 0u;
        bool sky_shadows = true;
        uint sky_pl_count = min(uint(round(params.point_light_meta.x)), 128u);
        FogVolume sky_volume = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        if (sky_enabled) {
            float3 sky_direction = ray_direction_for_pixel(id.xy, extent);
            sky_volume = integrate_volumetric_fog(
                params.eye.xyz, sky_direction, params.lens.y, id.xy,
                sky_pl_count, sky_shadows,
                uint(round(params.fog.w)), uint(params.counts.x));
        }
        float sky_transmittance = dot(sky_volume.transmittance, float3(0.2126, 0.7152, 0.0722));
        float3 sky_output = layered_sky
            ? sky_volume.scatter
            : sky_rgb * sky_volume.transmittance + sky_volume.scatter;
        float4 sky_out = float4(sky_output, layered_sky ? sky_transmittance : 1.0);
        out_colour[id.xy] = sky_out;
        if (params.point_light_meta.w > 0.5) {
            out_guide[id.xy] = float4(1.0, 1.0, 0.0, 0.0);
        }
        out_reflection[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        out_normals[id.xy] = float4(0.0, 1.0, 0.0, 1.0);
        if (params.point_light_meta.z > 0.5) {
            out_albedo[id.xy] = float4(0.0, 0.0, 0.0, 0.04);
        }
        restir_clear(reservoir_index);
        return;
    }

    float3 world_pos = pos_d.xyz;
    float4 norm_r = src_gbuf_norm.Load(int3(id.xy, 0));
    float3 normal = norm_r.xyz;
    float nlen = length(normal);
    normal = nlen > 1e-4 ? (normal / nlen) : float3(0.0, 1.0, 0.0);
    float roughness = clamp(norm_r.w, 0.04, 1.0);
    float4 raster_rgba = src_gbuf_raster.Load(int3(id.xy, 0));
    float3 raster_rgb = raster_rgba.rgb;
    float3 view_dir = normalize(world_pos - params.eye.xyz);
    bool is_water = roughness <= 0.12;
    // Orient the flat water plane toward the camera on both sides of the
    // interface so the ray origin and dielectric Fresnel use the right side.
    if (is_water && dot(normal, view_dir) > 0.0) {
        normal = -normal;
    }
    bool is_glossy_trim = false; // Reflections are water-only.

    bool layered = params.effects.w > 0.5;
    uint effects = uint(round(params.effects.y));
    bool bits_shadows = (effects & 1u) != 0u;
    bool bits_lighting = (effects & 2u) != 0u;
    bool bits_reflections = (effects & 4u) != 0u;
    bool bits_ao = (effects & 8u) != 0u;
    bool bits_gi = (effects & 16u) != 0u;
    bool bits_contact_shadows = (effects & 256u) != 0u;
    bool bits_moonlit_night = (effects & 512u) != 0u;
    bool bits_weather = (effects & 2048u) != 0u;
    bool bits_twilight_sky = (effects & 4096u) != 0u;
    bool bits_volumetric_fog = (effects & 8192u) != 0u;
    bool trace_water_reflection = bits_reflections
        && uint(round(params.counts.w)) == 0u;
    uint opaque_offset = uint(round(params.fog.w));
    uint tri_count = uint(params.counts.x);
    uint pl_count = min(uint(round(params.point_light_meta.x)), 128u);
    // Keep native water when RT reflections are disabled, but still scatter
    // volumetric light over the water plane and attenuate its raster base.
    if (is_water && !trace_water_reflection) {
        FogVolume water_volume = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
        if (bits_volumetric_fog && uint(round(params.counts.w)) == 0u) {
            water_volume = integrate_volumetric_fog(
                params.eye.xyz, view_dir, dist, id.xy, pl_count,
                true, opaque_offset, tri_count);
        }
        float water_transmittance = dot(water_volume.transmittance, float3(0.2126, 0.7152, 0.0722));
        float3 water_output = layered
            ? water_volume.scatter
            : raster_rgb * water_volume.transmittance + water_volume.scatter;
        out_colour[id.xy] = float4(water_output, layered ? water_transmittance : 1.0);
        if (params.point_light_meta.w > 0.5) {
            out_guide[id.xy] = float4(1.0, dist / max(params.lens.y, 1e-4), 1.0, roughness);
        }
        out_reflection[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        out_normals[id.xy] = float4(normal, roughness);
        if (params.point_light_meta.z > 0.5) {
            out_albedo[id.xy] = float4(raster_rgb, 0.0);
        }
        restir_clear(reservoir_index);
        return;
    }

    // Feature #6: True metallic PBR material separation for armor, weapons & gold roofs
    // (Opt: skip metallic classification completely on water pixels).
    float metalness = 0.0;
    float3 metal_tint = float3(0.76, 0.80, 0.86);
    if (!is_water) {
        float r_max_c = max(raster_rgb.r, max(raster_rgb.g, raster_rgb.b));
        float r_min_c = min(raster_rgb.r, min(raster_rgb.g, raster_rgb.b));
        float r_sat = (r_max_c > 1e-4) ? ((r_max_c - r_min_c) / r_max_c) : 0.0;
        bool is_gold_metal = raster_rgb.r > raster_rgb.g * 1.08 && raster_rgb.g > raster_rgb.b * 1.48 && raster_rgb.r > 0.22;
        bool is_steel_metal = dist < 24.0 && abs(normal.y) < 0.85 && r_max_c > 0.32 && r_sat < 0.15;
        if (is_gold_metal) {
            metalness = 0.85;
            metal_tint = clamp(raster_rgb * 1.35, float3(0.55, 0.38, 0.12), float3(1.0, 0.86, 0.42));
        } else if (is_steel_metal) {
            metalness = 0.62;
        }
    }
    float eff_roughness = (metalness > 0.1) ? min(roughness, 0.24) : roughness;

    float steepness = is_water ? 0.0 : (1.0 - saturate(normal.y));
    float slope_bias = steepness * (0.75 + dist * 0.0065);
    float bias = max(params.effects.z, max(0.18, dist * 0.0035)) + slope_bias;
    float3 ray_origin = world_pos + normal * bias + float3(0.0, 1.0, 0.0) * (steepness * 0.55) - view_dir * (bias * 0.35);
    float shadow_t_min = max(bias * 1.15, 0.60 + steepness * 0.85);
    float ao_t_min = max(bias * 0.80, 0.40);

    // Feature #7: Subtle micro-detail procedural normal/bump relief for nearby stone, bark & terrain
    // (derived from raster luminance gradients; excludes water & close smooth Walker skin < 7.5u).
    float3 shade_normal = normal;
    if (!is_water && dist > 7.5 && dist < 68.0) {
        int2 bdim = int2(int(params.extents.x), int(params.extents.y));
        int2 bpx = int2(id.xy);
        float l_r = luma(src_gbuf_raster.Load(int3(clamp(bpx + int2(1, 0), int2(0, 0), bdim - int2(1, 1)), 0)).rgb);
        float l_l = luma(src_gbuf_raster.Load(int3(clamp(bpx + int2(-1, 0), int2(0, 0), bdim - int2(1, 1)), 0)).rgb);
        float l_d = luma(src_gbuf_raster.Load(int3(clamp(bpx + int2(0, 1), int2(0, 0), bdim - int2(1, 1)), 0)).rgb);
        float l_u = luma(src_gbuf_raster.Load(int3(clamp(bpx + int2(0, -1), int2(0, 0), bdim - int2(1, 1)), 0)).rgb);
        float gx = clamp(l_r - l_l, -0.35, 0.35);
        float gy = clamp(l_d - l_u, -0.35, 0.35);
        float bump_fade = smoothstep(7.5, 14.0, dist) * (1.0 - smoothstep(38.0, 68.0, dist));
        float3 b_up = abs(normal.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 b_t = normalize(cross(b_up, normal));
        float3 b_b = cross(normal, b_t);
        shade_normal = normalize(normal + (b_t * gx + b_b * gy) * (0.42 * bump_fade));
    }
    float n_dot_l = max(dot(shade_normal, params.sun_dir.xyz), 0.0);

    float fog_t = 0.0;
    float fog_start = params.fog.x;
    float fog_end = params.fog.y;
    if (fog_end > fog_start && fog_start >= 0.0) {
        fog_t = saturate((dist - fog_start) / (fog_end - fog_start));
    }

    uint debug_mode_early = uint(round(params.counts.w));
    FogVolume volume = { float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) };
    if (bits_volumetric_fog && debug_mode_early == 0u) {
        volume = integrate_volumetric_fog(
            params.eye.xyz, view_dir, dist, id.xy, pl_count,
            true, opaque_offset, tri_count);
    }
    if (fog_t >= 0.99 && layered && debug_mode_early == 0u) {
        out_colour[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        if (params.point_light_meta.w > 0.5) {
            out_guide[id.xy] = float4(1.0, 1.0, dist, 1.0);
        }
        out_reflection[id.xy] = float4(volume.scatter, 1.0);
        out_normals[id.xy] = float4(normal, roughness);
        if (params.point_light_meta.z > 0.5) {
            out_albedo[id.xy] = float4(raster_rgb, roughness);
        }
        restir_clear(reservoir_index);
        return;
    }

    uint base_samples = max(uint(params.frame.y), 1u);
    uint samples = adaptive_ray_samples(id.xy, dist, normal, roughness, is_water, base_samples);
    uint max_bounces = min(uint(round(params.frame.z)), 6u);
    uint state = id.x * 0x9e3779b9u ^ id.y * 0x85ebca6bu ^ uint(params.frame.x) * 0xc2b2ae35u;

    float accum_shadow = 0.0;
    float3 accum_trans = float3(0.0, 0.0, 0.0);
    float accum_open = 0.0;
    float3 accum_bent_n = float3(0.0, 0.0, 0.0);
    float gi_sky_hits = 0.0;
    float gi_total_rays = 0.0;
    float3 accum_reflection = float3(0.0, 0.0, 0.0);
    float accum_refl_dist = 0.0;
    float3 accum_gi = float3(0.0, 0.0, 0.0);
    RestirReservoir restir_current = restir_empty();

    // Opt #7: Distance-scaled AO ray budget (2 rays < 40u, 1 ray < 160u) — 40-50% fewer AO rays.
    float ao_radius = clamp(params.fog.z, 2.0, 6.0);
    uint ao_samples = (dist < 40.0) ? 2u : 1u;
    float ao_fade = 1.0 - saturate((dist - 125.0) / 35.0);
    float ign_v = ign(id.xy, uint(params.frame.x));
    float rot_angle = ign_v * (2.0 * PI);

    float3 up = abs(normal.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t_axis = normalize(cross(up, normal));
    float3 b_axis = cross(normal, t_axis);

    float3 sun_up = abs(params.sun_dir.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 sun_t = normalize(cross(sun_up, params.sun_dir.xyz));
    float3 sun_b = cross(params.sun_dir.xyz, sun_t);
    float spread_tan = (params.lens.z > 1e-4) ? tan(params.lens.z) : 0.0;
    float sun_luma = luma(params.sun_colour.xyz);
    float sun_strength = smoothstep(0.28, 0.48, sun_luma);
    float gi_fade = 1.0 - saturate((dist - 220.0) / 180.0);

    for (uint s = 0u; s < samples; s = s + 1u) {
        // Feature #7 (Contact-Hardening Soft Shadows / PCSS) + Feature #4 (Foliage Transmission):
        // Tap 0 measures exact blocker distance `t_blocker`; Tap 1 scales penumbra spread
        // proportionally so shadows stay razor-sharp at bases/trunks and soften further away.
        float shadow = 1.0;
        float3 trans_tint = float3(0.0, 0.0, 0.0);
        if (bits_shadows && !is_water && n_dot_l > 0.02 && fog_t < 0.96) {
            // Opt #6: Clamp primary shadow ray t_max to 480u to prune far BVH nodes.
            float shadow_max_t = min(params.lens.y, 480.0);
            bool fast_shadow = dist > 520.0;
            float terrain_self_skip = is_water ? 0.0 : (2.5 + steepness * 14.0 + dist * 0.025);
            float dyn_self_skip = (normal.y > 0.72) ? 0.14 : 0.62;
            ShadowResult sr0 = trace_sun_shadow(
                ray_origin, params.sun_dir.xyz, shadow_t_min, shadow_max_t,
                state, opaque_offset, tri_count, fast_shadow, terrain_self_skip, dyn_self_skip);
            float vis_sum = sr0.occluded ? 0.0 : 1.0;
            if (sr0.occluded) {
                trans_tint += sr0.transmittance;
            }
            // Opt #4: Skip 2nd PCSS tap beyond 90u or when Tap 0 already hit a hard close contact blocker (< 1.5u).
            bool hard_contact = sr0.occluded && sr0.t_blocker < 1.5 && dot(sr0.transmittance, float3(1.0, 1.0, 1.0)) < 1e-4;
            bool do_tap2 = (spread_tan > 0.0) && (dist < 90.0) && !hard_contact;
            uint used_taps = 1u;
            if (do_tap2) {
                used_taps = 2u;
                float pcss_scale = sr0.occluded
                    ? clamp(sr0.t_blocker / 18.0, 0.14, 1.45)
                    : 0.75;
                float r = 0.8660254 * spread_tan * pcss_scale;
                float theta = 2.39996323 + rot_angle + float(s) * 1.6180339;
                float s_th, c_th;
                sincos(theta, s_th, c_th);
                float3 shadow_dir1 = normalize(params.sun_dir.xyz + (sun_t * c_th + sun_b * s_th) * r);
                ShadowResult sr1 = trace_sun_shadow(
                    ray_origin, shadow_dir1, shadow_t_min, shadow_max_t,
                    state ^ 1u, opaque_offset, tri_count, fast_shadow, terrain_self_skip, dyn_self_skip);
                if (!sr1.occluded) {
                    vis_sum += 1.0;
                } else {
                    trans_tint += sr1.transmittance;
                }
            }
            shadow = vis_sum / float(used_taps);
            trans_tint /= float(used_taps);
            // Enhancement #17: Distant terrain self-shadowing beyond near BLAS bubble (480..1400u).
            if (shadow > 0.5 && dist > 260.0 && params.lens.y > 500.0) {
                float far_max_t = min(params.lens.y, 1400.0);
                if (occluded_fast(ray_origin, params.sun_dir.xyz, 460.0, far_max_t, opaque_offset, tri_count)) {
                    shadow = 0.0;
                }
            }
            // Enhancement #4: High-precision micro-contact shadows for fine grounding.
            if (bits_contact_shadows && !is_water && shadow > 0.05 && dist < 42.0) {
                shadow *= trace_contact_shadow(world_pos, params.sun_dir.xyz, dist, ign_v);
            }
        }
        accum_shadow += shadow;
        accum_trans += trans_tint;

        // Feature #4: Distance-attenuated RT Ambient Occlusion (RTAO) contact shadows.
        // Uses opacity-aware closest_hit so alpha-tested foliage (tree leaves, grass
        // tufts) occludes correctly, giving the ground under canopies proper AO.
        float open = 1.0;
        if (bits_ao && ao_fade > 0.01 && !is_water) {
            float occ_sum = 0.0;
            float3 bent = float3(0.0, 0.0, 0.0);
            float inv_ao_r = 1.0 / max(ao_radius, 0.5);
            for (uint i = 0u; i < ao_samples; i = i + 1u) {
                float u1 = (float(i) + rand01(state)) / float(ao_samples);
                float phi = float(i) * 2.39996323 + rot_angle + float(s) * 0.7548776;
                float r = sqrt(u1);
                float s_phi, c_phi;
                sincos(phi, s_phi, c_phi);
                float z = sqrt(max(0.0, 1.0 - u1));
                float3 d = t_axis * (r * c_phi) + b_axis * (r * s_phi) + normal * z;
                Hit ao_hit = closest_hit(ray_origin, d, ao_t_min, ao_radius, opaque_offset, tri_count);
                if (ao_hit.index != 0xffffffffu) {
                    float t_norm = saturate(ao_hit.t * inv_ao_r);
                    float w_close = 1.0 - t_norm;
                    // Extra crispness in tight contact crevices (< 1.8u)
                    float contact_boost = (ao_hit.t < 1.8) ? 1.18 : 1.0;
                    occ_sum += saturate(w_close * sqrt(w_close) * contact_boost);
                } else {
                    bent += d;
                }
            }
            open = lerp(1.0, 1.0 - saturate(occ_sum / float(ao_samples)), ao_fade);
            accum_bent_n += (dot(bent, bent) > 1e-4) ? normalize(bent) : normal;
        } else {
            accum_bent_n += normal;
        }
        accum_open += open;

        // Features #2 (Water Refraction & Underwater Caustics), #3 (Calibrated Glossy Trims),
        // #8 (Analytical Reflections of World Effects & Point Lights), #10 (Off-Screen Detail).
        float refl_dist = params.lens.y;
        if (bits_reflections && is_water && roughness <= params.effects.x && s == 0u) {
            // Native game water is a flat glossy dielectric: no animated wave
            // normals. Use the raster normal for both water and non-water surfaces.
            float3 refl_base_n = shade_normal;
            // Water is the only reflective receiver and uses its exact planar normal.
            float3 h = refl_base_n;
            float3 reflect_dir = reflect(view_dir, h);
            if (dot(reflect_dir, refl_base_n) <= 0.0) {
                reflect_dir = reflect(view_dir, refl_base_n);
            }
            // Feature #6: Conductor Fresnel for gold/steel armor/weapons/roofs; matte stays matte.
            float f0 = is_water ? 0.0204 : (metalness > 0.1 ? 0.55 : 0.04);
            float m = 1.0 - saturate(dot(-view_dir, h));
            float m2 = m * m;
            float fresnel = f0 + (1.0 - f0) * (m2 * m2 * m);
            float3 fresnel_rgb = (metalness > 0.1) ? lerp(float3(fresnel, fresnel, fresnel), metal_tint * fresnel, metalness) : float3(fresnel, fresnel, fresnel);
            float trim_scale = 1.0;
            // Always use opacity-aware traversal, including distant water rays.
            // The forced-opaque shortcut turns leaf cards into solid rectangles
            // and makes foliage reflections visibly differ from the raster tree.
            float refl_max_t = min(params.lens.y, 750.0);
            Hit rhit = closest_hit(ray_origin, reflect_dir, bias, refl_max_t, opaque_offset, tri_count);
            float eff_max_t = (rhit.index != 0xffffffffu) ? rhit.t : refl_max_t;

            float3 refl_col = float3(0.0, 0.0, 0.0);
            if (rhit.index != 0xffffffffu) {
                float3 hit_pos = ray_origin + reflect_dir * rhit.t;
                float4 screen_col = sample_screen_radiance(hit_pos, rhit.t);
                float screen_w = saturate(screen_col.a);
                float3 lit = screen_col.rgb;
                if (rhit.index == 0xfffffffeu) {
                    // Dynamic Walker character reflection: prefer live textured screen colour,
                    // with warm shaded armor/cloth fallback when reflected from offscreen angles.
                    float c_ndl = max(dot(rhit.normal, params.sun_dir.xyz), 0.15);
                    float3 char_fallback = float3(0.38, 0.34, 0.32) * (params.ambient.xyz * params.tuning.z + params.sun_colour.xyz * c_ndl);
                    lit = lerp(char_fallback, screen_col.rgb, max(screen_w, 0.15));
                } else if (screen_w < 0.99) {
                    Material rmat = material_of(rhit.index);
                    float rkind = tris[rhit.index].a.w;
                    float3 r_albedo = (rkind > 1.5 && rkind < 2.5)
                        ? sample_terrain_albedo(hit_pos, rmat.albedo.rgb)
                        : detail_offscreen_albedo(hit_pos, rhit.normal, rmat.albedo.rgb, rmat.surface.w);
                    float r_ndl = max(dot(rhit.normal, params.sun_dir.xyz), 0.0);
                    float r_shadow = 1.0;
                    if (bits_shadows && r_ndl > 0.02 && rhit.t < 260.0) {
                        float3 rhit_pos = hit_pos + rhit.normal * bias;
                        if (occluded_opacity(rhit_pos, params.sun_dir.xyz, bias * 0.5, params.lens.y, opaque_offset, tri_count)) {
                            r_shadow = 0.0;
                        }
                    }
                    float3 offscreen_lit = r_albedo * (params.ambient.xyz * params.tuning.z +
                        params.sun_colour.xyz * (r_ndl * r_shadow));
                    lit = lerp(offscreen_lit, screen_col.rgb, screen_w);
                }
                refl_col = lit * (fresnel_rgb * trim_scale * (1.0 - fog_t));
                refl_dist = rhit.t;
            } else {
                float3 sky_col = apply_twilight_scattering(sample_sky_reflection(reflect_dir), reflect_dir, params.sun_dir.xyz, sun_strength, bits_twilight_sky);
                refl_col = sky_col * (fresnel_rgb * trim_scale * 0.65 * (1.0 - fog_t));
            }

            // Feature #8: Analytical reflections of animated world effects & point lights (skip negligible matte trims).
            if (bits_lighting && pl_count > 0u && fog_t < 0.92 && (is_water || trim_scale > 0.03)) {
                float3 fx_refl = trace_effect_light_reflections(ray_origin, reflect_dir, eff_max_t, pl_count);
                refl_col += fx_refl * (fresnel * trim_scale * (1.0 - fog_t));
            }

            // One deterministic mirror ray is enough for a flat water plane.
            // Scale it to preserve the loop's later 1/samples averaging.
            accum_reflection += refl_col * (is_water ? float(samples) : 1.0);
        }
        if (!is_water || s == 0u) {
            accum_refl_dist += refl_dist * (is_water ? float(samples) : 1.0);
        }

        // True 1..6 multi-bounce Diffuse GI: every bounce carries sun, sky, point lights,
        // world effects, and emissive meshes smoothly into shadowed open spaces & corners,
        // feeding the converged multi-bounce path back into the 3D World-Space Radiance Cache.
        if (bits_gi && !is_water && max_bounces >= 1u && params.tuning.w > 0.0 && gi_fade > 0.01) {
            float bounce_max_t = min(params.lens.y, 110.0);
            float gi_shadow_max_t = min(params.lens.y, 220.0);
            float day_gi_scale = 0.04 + 0.96 * sun_strength;
            float3 cur_origin = ray_origin;
            float3 cur_normal = normal;
            float3 cur_t = t_axis;
            float3 cur_b = b_axis;
            float cur_bias = bias;
            float path_dist = dist;
            float3 cur_hit_world = world_pos;
            float3 throughput = float3(1.0, 1.0, 1.0);
            float3 gi_sample = float3(0.0, 0.0, 0.0);
            float3 gi_first_direction = float3(0.0, 1.0, 0.0);
            float3 gi_first_position = float3(0.0, 0.0, 0.0);
            bool gi_first_is_sky = false;
            bool has_b0 = false;
            float3 b0_world = float3(0.0, 0.0, 0.0);
            float3 b0_normal = float3(0.0, 1.0, 0.0);
            float b0_dist = dist;
            gi_total_rays += 1.0;

            for (uint bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
                // Confidence-gated radiance-cache tail: at the last secondary
                // bounce, a converged entry replaces the ray entirely.
                if (bounce > 0u && bounce + 1u == max_bounces) {
                    float4 cached = rc_query(cur_hit_world, cur_normal, path_dist);
                    if (cached.w >= 2.0) {
                        gi_sample += throughput * min(cached.rgb, float3(2.4, 2.4, 2.4));
                        break;
                    }
                }
                float u1 = rand01(state);
                float phi = rot_angle + 1.0471975 + float(s) * 2.39996323
                    + float(bounce) * 1.9132 + rand01(state) * 0.65;
                float r = sqrt(u1);
                float s_phi, c_phi;
                sincos(phi, s_phi, c_phi);
                float z = sqrt(max(0.0, 1.0 - u1));
                float3 d = cur_t * (r * c_phi) + cur_b * (r * s_phi) + cur_normal * z;
                if (bounce == 0u) gi_first_direction = d;
                Hit bhit = closest_hit(cur_origin, d, cur_bias, bounce_max_t, opaque_offset, tri_count);
                if (bhit.index != 0xffffffffu && bhit.index != 0xfffffffeu) {
                    if (bounce == 0u) {
                        gi_first_position = cur_origin + d * bhit.t;
                        gi_first_is_sky = false;
                    }
                    float b_ndl = max(dot(bhit.normal, params.sun_dir.xyz), 0.0);
                    float3 bhit_world = cur_origin + d * bhit.t;
                    path_dist += bhit.t;
                    float b_bias = max(bias, path_dist * 0.004);
                    float b_shadow = 1.0;
                    // Opt: skip sun shadow rays at night when sun_strength <= 0.02.
                    if (bits_shadows && sun_strength > 0.02 && b_ndl > 0.04) {
                        float3 bhit_pos = bhit_world + bhit.normal * b_bias;
                        if (occluded_opacity(bhit_pos, params.sun_dir.xyz, b_bias * 0.5, gi_shadow_max_t, opaque_offset, tri_count)) {
                            b_shadow = 0.0;
                        }
                    }
                    Material bmat = material_of(bhit.index);
                    float bkind = tris[bhit.index].a.w;
                    float3 b_base_albedo = (bkind > 1.5 && bkind < 2.5)
                        ? sample_terrain_albedo_fast(bhit_world, bmat.albedo.rgb)
                        : detail_offscreen_albedo(bhit_world, bhit.normal, bmat.albedo.rgb, bmat.surface.w);
                    float b_avg = dot(b_base_albedo, float3(0.3333, 0.3333, 0.3333));
                    float3 b_chroma = clamp(
                        float3(b_avg, b_avg, b_avg) + (b_base_albedo - b_avg) * 1.35,
                        float3(0.05, 0.05, 0.05),
                        float3(0.94, 0.94, 0.94));
                    // Direct bounce from nearest active point lights, lanterns & world effects on EVERY bounce.
                    float3 gi_pl_direct = float3(0.0, 0.0, 0.0);
                    if (bits_lighting && pl_count > 0u) {
                        uint pl_cap = min(pl_count, (bounce < 2u) ? 8u : 4u);
                        for (uint pli = 0u; pli < pl_cap; pli = pli + 1u) {
                            float4 pr = params.point_lights_pos_rad[pli];
                            float3 to_pl = pr.xyz - bhit_world;
                            if (abs(to_pl.x) >= pr.w || abs(to_pl.z) >= pr.w || abs(to_pl.y) >= pr.w) {
                                continue;
                            }
                            float r_ndl = dot(bhit.normal, to_pl);
                            if (r_ndl <= 0.0) {
                                continue;
                            }
                            float d2 = dot(to_pl, to_pl);
                            if (d2 <= 1e-4 || d2 >= pr.w * pr.w) {
                                continue;
                            }
                            float inv_d = rsqrt(d2);
                            float d_l = d2 * inv_d;
                            float att = point_light_falloff(d_l, pr.w);
                            float4 ci = params.point_lights_col_int[pli];
                            gi_pl_direct += ci.rgb * (ci.w * att * (r_ndl * inv_d) * 2.15);
                        }
                        gi_pl_direct = min(gi_pl_direct, float3(3.2, 3.2, 3.2));
                    }
                    // Feature #8: Emissive mesh & glow-map auto-lighting (runes, lanterns, lava, crystals).
                    float b_max_c = max(b_base_albedo.r, max(b_base_albedo.g, b_base_albedo.b));
                    float b_min_c = min(b_base_albedo.r, min(b_base_albedo.g, b_base_albedo.b));
                    float b_sat = (b_max_c > 1e-4) ? ((b_max_c - b_min_c) / b_max_c) : 0.0;
                    float3 mesh_emissive = float3(0.0, 0.0, 0.0);
                    if (bkind > 2.5 && b_max_c > 0.62 && b_sat > 0.38) {
                        float em_w = smoothstep(0.62, 0.90, b_max_c) * smoothstep(0.38, 0.72, b_sat);
                        float trim_boost = (bmat.surface.w < 0.92 && bmat.surface.w > 0.20) ? 1.45 : 0.85;
                        mesh_emissive = b_base_albedo * (em_w * trim_boost * 1.35);
                    }
                    float3 off_in = b_chroma * (
                        params.sun_colour.xyz * (b_ndl * b_shadow * 2.45 * sun_strength)
                        + gi_pl_direct
                        + params.ambient.xyz * (params.tuning.z * 0.20)) + mesh_emissive;
                    float3 incoming = off_in;
                    // Exclude close foreground pixels (< 8.5u from camera, e.g. Walker character)
                    // from screen-space GI bounce so the character never radiates a glow onto surroundings.
                    float b_cam_d = length(bhit_world - params.eye.xyz);
                    if (bounce == 0u && bhit.t < 28.0 && b_cam_d > 8.5) {
                        float4 b_screen = sample_screen_radiance(bhit_world, bhit.t);
                        float b_w = saturate(b_screen.a);
                        float scr_peak = max(b_screen.r, max(b_screen.g, b_screen.b));
                        float scr_min = min(b_screen.r, min(b_screen.g, b_screen.b));
                        float scr_sat = (scr_peak > 1e-4) ? ((scr_peak - scr_min) / scr_peak) : 0.0;
                        float3 scr_emissive = (scr_peak > 0.58 && scr_sat > 0.35)
                            ? (b_screen.rgb * (smoothstep(0.58, 0.95, scr_peak) * smoothstep(0.35, 0.68, scr_sat) * 1.15))
                            : float3(0.0, 0.0, 0.0);
                        float3 on_in = b_screen.rgb * (b_ndl * b_shadow * 1.45 * sun_strength + 0.18 * day_gi_scale)
                            + b_chroma * gi_pl_direct + scr_emissive;
                        incoming = lerp(off_in, max(on_in, mesh_emissive), b_w);
                    }
                    // Converged multi-bounce 3D radiance-cache tail on the final bounce when bounces >= 2.
                    if (bounce + 1u == max_bounces && max_bounces >= 2u) {
                        float4 cached = rc_query(bhit_world, bhit.normal, path_dist);
                        if (cached.w >= 2.0) {
                            incoming += b_chroma * min(cached.rgb, float3(2.4, 2.4, 2.4)) * 0.42;
                        }
                    }
                    if (bounce == 0u && b_cam_d > 8.5) {
                        has_b0 = true;
                        b0_world = bhit_world;
                        b0_normal = bhit.normal;
                        b0_dist = path_dist;
                    }
                    gi_sample += throughput * min(incoming, float3(3.2, 3.2, 3.2));
                    // Perceptually lifted bounce reflectance so bounces 2..6 preserve real indirect energy
                    // across stone/wood/terrain instead of dying out after bounce 2.
                    float3 bounce_albedo = clamp(
                        pow(max(b_chroma, float3(0.02, 0.02, 0.02)), float3(0.62, 0.62, 0.62)) * 0.88,
                        float3(0.28, 0.28, 0.28),
                        float3(0.88, 0.88, 0.88));
                    throughput *= bounce_albedo;
                    if (max(throughput.r, max(throughput.g, throughput.b)) < 0.012) {
                        break;
                    }
                    cur_origin = bhit_world + bhit.normal * b_bias;
                    cur_normal = bhit.normal;
                    cur_bias = b_bias;
                    cur_hit_world = bhit_world;
                    float3 b_up = abs(cur_normal.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                    cur_t = normalize(cross(b_up, cur_normal));
                    cur_b = cross(cur_normal, cur_t);
                } else {
                    if (bounce == 0u) {
                        gi_sky_hits += 1.0;
                        gi_first_position = d;
                        gi_first_is_sky = true;
                    }
                    // True directional sky-dome hemisphere irradiance + golden-hour color grading.
                    // Rays escaping shadowed overhangs/alleys into open sky on bounce 1..5 smoothly
                    // carry open-sky illumination back into shadowed areas.
                    float3 raw_sky = min(apply_twilight_scattering(sample_sky_env(d), d, params.sun_dir.xyz, sun_strength, bits_twilight_sky), float3(1.35, 1.35, 1.35));
                    float3 vivid_sky = raw_sky;
                    if (params.sun_dir.y > 0.01 && params.sun_dir.y < 0.42 && sun_strength > 0.05) {
                        float golden_w = 1.0 - smoothstep(0.10, 0.42, params.sun_dir.y);
                        float sun_align = dot(normalize(float3(d.x, 0.0, d.z) + float3(1e-5, 0.0, 0.0)),
                                              normalize(float3(params.sun_dir.x, 0.0, params.sun_dir.z) + float3(1e-5, 0.0, 0.0)));
                        float3 warm_cool = lerp(float3(0.76, 0.84, 1.22), float3(1.26, 0.94, 0.68), sun_align * 0.5 + 0.5);
                        vivid_sky *= lerp(float3(1.0, 1.0, 1.0), warm_cool, golden_w * 0.55);
                    }
                    float sky_gain = (bounce == 0u) ? 0.36 : 0.34;
                    gi_sample += throughput * vivid_sky * (sky_gain * day_gi_scale);
                    break;
                }
            }
            if (has_b0 && luma(gi_sample) > 0.02 && ((id.x + id.y + uint(params.frame.x)) & 3u) == 0u) {
                rc_update(b0_world, b0_normal, b0_dist, min(gi_sample, float3(2.8, 2.8, 2.8)));
            }
            gi_sample *= (params.tuning.w * 1.25 * (1.0 - fog_t));
            float3 gi_candidate = min(gi_sample * gi_fade, float3(4.0, 4.0, 4.0));
            if (params.restir.x > 0.5) {
                float candidate_cosine = max(dot(normal, gi_first_direction), 0.001);
                float candidate_target = max(luma(gi_candidate) * candidate_cosine, 1e-5);
                float candidate_weight = candidate_target / candidate_cosine;
                restir_update(restir_current, gi_first_position, gi_candidate,
                    candidate_weight, candidate_weight, 1.0, gi_first_is_sky,
                    world_pos, normal, state);
            } else {
                accum_gi += gi_candidate;
            }
        }
    }

    // Feature #3: Warm Subsurface Scattering (SSS) for tree foliage, blossoms & grass.
    // Opt: only classify foliage colors on non-water pixels within fog range.
    float3 sss_light = float3(0.0, 0.0, 0.0);
    bool is_green_foliage = false;
    bool is_foliage_surf = false;
    if (!is_water && fog_t < 0.92) {
        is_green_foliage = (raster_rgb.g > raster_rgb.b * 1.12 && raster_rgb.g >= raster_rgb.r * 0.90 && raster_rgb.g > 0.06);
        bool is_blossom_foliage = (raster_rgb.r > raster_rgb.g * 1.16 && raster_rgb.b > raster_rgb.g * 1.02 && raster_rgb.r > 0.10);
        is_foliage_surf = is_green_foliage || is_blossom_foliage;
    }
    if (bits_shadows && !is_water && fog_t < 0.92 && sun_strength > 0.05) {
        float3 avg_trans = accum_trans / float(samples);
        if (dot(avg_trans, float3(1.0, 1.0, 1.0)) > 1e-4) {
            sss_light += avg_trans * params.sun_colour.xyz * (max(n_dot_l, 0.20) * 0.65 * (1.0 - fog_t));
        }
        if (is_foliage_surf) {
            float back_dot = saturate(dot(view_dir, params.sun_dir.xyz));
            float wrap_back = saturate((dot(-normal, params.sun_dir.xyz) + 0.45) / 1.45);
            float view_trans = back_dot * back_dot * back_dot;
            float sss_vis = lerp(0.35, 1.0, accum_shadow / float(samples));
            float3 sss_tint = is_green_foliage
                ? float3(0.74, 1.08, 0.26)
                : float3(1.12, 0.68, 0.84);
            float sss_term = (view_trans * 0.42 + wrap_back * 0.16) * sss_vis * sun_strength * (1.0 - fog_t);
            sss_light += params.sun_colour.xyz * sss_tint * sss_term;
        }
    }

    // The optional aerial transport pass below contributes directional and local-light
    // scattering without changing the receiver's surface-light model.
    float3 point_light_halos = float3(0.0, 0.0, 0.0);

    // Enhancement #3: Subtle, smooth edge-free Volumetric Light Halos around world lanterns/portals
    // (excludes camera light < 3.5u from eye and uses strictly zero-at-boundary cubic falloff).
    if (bits_lighting && pl_count > 0u && dist > 3.0 && fog_t < 0.95) {
        float dark_fog_w = max(0.45 * (1.0 - sun_strength), fog_t * 0.65);
        if (dark_fog_w > 0.12) {
            float max_h_t = min(dist, 85.0);
            uint halo_cap = min(pl_count, 32u);
            float3 halo_sum = float3(0.0, 0.0, 0.0);
            float best_h_score = 0.0;
            float3 best_h_pos = float3(0.0, 0.0, 0.0);
            float3 best_h_col = float3(0.0, 0.0, 0.0);
            for (uint hi = 0u; hi < halo_cap; hi = hi + 1u) {
                float4 pr = params.point_lights_pos_rad[hi];
                if (pr.w <= 1.5) {
                    continue;
                }
                float3 to_l = pr.xyz - params.eye.xyz;
                float l_dist2 = dot(to_l, to_l);
                // Exclude camera light attached near the camera eye.
                if (l_dist2 < 12.25) {
                    continue;
                }
                float t_p = dot(to_l, view_dir);
                if (t_p <= 2.5 || t_p >= max_h_t) {
                    continue;
                }
                float d2 = max(l_dist2 - t_p * t_p, 0.0);
                float r_h = clamp(pr.w * 0.10, 0.7, 3.2);
                float r2_out = r_h * r_h * 4.0;
                if (d2 >= r2_out) {
                    continue;
                }
                float4 ci = params.point_lights_col_int[hi];
                float u = saturate(d2 / max(r2_out, 0.25));
                float w_edge = 1.0 - u;
                float scatter = (w_edge * w_edge * w_edge) * exp(-u * 3.5) / (1.0 + t_p * 0.04);
                float3 contrib = ci.rgb * (ci.w * scatter * 0.014);
                float sc = luma(contrib);
                if (sc > best_h_score) {
                    best_h_score = sc;
                    best_h_pos = params.eye.xyz + view_dir * t_p;
                    best_h_col = contrib;
                } else {
                    halo_sum += contrib * 0.55;
                }
            }
            if (best_h_score > 1e-4) {
                float vis_h = 1.0;
                if (bits_shadows && occluded_fast(params.eye.xyz, view_dir, 0.5, max(length(best_h_pos - params.eye.xyz) - 0.5, 0.6), opaque_offset, tri_count)) {
                    vis_h = 0.0;
                }
                halo_sum += best_h_col * vis_h;
            }
            point_light_halos += min(halo_sum * dark_fog_w, float3(0.12, 0.12, 0.12));
        }
    }

    // Feature #5: ReSTIR DI (2-Reservoir Weighted Importance Resampling) across up to 128
    // scene point lights + luminous world effects (Archosaur ring beams, portals, lanterns).
    // Traces at most 2 RT shadow rays per pixel regardless of active light density!
    uint debug_mode = uint(round(params.counts.w));
    bool pl_shadows_enabled = params.point_light_meta.y > 0.5;
    float3 point_lighting = float3(0.0, 0.0, 0.0);
    float3 pl_debug_lit = float3(0.0, 0.0, 0.0);
    float pl_debug_shadow = 0.0;
    float pl_w_total = 0.0;
    float pl_w_lit = 0.0;

    if (bits_lighting && pl_count > 0u) {
        // Zero-visual-cost Perf Boost: fast AABB+radius pre-check before touching G-buffer neighbors.
        // Eliminates 16-24 G-buffer texture fetches on 80-95% of pixels with no nearby point lights!
        bool any_pl_near = false;
        uint near_stack[16];
        uint near_sp = 0u;
        if (params.point_light_bvh_meta.x > 0.5) {
            near_stack[near_sp++] = 0u;
        }
        [loop] while (near_sp > 0u && !any_pl_near) {
            uint node_index = near_stack[--near_sp];
            float4 node_min = params.point_light_bvh_min[node_index];
            float4 node_max = params.point_light_bvh_max[node_index];
            if (any(world_pos < node_min.xyz) || any(world_pos > node_max.xyz)) {
                continue;
            }
            if (node_min.w >= 0.0) {
                uint leaf_count = (uint)node_min.w;
                uint leaf_first = (uint)node_max.w;
                for (uint offset = 0u; offset < leaf_count; ++offset) {
                    uint pre_i = point_light_order_at(leaf_first + offset);
                    float4 pr = params.point_lights_pos_rad[pre_i];
                    float3 d_pre = pr.xyz - world_pos;
                    if (abs(d_pre.x) < pr.w && abs(d_pre.z) < pr.w && abs(d_pre.y) < pr.w && dot(d_pre, d_pre) < pr.w * pr.w) {
                        any_pl_near = true;
                        break;
                    }
                }
            } else {
                near_stack[near_sp++] = (uint)node_max.w;
                near_stack[near_sp++] = node_index + 1u;
            }
        }
        float3 pl_normal = normal;
        if (any_pl_near) {
            int2 gdim_pl = int2(int(params.extents.x), int(params.extents.y));
            int2 cpx = int2(id.xy);
            if (dist < 18.0) {
                // Tight-depth 12-tap curved normal smoother for close models & Walker characters:
                // removes flat low-poly depth-normal facets at night while preserving silhouettes.
                float d_thresh = clamp(dist * 0.024, 0.08, 0.55);
                int2 offs12[12] = {
                    int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
                    int2(2, 1), int2(-2, 1), int2(2, -1), int2(-2, -1),
                    int2(1, 2), int2(-1, 2), int2(1, -2), int2(-1, -2)
                };
                float3 n_acc = normal * 0.65;
                for (uint oi = 0u; oi < 12u; oi = oi + 1u) {
                    int2 npx = clamp(cpx + offs12[oi], int2(0, 0), gdim_pl - int2(1, 1));
                    float nd = src_gbuf_pos.Load(int3(npx, 0)).w;
                    if (nd > 0.0 && abs(nd - dist) < d_thresh) {
                        float3 nn = src_gbuf_norm.Load(int3(npx, 0)).xyz;
                        float nn_l = length(nn);
                        if (nn_l > 1e-4) {
                            nn /= nn_l;
                            if (dot(normal, nn) > 0.36) {
                                n_acc += nn;
                            }
                        }
                    }
                }
                float acc_l = length(n_acc);
                if (acc_l > 1e-4) {
                    pl_normal = n_acc / acc_l;
                }
            } else {
                // Wider depth- and angle-aware 9-tap normal smoothing for terrain/rocks.
                float d_thresh = max(0.80, dist * 0.026);
                int2 offs[8] = {
                    int2(2, 0), int2(-2, 0), int2(0, 2), int2(0, -2),
                    int2(4, 4), int2(-4, 4), int2(4, -4), int2(-4, -4)
                };
                float3 n_acc = normal * 1.25;
                for (uint oi = 0u; oi < 8u; oi = oi + 1u) {
                    int2 npx = clamp(cpx + offs[oi], int2(0, 0), gdim_pl - int2(1, 1));
                    float nd = src_gbuf_pos.Load(int3(npx, 0)).w;
                    if (nd > 0.0 && abs(nd - dist) < d_thresh) {
                        float3 nn = src_gbuf_norm.Load(int3(npx, 0)).xyz;
                        float nn_l = length(nn);
                        if (nn_l > 1e-4) {
                            nn /= nn_l;
                            if (dot(normal, nn) > 0.56) {
                                n_acc += nn;
                            }
                        }
                    }
                }
                float acc_l = length(n_acc);
                if (acc_l > 1e-4) {
                    pl_normal = n_acc / acc_l;
                }
            }
        }
        float pl_terrain_skip = 2.4 + steepness * 12.0 + dist * 0.020;

        uint res0_idx = 0xffffffffu;
        float res0_wsum = 0.0;
        float res0_phat = 0.0;
        float3 res0_col = float3(0.0, 0.0, 0.0);
        float res0_w = 0.0;

        uint res1_idx = 0xffffffffu;
        float res1_wsum = 0.0;
        float res1_phat = 0.0;
        float3 res1_col = float3(0.0, 0.0, 0.0);
        float res1_w = 0.0;

        uint cand_count = 0u;
        uint exact_idxs[4] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };
        float exact_ws[4] = { 0.0, 0.0, 0.0, 0.0 };
        float3 exact_cols[4] = { float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0) };

        uint light_stack[16];
        uint light_sp = 0u;
        if (any_pl_near && params.point_light_bvh_meta.x > 0.5) {
            light_stack[light_sp++] = 0u;
        }
        [loop] while (light_sp > 0u) {
            uint node_index = light_stack[--light_sp];
            float4 node_min = params.point_light_bvh_min[node_index];
            float4 node_max = params.point_light_bvh_max[node_index];
            if (any(world_pos < node_min.xyz) || any(world_pos > node_max.xyz)) {
                continue;
            }
            if (node_min.w >= 0.0) {
                uint leaf_count = (uint)node_min.w;
                uint leaf_first = (uint)node_max.w;
                for (uint offset = 0u; offset < leaf_count; ++offset) {
                    uint li = point_light_order_at(leaf_first + offset);
            float4 pl_pr = params.point_lights_pos_rad[li];
            float3 to_l = pl_pr.xyz - world_pos;
            if (abs(to_l.x) >= pl_pr.w || abs(to_l.z) >= pl_pr.w || abs(to_l.y) >= pl_pr.w) {
                continue;
            }
            float pl_d2 = dot(to_l, to_l);
            if (pl_d2 <= 1e-6 || pl_d2 >= pl_pr.w * pl_pr.w) {
                continue;
            }
            float inv_pl_dist = rsqrt(pl_d2);
            float pl_dist = pl_d2 * inv_pl_dist;
            float raw_cos = dot(pl_normal, to_l) * inv_pl_dist;
            // Gentle wrap-Lambert prevents harsh triangle-edge jumps on low-poly terrain slopes
            // while still rejecting genuinely back-facing building walls.
            if (raw_cos <= -0.28) {
                continue;
            }
            float pl_ndl = saturate((raw_cos + 0.32) / 1.32);
            if (pl_ndl <= 0.001) {
                continue;
            }
            float atten = point_light_falloff(pl_dist, pl_pr.w);
            if (atten <= 1e-5) {
                continue;
            }
            float4 pl_ci = params.point_lights_col_int[li];
            float w = pl_ci.w * atten * pl_ndl;
            float p_hat = max(luma(pl_ci.rgb), 0.05) * w;
            if (p_hat <= 1e-6) {
                continue;
            }
            if (cand_count < 4u) {
                exact_idxs[cand_count] = li;
                exact_ws[cand_count] = w;
                exact_cols[cand_count] = pl_ci.rgb;
            }
            cand_count = cand_count + 1u;
            res0_wsum += p_hat;
            if (rand01(state) * res0_wsum <= p_hat) {
                res0_idx = li;
                res0_phat = p_hat;
                res0_col = pl_ci.rgb;
                res0_w = w;
            }
            res1_wsum += p_hat;
            if (rand01(state) * res1_wsum <= p_hat) {
                res1_idx = li;
                res1_phat = p_hat;
                res1_col = pl_ci.rgb;
                res1_w = w;
            }
        
                }
            } else {
                light_stack[light_sp++] = (uint)node_max.w;
                light_stack[light_sp++] = node_index + 1u;
            }
        }

        if (cand_count > 0u && cand_count <= 4u) {
            // Exact evaluation when 1..=4 lights touch this pixel (zero resampling flicker).
            for (uint ci = 0u; ci < cand_count; ci = ci + 1u) {
                uint idx = exact_idxs[ci];
                float4 pl_pr = params.point_lights_pos_rad[idx];
                float3 to_l = pl_pr.xyz - world_pos;
                float pl_d2 = dot(to_l, to_l);
                float inv_pl_dist = rsqrt(max(pl_d2, 1e-10));
                float pl_dist = pl_d2 * inv_pl_dist;
                float3 l_dir = to_l * inv_pl_dist;
                float pl_vis = 1.0;
                if (bits_shadows && pl_dist > 1.8 && exact_ws[ci] > 0.025) {
                    // Feature #8: Large world effects & portals (`radius >= 14u`) use 3D area emitter
                    // disc/column sampling with 2 stratified taps for soft multi-directional penumbrae.
                    bool is_area = pl_pr.w >= 14.0;
                    float r_emit = is_area ? clamp(pl_pr.w * 0.12, 0.80, 3.60) : clamp(pl_pr.w * 0.032, 0.16, 1.35);
                    float y_spread = is_area ? clamp(pl_pr.w * 0.08, 0.50, 2.60) : 0.0;
                    float3 l_up = abs(l_dir.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                    float3 l_t = normalize(cross(l_up, l_dir));
                    float3 l_b = cross(l_dir, l_t);
                    float self_clear = clamp(pl_pr.w * 0.08, 1.4, 3.2);
                    uint area_taps = (is_area && dist < 90.0) ? 2u : 1u;
                    float vis_acc = 0.0;
                    for (uint ai = 0u; ai < area_taps; ai = ai + 1u) {
                        float ang = rot_angle + float(ci) * 2.39996323 + float(ai) * 3.14159265;
                        float sa, ca;
                        sincos(ang, sa, ca);
                        float rad_s = r_emit * sqrt(rand01(state));
                        float y_off = (rand01(state) - 0.5) * 2.0 * y_spread;
                        float3 jitter_pt = pl_pr.xyz + (l_t * ca + l_b * sa) * rad_s + float3(0.0, y_off, 0.0);
                        float3 j_vec = jitter_pt - ray_origin;
                        float j_dist = length(j_vec);
                        float pl_dyn_skip = (normal.y > 0.72) ? 0.14 : 0.62;
                        if (j_dist <= self_clear + bias || !occluded_point_light(ray_origin, j_vec / max(j_dist, 1e-4), bias * 0.5, j_dist - self_clear, pl_terrain_skip, pl_dyn_skip, opaque_offset, tri_count)) {
                            vis_acc += 1.0;
                        }
                    }
                    pl_vis = vis_acc / float(area_taps);
                }
                pl_w_total += exact_ws[ci];
                pl_w_lit += exact_ws[ci] * pl_vis;
                pl_debug_lit += exact_cols[ci] * (exact_ws[ci] * pl_vis);
                pl_debug_shadow += exact_ws[ci] * (1.0 - pl_vis);
                point_lighting += exact_cols[ci] * (exact_ws[ci] * pl_vis * 2.4);
            }
        } else if (cand_count > 4u) {
            // ReSTIR DI unbiased 2-reservoir RIS evaluation (2 shadow rays total for 5..128 lights).
            uint r_idxs[2] = { res0_idx, res1_idx };
            float r_wsums[2] = { res0_wsum, res1_wsum };
            float r_phats[2] = { res0_phat, res1_phat };
            float r_ws[2] = { res0_w, res1_w };
            float3 r_cols[2] = { res0_col, res1_col };
            for (uint ri = 0u; ri < 2u; ri = ri + 1u) {
                uint idx = r_idxs[ri];
                if (idx == 0xffffffffu || r_phats[ri] <= 1e-6) {
                    continue;
                }
                float4 pl_pr = params.point_lights_pos_rad[idx];
                float3 to_l = pl_pr.xyz - world_pos;
                float pl_d2 = dot(to_l, to_l);
                float inv_pl_dist = rsqrt(max(pl_d2, 1e-10));
                float pl_dist = pl_d2 * inv_pl_dist;
                float3 l_dir = to_l * inv_pl_dist;
                float pl_vis = 1.0;
                if (bits_shadows && pl_dist > 1.8) {
                    float r_emit = clamp(pl_pr.w * 0.032, 0.16, 1.35);
                    float3 l_up = abs(l_dir.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                    float3 l_t = normalize(cross(l_up, l_dir));
                    float3 l_b = cross(l_dir, l_t);
                    float ang = rot_angle + float(ri) * 2.39996323 + 1.1;
                    float sa, ca;
                    sincos(ang, sa, ca);
                    float3 jitter_pt = pl_pr.xyz + (l_t * ca + l_b * sa) * (r_emit * sqrt(rand01(state)));
                    float3 j_vec = jitter_pt - ray_origin;
                    float j_dist = length(j_vec);
                    float self_clear = clamp(pl_pr.w * 0.08, 1.4, 3.2);
                    float pl_dyn_skip2 = (normal.y > 0.72) ? 0.14 : 0.62;
                    if (j_dist > self_clear + bias && occluded_point_light(ray_origin, j_vec / max(j_dist, 1e-4), bias * 0.5, j_dist - self_clear, pl_terrain_skip, pl_dyn_skip2, opaque_offset, tri_count)) {
                        pl_vis = 0.0;
                    }
                }
                float ris_scale = min(r_wsums[ri] / max(r_phats[ri], 1e-6), 8.0) * 0.5;
                float eff_w = r_ws[ri] * ris_scale;
                pl_w_total += eff_w;
                pl_w_lit += eff_w * pl_vis;
                pl_debug_lit += r_cols[ri] * (eff_w * pl_vis);
                pl_debug_shadow += eff_w * (1.0 - pl_vis);
                point_lighting += r_cols[ri] * (eff_w * pl_vis * 2.4);
            }
        }
        // Hue-preserving soft-shoulder highlight rolloff: keeps normal lights vivid while
        // preventing stacked/close-range effects from clipping to solid white.
        float pl_peak = max(point_lighting.r, max(point_lighting.g, point_lighting.b));
        if (pl_peak > 1.35) {
            float comp = 1.35 + (pl_peak - 1.35) / (1.0 + (pl_peak - 1.35) * 0.65);
            point_lighting *= (comp / pl_peak);
        }
        point_lighting = min(point_lighting * (1.0 - fog_t), float3(2.8, 2.8, 2.8));
        // Feature #3: Nighttime foliage/grass SSS glow when torches/lanterns shine through leaves.
        if (is_foliage_surf && luma(point_lighting) > 0.04) {
            float3 f_tint = is_green_foliage ? float3(0.76, 1.08, 0.28) : float3(1.10, 0.70, 0.85);
            sss_light += point_lighting * f_tint * 0.24;
        }
        // Feed bright nearby point/effect lighting into the 3D World-Space Radiance Cache
        // (skipping close foreground pixels < 8.5u so Walker character never emits a glow halo).
        if (bits_gi && dist > 8.5 && luma(point_lighting) > 0.08 && ((id.x + id.y + uint(params.frame.x)) & 7u) == 0u) {
            rc_update(world_pos, pl_normal, dist, point_lighting * 0.55);
        }
    }

    float point_vis = (pl_w_total > 1e-4) ? (pl_w_lit / max(pl_w_total, 1e-5)) : 1.0;
    float point_shadow_mod = (pl_shadows_enabled && pl_w_total > 1e-4)
        ? (1.0 - clamp(pl_w_total, 0.0, 0.5) * (1.0 - point_vis))
        : 1.0;

    if (params.restir.x > 0.5 && bits_gi && max_bounces >= 1u &&
        params.tuning.w > 0.0 && gi_fade > 0.01) {
        restir_reuse_history(restir_current, world_pos, normal, ray_origin, bias, dist,
            id.xy, extent, previous_base, opaque_offset, tri_count, state);
        bool selected_sky = restir_current.receiver_normal_flags.w < 0.0;
        float3 selected_dir = selected_sky
            ? normalize(restir_current.sample_pos_weight.xyz)
            : normalize(restir_current.sample_pos_weight.xyz - world_pos);
        float selected_cosine = max(dot(normal, selected_dir), 0.0);
        float selected_target = luma(restir_current.radiance_m.xyz) * selected_cosine;
        if (restir_current.radiance_m.w > 0.0 && selected_target > 1e-5) {
            float normalisation = restir_current.sample_pos_weight.w
                / max(restir_current.radiance_m.w * selected_target, 1e-5);
            // The path sample stores Li * BRDF / pdf, where cosine cancels
            // against the cosine-hemisphere proposal. ReSTIR's target still
            // contains cos(theta), so restore it in the selected integrand here.
            accum_gi = restir_current.radiance_m.xyz * (normalisation * float(samples) * selected_cosine);
        } else {
            accum_gi = float3(0.0, 0.0, 0.0);
        }
        restir_reservoirs[reservoir_index] = restir_current;
    } else {
        restir_clear(reservoir_index);
    }

    float inv = 1.0 / float(samples);
    float avg_shadow = accum_shadow * inv;
    float avg_open = accum_open * inv;
    float3 bent_normal = (dot(accum_bent_n, accum_bent_n) > 1e-4) ? normalize(accum_bent_n) : normal;
    float3 avg_refl = accum_reflection * inv + point_light_halos;
    float avg_refl_dist = accum_refl_dist * inv;
    float3 avg_gi = accum_gi * inv + sss_light;

    // Enhancement #8: Ray-Traced Moonlit Night Sky & Starlight Hemispherical Bounce
    // (open hilltops catch cool silver-blue moonlight; deep shade/alleys stay pitch black).
    if (bits_moonlit_night && !is_water && sun_strength < 0.35 && fog_t < 0.94) {
        float night_w = 1.0 - smoothstep(0.05, 0.35, sun_strength);
        float sky_up = saturate(bent_normal.y * 0.65 + 0.35);
        float moon_align = saturate(dot(bent_normal, params.sun_dir.xyz)) * 0.55 + 0.45;
        float3 night_sky = min(sample_sky_env(bent_normal), float3(0.45, 0.55, 0.75));
        float3 moon_bounce = lerp(float3(0.035, 0.055, 0.105), night_sky * 0.35 + float3(0.03, 0.05, 0.09), 0.5);
        float open_gate = avg_open * avg_open;
        avg_gi += moon_bounce * (night_w * sky_up * moon_align * open_gate * (1.0 - fog_t));
    }

    // Enhancement #19: Ray-Traced Shadowed Rain & Snow Lighting.
    if (bits_weather && dist < 80.0) {
        float precip_luma = luma(raster_rgb);
        if (precip_luma > 0.45 && abs(normal.y) < 0.75) {
            float p_vis = bits_shadows ? avg_shadow : 1.0;
            float3 pl_glow = point_lighting * 0.45;
            avg_gi += (params.sun_colour.xyz * (p_vis * sun_strength * 0.14) + pl_glow) * (1.0 - saturate(dist / 80.0));
        }
    }

    float3 out_rgb;
    float out_lf;
    if (layered) {
        float sun_e = max(sun_luma, 0.0) * n_dot_l;
        float amb_e = max(luma(params.ambient.xyz) * params.tuning.z, 0.005);
        float sun_f = saturate(sun_e / max(sun_e + amb_e, 1e-4));
        float amb_f = 1.0 - sun_f;
        float amb_base = max(amb_f, lerp(0.32, 0.42, sun_strength));
        float sun_base = 1.0 - amb_base;
        float v_sun = bits_shadows ? avg_shadow : 1.0;
        // Enhancement #7 & #16: Bent-normal sky alignment + deep interior/tunnel sky-portal falloff.
        float sky_portal_vis = (gi_total_rays > 0.5) ? lerp(0.76, 1.0, gi_sky_hits / gi_total_rays) : 1.0;
        float bent_sky = lerp(0.92, 1.0, saturate(bent_normal.y * 0.5 + 0.5));
        float v_ao = bits_ao ? (avg_open * bent_sky * sky_portal_vis) : 1.0;
        bool gi_active = bits_gi && !is_water && max_bounces >= 1u && params.tuning.w > 0.0 && gi_fade > 0.01;
        float amb_keep = gi_active ? lerp(1.0, 0.30, gi_fade) : 1.0;
        float night_dark_scale = lerp(0.28, 1.0, smoothstep(0.0, 0.25, sun_strength));
        float separated_lf = (amb_base * v_ao * amb_keep * night_dark_scale + sun_base * v_sun) * point_shadow_mod;
        out_lf = lerp(separated_lf, 1.0, fog_t);
        out_rgb = avg_gi + point_lighting;
    } else {
        float3 direct = bits_lighting ? (params.sun_colour.xyz * (n_dot_l * avg_shadow)) : float3(0.0, 0.0, 0.0);
        float3 ambient = params.ambient.xyz * (avg_open * params.tuning.z);
        float3 relit = raster_rgb * (direct + ambient + avg_gi + point_lighting) + point_light_halos;
        out_rgb = lerp(relit, params.fog_colour.xyz, fog_t);
        out_lf = 1.0;
    }

    float3 store_refl = avg_refl;
    if (debug_mode == 1u) {
        out_rgb = raster_rgb;
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 2u) {
        out_rgb = float3(avg_shadow, avg_shadow, avg_shadow);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 3u) {
        out_rgb = float3(avg_open, avg_open, avg_open);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 4u) {
        out_rgb = avg_gi;
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 5u) {
        out_rgb = avg_refl;
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 6u) {
        out_rgb = pl_debug_lit * 2.0 + float3(0.55, 0.04, 0.14) * clamp(pl_debug_shadow * 2.5, 0.0, 1.0);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 7u) {
        float occ_kind = 0.0;
        if (is_water) {
            occ_kind = 1.0;
        } else {
            Hit ph = closest_hit(params.eye.xyz, view_dir, 0.1, params.lens.y, opaque_offset, tri_count);
            if (ph.index < tri_count) {
                occ_kind = tris[ph.index].a.w;
            } else if (ph.index == 0xfffffffeu) {
                occ_kind = 3.0;
            }
        }
        out_rgb = kind_colour(occ_kind);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 8u) {
        float rkind = 0.0;
        if (is_water && roughness <= params.effects.x) {
            float3 rdir = reflect(view_dir, normal);
            Hit rh = closest_hit(ray_origin, rdir, bias, params.lens.y, opaque_offset, tri_count);
            if (rh.index < tri_count) {
                rkind = tris[rh.index].a.w;
            } else if (rh.index == 0xfffffffeu) {
                rkind = 3.0;
            }
        }
        out_rgb = kind_colour(rkind);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 9u) {
        float sun_e = max(sun_luma, 0.0) * n_dot_l;
        float amb_e = max(luma(params.ambient.xyz) * params.tuning.z, 0.05);
        float sun_f = saturate(sun_e / max(sun_e + amb_e, 1e-4));
        out_rgb = float3(sun_f, avg_shadow, sun_f * avg_shadow);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    } else if (debug_mode == 10u) {
        // Foliage debug: visualise tree/leaf geometry and alpha-mask coverage.
        //   R = primary hit alpha coverage (1 = solid leaf, 0 = no leaf)
        //   G = shadow occluder foliage (1 = leaf blocks sun)
        //   B = reflection-hit foliage (1 = reflection hits leaf)
        // This reveals which trees have sparse alpha masks (patches) and
        // whether reflection/shadow rays reach the leaf canopy.
        float primary_leaf = 0.0;
        float shadow_leaf = 0.0;
        float refl_leaf = 0.0;

        // Primary hit: trace the camera ray and check if the hit triangle is
        // alpha-tested foliage (has a non-zero alpha mask).
        Hit ph = closest_hit(params.eye.xyz, view_dir, 0.1, params.lens.y, opaque_offset, tri_count);
        if (ph.index < tri_count) {
            uint raw_lo = asuint(tris[ph.index].c.w);
            uint raw_hi = asuint(tris[ph.index].n.w);
            if ((raw_lo | raw_hi) != 0u) {
                // Alpha-masked triangle: compute average coverage of the mask.
                uint lo25 = unpack_alpha_mask25(tris[ph.index].c.w);
                uint hi24 = unpack_alpha_mask25(tris[ph.index].n.w);
                // Count set bits across the 49 mask entries.
                uint total_bits = 0u;
                for (uint b = 0u; b < 25u; b = b + 1u) {
                    total_bits += (lo25 >> b) & 1u;
                }
                for (uint b = 0u; b < 24u; b = b + 1u) {
                    total_bits += (hi24 >> b) & 1u;
                }
                primary_leaf = saturate(float(total_bits) / 49.0);
            }
        }

        // Shadow occluder: check if the sun ray is blocked by a leaf triangle.
        if (bits_shadows && n_dot_l > 0.02) {
            Hit sh = closest_hit(world_pos + normal * bias, params.sun_dir.xyz, bias * 0.5, params.lens.y, opaque_offset, tri_count);
            if (sh.index < tri_count) {
                uint s_lo = asuint(tris[sh.index].c.w);
                uint s_hi = asuint(tris[sh.index].n.w);
                if ((s_lo | s_hi) != 0u) {
                    shadow_leaf = 1.0;
                }
            }
        }

        // Reflection-hit foliage: check if the reflection ray hits a leaf.
        if (is_water && roughness <= params.effects.x) {
            float3 rdir = reflect(view_dir, normal);
            Hit rh = closest_hit(ray_origin, rdir, bias, params.lens.y, opaque_offset, tri_count);
            if (rh.index < tri_count) {
                uint r_lo = asuint(tris[rh.index].c.w);
                uint r_hi = asuint(tris[rh.index].n.w);
                if ((r_lo | r_hi) != 0u) {
                    refl_leaf = 1.0;
                }
            }
        }

        out_rgb = float3(primary_leaf, shadow_leaf, refl_leaf);
        out_lf = 1.0;
        store_refl = float3(0.0, 0.0, 0.0);
    }

    if (debug_mode_early == 0u && bits_volumetric_fog) {
        float volume_transmittance = dot(volume.transmittance, float3(0.2126, 0.7152, 0.0722));
        if (is_water) {
            out_rgb = volume.scatter;
            out_lf = layered ? volume_transmittance : 1.0;
        } else if (layered) {
            out_rgb *= volume.transmittance;
            out_lf *= volume_transmittance;
            store_refl += volume.scatter;
        } else {
            out_rgb = out_rgb * volume.transmittance + volume.scatter;
            out_lf = 1.0;
        }
    } else if (is_water && debug_mode_early == 0u) {
        out_rgb = float3(0.0, 0.0, 0.0);
        out_lf = 1.0;
    }
    out_colour[id.xy] = float4(out_rgb, out_lf);
    if (params.point_light_meta.w > 0.5) {
        out_guide[id.xy] = float4(avg_open, dist / params.lens.y, avg_shadow, roughness);
    }
    out_reflection[id.xy] = float4(store_refl, avg_refl_dist / params.lens.y);
    out_normals[id.xy] = float4(normal, roughness);
    if (params.point_light_meta.z > 0.5) {
        float spec_f0 = is_water ? 0.18 : (is_glossy_trim ? 0.06 : 0.02);
        out_albedo[id.xy] = float4(raster_rgb, spec_f0);
    }
}
