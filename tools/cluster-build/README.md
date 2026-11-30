# Cluster page builder

A workspace binary for offline construction of per-page cluster LOD data.
The mesh optimizer is pinned to `meshopt = 0.6.2`.

## Input format

The page interchange format is little-endian:

| Field | Type |
| --- | --- |
| Magic | 8 bytes: `PWEINP01` |
| Vertex stride | u32 |
| Position byte offset | u32 |
| Vertex count | u32 |
| Index count | u32 |
| Vertex data | `vertex_count * stride` raw bytes |
| Indices | `index_count` u32 values |

Positions are three f32 values at the supplied byte offset. Remaining vertex
attributes are opaque and copied unchanged. Indices must form complete
triangles and reference valid vertices.

## Run

```powershell
cargo test --locked --manifest-path tools/cluster-build/Cargo.toml
cargo run --release --locked --manifest-path tools/cluster-build/Cargo.toml -- page.pwin page.pwlod
```

The output contains a versioned header, node table, source vertex bytes, and
concatenated index ranges for all hierarchy nodes. Leaves use meshlets capped at
64 vertices and 124 triangles. Adjacent nodes are paired and simplified to
approximately half the combined triangle count per level.

The input interchange is not the viewer's current page-cache record. Exporting
a real client page and teaching the renderer's cache reader/writer to consume
these LOD payloads are follow-on runtime integration work.
