# Raywatcher startup shader and pipeline caches

This note records what is actually cached on the pinned renderer stack. It intentionally does not claim that a cached shader module is a cached native GPU pipeline.

## Persistent caches that are implemented

| Layer | Persisted data | Key / validation | What is still created at startup |
|---|---|---|---|
| `shader_cache.rs` | Naga-generated SPIR-V words | Shader source digest plus a versioned envelope; corrupt or mismatched entries are rejected | A device-specific `wgpu::ShaderModule` and its backend compilation |
| `dxr.rs` | D3D12 driver compute-PSO cached blob for the Raywatcher trace kernel | DXIL + serialized root signature + adapter LUID; version, magic, key and payload length are checked | The D3D12 root signature and `ID3D12PipelineState`; the driver consumes the cached blob and can reject it |
| `scene_cache.rs` | Harvested CPU scene arrays and BVH | Geometry/source fingerprint, scene inputs, versioned envelope and SHA-256 payload checksum | GPU buffers, BLAS/TLAS and the rest of device-bound Raywatcher state |

The D3D12 PSO cache is deliberately device-scoped. A driver update or adapter change can invalidate a blob; the code removes a rejected blob, retries once without it, and stores the fresh driver blob. Cache hits and misses are logged.

## Why there is no wgpu::PipelineCache on this DX12 path

The project pins wgpu 0.19 and uses its D3D12 backend. That API version does not expose the later PipelineCache / Device::create_pipeline_cache interface. The current upstream wgpu documentation also describes its application-managed PipelineCache as Vulkan-only; it is not a route to persist D3D12 graphics/compute pipeline blobs for this build.

Therefore this branch does not add a guessed PipelineCacheDescriptor, does not bump wgpu just to reach an API that still does not support D3D12, and does not conflate SPIR-V caching with native pipeline caching. Native D3D12 cache support remains explicit and limited to the compute PSO path where the API provides D3D12_CACHED_PIPELINE_STATE.

## Relevant implementation

- src/modules/raywatcher/shader_cache.rs: source-keyed SPIR-V cache and device module creation timing.
- src/modules/raywatcher/dxr.rs: adapter-scoped D3D12 compute-PSO cache, rejection/retry path and compile timing.
- src/modules/raywatcher/scene_cache.rs: persistent geometry/BVH cache.

A normal wgpu render/compute pipeline is still device-bound and rebuilt when the device is recreated. That remaining work is reported as a limitation, not misrepresented as cached.
