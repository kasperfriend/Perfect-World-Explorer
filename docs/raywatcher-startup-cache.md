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

## Scene identity, storage limits and tree reuse

The harvested-scene key includes the full 256-bit world-content digest (covering the immutable terrain-source fingerprint and every per-page ray-geometry fingerprint), the loaded tree-species fingerprint, water geometry, harvest configuration, camera position, view direction, view-projection matrix, view distance, base terrain cell size, LOD scale, page/tree triangle budgets and the active CPU-BVH/DXR mode. These camera inputs are hashed at their exact floating-point bit patterns; this is a conservative disk-cache key, not a quantized yaw/pitch sector. The in-memory rebuild hysteresis is separate: the live content signature includes a quantized view-direction sector (16 yaw by 8 pitch), because terrain and proxy harvesting are frustum-limited and SpeedTree billboards depend on view direction. Crossing into another sector is therefore a scene-input change and is coalesced with streamed content for 1.5 seconds; horizontal travel, configuration changes and far-distance buckets also drive the rebuild policy. The shorter 64-bit content value remains only a fast in-memory rebuild signature; it is not used as the persistent cache's sole content identity. The cache stores the triangle/material arrays, BVH nodes and order, bounds and build metadata. Each file has a format version, key and SHA-256 payload checksum; invalid files are deleted and rebuilt.

- One scene-cache file is limited to 512 MiB.
- The scene-cache directory is pruned oldest-first to a 2 GiB total budget, while protecting the entry currently being written.
- The in-process tree-instance cache retains at most 300,000 expanded triangles. Its key includes tree source fingerprint, species ID, placement, chosen LOD and a tightly quantized billboard view direction.
- A disk scene-cache hit skips harvesting and BVH construction. The tree instance cache additionally reuses expanded world-space tree geometry when a later camera-driven scene build selects the same placement and LOD.

## Startup order and progressive scene availability

Raster-first behavior is retained:

1. The normal raster world pass runs first.
2. Raster terms are not suppressed until RasterOverrides::for_plan_when_ready sees a complete RT frame.
3. raywatcher_record runs after the world pass; if no scene is ready, it returns without replacing the raster image.
4. On a scene-cache miss, the background harvester publishes a bounded near-camera scene first (up to 512 world units), then continues with the complete far scene. The near result is explicitly marked partial and cannot satisfy a complete-scene cache lookup. The final result replaces it.
5. If the worker is cancelled or disconnects after the near pass, that partial scene is not accepted as a completed build; the next frame schedules a replacement.

A cache hit publishes the complete scene directly and skips the two harvest passes.

## Rebuild and cancellation policy

Content snapshots are coalesced for 1.5 seconds. Every distinct terrain/content/far-distance signature restarts that quiet window. A pending worker for the same newest snapshot is allowed to finish; a worker for an older snapshot is cancelled only after the newer snapshot is stable. Explicit configuration changes and sufficiently large camera jumps can cancel an obsolete worker immediately. Ordinary streamed page changes do not repeatedly cancel and restart CPU work.

## Upload waits and diagnostics

The world-terrain startup upload path submits bounded batches and calls Maintain::Poll instead of waiting for GPU completion on the render thread. Queue ordering keeps later draws behind the uploads, while completed staging resources can retire as the device progresses. The two Maintain::Wait calls remaining in the terrain upload file are test readbacks. Other waits elsewhere are scoped to asynchronous pipeline validation, swapchain handover, SDK initialization or explicit readback; they are not the main-thread terrain startup flush removed here.

Raywatcher build timing is always written to the diagnostics log raywatcher-builds.log; it does not require an environment variable. The log retains at most 256 recent build rows and updates the active build row as phases complete. Its CPU worker duration already includes the near pass; near-pass time is shown separately as a sub-phase and is not added a second time. The snapshot also includes terrain sampling, tree harvesting, real-mesh proxy work, BVH build, GPU upload, shader-module creation, device-specific wgpu pipeline prewarm/validation, DXR BLAS/TLAS, DXR PSO creation and DXR resource setup. Pipeline prewarm is included once in aggregate work; shader-module creation is shown as a nested phase for cache diagnostics and is not added a second time. The worker and device phases can overlap, so aggregate work is not a substitute for a measured end-to-end wall-clock startup time. DXR resource timing is correlated with the scene build even when the near scene initializes the GPU before the far pass finishes.

## Validation boundary

CI can validate compilation, tests and the Windows DX12 build. It cannot provide RTX 3080 cold/warm startup measurements. Those require running this branch on the target GPU with an empty scene cache (cold) and then the same world/settings again (warm); no hardware timings are fabricated here.
