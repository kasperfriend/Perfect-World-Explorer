# Raywatcher independent volumetric god rays

The independent god-ray pass adds celestial-light scattering without changing the canopy-fog medium, density, near-camera start, or integration distance. It is disabled by default.

## Controls

All keys live in the existing `[raywatcher]` settings section:

- `godrays_enabled`: enables the effect (default `false`)
- `godrays_intensity`: additive HDR radiance multiplier, clamped to 0–4 (default 1)
- `godrays_medium_density`: independent Beer–Lambert extinction coefficient, clamped to 0–0.002 (default 0.00042)
- `godrays_medium_height`: vertical density ramp scale, clamped to 128–2048 world units (default 768)
- `godrays_max_distance`: independent march limit, clamped to 256–4096 world units (default 2048)
- `godrays_quality`: `low` (16), `medium` (24), or `high` (32) samples
- `godrays_moon_enabled`: enables the moon source (default `true`)

The march target is always half resolution. Medium density and vertical falloff are independent of the canopy-fog medium. Quality selects 16/24/32 stratified integration steps. Density variation uses a low-frequency world-space field with a weaker fine octave; its lattice hash uses integer avalanche operations rather than per-corner transcendental functions. The field is anchored in world space and drifts very slowly along a fixed wind direction, so it does not swim with camera motion; the displacement is small enough to remain temporally stable. The shared static and dynamic visibility maps are 768×768; edge-aware visibility reconstruction preserves narrow silhouettes without hard nearest-neighbour filtering. Visibility fades smoothly across the final two texels inside the finite map footprint, preventing a hard shaft cutoff at its border; samples outside the traced footprint remain fully unlit. The visibility reconstruction now leans more toward the bilinear average at silhouette boundaries (while retaining a nearest-sample contribution), producing softer penumbrae without discarding thin blockers.

## Rendering path

1. Raywatcher's shared celestial visibility owner refreshes the existing 768×768 sun/moon BVH transmittance maps at its existing cadence and renders current-frame dynamic character/Populator occluder depth maps.
2. The god-ray compute pass reconstructs each half-resolution view ray from reversed-Z depth, caps the ray just in front of the first visible surface (with a small receiver clearance) or at the independent god-ray distance, and integrates 16/24/32 exponentially distributed samples, according to the selected quality.
3. Each sample evaluates Beer–Lambert extinction and a Henyey–Greenstein phase term. Stratified jitter moves the evaluation point inside each exponential segment while integrating the complete segment range, including the final tail. The source phase is evaluated at three scales (sharp forward shaft, medium penumbra, broad low-energy scatter). Their weights broaden progressively with camera-to-sample distance while Beer–Lambert view transmittance naturally attenuates distant samples. Every lobe remains gated by visibility contrast, so distant softness does not become a uniform fog overlay. A restrained two-frequency 3D density variation is sampled in world space, so the medium has natural low-frequency structure and does not swim with camera movement; its fine octave is deliberately weaker to avoid visible grain. The source is gated by local visibility contrast in the shared static and current-frame dynamic maps, so uniformly unoccluded space does not add a broad coloured fog layer. Moonlight uses an approximate illuminated lunar fraction derived from the apparent sun/moon directions, suppressing new-moon shafts and strengthening full-moon shafts. Temporal history tracks both sun and phase-weighted moon radiance, so lunar phase changes reduce history weight instead of leaving stale brightness. The volume march does not issue per-sample scene/DXR queries; the shared light-space visibility maps are still ray-traced from Raywatcher's scene BVH.
4. A separate temporal pass reprojects with object motion when available and camera matrices otherwise. It rejects camera cuts, out-of-bounds or excessive motion, depth disagreement, large light-direction jumps, and visibility-map recentering. During gradual celestial movement or radiance changes, it smoothly reduces history weight. History is clamped to the current 3×3 neighborhood.
5. A depth-aware bilateral upsample adds the result to the HDR destination. The composite uses additive blending and emits no alpha coverage, so it does not replace or tint the underlying image.

Canopy fog and god rays are independent layers. Enabling god rays does not disable canopy fog's ambient or directional sun/moon scattering, and the canopy moon-shaft toggle remains effective. If both are enabled, canopy fog is composited first with its transmittance blend, then god rays are added with a separate additive HDR composite. Their density, distance, start-distance, quality, intensity, and history remain independent. This intentionally allows both layers to contribute; tune their strengths separately if their combined radiance is too strong.

## Limitations and validation

Canopy fog and god rays remain Raywatcher RT effects and require Ray Tracing Mode to be enabled (Software or Hardware). Turning the mode Off disables both, even if their individual checkboxes remain selected. When either volumetric effect runs without core replacement effects, the native raster scene remains untouched and the core path tracer is skipped; the shared visibility maps are still generated from the RT scene BVH. The effect requires the CPU BVH visibility-map path and uses the existing light-space map footprint (2048 world units) and depth range (4096 world units). The volumetric integration distance is independently adjustable up to 4096 units; samples outside the finite visibility-map footprint contribute no god-ray light, avoiding false open shafts where visibility data is unavailable. Runtime image quality, adapter storage-texture support, and GPU timing should be checked on the target machine.
