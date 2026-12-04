# Raywatcher volumetric fog and Sun/Moon god rays

## Independent effects

Raywatcher exposes two independent effects. **Volumetric fog** is an ambient/environment layer controlled only by **Enable volumetric fog**. **Sun/Moon god rays** are direct-light beams controlled only by **Enable Sun/Moon god rays**. Either effect can run by itself.

The god-ray pass is not a second fog or participating atmosphere. It adds direct Sun/Moon radiance only inside a bounded beam volume; it never adds fog opacity or ambient scattering. It does not illuminate open sky uniformly, colour blocker silhouettes, or reuse fog's noisy density field. Fog OFF leaves the fog output neutral regardless of the god-ray toggle.

## How real beams are formed

The 512×512 light-space visibility maps are generated from the Raywatcher BVH. They store direct-light transmission and the first opaque blocker depth. At each deterministic world sample, the **centre light path must be directly illuminated** (positive transmission). Eight wider neighbouring taps are used only to locate the canopy aperture and estimate its source depth. Opaque neighbouring taps cannot emit light: if the centre path itself is blocked, the sample produces exactly zero beam radiance. Dynamic character/NPC depth visibility must also leave the centre path illuminated.

A valid aperture emits a beam only on the receiver side of its canopy source plane. The beam fades in just below the aperture, has a hard maximum travel distance of **128 world units**, fades out through its last 30%, and fades to zero within 24 world units of the visible receiving surface. This prevents long streaks from striking or bleeding through the ground. The light-space aperture neighbourhood is wider than a single map texel and its blocked fraction is smoothed, avoiding razor-thin high-contrast edge slivers.

God-ray samples are deterministic and uniformly spaced along the view segment. They do not use fog's interleaved jitter or procedural medium noise. Fog keeps its own noisy sample positions, density, scattering, transmittance and history; no fog variable is used to determine whether a god ray exists. The camera ray is only the numerical integration path for a world-space beam; beam direction and aperture are determined by the real Sun/Moon direction and scene light blockers, not by camera alignment or a screen-space radial effect.

The shaft history stores a per-pixel beam-presence mask in its alpha channel. If a pixel has no current beam, its shaft result is written as exact zero and prior colour is not reprojected into it. Where a current beam exists, the history blend is clamped to the current beam neighbourhood and uses a lower accumulation weight to limit trails. This prevents coloured noise remaining on ground pixels after rays disappear.

## Controls

- **Enable volumetric fog** — toggles only ambient/environment fog.
- **Enable Sun/Moon god rays** — toggles only direct Sun/Moon beams. It does not enable fog.
- **Fog density** — fog extinction slider in thousandths; 1.0 maps to 0.001.
- **Ray energy** — controls radiance along valid aperture beams only; it is not an atmospheric density and cannot create haze.
- **God-ray brightness** — multiplier for direct Sun/Moon ray radiance.
- **Shaft occlusion contrast** — sharpens or softens the aperture's direct-light transmission mask; it does not turn blocked samples into sources.
- **Volume top height**, **Volume max distance**, and **Volume start distance** — shared world-sampling bounds. Samples stop at the nearer visible surface or camera far plane; the beam additionally stops at its 128-unit maximum and fades before the receiver.
- **God-ray quality** — Low / Medium / High allows up to 24 / 40 / 64 deterministic volume samples per ray. Short paths adaptively use fewer. Static light maps refresh only when their camera/light transform changes, subject to the existing Low/Medium/High refresh cadence.
- **Volumetric resolution** — Full, half, quarter, or eighth resolution.

All settings are stored in the Raywatcher module's own `[raywatcher]` section. Existing `canopy_fog_enabled` values migrate to both independent toggles, preserving the previous combined setting state. The legacy `canopy_shaft_density` setting is retained as the ray-energy control for existing configuration compatibility.

## Composition and temporal stability

Fog and god-ray radiance use separate output textures and temporal histories. The final depth-aware composition is fused into one fullscreen draw: RGB combines fog in-scattering with additive god-ray radiance, while alpha carries only fog opacity. When fog is disabled, its output is exactly neutral (zero RGB and full transmittance), so enabling rays cannot change fog opacity or fog colour.

Fog and god-ray histories both use existing object motion vectors for moving geometry and previous view-projection reprojection for static geometry. Both reject invalid history, camera teleports, off-screen/excessive-motion reprojections, and depth discontinuities. A Sun/Moon source transition invalidates only the god-ray history. God-ray history is additionally gated per pixel by current beam coverage: no current beam means zero history contribution and zero shaft output.

Reflection and refraction views do not invoke this feature; it is recorded only from the existing main-view Raywatcher render path. Disabling both effects or the whole Raywatcher module invalidates cached light maps and both temporal histories. The compute BVH is retained in Hardware mode whenever either effect is enabled.

## Performance and verification

The default volumetric resolution is quarter resolution. Low/Medium/High allow up to 24/40/64 march samples (with shorter rays adapting down), plus active 512×512 light-space map work and current-frame dynamic-actor depth passes. The direct god-ray path performs eight additional neighbouring light-map reads per sample to identify a canopy opening; these taps are deterministic and contain no procedural noise. When god rays are disabled, light-space maps and dynamic shaft depth passes are skipped; fog still runs without directional map lookups. When fog is disabled, its output remains neutral and only valid finite god-ray beams are composited.

GPU timing is reported as separate `canopy shaft maps` and `canopy fog` stages when timestamp queries are available. Actual GPU cost depends on BVH complexity, alpha-cutout layers, scene extent, adapter and driver. In-game visual verification and target-GPU timings remain required; no visual parity or frame-time target is claimed here.

## Known limitations

- The scene data does not expose a semantic leaf material class. Alpha-cutout masks and scalar opacity are used as a foliage proxy; masked non-leaf geometry may also attenuate direct light.
- The light-space maps cover a finite 2048-world-unit plane and trace up to 4096 world units. Samples outside the map footprint default to unoccluded visibility and cannot form a canopy aperture unless neighbouring in-map blockers are present.
- Fog and god rays share the volume height, start/end distance and resolution bounds, but their toggles, radiance, temporal histories and composite channels are independent. God-ray travel is additionally limited to 128 world units.
- Moon direction follows the tracked celestial clock, but lunar phase and phase-angle brightness are not modeled.
- No new external dependencies are required.
