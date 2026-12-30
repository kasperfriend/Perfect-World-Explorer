# Automatic world PBR

## Art-direction target

Perfect World is a stylised, hand-authored MMO world rather than a physically scanned environment. Its look depends on painted diffuse maps, vertex colours, day/night terrain lightmaps, atmosphere, billboard foliage, low-poly silhouettes and emissive/translucent scenery. A blanket metallic/roughness conversion would make grey rock look like chrome, turn painted leaves into plastic, double-light the terrain and damage the original colour palette.

This feature therefore targets **material depth, not wholesale relighting**. It is opt-in and the disabled path preserves the legacy shader response.

## What can be inferred automatically

Most world assets do not ship modern ORM, metallic/roughness or normal maps. A diffuse texture alone cannot reveal physically accurate material properties. The fallback is intentionally conservative:

1. Authored geometry normals remain authoritative. No synthetic height or normal map is inferred from diffuse brightness: painted brushwork, mip transitions, lightmaps and shadows are not reliable height cues.
2. Opaque diffuse-only world materials default to dielectric. A narrow yellow/brass hue cue is allowed to raise F0 slightly; neutral grey is never treated as metal because stone, ash and painted surfaces are common.
3. Roughness is assigned by renderer-owned surface family: terrain is very rough, foliage almost fully rough, and ordinary architecture/scenery receives a broad highlight.
4. Existing skinned-model material power/specular constants provide stronger smoothness evidence. Their native Blinn highlight is replaced with a GGX lobe only with PBR enabled and only on ordinary opaque materials. Face shaders retain their dedicated native highlight/gloss behavior.
5. A shared Cook–Torrance/GGX implementation supplies the normal distribution, Schlick-Smith geometry and Schlick Fresnel terms.

## Material-family behaviour

- **Layered terrain:** preserve authored day/night lightmaps, texture masks and baked shadows. The PBR path applies a low-energy GGX sun lobe and a Fresnel diffuse-energy factor; it never adds a second direct diffuse/sun term on top of the lightmap.
- **Opaque scenery and BMD:** retain native albedo and vertex/baked colour. Add restrained specular after the existing diffuse result; skip alpha-blended material bands.
- **Trees and foliage:** preserve cutout thresholds, wind, LOD dither and regional lighting. Use extremely rough material response and very low specular; no coating that makes leaves plastic.
- **Grass:** uses the central world shader and inherits the same setting while retaining alpha, wind and area lightmap logic.
- **Skinned/rigid models:** reuse authored material power and specular values for GGX. Keep special face/skin/eye shaders on their recovered native path.
- **Water, particles, ribbons, decals and emissive effects:** remain on purpose-built shaders. They are not generic opaque diffuse materials.

The setting is packed into the shared world frame uniform so main, mirror and refraction views always agree.

## Tool usage

From the repository root, with Pillow installed:

```powershell
python tools/pbr-material-census.py "E:\\PandaWowee\\WoW\\element\\textures" --output "Findings\\pbr-materials.json"
python tools/pbr-material-census.py "E:\\PandaWowee\\WoW\\element\\textures" --output "Findings\\pbr-materials.json" --generate-normals --normal-dir "element\\pbr-generated-normals"
python tools/pbr-visual-regression.py "captures\\pbr-off" "captures\\pbr-on" --performance-csv "captures\\frame-times.csv" --require-scenes
```

The generated normal maps are intentionally opt-in and low-confidence; do not enable them globally without visual review.

## Starting material profiles

These are conservative authoring defaults for the sidecar generator, not measured physical constants. Review them against the original game art before shipping a profile:

| Family | Roughness | Metalness |
|---|---:|---:|
| Polished metal | 0.15–0.30 | 0.6–1.0 |
| Ordinary metal | 0.30–0.50 | 0.4–1.0 |
| Wood | 0.55–0.85 | 0.0 |
| Stone / masonry | 0.75–0.95 | 0.0 |
| Soil / sand | 0.90–0.99 | 0.0 |
| Leather | 0.55–0.80 | 0.0 |
| Cloth | 0.80–0.95 | 0.0 |
| Foliage | 0.90–0.99 | 0.0 |
| Glass / crystal | 0.05–0.20 | 0.0 |

The current shader's automatic classifier intentionally stays more conservative than these ranges: only a narrow gold/brass cue can raise metalness, and diffuse-only foliage remains very rough.

## Energy handling\n\nThe direct-light path applies a Schlick Fresnel diffuse-energy factor and suppresses diffuse as the conservative metalness cue rises, rather than adding the GGX lobe at full diffuse energy. This is a bounded approximation because the existing world lighting still includes authored baked terms and is not a fully linear HDR/IBL pipeline.\n\n## Visual and performance regression tooling

`tools/pbr-visual-regression.py` compares paired baseline/PBR PNG captures for the required town, forest, mountain, grassland, dungeon, water, day and night scenes. It reports mean and 95th-percentile pixel difference plus changed-pixel fraction. An optional CSV (`scene,mode,frame_ms`) adds median and p95 frame-time summaries. Run it with `--require-scenes` in a capture-validation job so missing scene pairs fail loudly. The script does not capture scenes itself; the viewer still needs repeatable capture automation and reviewed reference images.

## Reflections and ambient occlusion

The project already has a separate Raywatcher renderer with real ray-traced reflections, hemisphere-sampled ambient occlusion, shadows and diffuse bounce lighting. The Graphics → PBR subtab links to that module rather than introducing a second, incomplete screen-space implementation that could double-light the scene. Raywatcher owns replacement of the raster terms when its output is ready.

This means those effects are available through Raywatcher, but they are not yet controlled by the PBR toggle itself and require Raywatcher to be enabled/configured separately.

## Performance and fallback

The toggle defaults off. When enabled, the extra work is local to opaque material fragments: a few dot products/powers and GGX terms. It does not generate or store full-world texture maps, duplicate texture atlases, require new assets or allocate a screen-space PBR buffer. Existing resolution, antialiasing and upscaling settings remain independent.

## Future accuracy work

The next meaningful accuracy step is a persistent material sidecar built during asset census: verified per-texture semantic labels, explicit roughness/metalness/height confidence, and optional offline normal maps. `tools/pbr-material-census.py` now builds a reviewable JSON sidecar from extracted texture folders, classifies likely material families from paths, records image statistics, and can optionally generate explicitly low-confidence diffuse-luminance normal maps. The current branch does not yet load this generated sidecar or those normal maps in the runtime renderer. Original model/skin/shader metadata should always outrank colour heuristics. The current path is an adaptive fallback for the existing diffuse-only world corpus, not a substitute for authored PBR maps.
