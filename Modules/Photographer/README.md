# Photographer

Press **P** to enter or leave Photo Mode. Change the binding from Modules → Photographer.

The floating panel includes **Save screenshot**. It writes a clean PNG of the rendered 3D scene (without HUD, panel or gizmos) to the application-root `screenshots/` folder; output resolution follows the active world render scale. Captures are named `Photographer-<width>x<height>-<timestamp>.png`. The panel also controls FOV, optical zoom, camera roll and 20 colour looks. Manual grading includes exposure in EV, contrast, saturation, vignette and stable per-pixel film grain. Composition overlays include rule-of-thirds, a center crosshair and optional 4:3, 16:9 or 21:9 framing guides. World simulation is paused on entry; turn off **Freeze world simulation** to resume the world without leaving photo mode.

The lighting panel contains three independent light tabs. Each light has enable, colour, intensity, reach, spotlight direction and cone width, edge smoothness and emitter source size. A light enabled from the panel is placed in front of the current camera and aimed forward into the scene. Use the coloured X/Y/Z axis handles for precise world-axis movement, drag the centre to move in the camera plane, or hover over the centre and use the mouse wheel to move in depth. Handles remain inside their clickable area and dragging is relative to the position at the start of the gesture. Numeric position fields are available too. Reset and Aim at camera actions make light setup quicker. Enable Raywatcher Combined to render the lights through the existing ray-traced lighting and shadow pipeline; shadow behaviour is controlled globally by Raywatcher, not by a redundant per-light checkbox.

Looks: Off, Vivid, Warm, Cool, Sepia, Monochrome, Noir, Vintage, Faded, Teal & Orange, Golden Hour, Arctic, Forest, Rose, Lavender, Infrared, Bleach Bypass, Night Vision, Retro Film, Cinematic, Soft Contrast.


### Panorama and supersampled captures

- **Save 360° panorama** renders six square 90° views around the current camera position and stitches them into a 2:1 equirectangular PNG (face resolution follows the smaller dimension of the active world render target). Every face runs the normal raster scene, photographic post-processing and the separate Raywatcher pass when enabled, so the panorama retains the same scene effects as an ordinary view. The app is blocked during capture and restores the original camera view afterwards.
- **Supersampled screenshot** offers 100%, 200%, 300% and 400% output scales. It renders a grid of sub-pixel camera samples and interleaves them into a genuinely higher-detail still; 400% uses 16 scene renders (4×4 sample positions) to produce 4× width and height (16× the pixels). This is SSAA (super-sampling), not MSAA and not Lanczos resizing. The app pauses during capture; scene effects and Raywatcher are evaluated for each sample.
