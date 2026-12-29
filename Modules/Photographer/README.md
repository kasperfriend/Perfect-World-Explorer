# Photographer

Press **P** to enter or leave Photo Mode. Change the binding from Modules → Photographer.

The floating panel includes **Save screenshot**. It writes a clean PNG of the rendered 3D scene (without HUD, panel or gizmos) to the application-root `screenshots/` folder; output resolution follows the active world render scale. Captures are named `Photographer-<timestamp>.png`. The panel also controls FOV, optical zoom, camera roll and 20 colour looks. Manual grading includes exposure in EV, contrast, saturation, vignette and stable per-pixel film grain. Composition overlays include rule-of-thirds, a center crosshair and optional 4:3, 16:9 or 21:9 framing guides. World simulation is paused on entry; turn off **Freeze world simulation** to resume the world without leaving photo mode.

The lighting panel contains three independent light tabs. Each light has enable, colour, intensity, reach, spotlight direction and cone width, edge smoothness, emitter source size, and optional ray-traced shadows. Use the coloured X/Y/Z axis handles for precise world-axis movement, drag the centre to move in the camera plane, or hover over the centre and use the mouse wheel to move in depth. Numeric position fields are available too. Reset and Aim at camera actions make light setup quicker. Enable Raywatcher for the three lights to contribute dynamic ray-traced illumination and shadows.

Looks: Off, Vivid, Warm, Cool, Sepia, Monochrome, Noir, Vintage, Faded, Teal & Orange, Golden Hour, Arctic, Forest, Rose, Lavender, Infrared, Bleach Bypass, Night Vision, Retro Film, Cinematic, Soft Contrast.


### Panorama and upscaled captures

- **Save 360° panorama** renders six square 90° views around the current camera position and stitches them into a 2:1 equirectangular PNG (2:1 output; face resolution follows the smaller dimension of the active world render target). The app is blocked during the six-view capture; the world simulation clock is held for the capture.
- **Upsampled screenshot** enables a 100–400% output scale for regular screenshots. The app pauses while the captured image is enlarged with Lanczos resampling and written as a PNG. 400% is 4× width and height (16× pixels); it increases output dimensions but does not invent additional scene detail.
