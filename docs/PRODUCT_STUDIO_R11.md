# Product Studio R11 — ARTISAN

Additive hardware asset path for the existing 30-second Chronicle/Lustre edit. No replacement of earlier directors, published plugin states, or main.

## Original source assets

- Exact Skelliere source handoff at fac3b6a44ca9b3eb116fa86c63849874537d0ff6: GitHub artifact 16124064021. Source archive checksum passed. Original 256x256 RGBA `assets/knob_cap_big.png` Git blob 3906e520d102b83751e08061c5fc0115187a27d8; SHA-256 0f8a8d11a84574a79405c79c4803b647fe63f85aa2dd1eb495b9cb4d46b701b7. Supply that existing owner asset externally; do not commit a duplicated binary.
- Port the original `Source/AnalogHardwareMath.h` turned-metal and engraving equations and `Source/Look.h` rotation mapping. Render new 512x512 cap materials (optional 256/1024 internally) with source artwork alpha, independent visual pointer angle and light phase. This is analytic shading on a native rounded lathe, not an independently ray-traced top material. Sidewalls use VTK PBR.
- Correct the 17 separate control caps, retain genuine labels, tick marks and captured values. Fill the old cap interiors only. Control angles in the film are visually reviewed estimates, not recovered normalized automation values. Captured readout shots and complete rack remain genuine. The new set_angle interface changes a single cap's pointer and engraving independently; not a real plugin parameter or DSP trace. No invented control motion in the advertisement.
- Recovered the 150% effect identity catalog at the same source commit, artifact 16125324208. Four actual 1890x1263 images cover other module configurations. Not substituted into the exact approved four-module film capture (1260x842). A fresh 2x capture of that exact layout remains needed.
- Verified the recovered November 26 Quick4 offline kit's 13 listed SHA-256 entries in this session. No local JUCE build or fresh capture claimed.

## Usage

```sh
python studio_product_artisan.py ./captures ./film.mp4 --art ./source/assets/knob_cap_big.png --soundtrack ./owned-track.mp3 --preview
python studio_product_artisan.py ./captures ./film-hd.mp4 --art ./source/assets/knob_cap_big.png --soundtrack ./owned-track.mp3 --native-limit 1920
python studio_product_artisan.py ./captures ./vertical.mp4 --art ./source/assets/knob_cap_big.png --soundtrack ./owned-track.mp3 --format portrait --preview
```

Native OpenGL/VTK required. Earlier R10 is the fallback. No silent fallback. Cache at most 192 generated texture entries; light phase quantized at .02 rad increments. No physical GPU speed claim.

## Verification

- Seven focused R10/R11 tests passed locally, including four R11 cases: digest rejection, independent material and angle, local cap repair, native independent control and deterministic seeking. Exact tested source blobs 82a925e4127b781e058d808fc8d40ef3a82087e4 and 8ec3df88810f81b28a5f03957546f39edd7d94e4.
- Mesa llvmpipe EGL software OpenGL. 960x540 native landscape preview completed in 207.92s in this constrained environment; no claim of improved end-to-end speed. Actual 720 decoded frames at 24 FPS and exact 30-second video/audio tracks. Inspected all 18 decoded shot midpoints.
- Native 1920x1080 and 1080x1920 stills for two detail shots were rendered at full output resolution. Full HD and vertical motion exports not qualified.
- Original 30-second shot clock and opening soundtrack preserved. Initial encoder audio measured -0.3 dBTP; final private preview remuxed the existing R10 finished AAC audio unchanged (measured -13.7 LUFS, -5.3 dBTP on the prior finished soundtrack). Exact duration and complete final decode verified. The CLI itself still needs improved default audio finishing; remux was an output-only correction. No private track or media committed.
- Remaining: native high-resolution capture of exact target scene, fully independent faceplate and glass material assets, real parameter/DSP trace, GPU render validation and packaged GUI integration. The new cap top is analytical source-derived material; it is not fully physically based hardware or reference-quality qualification.
