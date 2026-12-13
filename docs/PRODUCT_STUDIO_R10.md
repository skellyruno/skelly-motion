# Product Studio R10 — Lustre / hardware fidelity repair

R10 preserves the R9 30-second, 18-shot clock and all previous modes. The user's feedback identified overly dark modeled modules and incorrect knobs. The repair is intentionally about faithful product appearance, not adding another visual theme.

## Root cause and correction
- Unlit capture textures had sRGB sampling enabled in the software OpenGL path and were being output darker than their actual display-referred colors. The new native stage uploads already display-referred capture textures without sRGB decoding; a bounded 0.94 power curve provides a small shadow lift without clipping. PBR material lighting remains separate.
- Direct native projection measurements of six Bell 73 faceplate patches confirmed the issue: at source (650,220), actual capture RGB was (83.8,92.0,96.7), R9 (22.7,27.6,30.5), and the corrected path (89.8,98.0,102.6), on an 8-bit scale (five-by-five rendered means versus seven-by-seven source means). This is a source-color fidelity measurement, not a generic brightness benchmark.
- Five Opto C cap centers were shifted vertically by approximately five pixels. Corrected using the real 1260x842 capture. All 17 reviewed control footprints now use a continuous pixel-registered shallow raised mesh; the actual complete faceplate texture remains intact, preserving the source cap, rim, shadow, pointer and ticks. No duplicate ring, cutout seam, or inpainting underneath the moving camera. Independent module enclosures and raised display housings remain 3D. The new knob surface is editorial relief rather than an independently animated mechanical knob.
- A separate round-cap experiment was rejected during visual review because baked contact shadows remained awkward at oblique angles. The continuous surface gave a closer match. Neutral fill and less glossy metal enclosure finishes keep the modeled sidewalls readable.
- R9 and R10 side-by-side native renders inspected in six corresponding shots. No changes to the actual plugin or original captures.

## Verification and operation
```sh
python studio_product_lustre.py ./captures ./film.mp4 --soundtrack ./owned-track.mp3 --preview --native
```
Use the same hash-verified Quick4 capture pack as R9. Existing Library kit recovered locally; all 13 entries in the archive's SHA256SUMS.txt matched. The newer Library search returned no results, so the verified existing cache was reused. Exact local R9 source matched afcaa8132ec7620e7fe17603acf45b43cf420eb9. R9 all eight applicable CI workflows passed. Local focused R9/R10 regression: 8 passed, including native color fidelity on a known RGB fixture, all 17 relief footprints, deterministic seeking and display-state reset. Native OpenGL is software-rendered; physical GPU and fresh high-resolution capture remain unverified.

The soundtrack is supplied locally, opening 30 seconds, 139 measured transients, no media or owner audio committed. No claims of live DSP, independently rotated knobs, or reference parity. Main unchanged; exact-head R10 CI remains required.
