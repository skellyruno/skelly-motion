# Product Studio R9 — Chronicle: 30-second feature-led film

Additive to earlier directors. No changes to the plugin, previous product directors, or published parameter identities. The user-owned soundtrack is external and must not be committed.

## Root causes and corrections

The earlier 14-control relief used broadly shared radii, coarse machined ridges and exaggerated depth. Some baked cylinder rims remained in the underlying screenshot. Chronicle calibrates all 17 visible controls on the verified 1260 × 842 Skelliere capture, with per-cap center/radius, removal of the old baked silhouettes, shallow smooth 96-segment metal walls, dark mounting collars and the original face/pointer texture. The faceplate outside the repair masks and the original top-cap pixels are unchanged. This is reconstructed editorial geometry, not measured CAD; the top textures still contain their original baked lighting. The former nonuniform scaling in the initial split layout was rejected in favor of an aspect-preserving center crop. Portrait reel and paired-control views are fitted independently.

Eighteen authored scenes across exactly thirty seconds emphasize identifiable controls, dynamics, EQ, two genuine Tape Echo time states, modulation, assembly and a full product reveal. The soundtrack is the first 30 seconds of the supplied source, analyzed for transients rather than forcing a tempo grid; the selected source requires -5.9564 dB peak-derived headroom and short fades without changing tempo or pitch. Measured 139 attacks, 16/17 internal cuts within half a frame of a detected transient. No assertion of actual DSP-linked continuous automation or plugin sound demonstration.

## Reproduction

Use the exact reviewed Quick4 asset pack from Skelliere commit fac3b6a44ca9b3eb116fa86c63849874537d0ff6 (artifact 16126202157), the existing hash checks, and the existing optional VTK/OpenGL runtime. Recovered offline kit checksum manifest passed.

```sh
python studio_product_chronicle.py ./captures ./chronicle.mp4 --soundtrack ./owned-track.mp3 --native
python studio_product_chronicle.py ./captures ./chronicle-vertical.mp4 --soundtrack ./owned-track.mp3 --native --format portrait --preview
```

The native stage is bounded at 960 pixels on the long side, regardless of final delivery size. The source is a 1260 × 842 screenshot. Software OpenGL is not physical GPU rendering. Native mesh mode remains an explicit CLI option, not a packaged graphical editor. Native 3D, file export, full clock, crop preservation and seeking have distinct tests.

## Verification

R8 exact head passed all eight applicable CI workflows (optional narration skipped). R9 five focused tests passed after the final aspect-preserving crop correction, including the native OpenGL test (SKELL_PRODUCT_MESH_TEST=1). Implementation and regression tests exactly match locally tested Git blobs afcaa8132ec7620e7fe17603acf45b43cf420eb9 and dcdc4266483cea82b7421c12835c8b26abd14b13. Full R9 CI and physical Windows/graphics validation are separate gates.

The largest remaining visual quality gap is source material: capture-derived knob faces and display art cannot fully substitute for layered albedo, normal and roughness assets, designed glass, true continuous parameter samples and art-directed full-resolution materials. Next native capture work should produce higher-resolution lossless control layers with parameter IDs, timestamps and real before/after audio rather than upscaling baked screenshots or inventing motion. Main remains protected.
