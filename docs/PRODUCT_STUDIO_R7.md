# Product Studio R7 — Foundry

New creative direction, not a destructive rewrite of the verified render and export infrastructure. R3–R6 remain available. The twelve-shot authored sequence is inspired by the supplied soundtrack and genuine Skelliere effect artwork. No private audio, capture pixels, output films or fonts are committed.

## Production

```sh
python studio_product_foundry.py ./captures ./film.mp4 --soundtrack ./owned-track.mp3 --start 9 --native
python studio_product_foundry.py ./captures ./vertical.mp4 --soundtrack ./owned-track.mp3 --start 9 --native --format portrait --preview
```

The CLI supports landscape/portrait/square, 15/30/60 seconds, a preview switch, explicit source interval and optional native VTK/OpenGL stage. The current story is Skelliere-specific; longer durations retime the authored sequence, not automatically invent shots. Exact existing 31 Quick4 asset hashes plus three additional genuine effect-art hashes are required. The native stage caps its longest internal dimension at 1280 pixels and composites to requested output dimensions. Other shots render directly to the output canvas. Native failure is explicit, not a silent fallback.

New independent beveled metal surrounds, optical orbit/convergence, captured skull opening, oversized typography, dedicated genuine art interludes, real ordered reel motion samples, separate captured time-state readouts, and short directional transitions. Original faceplates and pointer textures remain capture-derived. The experimental relit procedural knob-face material was rejected after its visual review showed loss of markings and flat highlights. The retained native stage reconstructs surrounds and metal grips editorially; it is not measured physical hardware or a fresh plugin capture. No live parameter trace or audio effect demonstration.

## Verification

- Previous R6 exact-head CI: all eight applicable workflows passed, optional narration skipped. Recovered source archive provided exact existing R6 source blob. The local Quick4 offline archive checksum manifest contained 13 entries and all 13 verified. Reviewed December 8 captures reused; no fresh high-resolution native capture.
- Exact final local R7 source and test blobs: ae8cb731a2a7454069214ae9a5f02dbcab655fcc and 9f5184bed42f9da784f10fecbaf49161dc79d4ed. Combined R3–R7 suite: 58 passed with native test enabled and actual capture root supplied. Synthetic capture tests cover all twelve shots, landscape/portrait/square, exact frame counts, invalid frame indices, hash rejection, ordered seeking, audio coverage, no-overwrite and native group restoration.
- Owner-supplied 15-second excerpt from 9–24 seconds. Measured 67 multiband attacks, 10 of 11 internal cuts within half a frame of a detected attack. One authored boundary retained. -4 dB source gain plus short entrance and exit fades; pitch and tempo unchanged. Encoded landscape: -9.1 LUFS, -1.3 dBTP.
- H.264/AAC landscape 1920x1080, native portions rendered internally 1280x720; vertical 540x960 native preview. Both 360 decoded frames at 24 FPS and 15.000 seconds audio and video. Local elapsed landscape 81.09s, portrait 50.37s, with overlapping validation/render workload; not comparable speed benchmarks. Decoded contact sheets visually inspected. Corrected time readout overlap, rejected bad knob-face material, adjusted portrait grouping.
- Remaining: independent high-resolution physical surfaces, actual continuous parameter trace and synchronized before/after DSP, current native Quick4 capture, packaged GUI and physical GPU qualification. Native OpenGL tested through offscreen EGL, not a verified hardware GPU. No commercial quality or release claim. Main untouched.
