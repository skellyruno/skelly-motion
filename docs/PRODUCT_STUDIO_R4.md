# Product Studio R4 — cinematic direction and native macro geometry

R4 is additive. R3 remains the existing fast trailer interface. The new director uses the same exact-hash-bound real Quick4 capture pack (Skelliere fac3b6a, artifact 16126202157) and the existing beat analyzer. No private media or binaries are committed.

## Authoring

```sh
python studio_product_director.py ./captures ./preview.mp4 --preview --soundtrack ./owned-score.wav
python studio_product_director.py ./captures ./film.mp4 --soundtrack ./owned-score.wav --mesh-macros
python studio_product_director.py ./captures ./vertical.mp4 --format portrait --preview
```

The optional native mode requires VTK and a working OpenGL context. The default remains the OpenCV fast compositor. Native mode is explicit and must not silently fall back. The native macro stage reuses actual capture pixels on the printed faceplate and knob tops; independent 64-segment control rings, material-specific bevels, depth testing, PBR side-wall lighting and a neutral analytic studio reflection environment are new. Geometry is an editorial reconstruction, not a measured physical model. The original source contains baked illumination, so faceplate/knob-top lighting is deliberately disabled to avoid double-lighting. State and reel shots use real captured pixels; native geometry is used for the three macro shots. No invented intermediate parameter values or DSP meters. No actual DSP demonstration.

Custom product profiles reuse the R3 capture, digest, shot, ROI and relief contract. R4 adds 'type' shots and at most two nonempty headline lines separated by '|'. Use the optional --beats file for reviewed shot-relative beat timestamps or let the existing confidence-gated soundtrack analyzer supply them; low-confidence and silent soundtracks do not force cuts, and beat estimates never extend over unprovided audio. 15/30/60-second clocks are supported, longer durations retime the same authored shots. Preview and quality paths remain separate. Use --font with a locally available licensed font; no font files distributed.

## Evidence

- Quick4 offline cache: all 12 listed SHA256 checks passed again. Native assets from Dec 8 reused; not a fresh live JUCE capture. Existing R3 source SHA 9410f655d02d397ca201b60795243821c97a2495 and recovered studio_beat.py SHA 3f99a1bd6a8d789b9520109b6efc633e94a712ab matched the exact repository blobs.
- R3 exact-head all eight applicable workflows passed, optional narration skipped.
- R4 local combined regression: 33 passed with SKELL_PRODUCT_MESH_TEST=1, including actual native OpenGL frame rendering, deterministic tolerance, closure, beat detection/silence/coverage, exact ordered shot clocks, no-overwrite encoding and frame validation. The native test is opt-in when a verified graphics runtime is available. No physical GPU validation.
- Same 60 samples at 960x540, differing editorial shots (not equivalent-pixel benchmark): R3 median 7.167 ms, p95 16.639 ms; R4 fast median 5.522 ms, p95 12.787 ms. About 1.30x median throughput. Full HD fast 18.81s, portrait preview 5.07s, including decoded clock verification. Native Full HD 32.96s on Mesa llvmpipe (software OpenGL); do not report hardware acceleration. A full-resolution native portrait render timed out; partial output not published. Valid fast portrait preview retained.
- The new original procedural score was estimated at 120.1 BPM, confidence 1.0 on this specific steady fixture. Native Full HD H.264/AAC: 1920x1080, 24 fps, 360 decoded frames, exactly 15 seconds for both tracks. Encoded soundtrack -19.1 LUFS, -2.0 dBTP. Original synthetic editorial music, not an audible demonstration of Skelliere.
- Inspected decoded landscape and portrait fast frames and native landscape. Fixed empty-slot focus, hero title overlap, portrait title spacing, texture shader mismatch and rainbow reflections. Experimental SSAO disabled after visible speckles. Real 3D stage verified on Linux software OpenGL only; current optics remain based on real capture textures and cannot match independently authored high-resolution physical assets. No packaged GUI integration, Windows native mesh runtime, arbitrary source control extraction, actual plugin audio or professional reference parity verified.

## Remaining gates

Exact-head CI, packaged editor entrypoint, native Windows hardware render and sustained UHD; accurate continuous control animation linked to actual plugin audio, automatic semantic geometry extraction, more sophisticated editorial treatments and independent listening. Preserve original R3 files and main branch.
