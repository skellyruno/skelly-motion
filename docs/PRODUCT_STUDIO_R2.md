# Product Studio R2 — capture-driven campaign camera

Opt-in Python frame-writer mode: `product_camera: campaign`. Existing legacy and perspective modes remain unchanged. Use actual capture assets; this mode does not generate plugin UI, invoke a VST3, or certify screenshot provenance. A PNG taken from a user guide is historical reference material, not a current native capture.

## Input contract

Scene uses existing start/end/frame-count clock; duration is at most 60 seconds and frame rate at most 60. Optional `product_title`, `product_tagline`, `focus_point` and `product_beats` accept approved text, normalized focus coordinates and ascending shot-relative beat seconds. No beat track is fabricated when none is supplied. Use the existing beat analyzer to supply times when confidence and alignment have been reviewed.

An optional `product_capture_manifest` is a JSON file relative to the base capture directory. Version 1:

```json
{"version":1,"captures":[{"time":0,"file":"capture_0000.png","sha256":"<64 lowercase hex characters>","parameter_id":"mix","value":0.25}]}
```

Every capture is hash-checked and has the same decoded dimensions. Timestamps start at zero and strictly increase; normalized parameter metadata is validated but not independently authenticated. Only the last actual state at or before a frame time is shown. No interpolation invents controls. Relative paths are confined to the asset directory; capture count, input bytes, decoded pixels, output dimensions and duration are bounded. The decoded cache holds two states plus the base image. Never include private media in the repository.

The camera projects a shallow slab with a real front texture, geometric side faces, soft shadow and restrained beat-responsive accents. Title positions fit the final product silhouette and type is width/height constrained. This is a CPU-rendered perspective compositor, not a physically based knob reconstruction. Automatic Quick4 layer capture, an editor-facing authoring interface, per-knob meshes, synchronized actual DSP before/after recordings, full campaign templates, and sustained physical GPU 4K remain separate validation and development gates.

## Windows recovery

The earlier Windows job failed at the pinned FFmpeg URL with HTTP 503 before compiling. Restore the exact pinned archive via checksum-specific cache and retry bounded downloads; always re-check SHA-256 before extraction and retain the real libass/H.264 smoke render. A cache miss still depends on the original server; no insecure fallback.

## Local evidence

Capture-clock, digest/path/size/value rejection, deterministic render, beat causality and 240 projection checks were exercised with synthetic test images. A separate visual study uses a historical Skelliere user-guide image. No physical GPU, current Quick4 or DSP proof is implied. Full application and Windows CI remain required before merging.
