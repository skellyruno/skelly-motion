# Product Studio R3 — fast capture-driven trailer production

## Reference audit and direction

The comparison film is a 50.7-second 13x Audio product advertisement. Its strengths are a multi-shot editorial structure, real moving reel/control details, hard camera cuts, dark negative space for oversized kinetic typography, directional lighting and a final product reveal. R1/R2 were continuous single-capture camera studies, not equivalent advertisements. Do not reuse the reference company's identity, soundtrack, footage or claims.

## Verified asset recovery

- Original Library archive: `SKELLY_QUICK4_OFFLINE_KIT_2026-11-26.zip`. All 12 SHA256SUMS entries verified. Contains JUCE 8.0.12, historical Skelliere source and actual captures; full local native build was not attempted for this pass.
- Newer Quick4 native capture artifact: [Skelliere fac3b6a](https://github.com/skellyruno/skelliere-rack/actions/artifacts/16126202157), from commit `fac3b6a44ca9b3eb116fa86c63849874537d0ff6` on Dec 8. Archive manifest identifies SkellCore Headless JUCE Renderer v1. The default trailer profile admits only the 31 exact SHA-256-pinned capture assets: approved rack, two Tape Echo states and 28 genuine ordered reel motion samples. No media files, reference video or private audio are committed.
- The timing shots show the genuine captured sync 1/8 D and slapback 120 ms readouts. Reel sample playback timing is editorial, not a verified live DSP clock. The two parameter states cut rather than synthesize intermediate values.

## One-command authoring

Unzip the Quick4 artifact into a project-owned directory. Use the same existing Python/OpenCV/Pillow/FFmpeg environment as Skell Motion. No new runtime dependency.

```sh
python studio_product_trailer.py ./captures ./skelliere-preview.mp4 --preview --duration 15
python studio_product_trailer.py ./captures ./skelliere-hd.mp4 --duration 15 --soundtrack ./owned-score.wav
python studio_product_trailer.py ./captures ./skelliere-vertical.mp4 --format portrait --preview
```

Options: 15/30/60 seconds (same seven shots retimed, not independently authored longer trailers), 24/30/60 FPS, landscape/portrait/square, preview half resolution, optional user-authorized soundtrack and font. Existing R1/R2 frame-writer behavior remains unchanged. The seven-shot profile is explicit and reusable, not a learned editor. Custom product layouts require a profile; do not silently reuse the rack-specific control coordinates.

Custom `--profile profile.json` example (replace digest and text with verified capture/approved product copy):

```json
{
  "version": 1,
  "capture": {"file": "capture.png", "sha256": "<actual SHA256>"},
  "shots": [
    ["macro", 2, [0.45, 0.5], 2.4, -0.2, "CONTROL", "01 / DETAIL"],
    ["hero", 2, [0.5, 0.5], 0.78, -0.1, "PRODUCT NAME", "APPROVED COPY"]
  ],
  "relief": [[0.45, 0.5, 0.025]]
}
```

Shot fields: mode, relative duration weight, normalized focus, zoom, yaw radians, title, subtitle. Relief records are manually reviewed normalized center and radius (radius relative to capture width). Optional ordered `motion` and `states` arrays use the same file/digest record. For these arrays supply explicit normalized `intro_roi`, `reel_roi`, `state_roi` as applicable, plus approved `state_labels`. No automatic recognition or generated values. Validate layout and readouts after changing profiles.

## Rendering and performance

- OpenCV rigid projection, bounded independently elevated circular control faces with actual source pixels, geometric shaded side walls and reconstructed hidden plate. This is a CPU textured-relief compositor, not physically based 3D material rendering.
- Seven cuts, ordered real motion samples, actual discrete state changes, kinetic title reveals, dark type lane, adaptive portrait framing, separate full-rack reveal.
- Stream raw RGB to FFmpeg instead of staging JPEGs; temporary-file publication refuses overwrite. Current publication uses same-filesystem hard links; Windows/NTFS expected but unverified, unsupported filesystems fail closed.
- Local exact-source 15/15 regression tests passed. Same 60 sampled frames, same source and 960x540 canvas: R2 median 29.897 ms, p95 38.337 ms; R3 median 7.120 ms, p95 12.019 ms. 4.20x median improvement in this CPU environment; differing shots and geometry, not equivalent-pixel or GPU benchmark.
- Actual 1920x1080 and 540x960 MP4s decoded successfully, 360 frames each at 24 FPS, exactly 15 seconds with AAC soundtrack. Full HD render/encode invocation 23.41 seconds, portrait preview 5.85 seconds. Original synthetic 120 BPM score is editorial proof, not a plugin sound comparison; measured landscape true peak -6.1 dBFS and loudness -27.3 LUFS. Soundtrack needs professional mix/master and genuine DSP recordings for release. At 15 seconds the shot boundaries align to this score; arbitrary supplied music is not automatically analyzed/synchronized.
- Inspect landscape and portrait decoded contact sheets and correct title overlap, framing and state shot before publishing. No claim of reference parity: still image-derived materials, restrained motion typography and limited native animation. No physical GPU, Blender/Cycles, native Quick4 recapture, packaged GUI integration or independent audio A/B verified.

Existing draft PR #14 only; no main merge or production release.
