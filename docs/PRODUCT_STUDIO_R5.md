# Product Studio R5 — articulated modular cinema

R5 adds an optional Skelliere-specific director to the existing R3/R4 production pipeline. Previous modes and project states are unchanged. No private media, source recordings or binaries are committed.

## Authoring

```sh
python studio_product_assembly.py ./captures ./preview.mp4 --preview --soundtrack ./owned-score.wav
python studio_product_assembly.py ./captures ./film.mp4 --mesh-macros --soundtrack ./owned-score.wav
python studio_product_assembly.py ./captures ./vertical.mp4 --format portrait --preview --mesh-macros --soundtrack ./owned-score.wav
```

Use the exact Quick4 capture pack from Skelliere fac3b6a, GitHub artifact 16126202157. All 31 existing capture hashes are checked before rendering. This profile is intentionally restricted to that reviewed layout (1260 x 842); arbitrary layouts require newly reviewed capture regions and controls. Four sample modules are visualized, not a claim that the rack contains only four effects.

## New production stage

- Native VTK/OpenGL stage: four separately articulated assemblies, textured panel faces, thick enclosures and the existing independent reconstructed beveled knobs. The same depth-tested stage renders both wide assembly shots and isolated module macro shots. Switching shots resets visibility and transforms. Existing source texture markings are preserved; some controls remain baked into textures. This is an editorial reconstruction, not a measured physical model.
- Analytic studio illumination, transparent framebuffer compositing over a moving softbox background, separate portrait two-by-two group framing, corrected full-rack framing and a reserved type lane. The CPU fast path uses per-panel perspective slabs, not full native geometry. The render uses real captured tape animation and two actual captured readout states; it does not invent interpolated parameter values.
- Existing confidence-gated beat analysis and checked export, 15/30/60-second clocks (same ten-shot structure retimed), 24/30/60 FPS, preview resolution, landscape/portrait/square, optional soundtrack. Native mode requires optional VTK and working OpenGL. No silent fallback. The native stage is not integrated into the packaged graphical editor.
- Visual QA found and corrected clipping of the full-rack hero, insufficient portrait scale, module/title overlap, dark empty background, and neighboring library/control distractions in macro views.

## Verification

R4 exact head: all eight applicable workflows passed (optional narration skipped). The recovered offline kit's 12 listed checksums passed. Existing R3/R4 local implementation blob hashes matched the exact repository revisions. R5 final combined local suite: 42 passed with SKELL_PRODUCT_MESH_TEST=1, including 9 R5 tests, 672 CPU panel geometry cases, native independent group transforms, deterministic isolation/restoration, source integrity, exact export and no-overwrite behavior. Native OpenGL proof uses Mesa llvmpipe via EGL, not a physical GPU. Source blobs match locally tested bytes.

Full HD native final render completed locally; preview/quality modes remain distinct. The native full-resolution vertical path is still unqualified; the 540x960 preview uses the native stage. Existing original procedural soundtrack is editorial, not actual plugin DSP. Exact-head R5 CI, packaged app entrypoint, physical Windows native graphics, sustained UHD, higher-resolution current native captures, automatic geometry extraction, continuous real parameter animation, actual synchronized sound demonstrations and reference-level commercial art direction remain outstanding. Preserve main and the earlier R3/R4 modes.
