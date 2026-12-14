# Product Studio R15 — Independent lettering and local workbench

Additive to R14. Original Skelliere interface, earlier directors, 18-shot clock and owner soundtrack are preserved. No audio, fonts, private captures, private job paths or binaries committed.

## Lettering
The pinned native Skelliere source paints the four headers as SKELL and OPTO C (LEGACY), BELL 73, TAPE ECHO and JET. Generate independent supersampled font layers using those exact strings and the reviewed 150% native capture, compare glyph masks against the captured outlines, remove existing ink only in reviewed header masks, then composite the new layers onto cleaned panel textures. Controls, readouts, tick marks and other surface details remain capture-derived. Local font approximations, not original font files or exact source vector paths. The 1890x1263 genuine capture is the substrate; doubling the panel texture is not fresh native 4K capture.

## Workbench
Run python studio_product_workbench.py for the local Tk interface. Browse for Quick4 captures, base film, original knob art, authorized soundtrack, 150% native capture, approved shot-clock JSON, local cache, locally available brand and serif fonts and a new MP4 destination. Choose shot indices, native resolution limit, optional independent headers and optional hardware-reported graphics requirement. Save a local job and reopen it for repeatable production.
CLI: python studio_product_workbench.py --validate job.json ; python studio_product_workbench.py --run job.json ; python studio_product_workbench.py --job job.json.
The version-1 JSON job keys are captures, base, output, art, soundtrack, hires, clock, cache, sans, serif, version, shots, base_sha, native_limit, lettering, require_gpu. Relative paths resolve against the manifest directory. No network calls. Inputs and existing output protected; base is hash-bound. Existing frame cache is reused with font digests included. Renderer/driver classification is not independent physical GPU verification. Worker logs progress; cancel keeps completed cache entries. UI remains a standalone Python prototype, not packaged Windows integration.

## Evidence
Recovered cached offline kit checksum manifest: all 13 lines verified. Local R15 combined tests: 11 passed, one skipped native-faceplate fixture test. Reviewed actual 980x760 Linux Tk UI under virtual display, fixed unreadable labels and shot field. CLI film export using the initial workbench revision completed on software OpenGL; final GUI and cache-key changes were subsequently regression tested, not subjected to another full 30-second export. Two assembly shots replaced (95 frames), verified 720 decoded video frames and 30 seconds, encoded audio byte-identical to R14. Decoded comparison reviewed. Selected common local fonts: FreeSansBold and LiberationSerif Bold Italic. Outline match is approximate; no claim of pixel-identical typography. The original R14 film remains available. No change to real plugin state or DSP.

## Open gates
Fresh native 4K capture, source-native all-control lettering, actual host/DSP-linked automation and audio, physically calibrated BRDF/refraction, physical GPU/Windows testing, packaged app entrypoint and GUI-triggered full production are pending. Do not merge without validation.
