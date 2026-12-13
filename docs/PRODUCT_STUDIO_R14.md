# Product Studio R13/R14 — optics and resumable production

Preserves R12 and earlier directors, main, genuine captures, the 18-shot clock and the owner soundtrack. No private media, local caches or binaries are committed.

## Optical hardware

Recovered the previously unsynchronized R13 implementation and tests, exact local Git blob hashes 4ff8846be6fc2a1b75034a7ea60990eb67deb580 and 0ff0108fcb7efa967727501c7f2d420583ff77e2. Camera-dependent turned-metal micro-normal model, Schlick conductor approximation, independent thin-film glass overlay and contact shading. No physical refraction or ray-traced transport. Preserve original pointer positions and independently measured reel motion. A 3840x2160 native R13 still was rendered, but source asset resolution remains 1890x1263 maximum for the reviewed rack.

R14 replaces expensive vector intermediates in the analytical material evaluation with separate scalar component arrays. At 512x512 over 16 sampled view/rotation combinations on the local CPU, R13 median 89.577 ms, R14 29.191 ms (3.07x material calculation improvement only; not an overall rendering speedup). Pixel parity tested at four views, max absolute channel difference 1 and mean below .001 at 256x256. Native rendering remains software Mesa llvmpipe via VTK EGL, not physical GPU acceleration.

## Resumable export

```sh
python studio_product_optics_export.py ./captures ./approved-base.mp4 ./optical-film.mp4 --art ./knob_cap_big.png --hires ./approved_studio_150.png --soundtrack ./owned-track.mp3 --clock ./approved-clock.json --cache ./local-render-cache --base-sha APPROVED_BASE_SHA256 --shots 0 9
```

Clock JSON is a contiguous array of [start_frame,end_frame] pairs for the approved base. Use --warm-only for preparing/recovering the selected frames without producing an MP4. The base digest and timeline are checked. Cache keys incorporate source file hashes, capture PNG hashes, asset and soundtrack digests, base digest, selected shots, dimensions, native limit, runtime versions and selected environment variables. Cache each raw RGB frame with SHA-256 and atomic replacement; validate on read, regenerate corrupt frames. Local cache, not a portable or adversarially authenticated content store: changes to installed fonts or untracked system dependencies are not fingerprinted, so clear/use a fresh cache after environment changes. Cache space is proportional to selected raw frames; operator manages retention. Existing selective updater reencodes video and copies audio; unchanged shots are not bitwise-identical encoded video packets. Publication validates decoded media and refuses overwrite.

## Verification

- Reverified the recovered November 26 offline kit: all 13 entries in its actual checksum manifest passed. No newer kit found by Library search. Reused existing December 8 Quick4 capture and source assets; no new native capture.
- Exact R12 head f3203db515654349af901bff5a643c9b2afb2aa8 passed all eight applicable GitHub workflows; optional narration skipped.
- Focused R13/R14 native and updater regression suite: 8 passed, including pixel parity, corrupt-frame recovery, invalidation, independent optics, native out-of-order seeking and audio stream preservation.
- Native 30-second R14 landscape preview: 960x540, 24fps, 720 decoded frames, exactly 30 seconds of both audio and video. Updated 87 frames in two reel shots; retained 633 existing decoded frames before reencoding. Compared encoded ADTS AAC payload with approved base and verified exact byte equality (765507 bytes). Actual decoded scene review inspected.
- Repeated independent warm-only invocation recovered 87/87 cached replacement frames, zero newly rendered frames, 15.327 seconds including input inspection and native initialization.
- Native stage warm profile before optimization: approximately .718s/frame, .407s native render and .149s optical update. Bottleneck remains software graphics. The new film is a selective update, not a fully regenerated Full HD or vertical release. Physical GPU, source-native UHD assets, independent faceplate lettering, genuine DSP-linked control animation, more ambitious art direction and graphical editor integration remain outstanding.

No release qualification or merge into main.
