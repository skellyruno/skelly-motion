# Product Studio R12 — mechanical asset and shot-update pipeline

R12 preserves the R11 30-second director, soundtrack timing and 17 source-artwork cap assets. No media, song or source artwork is committed.

## Evidence and asset inputs

- Same original Dec 8 Skelliere fac3b6a capture pack, artifact 16126202157. The cached offline kit passed all 13 checksum lines in its actual manifest. R11 exact head passed all eight applicable workflows.
- The larger native UI artifact [16125819836](https://github.com/skellyruno/skelliere-rack/actions/artifacts/16125819836) contains approved_studio_150.png, a genuine 1890 x 1263 capture, theme 8, mode 1, same approved rack. SHA256 be1c259eca9e86cfcffd572fc692cf48c6e151a756efa999c6d7b435c559874e. All four modules are registered to the original 1260 x 842 configuration: grayscale ECC 0.9987 or higher, mean absolute pixel differences below 1.9 on registered grayscale samples. Optional high-resolution path verifies digest, dimensions and normalized color agreement before installation. Texture crops preserve the extra source pixels; the original mask removes only the old knob interiors. UI labels and states are not invented.
- Tape reel motion uses the first 24 genuine double-scale capture frames. The third angular harmonic measures the three openings separately for each reel, unwrapping the 120-degree symmetry. Measured travel is about 104.62 and 142.10 degrees. Interpolation is editorial, not actual plugin DSP synchronization. The geometry has real apertures, enclosed thickness and independent transforms, along with separate modeled tape packs and hubs. Metal uses analytic 512px shading, not ray tracing. The surrounding capture casing is retained; hidden reel backing is reconstructed. First material pass was rejected for overexposure.
- Original R11 material/knob tests and R12 focused tests passed locally: 11 in the R10/R11/reel run, 7 in the reel/faceplate run (4 overlapping), plus 2 shot update tests. Native tests use actual source assets and software OpenGL; opt-in environment variables SKELL_REEL_CAPTURE_ROOT, SKELL_REEL_ART, SKELL_HIRES_CAPTURE. Source blob hashes match tested local bytes.

## Usage
```sh
python studio_product_reels.py ./captures ./new-film.mp4 --art ./knob_cap_big.png --hires ./approved_studio_150.png --soundtrack ./owned-song.mp3 --preview
```
Use --portrait for the separate portrait framing. Omit --hires to reuse the older capture surfaces. No dependency changes. Full 30-second native rerender exceeded the bounded execution window on CPU software OpenGL. Do not publish partial files.

The new studio_product_shot_update.update_shots API accepts a director, approved base film, output path, independently recorded base SHA256 and exact authored shot clock, and unique zero-based shot indices. It checks the hash, frame count, resolution, duration, frame rate, shot partition and output before publishing without overwrite. It renders only requested frames; all other frames are decoded from the approved base, re-encoded once, and audio is stream-copied. Unchanged video pixels are not guaranteed byte-identical after H.264 re-encoding. The caller must preserve trustworthy base metadata; a hash computed from an arbitrary base does not independently prove editorial identity. Tests verify selective invocation, audio packet identity, rejection of mismatched hashes and no overwrite.

Remaining: freshly captured current-generation 2x/4x UI, independently authored lettering/faceplate material layers, real glass and calibrated light transport, genuine control and DSP audio evidence, GPU performance, fully regenerated HD and portrait motion and GUI integration. Main untouched.
