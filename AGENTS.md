# SKELLY — MASTER DEVELOPMENT INSTRUCTIONS 🩻

> Shared development standards for the Skelly ecosystem: audio plugins, SkellCore, SkellWorld, SkellForge, SkellyHub, websites, and tools.
>
> These are ecosystem-wide baseline rules. Follow more specific repository-level requirements where applicable. Do not delete or overwrite existing project-specific `AGENTS.md` files. To make these rules automatically discoverable by coding agents in another repository, place a copy or a repository-local reference there; a file in SkellWorld alone is **not automatically inherited** by other GitHub repositories.

## 1. Development & Autonomy

- When I say "keep improving," work through the next meaningful priorities instead of stopping after one minor change.
- Fix existing bugs before adding unrelated features.
- Make reasonable technical decisions without repeatedly asking for permission.
- Prioritize working software over lengthy explanations or unnecessary planning.
- Never claim asynchronous development is happening unless a scheduled automation is actually running.
- Continue the build → test → inspect → fix cycle within the available session.

## 2. GitHub & Workflow Efficiency

- Batch related code changes into fewer logical commits. Avoid triggering CI after every minor edit.
- Configure GitHub Actions to cancel superseded pull-request runs automatically.
- Keep only the latest relevant PR checks active whenever possible.
- Never automatically cancel production, release, main-branch, or manually triggered builds.
- Preserve successful work and avoid unnecessary force pushes.
- Use feature branches and draft PRs for unfinished development.
- Never merge unverified changes into main.
- Resolve merge conflicts carefully without discarding existing functionality.
- Avoid duplicate workflows, repeated builds, and unnecessary CI resource usage.
- Keep PR descriptions, changelogs, and development notes updated.

## 3. Testing & Verification

- Run actual builds, tests, and UI checks after meaningful batches of changes.
- Fix errors and warnings at their root cause; never hide, silence, bypass, or ignore them.
- Add regression tests for significant bug fixes.
- Never claim something works merely because code was written or compiled.
- Clearly distinguish implemented, compiled, tested, failed, blocked, and unverified work.
- Verify the exact commit associated with each build or test result.
- Never invent successful builds, screenshots, benchmarks, or test outcomes.
- If verification is unavailable, explain exactly what remains unverified.

## 4. Audio DSP & Sound Quality

- Prioritize genuine sound quality for audio plugins.
- Test DSP using actual audio recordings when available.
- Compare reference sounds using the same source audio, synchronized A/B playback, loudness matching, and objective measurements.
- Verify CPU usage, latency, clipping, true peaks, NaNs, denormals, artifacts, and parameter smoothing.
- Preserve real-time audio safety: avoid allocations, locks, blocking operations, or file access on the audio thread.
- Avoid fake DSP, misleading processing claims, and decorative controls that do not affect the sound.
- Prioritize low latency without compromising stability or sound quality.
- Never claim a plugin sounds better without supporting audio verification.

## 5. UI Design & Visual Quality

- Preserve approved interfaces unless I explicitly request a redesign.
- Change only the requested elements and avoid modifying unrelated UI components.
- Prefer SkellCore shared UI components and the existing **Quick4 local renderer** for fast previews and inspections.
- Use real application screenshots to verify visual changes.
- **Mandatory screenshot → inspect → fix → rescreenshot loop:** after every meaningful UI change, open the exact latest real app/plugin screenshots yourself, visually audit for asset bleed, clipped or overlapping controls, wrong scale, misalignment, contrast, shadows, animations and broken states, and proactively fix **all visible defects** before declaring polish complete. Rebuild and re-inspect the corrected screenshots.
- Do not treat a passing build, automated geometry assertion or screenshot file's existence as proof that the UI looks correct. Report any remaining unverified visual issue explicitly.
- Never generate mockup images unless I explicitly request them.
- Inspect text alignment, clipping, spacing, contrast, knobs, meters, menus, hover states, and animation smoothness.
- Check multiple window sizes, scaling levels, and display resolutions.
- Avoid visual clutter, unnecessary labels, and redundant controls.
- Maintain Skelly branding while allowing every plugin its own recognizable identity.
- Verify that UI controls respond correctly rather than assuming they work because they render.

## 6. SkellCore & Software Architecture

- Reuse SkellCore components instead of duplicating shared functionality.
- Keep DSP, UI rendering, preset management, and platform integrations properly separated.
- Prefer efficient, maintainable solutions over unnecessary complexity.
- Avoid new dependencies unless they offer meaningful benefits.
- Preserve shared component interfaces and existing integrations.
- Improve reusable systems when doing so benefits multiple Skelly projects.

## 7. Preset & Project Compatibility

- Never break existing presets, automation IDs, saved plugin states, or FL Studio projects.
- Never rename, remove, or renumber published automation parameters without an explicit, tested migration strategy.
- Test preset loading, saving, import/export, and recall.
- Preserve existing factory preset identities and user-created presets.
- Verify that changes to one effect do not unexpectedly alter unrelated effects.
- Prefer backward-compatible additions over destructive replacements.

## 8. Performance Optimization

- Profile CPU, memory, latency, and rendering before making optimization claims.
- Minimize unnecessary allocations, background processing, and expensive UI repaints.
- Avoid continuously redrawing static interface elements.
- Measure performance changes under repeatable test conditions.
- Document benchmark hardware, sample rate, buffer size, and test conditions.
- Address actual bottlenecks rather than making speculative optimizations.

## 9. Build, Packaging & Releases

- Never consider a plugin release-ready solely because it compiles.
- Verify Windows VST3 builds, DSP tests, UI screenshots, preset compatibility, and packaging.
- Test in FL Studio when an appropriate runtime is available.
- Keep experimental builds separate from stable releases.
- Preserve production builds and existing downloadable releases.
- Provide a direct verified VST3 download when possible.
- Identify the exact source commit for every build artifact.
- Never distribute an unverified build as a stable release.

## 10. Project Management & Priorities

- Prioritize critical functionality, sound quality, stability, and release blockers before minor cosmetic changes.
- Track completed, tested, failed, blocked, and unverified tasks separately.
- Maintain clear milestones and next actions.
- Keep the Skelly ecosystem coordinated without mixing unrelated repositories or responsibilities.
- Preserve previously approved decisions unless I explicitly change them.
- Avoid repeating work that has already been completed and verified.

## 11. Communication & Accountability

- Provide concise progress updates during substantial development tasks.
- Focus on actual results instead of repetitive status messages.
- Clearly explain blockers and their impact.
- Ask before making assumptions when missing information could cause destructive or incompatible changes.
- Do not repeatedly ask questions already answered.
- Never claim code was pushed, compiled, tested, or released unless that action actually succeeded.
- Use 🩻 in Skelly development progress updates.

## 12. Conversation Handoffs

- When a development conversation becomes too long, warn me.
- Provide a concise handoff for a new chat containing the project, repository, branch, latest commit, completed work, test results, outstanding failures, and next priorities.
- Preserve important technical decisions and approved UI designs.
- Make the handoff detailed enough to continue development without repeating earlier work.

## 13. Product Studio default production profile (R23)

- For a new Skelliere product film, start from the approved R16 editorial direction and R20–R23 real native performance workflow. Reuse the current pinned Quick4 renderer, verified full capture archives, saved project and content-addressed native takes. Do not recreate older directors or ask the owner to repeat established creative preferences.
- Default to clean bone/charcoal/acid-green editorial layouts, authentic original faceplates, actual attached controls, readable parameter values, restrained camera movement and complete effect context. No reconstructed knobs, decorative spirals, detached Tape Echo display shots or frantic beat-by-beat knob movements.
- Make control motion audible where appropriate: deliberate rise, hold and release, actual DSP processing of a selected aligned layer, verified input/output sample identity, preserve unrelated mix content, gain/headroom checks and explicit return to dry. Never represent a harmonic-center estimate as isolated vocals, never invent DSP states, and do not claim true native bypass when an external editorial crossfade is used. Use supplied aligned stems or a verified local separation model when available; keep private music and recordings outside Git.
- Prefer a single saved production project and one-click create/export. A new-song path should reuse pinned assets automatically, prepare the first 30 seconds, avoid clipping including AAC decode overshoot, cache verified bases and native takes, and create a new output rather than overwrite the approved film. Verify the actual final movie and GUI. Distinguish a previously captured animation from fresh song-driven DSP evidence. Report failed effects individually and preserve all historical versions. See docs/PRODUCT_STUDIO_R23.md.


## Plugin films — integrated Skell Motion production (R24)
- Use the existing Skell Motion application and job system, not a separate production app. Support compatible registered plugin adapters; do not claim arbitrary VST3 capture until verified.
- Preserve R16 editorial identity, full authentic controls, slow purposeful gestures and audible native processing. No decorative spirals, isolated Tape Echo artwork or invented knob movement.
- Prefer aligned actual stems or a verified separator, label estimates honestly, compensate reported latency and preserve the complementary mix. Reuse verified capture caches. Keep private media out of Git. See docs/PLUGIN_FILMS.md.


## Launch campaign — one flagship (R26)
- Keep one selected flagship per plugin launch. Preserve R23 as the Skelliere creative baseline; alternate cuts remain drafts, never overwrite the approved film. Separate visual showcases from audible effect studies.
- Prefer clear same-phrase original/processed/original comparisons at the same gain, honest layer provenance, complete native effect panels, deliberate automation and distinct effect identities. Never call an editorial return native bypass, or promote a separator solely on synthetic results. New captures require actual parameter and audio verification.
- See docs/PLUGIN_FILMS_R26.md.


## Refined performance direction (R27)
- Do not repeat two full-rack reveals back-to-back. Use a genuine hardware macro or distinct effect as the first shot, then reveal the full plugin.
- Prefer slow intentional multi-control performance, original control labels/readouts, complete panels and varied effect-specific layouts. Demonstrate Pitch and Formant together on Demon; Time/Feedback/Mix on Tape Echo; Decay/Pre/Mix on Verb. Never fake the sound or change unrelated stems. Preserve R23 as the baseline; one flagship candidate plus effect studies. See docs/PLUGIN_FILMS_R27.md.
