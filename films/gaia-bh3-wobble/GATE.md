# GATE.md — Gaia BH3: An 11.6-Year Wobble Weighs 33 Suns

F2-9, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 1,519,255 bytes, SHA-256 `462d71f05963c15bbee65dae4967fadeb85978d0fe50daa8b147959d3eb44312` (the Mac `out/ig.mp4`, pulled by base64 over macssh, SHA-256 verified on arrival; make sync does not work).
- Mac master: `out/master.mp4`, 2,141,642 bytes, SHA-256 `3089c848fe33705de4b1a15737904e6d6d3b12a6747b275ee25c87a5140051e7`.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/gaia-bh3-wobble/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus 6 tests in `tests/test_gaia_bh3.py`).

## Space check

PASS. `~/workspace/space_check.py` before the build: volume free 362.9 GB, home usage 114.4 GB, verdict OK to build.

## Gate A: spec and wording

PASS. verify_spec passed with 0 errors. Numbers re-checked against live sources at build time (Dec 10, 2026): Panuzzo et al. 2024 (A&A 686, L2) — dark companion 32.70 plus or minus 0.82 solar masses, period 11.6 years, visible star an old very metal-poor halo giant at 590 pc, found in Gaia DR4-preview validation, radial velocities validating the orbit. ESA Gaia (April 2024): 590 pc or 1,926 light-years, second closest black hole known at announcement, observations 25 July 2014 to 20 January 2020. Published orbital solution: period 4,253 days, eccentricity 0.7291. Visible star about 0.76 solar masses. One correction to the slate brief: Gaia DR4 (2 December 2026) slimmed Gaia BH3 to about 31 solar masses and found heavier (Gaia BH15, about 37 Suns) and closer (Gaia BH21, about 650 light-years) black holes, so the film states the 2024 records in the past tense and the closing card carries the DR4 update. No record is claimed as current.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. Both bodies follow Kepler ellipses about the common centre of mass with the published period and eccentricity, in opposite phase. Semi-major axes come from Kepler's third law with the two published masses, split by mass. Bake events: periastron for both bodies at t = 15.0 s, star 4.383 AU from the centre of mass.

| Quantity | Value |
|---|---|
| Orbital period | 11.644 years (4,253 days) |
| Eccentricity | 0.7291 |
| Visible star mass | 0.76 solar masses |
| Dark companion mass, 2024 paper | 32.70 plus or minus 0.82 solar masses |
| Dark companion mass, Gaia DR4 | about 31 solar masses |
| Relative semi-major axis | 16.55 AU |
| Star semi-major axis about centre of mass | 16.178 AU |
| Black hole semi-major axis about centre of mass | 0.376 AU |
| Separation at periastron | 4.48 AU |
| Separation at apastron | 28.62 AU |
| Star wobble semi-major axis on the sky at 590 pc | 27.4 milliarcseconds |
| Star speed at periastron | about 105 km/s |
| Star speed at apastron | about 16 km/s |
| Simulated span in the film | 11.644 years at 142 days per second |
| Periastron time in the film | 15.0 s, frame 450 of 900 |
| Distance | 590 pc, 1,926 light-years |

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors and 0 warnings (900 total frames, 0 occluded, 0 clipped, fov_x 37.3 deg). Note the composable path reports frames_checked 0 and min_hero_diameter_px 0.0, so this gate is weak for this film; framing was instead checked by eye on the preview and gate frames, and the star stays inside the frame at apastron after one camera tightening pass (dist 36 to 27, screen_uv u 0.5 to 0.60) that fixed first a too-small ellipse and then a clipped star.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, max label slew 10.0 px. The film uses hud.mode "none" with three staged cards only, because the stock captions are year-scale and would be wrong for this film. The cards carry every on-screen number.

## Preview gate: the three look frames, read by eye

PASS. Frame 0 (t=0): first card up ("A STAR THAT WILL NOT SIT STILL / One wobble 11.6 years / Distance 1,926 light-years"), gold star at apastron on the left of its faint ellipse ring, violet black hole marker near the right focus. Frame 450 (t=15 s, periastron): second card up ("THE DARK PARTNER BARELY MOVES / Visible giant star 0.76 Suns / Dark companion 32.7 Suns"), the gold star whipped in close beside the violet marker with its trail sweeping the bottom of the ellipse. Frame 899 (t=30 s): star back near apastron with the full gold trail closing the ellipse; third card nearly faded out (see Honest defects).

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings, re-run explicitly after the build because a VM runtime restart interrupted the build's output pipe (the Mac build itself completed: 900 of 900 frames, master and ig written). H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.02307, minimum mean luma 1.509. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit. Three finished-film gate frames were read by eye: gate_00 (apastron, first card), gate_07 (mid-film, periastron close pass, second card), gate_14 (near the end, closed gold ellipse, third card fading).

## Tests

The film's 6 tests pass (period, Kepler semi-major axes, 43-to-1 mass split, separation swing, 27.4 milliarcsecond sky wobble, periastron speed). The full suite is 382 passed, 5 warnings (pre-existing ErfaWarning dubious-year notes in the apophis, clipper and yr4 bake smoke tests). No failures.

## Shared-file check

This run made no edits to shared files. The film uses the composable v2 path (schema_version 2, template composable): one kepler_bodies actor with two bodies, linear_v1 scale map, hud.mode none with staged cards. No new template, bake module or registry entry was needed. New files only: `films/gaia-bh3-wobble/` (spec.yaml, SCRIPT.md, GATE.md, out/) and `tests/test_gaia_bh3.py`. Other lanes building in the same repo at the same time were not touched.

## Honest defects

- The closing card ("WEIGHED WITHOUT SEEING IT") fades out over the last frames and is dim on gate_14. That is the standard cosine fade, the same as the Parker and 3I/ATLAS films.
- The astrometry is shown as the star's trail and faint ellipse ring, not as discrete Gaia measurement points. The composable kepler actor has no point-scatter mode, so the film replays the fitted ellipse rather than the raw epoch positions.
- The orbit is drawn in its own plane, tilted for the camera. The true orbit is inclined to our line of sight, so Gaia sees the wobble projected on the sky; disclosed in SCRIPT.md.
- The violet marker is a label for a companion that emits no light, drawn at 0.45 units against a true event horizon of about 190 km. The star disc is likewise enlarged. Disclosed in SCRIPT.md.
- The lower half of the frame is mostly empty black, the portrait schematic norm with cards at top. The ellipse fills about 85 percent of the frame width.
- The title keeps the slate's "33 Suns" (the 2024 discovery value, 32.7). The closing card and SCRIPT.md carry the DR4 revision to about 31 Suns.
