# GATE: Sixteen Years Around Nothing

Build date: Dec 4, 2026. Mode: silent_sim. Template: kepler_orbit (new).
Duration 30.0 s, 1080x1920, 30 fps, 900 frames.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, safe zones, tabular
digits and the wording lint all pass on spec.yaml and SCRIPT.md.
Data sources are stated in SCRIPT.md: the S2 orbital elements from
Gillessen et al. 2017 and the GRAVITY collaboration, and the HYG
star data under CC BY-SA 4.0 (900 background stars in the bake).
The scale disclosure is in SCRIPT.md: orbit geometry at the
declared 0.021 scene units per AU, with the star disc, the trail
thickness and the focus marker scaled for visibility.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake propagates S2 by
solving Kepler's equation on a half-day grid: 23,451 samples over
32.10 years, two full orbits, starting at apocenter. Measured from
the samples:

- Period between pericenter passages: 16.05 years.
- Pericenter: 111.55 AU. Apocenter: 1,828.45 AU.
- Peak speed at pericenter (vis-viva, central mass 4.15 million
  solar masses): 7,887.5 km/s, 2.631 percent of the speed of light.
- Share of each orbit within twice the pericenter distance: 2.52
  percent.
- Energy drift 1.15e-14, angular momentum drift 1.88e-15.

The published elements are rounded values from the orbit fits. The
bake applies the set as published: positions follow the published
period and semi-major axis, and speeds follow the published central
mass. This is stated in SCRIPT.md.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone
violations, 0 behind-camera labels, max label slew 7.5 px (limit
15), min box gap 233.6 px.

## Preview gate: the four look frames, read by eye

PASS. Checked on fresh renders (the template skips existing
preview PNGs, so the preview folders were cleared before the final
pass). Frame 0: the whole ellipse sits inside the frame, S2 at the
apocenter tip, the focus marker ring near the pericenter end with
its centre visibly empty. Frame 225 (first pericenter whip): S2
bright at 112 AU, the trail curving in behind it, the marker ring
large at frame left, nothing at its centre. Frame 539 (apocenter
turn, second orbit): S2 on its trail at 1,636 AU, label clear.
Frame 809 (closing readout): the full ellipse drawn in coral, the
end panel showing period 16.05 years, pericenter 112 AU, peak
speed 7,887 km/s, 2.63 percent of light speed, and 2.5 percent of
each orbit within twice the pericenter distance. The camera was
widened over three passes so the whole ellipse fits the opening
and closing shots, and S2 is camera-tracked through both climbs
so the star never leaves the frame.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264 High,
yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s
AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.6
dBTP. Motion scan: 0 frozen frame pairs, 0 black frames. Score:
original, minimalist piano and organ, C minor, 70 bpm, generated
by the repo audio_kit.

Master: out/master.mp4, 6,183,685 bytes.
Master SHA-256: ca4c57a33a41bd650dfa32468f0a8e66e2230db406d3be88799e0209a19d9ee4
IG cut: out/ig.mp4, 3,288,827 bytes.

## Tests

56 passed, 0 failed (50 baseline plus 6 new tests in
tests/test_kepler_orbit.py covering the circular case, the S2
extremes, the measured period, the peak speed and light share,
the dwell share, and energy and angular momentum conservation).
