# GATE: Halley Turns Around

Build date: Dec 4, 2026. Mode: silent_sim. Template: kepler_orbit,
extended with a calendar-anchored variant (the S2 path is unchanged:
every new spec field defaults to the film 4 behaviour). Duration
30.0 s, 1080x1920, 30 fps, 900 frames.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, safe zones, tabular
digits and the wording lint all pass on spec.yaml and SCRIPT.md.
Data sources are stated in SCRIPT.md: the NASA JPL Small-Body
Database elements for 1P/Halley (semi-major axis 17.834 AU,
eccentricity 0.967143, perihelion 0.586 AU, period 75.32 years),
anchored on the published aphelion passage of 9 December 2023, and
the HYG star data under CC BY-SA 4.0 (900 background stars in the
bake). The scale disclosure is in SCRIPT.md: orbit geometry at the
declared 1.0 scene unit per AU, Neptune's ring a true circle at
30.1 AU, with the Sun disc, the comet disc, the trail thickness
and the ring thickness scaled for visibility.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake propagates
Halley by solving Kepler's equation on a half-day grid: 55,030
samples over 75.33 years, one full orbit, starting at aphelion.
Measured from the samples:

- Period: 75.32 years (one pericenter passage inside the span, at
  37.66 years; the measured period doubles that passage time).
- Aphelion: 35.082 AU. Speed at aphelion (vis-viva, one solar
  mass): 0.912 km/s.
- Perihelion: 0.586 AU. Peak speed: 54.57 km/s.
- Share of the orbit spent beyond Neptune's distance of 30.1 AU:
  46.46 percent.
- Aphelion date as the bake places it: December 2023 (the declared
  anchor, 9 December 2023). The neighbouring pericenter passages
  fall at 1986.28 and 2061.60, so the panel prints 1986 and 2061.
- Energy drift 1.32e-13, angular momentum drift 6.45e-15.

The published elements are rounded values from the orbit fit. The
bake applies the set as published: positions follow the published
period and semi-major axis, and speeds follow the published
central mass. This is stated in SCRIPT.md.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone
violations, 0 behind-camera labels, max label slew 4.8 px (limit
15), min box gap 287.8 px.

## Preview gate: the four look frames, read by eye

PASS, on fresh renders (the preview folders were cleared before
the final pass). Frame 0: the whole ellipse and Neptune's ring sit
inside the frame, Halley at the aphelion tip at frame left, the
Sun glowing at the focus, and the turn panel reading December
2023, 35.1 AU, 0.91 km/s. Frame 225: Halley inbound at 29.3 AU,
just inside the ring, live panel and notes clear. Frame 539:
Halley outbound at 18.1 AU after the whip, the coral trail drawn
smoothly through perihelion. Frame 809: the settled panel shows
aphelion 35.1 AU, speed at aphelion 0.91 km/s, perihelion 0.59 AU,
peak speed 54.6 km/s, last perihelion 1986, next perihelion 2061.
One fix during the pass: the settled panel first printed the
return year as 2062 because it rounded the decimal year 2061.6;
it now takes the calendar year the passage falls in, 2061.
Mid-film check outside the four frames: frame 450 (t = 15.0 s)
shows the whip itself, clock at year 2061.6, panel at 0.59 AU and
54.5 km/s, the comet at the Sun's glow with the trail sweeping in.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264 High,
yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s
AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -2.2
dBTP. Motion scan: 0 frozen frame pairs, 0 black frames. Score:
original, minimalist piano and organ, E minor, 68 bpm, generated
by the repo audio_kit.

Master: out/master.mp4, 4,511,590 bytes.
Master SHA-256: 54be1c81ee20eb3f1304e6a77a668a9bc99667536ee3fcb9574aceaf78ca7d41
IG cut: out/ig.mp4, 2,415,070 bytes.

## Tests

69 passed, 0 failed (67 baseline plus 2 new tests in
tests/test_kepler_orbit.py covering the Halley extremes and
speeds, the single-passage period measure, and the dwell share
beyond Neptune's distance).
