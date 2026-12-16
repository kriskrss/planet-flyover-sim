# GATE.md — Eighty Jupiters

Silent simulation master for review. Nothing is posted from this build.

## Overall verdict: PASS WITH NOTES

## Gate A — spec and script lint (verify.verify_spec)

PASS. The spec parses under the strict schema (new
subjects.eighty_jupiters block), the hook is present, the score key
is in the audio kit's set (C_minor), and SCRIPT.md carries a plain
scale disclosure with no banned phrasing.

## Gate B1 — bake truth (verify.verify_truth)

PASS. This is a constants bake in the manner of films 5, 13, 14,
17 and 18: no integrator runs, so there are no energy or
angular-momentum drift fields to check. Every derived number in
the film is computed in the bake from the published inputs
(Jupiter's radius and mass, the solar mass, the star's mass in
Jupiter masses and radius in Jupiter radii, and the burning limit
in solar masses).

## Gate B2 — HUD label bounds (verify.verify_hud_bounds)

PASS on the preview and on the final build. 900 frames checked, 0
overlaps, 0 safe-zone violations, 0 labels behind the camera, min
box gap 10.0 px, max slew 0.0 px. Both labels are docked for the
whole film and neither body moves, so the label boxes never move.

## Preview gate — fresh renders at 0 / 25 / 60 / 90 percent

PASS after one fix round.

- Round 1: two faults. Jupiter ran off the left edge of the frame
  at the opening distance, and the star rendered as a flat,
  washed-out salmon disc (emissive colour #E8562A at strength 2.2
  blooms pale through the glow compositor). Fixes: the pair
  shifted right (Jupiter -3.55 to -3.3 units, the star 3.45 to
  3.7), the camera pulled back (23.5 units at the open, 20.5 at
  the close, from 20.0 and 17.0), and the star's colour deepened
  (#D84315 at strength 1.4).
- Round 2: the preview directories were cleared and the four
  frames re-rendered fresh. All read clean by eye: both bodies
  whole in frame with margins on both sides, the star a deep
  orange-red disc visibly smaller than Jupiter, Jupiter's right
  limb catching the star's warm light, the live panel legible,
  and at 90 percent the settled panel with the full count
  legible over the pair.
- After the full build, gate frames 2 and 13 (the live form and
  the settled form) were read as well and read clean.

## Gate C — finished film (verify.verify_film)

PASS. 1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
true peak -1.9 dBTP, 0 frozen frame pairs, 0 black frames. Master:
4,573,391 bytes, SHA-256
fa1414efca5560b56817271da690053748d528d3954ccf88c6911b9e0db80250.
Standalone make verify re-run after the build: PASS, same figures.

## Gate D — narration transcript check

Not applicable to the silent master (decision D1: narration is
added after review). It runs on the narrated cut.

## Test suite

138 passed (132 after film 18, plus 6 new eighty_jupiters tests
covering Jupiter's fact-sheet derivations, the star's conversions
from the paper's values, the smaller-but-heavier verdict, the
density contrast and the log g check against the paper's measured
5.50, the burning limit conversion and the star's margin above
it, and the drawn sizes keeping the true ratio).

## Truth results (bake)

| Body | Radius (km) | Mass (kg) | Mass (Jupiter masses) | Mass (Suns) | Density (kg/m3) |
|---|---|---|---|---|---|
| Jupiter | 69,911.0 | 1.8982e27 | 1.0 | 0.00095 | 1,326.2 |
| EBLM J0555-57Ab | 58,725.24 | 1.6172664e29 | 85.2 | 0.08133 | 190,642.0 |

- Radius share 0.84: the star's radius is 11,185.76 km smaller,
  its diameter 22,371.52 km smaller.
- Density contrast 143.75 to 1.
- Surface gravity: Jupiter 25.92 m/s2, the star 3,129.95 m/s2
  (log g 5.50, the paper's measured value).
- Escape speed: Jupiter 60.20 km/s, the star 606.31 km/s.
- Hydrogen-burning limit: 0.075 Suns = 78.57 Jupiter masses; the
  star clears it by 6.63 Jupiter masses.
- Drawn radii: Jupiter 3.0 units, the star 2.52 units, under one
  shared factor of 4.29117 x 10^-5 units per km.

## Planning figures checked

- Jupiter's mass 1.8982e27 kg and radius 69,911 km (NASA
  Planetary Fact Sheet): declared and used as given. Match.
- EBLM J0555-57Ab at about 85 Jupiter masses and about 0.84
  Jupiter radii (von Boetticher et al. 2017): verified from the
  paper itself (A&A 604, L6): 85.2 (+4.0, -3.0) Jupiter masses
  and 0.84 (+0.14, -0.04) Jupiter radii. The bake's conversions
  return 0.08133 Suns and 58,725.24 km against the paper's
  rounded 0.081 Suns and about 59,000 km. Match.
- The hydrogen-burning limit at about 80 to 85 Jupiter masses:
  the planning range named the star's own mass zone. The source
  the film declares, Chabrier et al. 2023, puts the limit at
  0.075 solar masses, which the bake converts to 78.57 Jupiter
  masses (the paper quotes 78.5). The film prints the converted
  value with its source, and SCRIPT.md records the difference.
- Jupiter's surface gravity and escape speed: the bake computes
  them at the declared mean radius (25.92 m/s2, 60.20 km/s). The
  NASA fact sheet quotes 24.79 m/s2 and 59.5 km/s at the
  equatorial radius of 71,492 km. One of the new tests states
  both conventions; SCRIPT.md states the convention plainly.
  Neither gravity is printed on the panel.

## Notes

- The star is drawn lit: an emissive surface and a warm point
  light of its own, because it is a star and it shines. The
  lighting is a drawing choice, stated in SCRIPT.md; its plotted
  colour (#D84315) is a plain red-orange stand-in for a very cool
  red dwarf, not a measured spectrum. Jupiter's right limb
  catches that light in frame.
- Both bodies are drawn at true relative size under one shared
  factor; nothing is enlarged relative to anything else. One
  scene unit stands for 23,303.7 km.
- The two docked labels sit over the gap between the bodies and
  the star's left edge. They are legible in every frame and
  Gate B2 passes; the panel carries the same radii on the left.
- In the settled form (the final five seconds, the closest
  camera), the panel's lower-left corner overlaps the top of
  Jupiter's limb by a few pixels. The panel is an overlay in
  every film of this series; no text or label is covered and
  both discs stay fully readable.
- The mid-film frame (frame 450, 15.0 s) shows the pair mid
  push-in under the live panel.
- The pure math (unit conversions, density, gravity, escape
  speed) lives in sim_core/eighty_jupiters_math.py, NumPy only,
  in the repo's pattern.

## New code

- sim_core/eighty_jupiters_math.py — pure conversion and body
  math.
- sim_core/eighty_jupiters.py — the constants bake (spec block
  to table, static body centres, frame manifest, HYG background
  slice).
- sim_core/spec_schema.py — EightyJupitersSpec and the
  subjects.eighty_jupiters field.
- sim_core/bake.py — dispatch for template "eighty_jupiters".
- blender_kit/templates/eighty_jupiters.py — starfield, Jupiter
  with its own texture, the emissive star with its point light,
  camera, label anchors.
- hud_overlay/composite.py — _eighty_jupiters_panel_pass (live
  and settled panel forms), called in the preview and full paths.
- tests/test_eighty_jupiters.py — 6 new tests.
