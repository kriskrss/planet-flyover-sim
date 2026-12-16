# GATE.md — Crossing the Horizon Whole

Silent simulation master for review. Nothing is posted from this build.

## Overall verdict: PASS WITH NOTES

## Gate A — spec and script lint (verify.verify_spec)

PASS. The spec parses under the strict schema (new
subjects.horizon_crossing block), the hook is present, the score key
is in the audio kit's set (A_minor), and SCRIPT.md carries a plain
scale disclosure with no banned phrasing.

## Gate B1 — bake truth (verify.verify_truth)

PASS. This is a constants bake in the manner of films 5, 13, 14 and
17: no integrator runs, so there are no energy or angular-momentum
drift fields to check. Every derived number in the film is computed
in the bake from the published inputs (the two black hole masses,
the star's mass and radius, the solar mass) with r_s = 2 G M / c^2
and r_t = R_star (M / m)^(1/3).

## Gate B2 — HUD label bounds (verify.verify_hud_bounds)

PASS on the preview and on the final build. 900 frames checked, 0
overlaps, 0 safe-zone violations, 0 labels behind the camera, min
box gap 10.0 px, max slew 4.138 px. The labels are written in two
groups, one per encounter, with no labels during the camera swing
(13 to 17.5 seconds), the hill spheres lesson: a group entering on
one frame has no previous positions to jump from.

## Preview gate — fresh renders at 0 / 25 / 60 / 90 percent

PASS after one fix round.

- Round 1: all four frames read well except one fault. The
  "Disruption radius" label, anchored at the top of the gold rings,
  ran behind the panel in the opening frames: the panel pass draws
  after the HUD, so the panel covered the label's left half (the
  hill spheres rim label fault, one film later). Fix, following
  that film's precedent: the label was removed. Both live panel
  forms print the disruption radius, and the first form's notes
  now name the rings: "The gold rings mark the disruption
  radius."
- Round 2: the preview directories were cleared and the four
  frames re-rendered fresh. All read clean by eye: the star
  labelled on its fall at frame 0, stretched and close at 25
  percent with its label touching the panel's bottom corner but
  no text covered, the M87* encounter at 60 percent with the star
  small above the huge horizon, and the settled form at 90
  percent with both ratios legible over the empty horizon.
- After the full build, frames 300 (the stream pieces clustered
  at the disruption point), 360 (the stream spread into its arc,
  stream label in place), 450 (the mid-swing frame: open space,
  no labels, the M87* panel up) and 720 (the second star at the
  horizon's edge, whole, at the crossing second) were read as
  well and read clean.

## Gate C — finished film (verify.verify_film)

PASS. 1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
true peak -1.7 dBTP, 0 frozen frame pairs, 0 black frames. Master:
7,978,013 bytes, SHA-256
033792bc4102759eb77b0af9d1e706ca3f87a09cb822c167c72710421b0bc96f.
Standalone make verify re-run after the build: PASS, same figures.

## Gate D — narration transcript check

Not applicable to the silent master (decision D1: narration is
added after review). It runs on the narrated cut.

## Test suite

132 passed (125 after film 17, plus 7 new horizon_crossing tests
covering the Schwarzschild radius against the textbook solar value
and both holes, the tidal radius at both holes, the table's two
ratios and which side of 1 each falls on, the drawn geometry's
true ratios and the two star enlargements, the stretch formula at
the marked moments, the staged tracks reaching the computed radii,
and the ring geometry).

## Truth results (bake)

| Black hole | Mass (solar masses) | Schwarzschild radius (km) | Disruption radius (km) | Ratio |
|---|---|---|---|---|
| Sagittarius A* | 4.15e6 | 12,256,543.3 | 111,799,030.0 | 9.1216 |
| M87* | 6.5e9 | 19,196,995,603.7 | 1,298,354,005.9 | 0.0676 |

- Sagittarius A*: the star breaks at 9.12 horizon radii (disruption
  radius 0.747 AU, horizon radius 0.082 AU).
- M87*: the disruption radius sits at 0.068 of the horizon radius
  (8.68 AU against 128.32 AU), inside the horizon.
- The two horizon radii differ by a factor of 1,566.27.
- Drawn stretch at the marked moments: 2.4 for the first star at
  its disruption radius, 1.000433 for the second star at its
  horizon, from the one tide formula.

## Planning figures checked

- Sagittarius A* mass 4.15 million Suns (the value film 4 used):
  declared and used as given. Match.
- M87* mass about 6.5 billion Suns (Event Horizon Telescope):
  declared and used as given. Match.
- The star at one solar mass and one solar radius (NASA Sun Fact
  Sheet): declared and used as given. Match.
- Sagittarius A*'s disruption radius several times its
  Schwarzschild radius: bake ratio 9.1216. Match.
- M87*'s disruption radius well inside its Schwarzschild radius:
  bake ratio 0.0676. Match.
- No planning figure needed correction.

## Notes

- The encounters are staged drawings of the computed outcomes,
  not integrations, and SCRIPT.md says so in its scale
  disclosure: each star falls on a declared staged path, its
  drawn stretch follows the tide formula at its drawn distance,
  and at Sagittarius A* the star gives way at the computed
  disruption radius to 90 seeded stream pieces (seed 18018) whose
  sizes, places and lags carry no individual values, in film
  15's manner.
- Two scales, both declared in the spec, on the panel and in
  SCRIPT.md: Sagittarius A*'s horizon drawn at 0.55 units of
  radius (one unit = 22,284,624.3 km), M87*'s at 3.2 units (one
  unit = 5,999,061,126.2 km). Inside each encounter the horizon
  and disruption radius keep their true ratio. M87*'s disruption
  radius would sit at 0.2164 units, inside its drawn horizon, so
  no ring marks it there.
- Enlargements, all disclosed in SCRIPT.md: the star drawn at
  0.30 units of radius in both encounters, about 9.6 times its
  true size at the first scale and about 2,587 times at the
  second.
- The disruption radius carries no label (see the preview gate
  section). The gold rings, the panel and the settled form carry
  its value.
- The mid-film frame (frame 450, 15.0 s) catches the camera swing
  between the two encounters: open space and the M87* panel, no
  labels, as the film's staging declares.
- The pure math (Schwarzschild radius, tidal radius, stretch,
  ring geometry) lives in sim_core/horizon_crossing_math.py,
  NumPy only, in the repo's pattern.

## New code

- sim_core/horizon_crossing_math.py — pure black hole radius,
  stretch and ring math.
- sim_core/horizon_crossing.py — the constants bake (spec block
  to table, the two staged star tracks, the seeded stream field,
  ring geometry, frame manifest, HYG background slice).
- sim_core/spec_schema.py — HorizonCrossingSpec and the
  subjects.horizon_crossing field.
- sim_core/bake.py — dispatch for template "horizon_crossing".
- blender_kit/templates/horizon_crossing.py — starfield, both
  black holes (black sphere and photon ring per the swap film's
  build), the gold disruption rings, the two stars, the stream
  pieces, camera, grouped label anchors.
- hud_overlay/composite.py — _horizon_crossing_panel_pass
  (Sagittarius A*, M87* and settled panel forms), called in the
  preview and full paths.
- tests/test_horizon_crossing.py — 7 new tests.
