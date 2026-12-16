# GATE.md — Bigger Than a Planet, Lighter Than One

Silent simulation master for review. Nothing is posted from this build.

## Overall verdict: PASS WITH NOTES

## Gate A — spec and script lint (verify.verify_spec)

PASS. The spec parses under the strict schema (new subjects.size_weight
block), the hook is present, the score key is in the audio kit's set
(E_minor), and SCRIPT.md carries a plain scale disclosure with no
banned phrasing.

## Gate B1 — bake truth (verify.verify_truth)

PASS. This is a constants bake in the manner of film 5: no integrator
runs, so there are no energy or angular-momentum drift fields to
check. Every derived number in the film is computed in the bake from
the six published inputs (three radii, three masses) with the SI
gravitational constant.

## Gate B2 — HUD label bounds (verify.verify_hud_bounds)

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations, 0 labels
behind the camera, min box gap 10.0 px, max slew 0.679 px.

## Preview gate — fresh renders at 0 / 25 / 60 / 90 percent

PASS after two rounds.

- Round 1 faults. (1) The opening framing cut both moons at the frame
  edges: the row stood 8.6 units either side of Mercury and the first
  camera sat 23 units away. Fixed by moving the moons to 7.8 units
  and the camera plan to 27 / 27 / 30 / 32 / 33 units. (2) The grid
  was drawn by a wireframe-modifier copy of the sheet, which drew
  triangulation diagonals across the flat sheet, and its coarse
  facets cut through the fine sheet inside the funnels, showing as
  dark blotches. Replaced with grid lines built as thin ribbons
  sampled from the same height field as the sheet.
- Round 2: all four frames read clean. The three bodies stand in a
  line at true relative sizes on the flat sheet, the wells grow under
  them, Mercury's well is far deeper than the wider moons', and each
  body rests at the lowest point of its own well. The settled panel
  carries the three masses, densities and well depths with the depth
  rule stated.

## Gate C — finished film (verify.verify_film)

PASS. 1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
true peak -2.0 dBTP, 0 frozen frame pairs, 0 black frames. Master:
10,754,893 bytes, SHA-256
986f414c4ab69036966dce4f1d47ba6fe9e69579acb43d257602dc3094b52ced.
Standalone make verify re-run after the build: PASS, same figures.

## Gate D — narration transcript check

Not applicable to the silent master (decision D1: narration is added
after review). It runs on the narrated cut.

## Test suite

100 passed (95 after film 12, plus 5 new size_weight tests covering
the fact-sheet derivations for all three bodies, the width and mass
ratios, the well depths, the funnel profile and the growth ramp).

## Truth results (bake)

| Body | Radius (km) | Mass (kg) | Density (kg/m^3) | Surface gravity (m/s^2) | Escape speed (km/s) | Well depth (units) |
|---|---|---|---|---|---|---|
| Ganymede | 2,634.1 | 1.4819e23 | 1,935.7 | 1.4255 | 2.740 | 1.4255 |
| Mercury | 2,439.7 | 3.301e23 | 5,426.8 | 3.7015 | 4.250 | 3.7015 |
| Titan | 2,574.7 | 1.3452e23 | 1,881.6 | 1.3544 | 2.641 | 1.3544 |

- Width against Mercury: Ganymede 1.0797, Titan 1.0553.
- Mass against Mercury: Ganymede 0.4489, Titan 0.4075 (Mercury is
  2.23 times Ganymede's mass and 2.45 times Titan's).
- Well depth is surface gravity at 1 unit per 1 m/s^2, so Mercury's
  well is 2.60 times deeper than Ganymede's and 2.73 times deeper
  than Titan's.

## Planning figures checked

- The brief's radii matched the published values exactly: Mercury
  2,439.7 km, Ganymede 2,634.1 km, Titan 2,574.7 km.
- The brief's masses were roundings. The bake uses the fact-sheet
  values: Mercury 3.301e23 kg (as briefed), Ganymede 1.4819e23 kg
  (brief said 1.482e23), Titan 1.3452e23 kg (brief said 1.345e23).
  The moon masses are their measured gravitational parameters
  (GM 9,887.8 and 8,978.1 km^3/s^2) divided by the gravitational
  constant, as the JPL satellite fact sheets give them.
- No other planning figure needed correcting: every derived value
  matched independent hand checks of the same formulas.

## Notes

- Well measure: surface gravity, chosen over escape speed because
  the two rank the bodies the same way here and surface gravity is
  the pull the settled panel can state in one plain line ("1 unit
  for each 1 m/s2 of surface gravity"). The rule is stated in
  SCRIPT.md and on the settled panel.
- Ganymede and Titan are drawn as matte colours (pale ice grey,
  orange haze) because the texture kit holds no texture for them;
  Mercury wears its NASA texture. Disclosed in SCRIPT.md.
- No simulated time passes; the bottom readout states that plainly
  on every frame ("ONE FIXED COMPARISON" / "NO TIME PASSES").
- The pure math (body stats, funnel profile, growth ramp) lives in
  sim_core/size_weight_math.py, NumPy only, so the Blender template
  loads the same functions the tests check, by file path, in the
  gravity_sheet pattern.

## New code

- sim_core/size_weight_math.py — pure body-stat, funnel and ramp math.
- sim_core/size_weight.py — the constants bake (spec block to table,
  well geometry, frame manifest, HYG background slice).
- sim_core/spec_schema.py — SizeWeightBodySpec / SizeWeightSpec and
  the subjects.size_weight field.
- sim_core/bake.py — dispatch for template "size_weight_wells".
- blender_kit/templates/size_weight_wells.py — sheet, ribbon grid
  lines, three bodies, camera, anchors.
- hud_overlay/composite.py — _size_weight_panel_pass (live and
  settled panel forms), called in the preview and full paths.
- tests/test_size_weight.py — 5 new tests.
