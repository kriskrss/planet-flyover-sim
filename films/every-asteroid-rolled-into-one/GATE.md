# GATE.md — Every Asteroid Rolled Into One

Silent simulation master for review. Nothing is posted from this build.

## Overall verdict: PASS WITH NOTES

## Gate A — spec and script lint (verify.verify_spec)

PASS. The spec parses under the strict schema (new subjects.belt_rollup
block), the hook is present, the score key is in the audio kit's set
(A_minor), and SCRIPT.md carries a plain scale disclosure with no
banned phrasing.

## Gate B1 — bake truth (verify.verify_truth)

PASS. This is a constants bake in the manner of films 5 and 13: no
integrator runs, so there are no energy or angular-momentum drift
fields to check. Every derived number in the film is computed in the
bake from the declared published inputs (the belt total, four member
radii and masses, the Moon's radius and mass) with the SI
gravitational constant.

## Gate B2 — HUD label bounds (verify.verify_hud_bounds)

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations, 0 labels
behind the camera, min box gap 10.0 px, max slew 7.504 px.

## Preview gate — fresh renders at 0 / 25 / 60 / 90 percent

PASS after three rounds.

- Round 1 faults. (1) Pallas and Hygiea stood on the far side of the
  field (y offsets) and the right-docked label pills covered both;
  Ceres also had crowd rocks sitting on its face. Fixed by putting
  all four members in the camera plane (height carried by z offsets
  instead of depth), spreading the field to the left, and keeping
  seeded rock positions clear of each member by its drawn radius
  plus a margin. (2) Hygiea still landed under its own label pill,
  because the pill follows the anchor's height; fixed by moving
  Hygiea left of the label column.
- Round 3: all four frames read clean. The four members stand in a
  loose field at true relative sizes with the crowd around them, the
  gather merges everything into the ball at the centre, and the Moon
  settles beside the ball at its true relative size, with the settled
  panel carrying the two widths, the ratio and the ball's gravity.

## Gate C — finished film (verify.verify_film)

PASS. 1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
true peak -1.8 dBTP, 0 frozen frame pairs, 0 black frames. Master:
5,324,095 bytes, SHA-256
541533856343f67a6afa8bda8bf71ffb978146444193d89bc2201c91e0d0bb25.
Standalone make verify re-run after the build: PASS, same figures.

## Gate D — narration transcript check

Not applicable to the silent master (decision D1: narration is added
after review). It runs on the narrated cut.

## Test suite

106 passed (100 after film 13, plus 6 new belt_rollup tests covering
the percentages from the published values, the ball rolled at
Ceres's density, the radius formula round trip, the drawn-size
ratios, the gather windows and ramps, and the member derivations).

## Truth results (bake)

| Body | Radius (km) | Mass (kg) | Density (kg/m^3) | Surface gravity (m/s^2) | Escape speed (km/s) | Share of belt |
|---|---|---|---|---|---|---|
| Ceres | 469.7 | 9.38e20 | 2,161 | 0.284 | 0.516 | 31.27% |
| Vesta | 262.7 | 2.5908e20 | 3,411 | 0.251 | 0.363 | 8.64% |
| Pallas | 256.0 | 2.04e20 | 2,903 | 0.208 | 0.326 | 6.80% |
| Hygiea | 217.0 | 8.32e19 | 1,944 | 0.118 | 0.226 | 2.77% |
| The whole belt, rolled into one | 692.0 | 3.0e21 | 2,161 | 0.418 | 0.761 | 100% |
| The Moon | 1,737.4 | 7.342e22 | 3,342 | 1.62 | 2.38 | 2,447% of the belt |

- Belt as a share of the Moon's mass: 4.09 percent.
- The top four members together: 49.48 percent of the belt. The rest
  of the belt: 50.52 percent.
- Ball width against the Moon's width: 1,384.1 km against 3,474.8 km,
  a ratio of 0.398.

## Planning figures checked

- The brief's belt total (about 3.0e21 kg), Moon mass (7.342e22 kg)
  and Ceres mass (9.38e20 kg) matched the published values the bake
  declares: Krasinsky et al. 2002 for the belt total, the NASA
  Planetary Fact Sheet for the Moon, Dawn for Ceres. No planning
  figure needed correcting: the computed percentages are the brief's
  own claims made exact (a few percent of the Moon at 4.09 percent;
  Ceres's large share at 31.27 percent).
- The published spread on the belt total (plus or minus 0.2e21 kg in
  Krasinsky et al. 2002) would move the Moon share between 3.8 and
  4.4 percent and the ball's width between about 1,352 and 1,414 km.
  The film prints the central values; the spread is recorded in
  SCRIPT.md.

## Notes

- The ball is rolled at Ceres's mean density, 2,161 kg/m^3, computed
  in the bake from Ceres's published radius and mass. The choice is
  stated on the settled panel and in SCRIPT.md.
- The crowd of 150 small rocks stands for the countless smaller
  members. Their count, sizes and places come from the film's seed,
  not a catalogue, and they carry no individual values; the
  disclosure is in SCRIPT.md. The four named members hold 49.48
  percent of the mass; the crowd stands for the other 50.52 percent.
- The gather is a staged drawing, not an orbit integration: straight
  lines to the centre over declared windows, members and rocks
  shrinking away as they arrive, the ball's radius growing as the
  cube root of the gathered share. No simulated time passes; the
  bottom readout states that plainly on every frame ("ONE FIXED
  COMPARISON" / "NO TIME PASSES").
- All bodies are drawn as matte colours because the texture kit
  holds no surface for Ceres, Vesta, Pallas, Hygiea or the Moon.
  Disclosed in SCRIPT.md.
- In the settled frames the two labels sit on the Moon's bright disc
  in the docked right column; the dark pills keep them readable.
  This matches the label behaviour of the earlier comparison films.

## New code

- sim_core/belt_rollup_math.py — pure body-stat, ball-radius,
  smoothstep, window and shrink math.
- sim_core/belt_rollup.py — the constants bake (spec block to table,
  gather and growth phases, seeded crowd, frame manifest, HYG
  background slice).
- sim_core/spec_schema.py — BeltMemberSpec / BeltRollupSpec and the
  subjects.belt_rollup field.
- sim_core/bake.py — dispatch for template "belt_rollup".
- blender_kit/templates/belt_rollup.py — members, crowd rocks,
  rolled ball, Moon, camera, anchors.
- hud_overlay/composite.py — _belt_rollup_panel_pass (live and
  settled panel forms), called in the preview and full paths.
- tests/test_belt_rollup.py — 6 new tests.
