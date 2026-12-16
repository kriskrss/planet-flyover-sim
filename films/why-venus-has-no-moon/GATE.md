# GATE.md — Why Venus Has No Moon

Silent simulation master for review. Nothing is posted from this build.

## Overall verdict: PASS WITH NOTES

## Gate A — spec and script lint (verify.verify_spec)

PASS. The spec parses under the strict schema (new subjects.hill_spheres
block), the hook is present, the score key is in the audio kit's set
(C_minor), and SCRIPT.md carries a plain scale disclosure with no
banned phrasing.

## Gate B1 — bake truth (verify.verify_truth)

PASS. This is a constants bake in the manner of films 5, 13 and 14: no
integrator runs, so there are no energy or angular-momentum drift fields
to check. Every derived number in the film is computed in the bake from
the published inputs (the Sun's mass, four masses and mean distances,
the Moon's distance, the Pluto system values) with the Hill formula
r = a (m / 3M)^(1/3).

## Gate B2 — HUD label bounds (verify.verify_hud_bounds)

PASS on the final build. 900 frames checked, 0 overlaps, 0 safe-zone
violations, 0 labels behind the camera, min box gap 10.0 px, max slew
2.512 px.

The first two preview runs failed this gate on slew alone (max
32.667 px, limit 15):

- Round 1: labels jumped during the camera swing from Venus to Pluto.
  The swing was stretched from 5 seconds to 14 (10 s to 24 s) and the
  run repeated.
- Round 2: the same jumps at the same size. A solver diagnostic showed
  they land exactly on the frames where a new label enters the docked
  column mid-stack (Pluto at frame 533, Charon at frame 537): the
  entering label holds its place and the column re-spaces around it,
  shoving the labels below by a full row in one frame. Swing speed has
  no effect on a discrete entry. Fix: the template writes the labels in
  two groups, Venus's three labels for the first 14 seconds, no labels
  during the swing, and Pluto's six labels entering together at 21 s,
  when the camera has settled. A group entering on one frame has no
  previous positions to jump from. Max slew fell to 2.512 px.

## Preview gate — fresh renders at 0 / 25 / 60 / 90 percent

PASS after the B2 fix and one further round.

- The settled frame (90 percent) showed Pluto's sphere rim label half
  hidden behind the settled panel: the panel pass draws after the HUD,
  and the rim point at the top of Pluto's sphere projects into the
  panel's corner in the final view. The rim label was removed; both
  panel forms print the sphere's radius instead. Venus's rim label
  clears its shorter panel and stays.
- All four frames then read clean by eye: Venus textured inside its
  gold stable zone and pale Hill rings, the swing frame crossing open
  space with Pluto's rings sweeping in, and the settled frame with the
  whole sphere in view, the five moons and Charon labelled at its
  centre, and the full four-sphere panel legible.
- After the full build, frames 419 (last Venus label frame), 630
  (first Pluto label frame) and 660 were read as well: labels clear of
  the panel at every window edge.

## Gate C — finished film (verify.verify_film)

PASS. 1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
true peak -1.9 dBTP, 0 frozen frame pairs, 0 black frames. Master:
7,505,897 bytes, SHA-256
991584ea0ff2f268092772297c77187f78225576e4b60a8616209924d46a8891.
Standalone make verify re-run after the build: PASS, same figures.

## Gate D — narration transcript check

Not applicable to the silent master (decision D1: narration is added
after review). It runs on the narrated cut.

## Test suite

125 passed (118 after film 16, plus 7 new hill_spheres tests covering
the Hill formula against the published radii, the four-sphere table
and its stable zones, the system-mass choice and the Pluto-alone
figure, the two moon shares, the film 16 pair split, the drawn
geometry's true ratios, and the ring geometry).

## Truth results (bake)

| Planet | Mass (kg) | Mean distance (AU) | Hill radius (km) | Stable zone (km) |
|---|---|---|---|---|
| Mercury | 3.301e23 | 0.387 | 220,615.5 | 110,307.7 |
| Venus | 4.867e24 | 0.723 | 1,010,652.5 | 505,326.3 |
| Earth | 5.972e24 | 1.000 | 1,496,521.8 | 748,260.9 |
| Pluto (system) | 1.4616e22 | 39.48 | 7,962,139.5 | 3,981,069.8 |

- Earth's Moon: 384,400 km out, 25.69 percent of Earth's Hill radius.
- Pluto's moons as shares of Pluto's Hill radius: Charon 0.22 percent
  (17,469.6 km), Styx 0.54 percent (42,656 km), Nix 0.61 percent
  (48,694 km), Kerberos 0.73 percent (57,783 km), Hydra 0.81 percent
  (64,738 km).
- Drawn sphere radii at the shared scale: Pluto 9.0004 units, Venus
  1.1424 units, a ratio of 7.88, the same as the true radii.

## Planning figures checked

- Mercury about 220,000 km: bake 220,615.5 km. Match.
- Venus about 1,010,000 km: bake 1,010,652.5 km. Match.
- Earth about 1,500,000 km with the Moon at about a quarter: bake
  1,496,521.8 km and 25.69 percent. Match.
- Pluto about 6 to 7 million km: bake 7,962,139.5 km from the published
  system mass, and 7,663,051.5 km from Pluto's mass alone. Both sit
  above the brief's range. The film prints the computed value and
  SCRIPT.md records the correction.
- Hydra about 65,000 km and about one percent: the published distance
  used is 64,738 km and its share computes to 0.81 percent.

## Notes

- Pluto's sphere is computed from the whole system's mass (Pluto and
  Charon together, 1.4616 x 10^22 kg) because the moons circle the
  pair. The Pluto-alone figure, 7,663,051.5 km, is recorded in the
  bake summary and in SCRIPT.md so the choice is on the record.
- The stable zone is drawn at one half of each Hill radius, the drawn
  form of the prograde limit of 0.49 Hill radii in Domingos, Winter
  and Yokoyama 2006. The settled panel cites the study.
- Enlargements, all disclosed in SCRIPT.md: Venus drawn about 49.7
  times wider than the sphere scale; the Pluto system's rings drawn
  at about 21.9 times the sphere scale with true distance ratios;
  Pluto and Charon at display radii that keep their true size ratio;
  the small moons at declared display sizes.
- The pair's balance point carries no marker ring in this film. At
  the drawn system scale the point falls inside Pluto's enlarged
  disc; film 16 marked it at the pair's true scale. The pair still
  rides on opposite sides of the point, as the bake places them.
- The moons stand at declared fixed phases, one frozen arrangement,
  and the bottom readout states that no time passes on every frame.
- The pure math (Hill radius, shares, ring geometry) lives in
  sim_core/hill_spheres_math.py, NumPy only, in the repo's pattern.

## New code

- sim_core/hill_spheres_math.py — pure Hill and ring math.
- sim_core/hill_spheres.py — the constants bake (spec block to table,
  pair split, ring geometry, frame manifest, HYG background slice).
- sim_core/spec_schema.py — HillPlanetSpec / HillMoonSpec /
  HillSpheresSpec and the subjects.hill_spheres field.
- sim_core/bake.py — dispatch for template "hill_spheres".
- blender_kit/templates/hill_spheres.py — starfield, both spheres'
  ring sets, Venus, the Pluto pair and moons, camera, grouped label
  anchors.
- hud_overlay/composite.py — _hill_spheres_panel_pass (Venus, Pluto
  and settled panel forms), called in the preview and full paths.
- tests/test_hill_spheres.py — 7 new tests.
