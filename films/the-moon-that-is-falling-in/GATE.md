# Gate record: the-moon-that-is-falling-in

Overall verdict: PASS WITH NOTES. Simulation only; nothing posted.

## Gates

- Test suite: 112 passed (106 baseline after film 14 plus 6 new
  phobos_decay tests: today's values from the published inputs, the
  two Roche limits from the densities, the decay model and its
  crossing time, the crossing-time round trip, the drawn sizes and
  enlargement, and the window ramps). One fix round: the first run
  of the new tests failed one assertion of mine, not of the bake;
  the constant-drift comparison was stated as over 3 times the
  model crossing and the true ratio is 2.79, so the test now
  states over 2.5 times.
- Gate A (spec and script lint): PASS on the first run, spec.yaml
  and SCRIPT.md.
- Gate B1 (truth verification): PASS. The bake is an analytic
  tidal model, so there is no integrator drift to measure; the
  truth checks (hash, frame count, finite values, monotone clock)
  all pass. The model's crossing lands on frame 720 of 900, which
  is 24.0 seconds, the film second the spec's clock was set from.
- Gate B2 (HUD layout on the shipped composite): PASS. 900 frames
  checked, 0 label overlaps, 0 safe-zone violations, 0 labels
  behind the camera, min box gap 10.0 px, max slew 7.5 px.
- Preview gate: PASS on fresh renders (the preview folders were
  cleared first). The four preview frames (0, 225, 539, 809) were
  read by eye: hook, live panel, clock and labels all legible; the
  orbit radius falls on the panel from 9,376 km to 8,869 km to
  7,682 km across the first three frames while Phobos rides the
  tightening spiral, and frame 809 shows the settled panel with the
  pieces spread along the gold Roche ring into a ring. No fault
  found, so no fix round was needed.
- Gate C (master verification): PASS. Master 8,769,731 bytes,
  SHA-256 abed615433dbbc4e88251bdea2a3c802daf2b1af0858c80aa24f0b2c3abd1518.
  1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
  0 frozen pairs, 0 black frames, min frame diff 0.13286, min mean
  luma 15.672.
- Gate D (visual read): PASS WITH NOTES. Beside the preview
  frames, two composited frames from the full build were read by
  eye: frame 720, the crossing frame, where Phobos sits on the
  gold Roche ring with the panel reading orbit radius 5,466 km and
  period 3.41 hours at +77.7 million years, and the verify pass's
  gate frame at about 28 seconds, where the pieces have spread
  along the ring and the settled panel is up. The spiral ribbon
  reads as a set of close rings from the film's low camera angle;
  it is the drawn path seen nearly edge-on, and the radius it
  traces is the model's at every frame.

## Truth results (from the bake, not the brief)

| Measure | Value |
|---|---|
| Orbit radius today | 9,376 km from Mars's centre |
| Height above the surface today | 5,986.5 km |
| Period today | 7.6565 hours |
| Speed today | 2.137 km/s |
| Measured inward drift today | 1.8 m per century |
| Synchronous orbit radius | 20,427.9 km |
| Rigid Roche limit | 5,466.0 km from the centre, 2,076.5 km up |
| Fluid Roche limit | 10,585.0 km from the centre |
| Crossing time under the model | 77.73 million years (frame 720) |
| Period at the Roche limit | 3.4081 hours |
| Speed at the Roche limit | 2.799 km/s |
| Film span | 97.17 million years at 3.24 million years per second |

- The bake carries the orbit with the standard tidal decay model,
  da/dt = -v0 (a/a0)^(-11/2), with v0 the measured present drift of
  1.8 metres per century. The radius at each frame is the model's
  closed-form value at that frame's year, and the period and speed
  at each frame are Kepler values from Mars's gravitational
  parameter (42,829.7 km^3/s^2, computed from the published mass;
  the published JPL parameter is 42,828.4, a rounding gap that
  moves no printed number).

## Planning figures the bake corrected or confirmed

- Confirmed: the orbit radius of about 9,376 km, the height of
  about 6,000 km above the surface, the period of about 7 hours 39
  minutes (the bake reads 7.6565 hours), and the measured drift of
  about 1.8 metres per century, which the spec declares as the
  published value the model is calibrated on.
- Outside the published range, on the record: published breakup
  estimates run 30 to 50 million years (NASA, 2015; Black and
  Mittal 2015, which treat Phobos as a weak rubble pile that comes
  apart earlier and farther out). This model, the measured drift
  steepening in the standard way down to the rigid Roche limit,
  gives 77.73 million years. The film prints the model's number,
  the settled panel prints both, and SCRIPT.md records both.

## Notes

- Phobos already orbits inside the fluid Roche limit (10,585 km)
  and outside the rigid one (5,466 km). It holds together because
  it is a rigid body. The film draws the rigid limit, the line
  where Mars's tides pull a body like Phobos apart, and SCRIPT.md
  states the fluid figure plainly.
- The breakup is a staged drawing of the published outcome, not an
  integration: at the crossing Phobos shrinks away over two seconds
  while 110 seeded pieces spread from its place around the circle
  into a ring at the Roche radius. The pieces' sizes, places and
  lags come from the film's seed and carry no individual values.
- The drawn circling is a declared display mapping. At the film's
  clock about 124 million true turns pass in one film frame, so
  Phobos is drawn circling at a slowed rate whose speed-up keeps
  the true period ratio: one drawn turn per 2.4 seconds of film
  today, quickening to about 1.07 seconds per turn at the Roche
  limit, in step with the true period's fall from 7.66 to 3.41
  hours. The drawn radius is the model's true radius at every
  frame.
- Display scale: Mars and the orbit are drawn at one shared factor
  of 0.0004906143 units per kilometre (Mars radius 1.663 units,
  orbit 4.600 units, Roche ring 2.682 units), so their size ratio
  on screen is true. Phobos is drawn enlarged 28.9 times (0.16
  units) so it stays readable, disclosed in SCRIPT.md. Mars wears
  the kit's Mars texture.
- Score: original minimalist piano and organ from the repo audio
  kit, D minor, 62 beats per minute, clock pulse on. No narration
  in this build, per decision D1.

## New code

- sim_core/phobos_decay_math.py: the pure math (Kepler period and
  speed, synchronous orbit, both Roche limits, the tidal decay
  model and its crossing time, window ramps).
- sim_core/phobos_decay.py: the bake (the model table, per-frame
  radius, period and speed, the slowed drawn phase, the dense
  spiral path, the Roche ring, and the seeded breakup field).
- sim_core/spec_schema.py: PhobosDecaySpec and the
  subjects.phobos_decay field.
- sim_core/bake.py: dispatch branch for the phobos_decay template.
- blender_kit/templates/phobos_decay.py: the scene template
  (textured Mars at its true drawn size, matte Phobos, the spiral
  ribbon, the gold Roche ring, and the seeded pieces).
- hud_overlay/composite.py: _phobos_decay_panel_pass, called in
  both the preview and full composite paths.
- tests/test_phobos_decay.py: 6 tests.
