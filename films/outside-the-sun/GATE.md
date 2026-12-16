# Gate Report: outside-the-sun

**Date:** 2026-12-04
**Template:** barycenter
**Mode:** silent_sim (score only; narration added post-review per D1)
**Overall Verdict:** PASS WITH NOTES

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| A | Spec & Script Lint | PASS | verify_spec passed=true, errors=[] |
| B1 | Truth Verification | PASS | Energy drift 1.28e-09, angular momentum drift 2.27e-14 |
| B2 | HUD Bounds | PASS | 900 frames checked, 0 overlaps, 0 safe-zone violations, 0 labels behind camera, min box gap 1109.16 px |
| C | Preview Visual Gate | PASS | 4 preview frames checked by eye: marker and Sun readable in all four, trail visible in frames 225, 539, 809 (the frame 0 trail is one day long), panel distance, state, and share match truth at frames 0, 225, 539, 809, hook readable, no label overlap |
| D | Film Verification | PASS | 900 frames, 30.0 s, 1080x1920, loudness -16.0 LUFS, 0 frozen pairs, 0 black frames |

## Truth results (66 year daily count from 1 January 2026)

| Measure | Value |
|---|---|
| Days counted | 24,108 |
| Days outside the Sun | 14,598 (60.55%) |
| Days inside the Sun | 9,510 (39.45%) |
| Greatest distance | 1.8054 solar radii, in year 35.29 |
| Mean distance | 1.1128 solar radii |
| Smallest distance | 0.1343 solar radii |
| Surface crossings | 7 |
| Distance on day one | 1.3606 solar radii (outside) |

## Notes

- The Sun is drawn at true scale: its radius is 2.6 scene units under the
  declared linear scale (559.0836 units per AU), and its centre reaches
  4.69 units from the barycenter. The barycenter marker, a cyan diamond
  with a thin ring, holds at the frame centre while the Sun loops.
- During inside stretches the barycenter marker is hidden behind the Sun's
  disc. That is the correct geometry at true scale: the point sits inside
  the Sun. The panel state line reads INSIDE THE SUN in gold and the
  distance keeps counting, checked on the final film at gate frame 14
  (0.40 solar radii, INSIDE THE SUN, share 61.0%).
- All four preview frames fall in outside stretches, so the inside state
  was verified on the built film's gate frames rather than the preview.
- The camera starts at 36.0 units and pushes in to 26.5 units. The Sun's
  whole loop stays in frame with margin at every checked frame.
- New template and bake: blender_kit/templates/barycenter.py and
  sim_core/barycenter.py, with a barycenter panel pass in
  hud_overlay/composite.py. make test: 45 passed, including 3 new
  barycenter statistics tests.
