# Gate record: wider-than-its-sun

Overall verdict: PASS WITH NOTES. Simulation only; nothing posted.

## Gates

- Test suite: 95 passed (90 baseline after film 11 plus 5 new
  white_dwarf_transit tests: the radius ratio from the published
  radii, disc overlap cases including the exact full and empty
  limits, front and back coverage on a synthetic orbit, transit
  statistics on the published orbit, and the implied central mass).
- Gate A (spec and script lint): PASS. One fix round: the first
  verify-spec run failed on the scale disclosure because the words
  scaled and visibility sat in different sentences; the Scale
  disclosure section was reworded so the sentence reads "The two
  discs are scaled for visibility", and verify-spec then passed on
  spec.yaml and SCRIPT.md.
- Gate B1 (truth verification): PASS. Relative energy drift over the
  dense grid 5.7e-16, angular momentum drift 5.2e-16, both far under
  the 1e-4 limit. The propagated states are Kepler states, so both
  hold by construction and the bake measures them to prove it.
- Gate B2 (HUD layout on the shipped composite): PASS. 900 frames
  checked, 0 label overlaps, 0 safe-zone violations, 0 labels behind
  the camera, min box gap 10.0 px, max slew 0.509 px.
- Preview gate: PASS on fresh renders (stale preview PNGs cleared
  first). The four preview frames (0, 225, 539, 809) were read by
  eye: hook, live panel, settled full-count panel, labels and clock
  all legible; the white dwarf reads as a small bright point with a
  tight glow, which is the film's subject; the planet shows its lit
  crescent on the side runs and its dark face at the crossings,
  lit from behind by the star it covers. No fault found, so no fix
  round was needed.
- Gate C (master verification): PASS. Master 3,818,137 bytes,
  SHA-256 76b7b63fa1495157b1c14cd694685077f4018bc0200b8d01aab11805c492c917.
  1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
  loudness range 1.2 LU, true peak -2.2 dBTP, 0 frozen pairs,
  0 black frames, min frame diff 0.01976, min mean luma 4.68.
- Gate D (visual read): PASS WITH NOTES. Beside the preview frames,
  three composited frames from the full build were read by eye:
  frame 37 (+0.3 days, panel reads Star covered now 68 percent),
  frame 487 (+4.6 days, 92 percent) and frame 787 (+7.4 days, the
  settled panel). In all three the planet sits on the star's place
  and the star's light is gone behind the planet's disc; at 787 the
  bake's sampled coverage is exactly 100 percent.

## Truth results (from the bake, not the brief)

| Measure | Value |
|---|---|
| Star radius | 0.01310 solar radii, 9,114 km, 1.43 Earth radii |
| Planet radius | 10.4 Earth radii, 66,332 km, 0.93 Jupiter radii |
| Width ratio, planet to star | 7.28 to 1 |
| Orbital period | 1.407939217 days |
| Semi-major axis | 0.0204 AU |
| Planet speed (vis-viva, published mass) | 150.1 km/s |
| Planet speed (implied by period and axis) | 157.6 km/s |
| Full crossing, first touch to last | 15.96 minutes |
| Star fully covered inside a crossing | 12.10 minutes |
| Deepest coverage on the dense grid | 100 percent |
| Crossings in the film span | 6 |

- The bake propagates the orbit by solving Kepler's equation on a
  grid of 5 simulated seconds (145,987 samples over 8.448 days) from
  the published period and semi-major axis, with speeds from the
  published central mass of 0.518 solar masses through the vis-viva
  equation. Crossing durations are means over the six crossings; the
  orbit is a circle, so all six agree to within the sampling grid.
- Coverage is the exact overlap area of the two discs at their
  sky-plane separation, counted only while the planet is on the near
  side of the star.

## Planning figures the bake corrected or confirmed

- Confirmed: the width ratio. The brief said roughly 7 times; the
  cited radii give 7.28 to 1, the figure the discovery paper quotes.
- Confirmed: the star's radius at about 1.4 Earth radii (the bake
  reads 1.43) and the planet's at about 0.93 Jupiter radii (0.9278).
- Stated, not hidden: the published period and semi-major axis imply
  a central mass of 0.571 solar masses against the published 0.518
  plus or minus 0.055. The implied figure sits inside the published
  range at its top edge. The same rounding shows in the two speed
  readings, 150.1 against 157.6 kilometres per second. The film
  prints the vis-viva figure from the published mass.
- Noted: a later re-analysis (Xu et al. 2021) revised the star's
  radius down to 0.0121 solar radii, which would widen the ratio to
  about 7.9. The film uses the discovery paper's set throughout, so
  every number on screen comes from one source.

## Notes

- The crossings in the film are head-on, and the real ones are not.
  The measured orbit tilts at 88.78 degrees, so the planet's centre
  passes 8.3 star radii from the star's centre and the telescopes
  record a grazing dip 56 percent deep and 8 minutes long
  (Vanderburg et al. 2020). The film draws the head-on case because
  the head-on case is what the sizes mean, and the grazing figures
  are printed in SCRIPT.md so the difference is on the record. At
  mid-crossing in the head-on case the coverage is a true geometric
  100 percent.
- Frame sampling note: one film frame spans 812 seconds of simulated
  time, wider than the 12.1 minute full-coverage window, so the
  frame-sampled coverage peaks below 100 percent at five of the six
  crossings (68 to 92 percent at the frames nearest centre) and
  lands on exactly 100 percent at the sixth (frame 787). The dense
  grid, not the frame grid, carries the true durations, and the
  settled panel prints those. In the render the star is behind the
  planet's disc at every crossing regardless of the sampled figure.
- Display scale: the orbit radius is drawn at 120 scene units per
  AU, and the two discs are enlarged by one shared factor of 11.3
  (planet display radius 0.60 units, star 0.0824 units), so their
  size ratio on screen is the true 7.28 to 1. Both are disclosed in
  SCRIPT.md. The planet wears the kit's Jupiter texture as a
  stand-in for a cold Jupiter-size world, credited in SCRIPT.md.
- Score: original minimalist piano and organ from the repo audio
  kit, A minor, 68 beats per minute, clock pulse on. No narration
  in this build, per decision D1.

## New code

- sim_core/white_dwarf_transit.py: the bake (Kepler propagation from
  the published period and axis, exact disc-overlap coverage, and
  crossing statistics measured on a 5 second grid).
- sim_core/spec_schema.py: TransitSystemSpec and the
  subjects.transit_system field.
- sim_core/bake.py: dispatch branch for the white_dwarf_transit
  template.
- blender_kit/templates/white_dwarf_transit.py: the scene template
  (emissive white dwarf with its point light, Jupiter-textured
  planet at the bake's display radius, closed orbit ring).
- hud_overlay/composite.py: _wd_transit_panel_pass, called in both
  the preview and full composite paths.
- tests/test_white_dwarf_transit.py: 5 tests.
