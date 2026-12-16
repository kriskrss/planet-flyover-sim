# Gate record: pluto-and-charons-shared-saddle

Overall verdict: PASS WITH NOTES. Simulation only; nothing posted.

## Gates

- Test suite: 118 passed (112 baseline after film 15 plus 6 new
  pluto_charon tests: the barycenter split from the published
  inputs, the Kepler period against the published period, the
  speeds and mass ratio, the locked opposite positions, the
  densities, and the drawn sizes). No fix round was needed.
- Gate A (spec and script lint): PASS on the first run, spec.yaml
  and SCRIPT.md.
- Gate B1 (truth verification): PASS. Energy drift 6.1e-16 and
  angular momentum drift 3.5e-16 across the bake, both at machine
  precision for an analytic two-body propagation; hash, frame
  count, finite values and monotone clock all pass.
- Gate B2 (HUD layout on the shipped composite): PASS. 900 frames
  checked, 0 label overlaps, 0 safe-zone violations, 0 labels
  behind the camera, min box gap 10.0 px, max slew 5.9 px.
- Preview gate: PASS WITH NOTES on fresh renders (the preview
  folders were cleared first). One fix round: at the first camera
  distance (21.5 units) Charon left the frame for 261 of the 900
  frames, so the camera was pulled back to 28.5 to 27.0 units and
  the preview was re-run; Charon then stays in frame for all 900
  frames (anchor u from 67 to 1018 px, v from 614 to 1432 px).
  The four preview frames were read by eye at both distances:
  hook, panel, clock and labels all legible, the gold saddle ring
  clear of Pluto's disc, and Pluto's small circle and Charon's
  wide circle both drawn whole.
- Gate C (master verification): PASS. Master 4,171,233 bytes,
  SHA-256 3753c03b9c18f391d0f6be2fdd4b41c3f817a150443e988ffd9b7afbba386bae.
  1080x1920, 30 fps, 900 frames, 30.0 s, loudness -16.0 LUFS,
  0 frozen pairs, 0 black frames, min frame diff 0.02483, min
  mean luma 5.838.
- Gate D (visual read): PASS WITH NOTES. Beside the preview
  frames, the mid-film frame (frame 450, +7.5 days) and the
  verify pass's gate frames were read by eye: the pair rides
  opposite sides of the marked point, the patches hold their
  sides, and the settled panel at frame 809 reads the separation,
  the two speeds and the mass ratio. Two notes stand. Charon
  passes behind the panel band briefly near the top of its
  circle, and its label is partly covered there; the panel sits
  at the same place in every film of this slate. Pluto's pale
  patch reads as a light band across the disc at some angles;
  it is a drawn marker, and SCRIPT.md says so.

## Truth results (from the bake, not the brief)

| Measure | Value |
|---|---|
| Pluto radius and mass (published) | 1,188.3 km, 1.303 x 10^22 kg |
| Charon radius and mass (published) | 606 km, 1.586 x 10^21 kg |
| Separation, centre to centre | 19,596 km |
| Shared period, computed | 6.3870 days (published 6.387) |
| Barycenter from Pluto's centre | 2,126.4 km |
| Barycenter above Pluto's surface | 938.1 km |
| Barycenter from Charon's centre | 17,469.6 km |
| Pluto's speed around the point | 0.0242 km/s (24 m/s) |
| Charon's speed around the point | 0.1989 km/s (199 m/s) |
| Relative speed | 0.2231 km/s |
| Mass ratio, Charon to Pluto | 0.1217 (Pluto is 8.216 times Charon) |
| Pluto mean density, computed | 1,853.9 kg/m^3 |
| Charon mean density, computed | 1,701.4 kg/m^3 |
| Film span | 14.98 days, 2.346 shared turns |
| Energy and angular momentum drift | 6.1e-16 and 3.5e-16 |

- The bake splits the separation in the inverse mass ratio:
  Pluto's mass times its distance from the point equals Charon's
  mass times its distance, and the two distances add back to
  19,596 km exactly. Kepler's third law on the published masses
  and separation returns the published period, a second check on
  the value set.

## Planning figures the bake corrected or confirmed

- Confirmed: the barycenter height of about 938 km above Pluto's
  surface. The bake computes 938.1 km from the published masses,
  radii and separation, so the brief's figure stands as printed.
- Confirmed: Pluto mass 1.303e22 kg, Charon mass 1.586e21 kg,
  separation 19,596 km, period 6.387 days, Pluto radius 1,188.3
  km and Charon radius 606 km. The computed period from the
  masses and separation is 6.3870 days, matching the published
  period at the precision printed. No planning figure needed a
  correction.

## Notes

- The published eccentricity is about 0.0002. The bake carries
  the orbit as a circle; the radial swing that leaves out is
  under 4 km, far below one pixel at the film's scale, and
  SCRIPT.md states it.
- Face lock: the pair stays on opposite sides of the point at
  every frame and each body keeps the same face toward the
  other. Two drawn patches show the lock: a dark patch on
  Charon's Pluto-facing side, and a pale patch on Pluto's far
  side standing for Sputnik Planitia, the heart, which sits on
  the line through the pair on the far side of Pluto from
  Charon. Both patches are markers, disclosed in SCRIPT.md.
- Display scale: one shared factor of 0.0004592774 units per
  kilometre draws both bodies, both circles and the separation
  at their true relative sizes (separation 9.0 units, Pluto
  radius 0.5458, Charon 0.2783, Pluto's circle 0.9766, Charon's
  8.0234). Nothing is enlarged. The gold ring and marker on the
  point are drawn markers; the point itself is empty space.
- Score: original minimalist piano and organ from the repo audio
  kit, A minor, 56 beats per minute, clock pulse on. No
  narration in this build, per decision D1.

## New code

- sim_core/pluto_charon_math.py: the pure math (Kepler period,
  the barycentric split, circular speeds, mean density, and the
  two-body positions).
- sim_core/pluto_charon.py: the bake (the computed table, the
  shared phase, per-frame positions of both bodies, the two
  circles, the conservation check, and the frame manifest).
- sim_core/spec_schema.py: PlutoCharonSpec and the
  subjects.pluto_charon field.
- sim_core/bake.py: dispatch branch for the pluto_charon
  template.
- blender_kit/templates/pluto_charon.py: the scene template
  (both matte bodies at their true drawn sizes, the two circle
  ribbons, the gold saddle ring and marker, and the two face
  patches).
- hud_overlay/composite.py: _pluto_charon_panel_pass, called in
  both the preview and full composite paths.
- tests/test_pluto_charon.py: 6 tests.
