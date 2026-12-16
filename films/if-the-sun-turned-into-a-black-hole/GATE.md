# Gate record: if-the-sun-turned-into-a-black-hole

Overall verdict: PASS WITH NOTES. Simulation only; nothing posted.

## Gates

- Test suite: 90 passed (87 baseline after film 10 plus 3 new
  black_hole_swap tests: the Schwarzschild radius of one solar mass,
  an unchanged synthetic orbit measuring equal before and after and
  counting as unchanged, and a stepped synthetic orbit counting as
  changed).
- Gate A (spec and script lint): PASS. verify-spec passed on spec.yaml
  and SCRIPT.md, including the plain-language scale disclosure.
- Gate B1 (truth verification): PASS. The bake's truth hash matches
  its summary; relative energy drift over the 8 year daily grid
  1.13e-9, angular momentum drift 1.14e-14, both far under the 1e-4
  limit.
- Gate B2 (HUD layout on the shipped composite): PASS. 900 frames
  checked, 0 label overlaps, 0 safe-zone violations, 0 labels behind
  the camera, min box gap 10.0 px, max slew 7.5 px.
- Preview gate: PASS on the first pass. The four fresh preview frames
  (0, 225, 539, 809) were read by eye: the Sun lit with the Sun panel
  in the first two, the black disc and photon ring with the black
  hole panel at 539, and the settled full-count panel at 809 with all
  eight planets labelled. No fault found, so no fix round was needed.
- Gate C (master verification): PASS. Master 8,754,289 bytes,
  SHA-256 91d5205ec88ff07399237a5c56450c6bb84dd75a5724df83302bb6399c2dc102.
  1080x1920, 30 fps, 30.000 s, loudness -16.0 LUFS, true peak
  -1.2 dBTP, 0 frozen pairs, 0 black frames. IG cut 4,724,969 bytes.
- Gate D (visual read): PASS WITH NOTES. Preview frames at 0, 7.5,
  18.0 and 27.0 seconds and the composited swap frame 450 (15.0 s,
  +4.0 YR) were read by eye: the swap lands on one frame, the Sun
  goes out, the black disc and its photon ring sit at the same
  centre, the panel header changes to A BLACK HOLE: ONE SOLAR MASS,
  and the planets run on dark. The settled panel reads Earth's year
  365.0 days on both sides, orbit size 0.9992 AU on both sides, and
  orbits changed 0 of 8.

## Truth results (from the bake, not the brief)

| Planet | Orbit size before (AU) | Orbit size after (AU) | Diff | Year before (days) | Year after (days) | Diff |
|---|---|---|---|---|---|---|
| Earth | 0.999195 | 0.999193 | 0.00012% | 364.815 | 364.815 | 0.00018% |
| Mars | 1.523676 | 1.523681 | 0.00033% | 686.969 | 686.973 | 0.0005% |
| Jupiter | 5.202893 | 5.203088 | 0.00374% | 4332.700 | 4332.943 | 0.0056% |

- Swap: day 1,461 of 2,923 daily samples, frame 450 at 15.0 s, the
  midpoint of the 8 year span from 1 January 2026 (JD 2461041.5).
- Central mass: 1.0 solar masses before and after. Schwarzschild
  radius computed from that mass: 2.9533 km (the brief's 2.95 km).
- Earth's year by the longitude sweep: 365.035 days before, 365.035
  days after. The panel shows this figure; the Kepler figure in the
  table reads the year off the orbit's size and is printed beside it
  in SCRIPT.md.
- Swap-jump test: 0 of 8 orbits changed. Every planet's step across
  the swap (90 day means either side) is smaller than the largest
  step it makes across any other 90 day boundary in the run. Earth:
  swap step 0.00144%, largest ordinary step 0.00288%.
- All eight year differences, half to half: Mercury 0.00011%, Venus
  0.00009%, Earth 0.00018%, Mars 0.0005%, Jupiter 0.0056%, Saturn
  0.124%, Uranus 0.445%, Neptune 0.482%.

## Notes

- The swap is a label and drawing change inside one unbroken
  integration, stated plainly in SCRIPT.md: the mass array, states
  and step schedule run straight through day 1,461. The film's proof
  is the measurement either side of that day, not a second run.
- The outer planets' larger half-to-half differences (Saturn, Uranus,
  Neptune) are slow drift from the planets pulling on each other. The
  drift runs at the same rate before and after the swap, and the jump
  test is what separates drift from a swap effect: no planet steps at
  the swap by more than it steps on its own elsewhere.
- Earth's two year measures differ because they measure different
  things: the sweep (365.035 days) counts Earth's trips around the
  centre of the moving system, and the Kepler figure (364.815 days)
  reads the year off the osculating orbit size, which sits a hair
  under 1 AU for the real perturbed Earth. Both are printed in
  SCRIPT.md; the panel and the settled count use the sweep figure.
- The sweep period is quoted only for Earth. Mars completes about
  two turns per half and Jupiter about a third of a turn, so a sweep
  rate over a part turn is not their year; their years come from the
  orbit size by Kepler's third law.
- A windowed mean-distance check was tried in prototyping and
  rejected: for eccentric orbits the mean distance over a window
  depends on which arc the window covers (Jupiter read 2.5% apart
  between halves on that measure alone), so the orbit size is
  measured by the osculating semi-major axis, which does not carry
  that bias.
- New code for this film: sim_core/black_hole_swap.py (bake and
  orbit statistics), blender_kit/templates/black_hole_swap.py, the
  bh_swap panel pass in hud_overlay/composite.py, the optional
  subjects.bh_swap block in sim_core/spec_schema.py, and a dispatch
  line in sim_core/bake.py. The generic planets path in bake.py also
  runs for this template; the film bake overwrites its frame arrays
  with samples from the daily integration, as nearest_neighbor does.
