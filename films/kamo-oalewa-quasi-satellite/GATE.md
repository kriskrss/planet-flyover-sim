# GATE: The Asteroid That Circles Earth Without Being Caught

Build date: Dec 7, 2026. Mode: silent_sim. Template: kamo_oalewa (new
template family built for this film: sim_core/kamo_oalewa.py,
sim_core/spec_schema.py KamoOalewaSpec, a kamo_oalewa dispatch in
sim_core/bake.py, a kamo_oalewa branch in hud_overlay/cards.py, and
blender_kit/templates/kamo_oalewa.py). Duration 30.0 s, 1080x1920,
30 fps, 900 frames. Not posted. Not narrated: narration comes only
after approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors, twice (once after the
SCRIPT.md and spec header were reconciled to the bake's measured
numbers). Hook, safe zones, tabular digits and the wording lint all
pass on spec.yaml and SCRIPT.md. Data sources are stated in SCRIPT.md:
the JPL DE421 planetary ephemeris (via the repo's JPLEphemeris kernel
reader) for Earth's position and velocity at the epoch, the JPL
Small-Body Database orbit solution for 469219 Kamo'oalewa (orbit_id
37, solution date 2026-09-03; epoch JD 2460400.5 = 2024-03-31, a
1.00094 AU, e 0.10269, i 7.79605 deg, node 65.7907 deg, perihelion
argument 305.0478 deg, mean anomaly 175.153 deg, sidereal period
365.77 d, aphelion 1.10373 AU, perihelion 0.89816 AU, Earth MOID
0.0311 AU), de la Fuente Marcos and de la Fuente Marcos (MNRAS 462,
3441-3456, 2016) and Sharkey et al. (Communications Earth and
Environment 2, 231, 2021) for the quasi-satellite reading, and the HYG
star data under CC BY-SA 4.0 (900 background stars in the bake). The
scale disclosure is in SCRIPT.md: one linear factor, 20.0 scene units
per AU; the drawn radius follows an ellipse with the measured
semi-major axis and the measured eccentricity multiplied by 1.0 (the
house factor of 5 is NOT used here, because 5x would stretch
Kamo'oalewa's drawn orbit to 0.49-1.51 AU and hide the near-overlap
that is the film's fact); the Sun disc, Earth globe and asteroid rock
are enlarged so they stay readable; the gold Hill ring is drawn at
five times the true Hill radius (declared in SCRIPT.md); all printed
distances, speeds, dates, periods and clearances are true values from
the bake.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake integrates the Sun,
Earth and Kamo'oalewa as a three-body system with the Phase 3 A2
ias15 integrator (rtol 1e-12), starting from the SBDB epoch
JD 2460400.5 (31 MAR 2024), over the union of the 900 frame times and
a 0.25-day dense grid (4,384 dense samples), 5,282 integrator steps.

- Earth osculating at the epoch: a 0.999666 AU, e 0.017016, period
  365.0741 d.
- Kamo'oalewa osculating at the epoch: a 1.00094 AU, e 0.10269,
  period 365.772 d.
- Perihelion passages (parabolic refinement on the integrated
  trajectory): 04 OCT 2024, 05 OCT 2025, 05 OCT 2026; intervals
  365.388 d and 365.300 d, spread 0.0874 d.
- Measured orbital period 365.344 d, against the published
  osculating period 365.772 d: agreement 0.117%, inside the bake's
  0.2% hard check. The difference is the physics, not an error:
  Earth's pull shifts each perihelion passage in the real three-body
  system, so the measured period is the period of the integrated
  trajectory and the published value is the osculating two-body
  period at the epoch. The film prints the measured period and states
  the published osculating value beside it.
- Perihelion 0.898469 AU (04 OCT 2024); aphelion 1.103726 AU
  (04 APR 2024). Semi-major axis 1.001098 AU; eccentricity measured
  0.102516 (published 0.10269). Earth semi-major axis 0.999663 AU,
  Earth eccentricity 0.017016.
- Earth-relative distance 16.476-42.496 million km. Hill clearance
  10.984x-28.331x. Hill radius 1.50 million km, drawn at 5x
  exaggeration as a 1.0027-unit ring.
- Loop closure: 0.010075 AU = 1.507 million km (limit 0.05 AU);
  loop size 0.28407 AU; the loop closes at t = 24.0 s exactly.
- Clock: 3.00 years in 30 seconds, 36.525 days per second, rate
  label "1 SEC = 36.5 DAYS". Blend window 11-14 s (Sun-centred to
  Earth co-rotating).
- Conservation: energy drift 1.6910935702317382e-14, angular momentum
  drift 8.441034710423173e-15, both far under the 1e-4 gate. The
  integrator step record shows a minimum step of 0.0 yr; that is an
  artifact of the step record (a step recorded at a dense-sample
  boundary), not a failed step: the drift is what the gate checks and
  it is 1.7e-14.
- truth_frames.npz sha256
  661046321b092c6b8b5c675334fe2f4d708db765c1d039b829367909d365af2c,
  358,568 bytes.

## Gate B0: visibility

PASS. 811 frames checked (89 skipped as target-transition frames
while the camera re-targets from the Sun to Earth), minimum hero
diameter 33.2 px, 0 clipped, 0 occluded, fov_x 37.3 deg. The hero is
Earth in the first half and Kamo'oalewa in the second half; both stay
in frame and above the 6 px floor.

## Gate B2: HUD bounds

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations,
0 behind-camera labels, minimum box gap 33.0 px, maximum slew
10.0 px. The gate took three rounds to pass honestly: the docked
label column first stacked Earth and Kamo'oalewa on top of each other
for the whole wide first half (615 overlaps), then the solver's disc
repulsion pushed both labels below Earth's globe in the co-rotating
half (71 overlaps). The fix is in the template, not the shared
solver: Kamo'oalewa's label is shown only when its screen height
clears Earth's by 60 px in the Sun-centred half, and by 170 px (the
visible globe radius plus label half-height plus margin) in the
co-rotating half, where Earth's label is dropped and the badge names
the frame instead. The first preview caught one more defect the gate
cannot see: Kamo'oalewa's label crossing Earth's globe at the last
frame; the 170 px rule was added for that, and the re-preview shows
the label clear of the globe.

## Gates C/D: film

PASS. verify_film passed with 0 errors and 0 warnings on
out/master.mp4: 1080x1920, h264 High, yuv420p, 30.0 fps, 900 frames,
30.0 s video, AAC audio 30.0 s, duration delta 0.0 s, moov before
mdat. Audio loudness -16.0 LUFS integrated, LRA 1.6 LU, true peak
-1.3 dBTP. Motion scan over 900 frames: 0 frozen pairs, 0 black
frames, minimum frame difference 0.05821, minimum mean luma 5.661.

## Preview (by eye, five frames)

PASS. Frame 0: hook, counter panel, Sun and Earth labelled, the two
near-overlapping ellipses and the gold Hill ring read. Frame 330:
the blend is starting, both trails are drawing, the panel reads
CHANGING FRAMES. Frame 420: Earth is the big centred globe with the
Hill ring, the FRAME: EARTH CO-ROTATING badge is up, Kamo'oalewa is
labelled with its coral trail winding away. Frame 720: the
kidney-bean loop is clearly drawn around Earth, the loop closing at
t = 24 s. Frame 899: the closing card lists the full count and the
loop is complete.

## Honest defects

- At t = 0 Earth and Kamo'oalewa are 25.7 million km apart and their
  dots sit side by side on the left; Kamo'oalewa is not labelled
  there (its screen height is inside Earth's label height), by the
  gating rule above. The counter panel names the colour key instead.
- Earth's label fades out over the last ~0.3 s of the first half:
  the solver fades a label over 10 frames before its anchor drops at
  the blend start. It reads as a smooth handoff to the centred globe.
- On the last frame the FRAME: EARTH CO-ROTATING badge sits at
  mid-left, pushed down by the closing card; it is readable.
- On the last frame Kamo'oalewa's label sits close to the right frame
  edge; the text is complete and readable.
- At t = 24 s the clock overlaps the coral trail slightly (the trail
  passes behind the semi-transparent clock box); the date stays
  readable.
- The loop's self-crossing near the bottom is the real synodic shape,
  not a rendering error: the kidney-bean loop crosses itself where the
  asteroid passes inside Earth's orbit.
- The Uranus disc shows no visible day/night terminator in sim 13;
  that is a sim 13 defect, not this film's. In this film the Sun is a
  featureless gold disc by design (schematic), and the directional
  lamp gives Earth and the asteroid a lit side.

## Tests

Full suite: 267 passed, 0 failed (254 before this film + 13 new
tests in tests/test_kamo_oalewa.py: SBDB elements reproduce the
published orbit, anomaly roundtrip, display radius matches the
published apsides 0.89816/1.10373 AU, integrated period,
eccentricity, distance range, Hill clearance, loop closure and energy
conservation from a module-scoped 3-body daily-grid fixture, blend
reaches the co-rotating frame, the synodic helper matches the blend
helper, stamp times, and the spec validates via load_spec).

## Files

- Master: films/kamo-oalewa-quasi-satellite/out/master.mp4,
  3,959,924 bytes, 30.000 s, 1080x1920, 30 fps, sha256
  e70c332045ae06ccac670242935d51b5dbfeef63e8a14acad26370a0a5950634.
- IG cut: films/kamo-oalewa-quasi-satellite/out/ig.mp4, 2,745,240
  bytes, 30.000 s, sha256
  c34a8d490393dba68ad91e1a171f4031b2da54198ccd38157a2b601e551efbe6.
- Truth: films/kamo-oalewa-quasi-satellite/out/truth_frames.npz
  (sha256 above), truth_summary.json, frame_manifest.json,
  screen_anchors.json, score.wav (-16.0 LUFS).
