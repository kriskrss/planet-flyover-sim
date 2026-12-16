# GATE: The Planet That Dives Like a Comet

Build date: Dec 9, 2026. Mode: silent_sim. Template: hd20782b (new
template family built for this film: sim_core/hd20782b.py,
sim_core/spec_schema.py Hd20782bSpec and RefCircleSpec, an hd20782b
dispatch in sim_core/bake.py, an hd20782b branch in
hud_overlay/cards.py, and blender_kit/templates/hd20782b.py).
Duration 30.0 s, 1080x1920, 30 fps, 900 frames. Not posted. Not
narrated: narration comes only after approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors, twice (once after SCRIPT.md
was reconciled to the bake's measured numbers). Hook, safe zones,
tabular digits and the wording lint all pass on spec.yaml and
SCRIPT.md. Data sources are stated in SCRIPT.md: Kane et al. (ApJ
821, 65, 2016) for the orbit elements (semi-major axis 1.3804 AU,
eccentricity 0.956, the same elements the Phase 3 A2 integrator
acceptance case integrates for this orbit), the NASA Exoplanet
Archive composite for the period (597.0643 days), and the HYG star
data under CC BY-SA 4.0 (900 background stars in the bake). The
scale disclosure is in SCRIPT.md: one linear factor, 20.0 scene
units per AU; the drawn ellipse is the true orbit (eccentricity
0.956, exaggeration 1.0, because the stretch is the film's fact);
three dashed cyan circles centred on the star mark the orbit
distances of Mercury (0.39 AU), Earth (1.00 AU) and Mars (1.52 AU);
the star disc and the planet disc are enlarged so they stay
readable; every printed number is a true value from the bake.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake propagates the
planet exactly on its published Kepler orbit with the repo Kepler
solver, opening at apocenter, over the 900 frame times and a
0.25-day dense grid (4,778 dense samples). The host mass is not
taken from a table: it is the mass Kepler's third law requires for
the published semi-major axis and period to describe one orbit,
0.984358 solar masses, so every propagated state belongs to one
consistent orbit.

- Measured period 597.0641 days, from two successive pericenter
  passages of the propagation, against the published 597.0643 days:
  agreement 0.0002 days, far inside the bake's 1.0-day hard check.
- Pericenter 0.060777 AU (analytic a(1-e) = 0.060738 AU; the small
  excess is the 0.25-day sampling grid reading the minimum).
  Apocenter 2.700062 AU. Eccentricity read back from the apsides
  0.955972, against the published 0.956.
- Speed at pericenter 167.642 km/s; speed at apocenter 3.772 km/s;
  speed ratio 44.44 (analytic apsidal ratio (1+e)/(1-e) = 44.45).
- Starlight at pericenter 270.72 times Earth's; at apocenter
  0.1372 times; flux ratio 1,973.67 (analytic inverse-square ratio
  1,976.2; the small difference is the same grid-read pericenter).
- Pericenter passages fall at film t = 7.5 s and t = 22.5 s,
  exactly where two 597-day orbits in 30 s put them.
- The planet spends 0.544 percent of each orbit inside twice its
  pericenter distance: the dive is brief, the coast is long.
- Clock: two full orbits in 30 seconds at one constant rate,
  39.8043 days per second, rate label "1 SEC = 39.8 DAYS". The
  speed contrast reads from the trace and the counters, not from
  a variable clock.
- Conservation: energy drift 6.92e-14, angular momentum drift
  4.75e-15, both far under the 1e-4 gate (the propagated states are
  analytic Kepler states, so the drift is solver round-off).
- truth_frames.npz sha256
  9ea860a973d029cc2f8753ff449326cca8818cdfe2094281761178692f6c9bd3,
  173,597 bytes.

## Gate B0: visibility

PASS. The first bake run passed under the house wide-shot exemption
with 0 frames checked (camera distance 128-136 is past the 100-unit
exemption line). Re-run with the exemption lifted: 900 frames
checked, minimum hero diameter 8.18 px, 0 clipped, 0 occluded,
fov_x 37.3 deg. The hero is the planet; it stays in frame and above
the 6 px floor for both orbits, including at apocenter, where it is
smallest on screen.

## Gate B2: HUD bounds

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations,
0 behind-camera labels, minimum box gap 10.0 px, maximum slew
2.855 px. The gate took two framing rounds to pass honestly. The
first framing (camera on the ellipse centre, distance 128-136)
projected the star to u = 870, inside the docked label column, and
the solver's disc repulsion pushed the star label and the Mercury
ring label into each other on all 900 frames; it also cut the
right-hand arcs of the Earth and Mars reference circles out of the
frame. Two fixes, both in this film's own files, not the shared
solver: the reference-ring anchors carry no disc radius (they are
marks on a dashed ring, not bodies), and the camera now targets
the star at the focus (distance 168-176), which puts the star at
screen centre, clears the label column, and keeps all three
reference circles fully in frame.

## Gates C/D: film

PASS. verify_film passed with 0 errors and 0 warnings on
out/master.mp4: 1080x1920, h264 High, yuv420p, 30.0 fps, 900
frames, 30.0 s video, AAC audio 30.0 s, duration delta 0.0 s, moov
before mdat. Audio loudness -16.0 LUFS integrated, LRA 1.6 LU,
true peak -1.3 dBTP. Motion scan over 900 frames: 0 frozen pairs,
0 black frames, minimum frame difference 0.01679, minimum mean
luma 4.754.

## Preview (by eye, four frames plus two gate frames)

PASS. Frame 0: hook, counter panel reading BEYOND MARS'S ORBIT,
planet at the far tip labelled 2.70 AU, all three dashed rings
complete. Frame 225 (first pericenter): panel reading INSIDE
MERCURY'S ORBIT, 0.06 AU, 167.7 km/s on the live counter, starlight
271 x Earth's, the coral trail whipping around the star. Frame 539:
planet outbound at 2.42 AU with the first orbit's trail complete.
Frame 809 and the final gate frame: the closing card lists the
full count (597.06 days, 0.06 AU, 2.70 AU, 167.6 km/s, 3.8 km/s,
44.4 times, 1,974 times) and the planet sits back at apocenter.

## Honest defects

- The drawn orbit is a thin sliver: at eccentricity 0.956 the
  ellipse is 2.76 AU long and 0.81 AU wide, so it reads as a narrow
  lens. That is the true shape of this orbit, drawn at exaggeration
  1.0 on purpose.
- The planet's disc is small (8.2 px at its smallest, at apocenter)
  because the whole orbit has to fit the frame; it reads as a
  bright point with a label, not a disc with surface.
- At closest approach the planet's centre passes 1.21 scene units
  from the star's centre, just outside the drawn star disc (radii
  0.45 and 0.70 units); for a few frames around each pericenter the
  two discs nearly touch and read as one bright knot before the
  planet pulls away.
- On the final frames the top anchor dot of the Mars reference ring
  sits at the lower edge of the closing card and is partly covered
  by it; the ring itself and its label stay fully visible.
- When the planet is at the far end of the orbit, its label leader
  line runs the full width of the frame to the docked label column;
  that is the house layout for docked labels, and the line crosses
  the dashed rings on its way.
- The film carries no day/night terminator or surface detail: the
  star and planet are emissive discs by design (schematic sim).

## Tests

Full suite: 275 passed, 0 failed (267 before this film + 8 new
tests in tests/test_hd20782b.py: the third-law host mass and its
round trip, published-orbit reproduction from the propagation,
apsidal speed and flux ratios, flux endpoints, Kepler solver
residual at e = 0.956 near pericenter, energy and angular momentum
conservation, the spec validating via load_spec with a constant
two-orbit clock, and a bake smoke test through bake_film).

## Files

- Master: films/hd-20782b-dives-like-a-comet/out/master.mp4,
  3,555,736 bytes, 30.000 s, 1080x1920, 30 fps, sha256
  c4c47370fd90ed658a1e3255c141095eccd88699475a278925efbaba13dab21e.
- IG cut: films/hd-20782b-dives-like-a-comet/out/ig.mp4, 2,619,810
  bytes, 30.000 s, sha256
  06a68ab509a0729590d9094ab901b070fd21aaf0056bb6e759cf1df8f8c4fde5.
- Truth: films/hd-20782b-dives-like-a-comet/out/truth_frames.npz
  (sha256 above), truth_summary.json, frame_manifest.json,
  screen_anchors.json, score.wav (-16.0 LUFS).
