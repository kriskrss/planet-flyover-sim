# GATE: Jupiter's Two-Way Moon Cloud

Build date: Dec 9, 2026. Mode: silent_sim. Template: jupiter_moon_cloud (new
template family built for this film: sim_core/jupiter_moon_cloud.py,
sim_core/spec_schema.py JupiterMoonsSpec, a jupiter_moon_cloud
dispatch in sim_core/bake.py, a jupiter_moon_cloud branch in
hud_overlay/cards.py, a jupiter_moon_cloud branch in
verify/verify_visibility.py, and blender_kit/templates/jupiter_moon_cloud.py).
Duration 30.0 s, 1080x1920, 30 fps, 900 frames. Not posted. Not
narrated: narration comes only after approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors, twice (once after SCRIPT.md
was reconciled to the bake's measured numbers, and once after the
scale disclosure was reworded to the lint's plain-language phrase).
Hook, safe zones, tabular digits and the wording lint all pass on
spec.yaml and SCRIPT.md. Data sources are stated in SCRIPT.md:
NASA/JPL Solar System Dynamics Planetary Satellite Mean Elements
(pinned catalogue data/jpl_satellites_v1.npz), Sheppard and Jewitt
(Nature 423, 261-265, 2003), and the HYG star data under CC BY-SA
4.0 (900 background stars in the bake). The scale disclosure is in
SCRIPT.md: one linear factor, 1 scene unit per 1,000,000 km,
Jupiter at the origin; the drawn ellipses are the true catalogue
orbits (eccentricity exaggeration 1.0); Jupiter's disc and the moon
markers are scaled for visibility; every printed number is a true
value from the bake.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake propagates all
115 moons of Jupiter on their own Kepler orbits from the pinned
JPL catalogue mean elements, over the 900 frame times and a
200-point mean-anomaly grid per moon for the conservation checks.
Jupiter's gravitational parameter is not taken from a table: it is
the median of n squared a cubed over the 115 moons,
126,656,941 km3/s2, within 0.02 percent of the JPL value
126,686,534 km3/s2, so every propagated state belongs to one
consistent catalogue.

- Catalogue counts, measured by the bake: 8 inner regular moons
  (Metis, Adrastea, Amalthea, Thebe, Io, Europa, Ganymede,
  Callisto), 15 irregular prograde moons, 92 irregular retrograde
  moons, 115 in total. Prograde 23, retrograde 92, outer
  irregular 107.
- Every moon's angular-momentum sign matches its catalogue
  retrograde flag, all 115 moons (hard check in the bake).
- The regular moons stay flat: their largest distance out of the
  shared plane over the whole film is 1.93 percent of their orbit
  radius (Thebe, inclination 1.10 degrees), inside the bake's
  2 percent hard check.
- Farthest moon Kore at 24.20 million km. Widest orbit reaches
  34.16 million km at apocenter (Aoede).
- Callisto starts at 73.32 degrees from the +x axis, 16.68
  degrees from screen-top, inside the bake's 25-degree framing
  guard, so its disc never clips the frame edge in the opening.
- Field radius 1.87 million km opening, 27.96 million km closing;
  pull-back ratio 14.955, inside the bake's 0.1 tolerance of 15.0.
- Clock: 7.5 days in 30 seconds at one constant rate, 0.25 days
  per second, rate label "1 SEC = 6 HOURS". The direction contrast
  reads from the motion and the counters, not from a variable
  clock. In the 7.5 days Io circles about 4.2 times, Europa about
  2.1, Ganymede about 1.05, Callisto about 0.45; the outer moons
  drift about 3.9 degrees.
- Conservation: energy drift 3.67e-15, angular momentum drift
  1.28e-15, both far under the 1e-6 bake check and the 1e-4 gate
  (the propagated states are analytic Kepler states, so the drift
  is solver round-off).
- truth_frames.npz sha256
  e78d0b7626f5718a03ee71f0c28de992476dec0075854afb1cb89f5a4b8fd6cb,
  1,620,733 bytes.

## Gate B0: visibility

PASS. 4,484 featured (frame, hero) checks, minimum hero diameter
6.32 px, 0 clipped, 0 occluded, fov_x 37.3 deg. The heroes are
Jupiter plus the eight regular moons, each featured only while the
camera is close enough to read its disc (presence masks from the
bake: Jupiter while camera distance is under 53.3 units, the
Galileans under 42.7, the moonlets under 13.3). The camera distance
stays 5.54-82.85, under the 100-unit wide-shot exemption line, so
every frame is checked.

## Gate B2: HUD bounds

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations,
0 behind-camera labels, minimum box gap 10.0 px, maximum slew
7.5 px. The gate took three rounds to pass honestly, all fixes in
this film's own template, not the shared solver. First run: 223
overlaps in four pairs (Metis vs Thebe 120 frames, Ganymede vs
Jupiter 63, Callisto vs Adrastea 36, Ananke vs Pasiphae 4). The
docked column keeps its label order from the frame each label
first appears, while the moons' anchor heights cross each other
constantly as they orbit; when the frozen order and the anchor
order disagree, the spacing solve pools the run and the slew clamp
squeezes the boxes together. Second run (Jupiter and the moonlets
unlabeled): 118 overlaps, now Galilean against Galilean (Ganymede
vs Io 93 frames, Europa vs Io 21) plus Ananke vs Pasiphae 4. A
radial-callout trial fixed the label collisions but pinned the
labels onto the HUD card's top-right corner for most of the film
(Callisto vs card 662 frames), so the mode was reverted. Final
fix: only Callisto carries a Galilean label (the slowest,
outermost Galilean, whose label never shares the column with
another Galilean); the family heads are labelled only while the
camera is past 25 units and before the end card comes up at 25 s,
and a head is pruned on any frame where its anchor height sits
within 60 px of another shown label.

## Gates C/D: film

PASS. verify_film passed with 0 errors and 0 warnings on
out/master.mp4: 1080x1920, h264 High, yuv420p, 30.0 fps, 900
frames, 30.0 s video, AAC audio 30.0 s, duration delta 0.0 s, moov
before mdat. Audio loudness -16.0 LUFS integrated, LRA 1.6 LU,
true peak -1.3 dBTP. Motion scan over 900 frames: 0 frozen pairs,
0 black frames, minimum frame difference 0.36457, minimum mean
luma 5.244.

## Preview (by eye, four frames)

PASS. Frame 0: hook, card reading EIGHT MOONS, ONE FLAT DISC,
field radius 1.9 million km, Jupiter's tan disc at centre with the
cyan orbit rings and the four Galilean markers bright, Callisto
labelled 1.9 M KM at the top of its ring. Frame 225 (day 1.9):
disc smaller, field radius 3.7 million km, the first coral trails
fading in at the frame edges. Frame 539 (day 4.5): card reading
THE CLOUD APPEARS (107 outer, 92 retrograde), the coral swarm
open around the small inner disc, Himalia labelled 11.4 M KM.
Frame 809 (day 6.7): the closing card lists the full count (8
inner, 107 outer, 23 prograde, 92 retrograde, Kore 24.2 million
km) and the swarm fills the frame around the tiny disc.

## Honest defects

- Only Callisto carries a Galilean label on screen. Io, Europa
  and Ganymede are visible as markers but unlabelled: their four
  labels collide in the docked column (see Gate B2), so the film
  labels one Galilean and the card counts all eight regular moons.
  The narration names Io, Europa and Ganymede. The four inner
  moonlets are unlabelled for the same reason.
- At full pull-back the 107 outer trails merge into a dense coral
  web; individual orbits are unreadable and the
  clockwise/counterclockwise contrast reads from the motion and
  the HUD counters, not from any single still.
- Mid-film the dense coral swarm passes behind the coral hook
  text at the top of the frame and lowers its contrast (frames
  roughly 500-800); the text stays readable but the red lines
  show through behind it.
- The widest orbit apocenters (Aoede 34.16 million km) reach past
  the closing field radius (27.96 million km), so the widest
  trails run out of frame late in the film. The farthest moon,
  Kore at 24.20 million km, stays inside the frame, and the HUD
  gives both numbers.
- Jupiter's disc is a plain tan emissive disc with no bands or
  surface detail, and the moon markers are points with no surface:
  the film is a schematic sim by design.
- The family-head labels appear only from 16.7 s to 25 s, and a
  head is unlabelled on frames where its anchor height sits within
  60 px of another shown label, so a family name can be absent
  for a stretch while its trail is visible.
- Callisto's label leader line runs from the docked label column
  to the moon; that is the house layout for docked labels, and
  the line crosses the swarm on its way.

## Tests

Full suite: 283 passed, 0 failed (275 before this film + 8 new
tests in tests/test_jupiter_moon_cloud.py: the catalogue counts
and regular-moon names, the gravitational parameter the catalogue
itself gives, propagated positions against
SatelliteCatalogue.propagate_orbit_km for all 115 moons,
angular-momentum signs against the catalogue retrograde flags,
regular-moon flatness over the film span, Callisto's start angle
against the framing guard, the clock span and Io's lap count, and
a bake smoke test through bake_film with the counts, the
pull-back, the field radii, the drift limits and the presence
masks).

## Files

- Master: films/jupiters-two-way-moon-cloud/out/master.mp4,
  40,182,016 bytes, 30.000 s, 1080x1920, 30 fps, sha256
  37d01bd8bc97d70b91a4bd0ce3009e809d050fd0bd14bc7a153bbce2d9997e07.
- IG cut: films/jupiters-two-way-moon-cloud/out/ig.mp4, 21,305,051
  bytes, 30.000 s, sha256
  e88397fe3d919bc7923ea5512201a648f413a19a1925f99f57c07f9df13cc44a.
- Truth: films/jupiters-two-way-moon-cloud/out/truth_frames.npz
  (sha256 above), truth_summary.json, frame_manifest.json,
  screen_anchors.json, score.wav (-16.0 LUFS).
