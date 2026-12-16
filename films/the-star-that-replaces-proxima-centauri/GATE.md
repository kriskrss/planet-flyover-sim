# GATE: The Star That Replaces Proxima Centauri

Build date: Dec 9, 2026. Mode: silent_sim. Template: stellar_kinematics (new
template family built for this film: sim_core/stellar_kinematics.py,
sim_core/spec_schema.py StellarKinematicsSpec, a stellar_kinematics
dispatch in sim_core/bake.py, a stellar_kinematics branch in
hud_overlay/cards.py, a stellar_kinematics branch in
verify/verify_visibility.py, and
blender_kit/templates/stellar_kinematics.py). Two shared-code fixes
landed with this film and are covered by the full suite: the generic
white_dwarf_transit/venus_days branch in verify_visibility.py now
skips per-star radius arrays (it treated star_radius_units as a
scalar and crashed on this film's five-element array), and the docked
label solver in hud_overlay/layout_solver.py gained Fix 11, a
neighbour fit on avoidance moves (see Gate B2).
Duration 30.0 s, 1080x1920, 30 fps, 900 frames. Not posted. Not
narrated: narration comes only after approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, safe zones, tabular
digits and the wording lint all pass on spec.yaml and SCRIPT.md.
Data sources are stated in SCRIPT.md: star positions and 3D space
velocities from the HYG Database v4.4 (Astronexus), CC BY-SA 4.0,
Gaia DR3 rows (Gaia Collaboration, 2023); encounter values checked
against Bailer-Jones et al., Astronomy and Astrophysics 616, A37
(2018), and Matthews, Quarterly Journal of the Royal Astronomical
Society 35, 1-9 (1994); background stars HYG Database, CC BY-SA 4.0
(900 background stars in the bake). The scale disclosure is in
SCRIPT.md: one linear factor, 1 scene unit per 1 light-year, the Sun
at the origin; the five stars travel on straight lines from their
present positions at their measured space velocities; star marker
sizes are scaled for visibility (Sun 0.40, Alpha Centauri AB 0.28,
the other three 0.24 scene units); the Alpha Centauri pair is drawn
as one marker at the HYG Rigil Kentaurus position and velocity; the
trails are the paths the stars travel in the film; every printed
number is a true value from the bake.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake advances all five
stars on straight lines from their present HYG positions at their
measured space velocities, over a 60,000-year span at one constant
clock rate of 2,000 years per second, with a dense 1-year grid
(60,001 points) for the encounter measurements and parabolic
refinement of each closest approach. There is no integrator, so
there is no energy or angular-momentum drift to measure: the bake
records both drifts as 0.0 (analytic straight-line states) and
enforces hard checks on the quantities the film actually prints,
the closest-approach distances, the overtake years and the
distances today, following the sim 13 precedent. The straight-line
model is the declared approximation, stated in SCRIPT.md: over
60,000 years the pull of the Galaxy and Proxima's slow orbit around
Alpha Centauri bend the true paths a little, and the film does not
model that bend.

- Distances today, measured by the bake: Proxima Centauri 4.23 ly,
  Alpha Centauri AB 4.32 ly, Barnard's Star 5.95 ly, Ross 248
  10.33 ly, Gliese 445 17.45 ly. All inside the bake's hard-check
  windows.
- Closest approaches, measured by the bake: Proxima Centauri
  3.50 ly in +24,838 years; Alpha Centauri AB 2.87 ly in +27,611
  years; Barnard's Star 3.66 ly in +9,975 years; Ross 248 3.07 ly
  in +36,353 years; Gliese 445 3.42 ly in +44,842 years. All inside
  the bake's hard-check windows. SCRIPT.md was reconciled to these
  exact values after the bake (Gliese 3.43 became 3.42; Alpha
  +27,610 became +27,611; Barnard +9,976 became +9,975; Ross
  +36,352 became +36,353).
- First-nearest years, measured by the bake: Proxima Centauri at
  +0 years; Alpha Centauri AB at +2,766 years; Ross 248 at +37,087
  years (at 3.08 ly); Gliese 445 at +43,880 years (at 3.44 ly);
  Barnard's Star never takes the lead. All inside the bake's
  hard-check windows.
- Lead changes hands five times, in this order: Proxima Centauri
  (start), Alpha Centauri AB (+2,766 yr), Ross 248 (+37,087 yr),
  Alpha Centauri AB (+39,605 yr), Gliese 445 (+43,880 yr), Alpha
  Centauri AB (+49,377 yr). The sequence reads from the motion, the
  snapping distance line and the HUD counters, not from a variable
  clock.
- Speeds, measured by the bake: Proxima Centauri 28.57 km/s, Alpha
  Centauri AB 35.06 km/s, Barnard's Star 140.87 km/s, Ross 248
  81.38 km/s, Gliese 445 114.42 km/s.
- Distances at the end (+60,000 yr): Proxima Centauri 4.84 ly,
  Alpha Centauri AB 4.75 ly, Barnard's Star 23.76 ly, Ross 248
  7.10 ly, Gliese 445 6.70 ly. Barnard's Star is the farthest star
  at the end, which is what sets the camera distance.
- Camera: one wide shot, distance 75.0 units, elevation 35 degrees,
  azimuth drifting -90 to -58 degrees over the film. The distance
  was raised from the drafted 58.0 because the bake's field-radius
  guard failed at 58: Barnard's Star reaches 23.76 ly by the end of
  the film, and the closing field radius at 58 units is only 19.57
  ly. At 75 units the field radius is 25.31 ly, clearing 1.02x the
  farthest star (24.24 ly). Marker radii were raised with the camera
  (Sun 0.40, Alpha 0.28, others 0.24) so the smallest hero stays
  readable.
- Clock: 60,000 years in 30 seconds at one constant rate, 2,000
  years per second, rate label "1 SEC = 2,000 YEARS".
- Conservation: energy drift 0.0, angular momentum drift 0.0
  (analytic straight-line states).
- truth_frames.npz sha256
  f8fb8ad4b779d0c25c2c343dc109db6b34a390e5d6e6362dac716cfdc9968173,
  125,129 bytes.

## Gate B0: visibility

PASS. 900 frames checked, minimum hero diameter 17.07 px,
0 clipped, 0 occluded, fov_x 37.3 deg. The heroes are the Sun plus
the five stars, each featured on every frame (presence masks from
the bake are all True; the camera holds the whole neighbourhood in
one wide shot).

## Gate B2: HUD bounds

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations,
0 behind-camera labels, minimum box gap 10.0 px, maximum slew
10.0 px. This gate failed on the first preview run (852 of 900
frames with label overlaps, worst -20.0 px) and the fix is a
shared-code change, recorded here because it affects the whole
rig: in docked mode the hero-disc repulsion (Fix 10) pushed labels
into their neighbours, and the slew clamp then froze the overlap
in place for the rest of the film. Proxima and Alpha Centauri sit
about 0.2 light-years apart, so their projected anchors are about
1.5 px apart and their docked labels share one slot region; the
repulsion pushed Proxima's label down 30 px into Alpha's, and
Barnard's disc pushed it the same way for 590 frames. Fix 11 in
hud_overlay/layout_solver.py: an avoidance move (card vertical
fallback or disc repulsion) must fit between the previous placed
label and the next slot's spaced box; if neither side fits, the
label keeps its spaced position and covers the obstacle instead of
overlapping a neighbour. The radial_callout mode was tried first
and was worse (906 overlaps, max slew 74.9 px), so the film stays
in right_column_docked mode. Full test suite after the fix: 286
passed / 0 failed (283 baseline + 3 new sim 17 tests), including
the 18-star HUD stress test and the card-aware solver tests.

## Gate C: render

PASS. 900 frames rendered in Blender 5.3.0 (EEVEE), 1080x1920,
30 fps. Preview frames were viewed by eye (all six preview
composites: frames 0, 225, 415, 555, 660, 809) and the full
render was checked on gate frames 00, 07 and 14. The hook, the
phase cards and the end card all carry the bake's numbers; the
nearest-neighbour line snaps to the new leader at each of the five
lead changes; the trails grow behind each star in its own colour.

## Gate D: audio and master

PASS. verify_film passed with 0 errors and 0 warnings. Master
5,723,072 bytes, sha256
464179c567b22bcdc5cd613cee8b95c7d37ac793647234860aa5949abed12eea,
1080x1920, 30 fps, 900 frames, 30.000 s, H.264 High, yuv420p,
AAC audio 30.000 s, moov before mdat. Loudness -16.0 LUFS, LRA
1.6 LU, true peak -1.3 dBTP. Motion scan over all 900 frames:
0 frozen pairs, 0 black frames, minimum frame difference 0.147,
minimum mean luma 4.782. IG cut out/ig.mp4: 3,684,904 bytes,
sha256
5e4081869c0ecf773a58dd0ff8111e7a05dc92c1192367326901c43a42c3db41,
1080x1920, 30 fps, 900 frames, 30.000 s. Score: original
composition, minimalist piano and organ, D minor, 72 bpm,
generated for this film; -16.0 LUFS, true peak -1.3 dBTP. No
narration (silent_sim; narration comes only after approval).

## Honest defects

- The star cluster is small in the frame: the wide shot that keeps
  Barnard's Star in frame at 23.76 light-years leaves the five
  stars occupying about the middle third of the picture, so the
  markers and trails are small and the viewer reads the story
  mostly from the labels, the cards and the snapping line. That is
  the price of the one-wide-shot design; a closer camera would cut
  Barnard out of the frame at the end.
- The leader lines tangle where the cluster is tightest: around the
  lead changes, several thin leader lines cross near the Sun and
  the Proxima/Alpha pair, and a label sometimes sits on top of a
  star's own small disc (the Fix 11 trade: the label keeps its
  slot instead of covering a neighbour). No label ever overlaps
  another label, and every label stays legible.
- The trails are thin (0.05 units) and, in the first seconds, very
  short; the trail story only becomes visible once the stars have
  travelled a few light-years.
- The Sun's label reads "0.00 LY" for the whole film. It is true
  and it anchors the distance column, but it carries no
  information.
- Barnard's Star races away from the Sun for the whole film and
  ends 23.76 light-years out; its long trail crosses the frame
  diagonally and passes behind the label column late in the film.
- The end card's footnote rounds the first-nearest years to
  "about 37,100" and "about 43,900" while the bake measures
  +37,087 and +43,880; the rounding is stated as "about" and the
  exact years are in the bake table in SCRIPT.md.

## Files

- Master: films/the-star-that-replaces-proxima-centauri/out/master.mp4
  (5,723,072 bytes, sha256
  464179c567b22bcdc5cd613cee8b95c7d37ac793647234860aa5949abed12eea)
- IG cut: films/the-star-that-replaces-proxima-centauri/out/ig.mp4
  (3,684,904 bytes, sha256
  5e4081869c0ecf773a58dd0ff8111e7a05dc92c1192367326901c43a42c3db41)
- Truth: films/the-star-that-replaces-proxima-centauri/out/truth_frames.npz
  (125,129 bytes, sha256
  f8fb8ad4b779d0c25c2c343dc109db6b34a390e5d6e6362dac716cfdc9968173)
- Spec: films/the-star-that-replaces-proxima-centauri/spec.yaml
- Script: films/the-star-that-replaces-proxima-centauri/SCRIPT.md
- Tests: tests/test_stellar_kinematics.py (3 tests: clock span,
  parabolic-minimum refinement, bake end to end)
- Rig changes in this build: sim_core/stellar_kinematics.py,
  sim_core/spec_schema.py (StellarKinematicsSpec),
  sim_core/bake.py (dispatch), hud_overlay/cards.py
  (stellar_kinematics branch), verify/verify_visibility.py
  (stellar_kinematics branch + per-star radius guard),
  blender_kit/templates/stellar_kinematics.py,
  hud_overlay/layout_solver.py (Fix 11 neighbour fit),
  tests/test_stellar_kinematics.py

## v2: zoom cut (Dec 9, 2026)

Sai asked Dec 9, 2026: "can we zoom in to allow for better view?"
This is a camera re-render of the same film, not a new idea: the
trajectories, the bake, the HUD numbers, the clock and the score are
unchanged. Only the camera path moved, plus the one guard change
the push-in forced (see Gate B1). Not posted. Not narrated:
narration comes only after approval.

### What the zoom changed

- Camera: a slow push-in replaces the one wide shot. Keyframes
  (dist, elev 35 deg, azim -90 to -58 deg, all as v1): 75.0 at
  0.0 s, 66.0 at 7.5 s, 50.0 at 15.0 s, 38.0 at 22.5 s, 30.0 at
  30.0 s, dist_interp linear (PCHIP). The film opens on the v1
  wide framing and ends 2.5x closer, so the stars, trails and the
  snapping nearest-neighbour line read large by the end. Field
  radius: 25.31 ly at the start (as v1), 10.13 ly at the end.
- Barnard's Star is allowed to leave the frame (spec
  subjects.stellar_kinematics.exit_stars). It races to 23.76 ly
  while the camera closes in: its disc reaches the top edge in the
  last ~2 s and its centre leaves the frame at frame 854
  (t=28.47 s). Its label fades out over the next 10 frames (the
  layout solver's normal exit behaviour); the end card still
  carries its closest-approach number. The other four stars stay
  in frame for the whole film: the new test projects every star at
  every frame, and the closest any framed star's disc comes to a
  frame edge is 367 px horizontally and 582 px vertically.
- Guard change (forced by the camera): the v1 bake guard compared
  the closing field radius against the farthest star overall
  (Barnard's Star at 23.76 ly), which a push-in can never satisfy.
  The guard is now per frame over the framed stars only, against
  their 3D distance from the Sun (a conservative proxy for the
  projected distance). Minimum margin over the film: 2.89 ly, at
  the end (field radius 10.13 ly against 1.02 x 7.10 ly for Ross
  248). The change is in sim_core/stellar_kinematics.py, driven
  by the new StellarKinematicsSpec.exit_stars field
  (sim_core/spec_schema.py); the Blender template's docstring and
  anchor comment were updated to match. No other shared code
  changed.
- No printed number moved. The bake's truth summary is identical
  to v1 on every trajectory, encounter and overtake value (see
  Gate B1); only the camera numbers changed (camera_dist_end 75.0
  to 30.03 at the last frame, field_radius_end_ly 25.31 to 10.13)
  plus three new summary keys (exit_stars, framed_stars,
  field_radius_min_margin_ly 2.89). SCRIPT.md is unchanged.

### Gate A: spec and wording

PASS. verify-spec passed with 0 errors on the new spec.yaml and
the unchanged SCRIPT.md.

### Gate B1: truth bake

PASS. verify_truth passed with 0 errors. Every measured value is
identical to v1: distances today Proxima 4.23, Alpha 4.32,
Barnard's 5.95, Ross 10.33, Gliese 17.45 ly; closest approaches
Proxima 3.50 ly in +24,838, Alpha 2.87 ly in +27,611, Barnard's
3.66 ly in +9,975, Ross 3.07 ly in +36,353, Gliese 3.42 ly in
+44,842; first-nearest years Proxima +0, Alpha +2,766, Ross
+37,087 (at 3.08 ly), Gliese +43,880 (at 3.44 ly), Barnard's
never; lead sequence Proxima, Alpha +2,766, Ross +37,087, Alpha
+39,605, Gliese +43,880, Alpha +49,377; end distances Proxima
4.84, Alpha 4.75, Barnard's 23.76, Ross 7.10, Gliese 6.70 ly;
speeds 28.57, 35.06, 140.87, 81.38, 114.42 km/s. Energy drift
0.0, angular momentum drift 0.0 (analytic straight-line states).
Truth sha256
b790268dfcd9379e09f3e8b3365703b3b0c0680edc557d432962eae471d4ce6b,
138,348 bytes (the sha changed from v1 because the
camera_dist_frame and field_radius_ly_frame arrays changed; the
trajectory arrays are identical).

### Gate B0: visibility

PASS. 900 frames checked, minimum hero diameter 17.07 px (the Sun
at the opening wide framing; it grows to about 43 px by the end),
0 clipped, 0 occluded, fov_x 37.3 deg. Note: as in v1, this gate
checks the camera target (the Sun); the four framed stars staying
in frame is covered by the new test_zoom_camera_push_in
projection check, not by this gate.

### Gate B2: HUD bounds

PASS. 900 frames checked, 0 overlaps, 0 safe-zone violations,
0 behind-camera labels, minimum box gap 10.0 px, maximum slew
10.0 px. Barnard's Star keeps its label and counter while its
disc is in frame (preview frame 809, +53,933 yr, still shows
BARNARD'S STAR 20.98 LY); the label fades once the disc exits.

### Gate C: render

PASS. 900 frames rendered in Blender 5.3.0 (EEVEE), 1080x1920,
30 fps. Preview frames were viewed by eye (all six preview
composites: frames 0, 225, 415, 555, 660, 809) and the full
render was checked on gate frames 00, 07 and 14. The push-in
reads as intended: frame 0 is the v1 wide shot, the cluster
grows steadily from about +15,000 years on, and by the end the
Sun's disc and the four remaining stars fill the middle of the
frame. The hook, the phase cards and the end card all carry the
bake's numbers; the nearest-neighbour line snaps to the new leader
at each of the five lead changes; the trails grow behind each star
in its own colour. Barnard's Star is visible for 95% of the film
and its white trail still runs up out of the top of the frame
after its disc exits.

### Gate D: audio and master

PASS. verify_film passed with 0 errors and 0 warnings. Master
6,426,413 bytes, sha256
2f844c00209babadac0475ca7eda78c738406539a3aef550b4a6a3053797f60b,
1080x1920, 30 fps, 900 frames, 30.000 s, H.264 High, yuv420p,
AAC audio 30.000 s, moov before mdat. Loudness -16.0 LUFS, LRA
1.6 LU, true peak -1.3 dBTP. Motion scan over all 900 frames:
0 frozen pairs, 0 black frames, minimum frame difference 0.15378,
minimum mean luma 4.78. IG cut out/ig-zoom-v2.mp4: 4,050,932
bytes, sha256
5ee6152624c20b9acda542eab7b5a9238490cf5a465e004709a69211516455c9,
1080x1920, 30 fps, 900 frames, 30.000 s. Score: the same original
composition as v1, regenerated unchanged; -16.0 LUFS, true peak
-1.3 dBTP. No narration (silent_sim; narration comes only after
approval).

### Honest defects (zoom cut)

- Barnard's Star leaves the frame: its disc reaches the top edge
  in the last ~2 s and its centre is out by frame 854 (t=28.47 s),
  and its label fades out with it. The HUD then carries only four
  star labels plus the Sun, and a viewer who joins in the last
  seconds never sees Barnard's disc. Its trail still runs up out
  of the top of the frame, and the end card still carries its
  closest-approach number (3.66 ly in +9,975 years).
- The push-in is gentle at first: the first ~7 seconds are nearly
  the v1 wide shot (dist 75 to 66), so the small-cluster defect is
  still present early in the film; the framing only clearly
  tightens from about +15,000 years on.
- The leader lines still tangle where the cluster is tightest:
  around the lead changes, several thin leader lines cross near
  the Sun and the Proxima/Alpha pair, and a label sometimes sits
  on top of a star's own small disc (the Fix 11 trade: the label
  keeps its slot instead of covering a neighbour). No label ever
  overlaps another label, and every label stays legible.
- Barnard's long trail is more prominent now: it crosses the frame
  diagonally and passes behind the phase cards and the end card
  late in the film, and after its disc exits, the trail's cut end
  at the top edge reads as a line leaving the picture.
- The trails are thin (0.05 units) and, in the first seconds, very
  short; the trail story only becomes visible once the stars have
  travelled a few light-years.
- The Sun's label reads "0.00 LY" for the whole film. It is true
  and it anchors the distance column, but it carries no
  information.
- The end card's footnote rounds the first-nearest years to
  "about 37,100" and "about 43,900" while the bake measures
  +37,087 and +43,880; the rounding is stated as "about" and the
  exact years are in the bake table in SCRIPT.md.

### Files (v2)

- Master: films/the-star-that-replaces-proxima-centauri/out/master-zoom-v2.mp4
  (6,426,413 bytes, sha256
  2f844c00209babadac0475ca7eda78c738406539a3aef550b4a6a3053797f60b)
- IG cut: films/the-star-that-replaces-proxima-centauri/out/ig-zoom-v2.mp4
  (4,050,932 bytes, sha256
  5ee6152624c20b9acda542eab7b5a9238490cf5a465e004709a69211516455c9)
- Truth: films/the-star-that-replaces-proxima-centauri/out/truth_frames.npz
  (138,348 bytes, sha256
  b790268dfcd9379e09f3e8b3365703b3b0c0680edc557d432962eae471d4ce6b)
- Spec: films/the-star-that-replaces-proxima-centauri/spec.yaml (v2 camera)
- Script: films/the-star-that-replaces-proxima-centauri/SCRIPT.md (unchanged)
- v1 preserved: out/master.mp4 and out/ig.mp4 are still the v1
  files, and films/the-star-that-replaces-proxima-centauri/out-v1/
  holds the v1 master, IG cut, truth npz, truth summary, frame
  manifest and screen anchors. The out/ working files
  (truth_frames.npz, truth_summary.json, frame_manifest.json,
  screen_anchors.json, frames_3d, frames_comp) are the v2 bake and
  render.
- Tests: tests/test_stellar_kinematics.py (4 tests: clock span,
  parabolic-minimum refinement, bake end to end, zoom camera
  push-in). Full suite: 297 passed / 0 failed (296 baseline + 1
  new zoom test).
- Rig changes in this build: sim_core/spec_schema.py
  (StellarKinematicsSpec.exit_stars),
  sim_core/stellar_kinematics.py (per-frame framed-star
  field-radius guard + summary keys),
  blender_kit/templates/stellar_kinematics.py (docstring and
  anchor comment), tests/test_stellar_kinematics.py (guard
  assertions updated, test_zoom_camera_push_in added).
