# Gate record: the-star-kicked-out

Overall verdict: PASS WITH NOTES. Simulation only; nothing posted.

## Gates

- Test suite: 87 passed (81 baseline after film 9 plus 6 new
  hypervelocity tests). Note: two older tests (the audio loudness
  pipeline and the Blender projection parity test) fail under a bare SSH
  shell because fluidsynth and blender are not on its PATH; with
  /opt/homebrew/bin on PATH the full suite passes. That is an
  environment matter, not a code failure.
- Gate A (spec and script lint): PASS. verify-spec passed on spec.yaml
  and SCRIPT.md, including the plain-language scale disclosure.
- Gate B1 (truth verification): PASS. The bake's truth hash matches its
  summary; relative energy drift over the dense grid 3.3e-11, angular
  momentum drift 1.3e-11, both far under the 1e-4 limit.
- Gate B2 (HUD layout on the shipped composite): PASS. 900 frames
  checked, 0 label overlaps, 0 safe-zone violations, 0 labels behind the
  camera, min box gap 10.0 px, max slew 4.548 px.
- Preview gate: PASS after five passes (see Notes).
- Gate C (master verification): PASS. Master 31,951,575 bytes,
  SHA-256 e883161a07862c1f12155268dd1aa8ff41a4423c348579bdbbe177bb7bf8b7a2.
  1080x1920, 30 fps, 30.000 s, loudness -16.0 LUFS, true peak
  -1.5 dBTP, 0 frozen pairs, 0 black frames. IG cut 15,266,466 bytes.
- Gate D (visual read): PASS WITH NOTES. Preview frames at 0, 7.5, 18
  and 27 seconds and composited frames at 3.3, 15, 16.5, 23.3 and 28.7
  seconds were read by eye: the kick framing at the centre, the trail
  growing out of the disc, the dive below the plane, the Sun's marker
  and label, the panel, and the clock all read as recorded in the
  Notes. One fault was found at this gate and fixed (the TODAY clock
  window, see Notes), after which Gate C was re-run and passed.

## Truth results (from the bake, not the brief)

| Quantity | Bake value |
|---|---|
| Closest approach to the centre | 8.5 pc |
| When | 4,808,175 years ago (4.81 Myr) |
| Speed at closest approach | 1,793 km/s |
| Present distance from centre | 8.574 kpc |
| Present speed | 1,721 km/s |
| Escape speed at present position | 542 km/s |
| Margin over escape speed | 1,180 km/s |
| Specific energy | +1.396 (kpc/Myr)^2, unbound |
| Speed kept after climbing out | 1,634 km/s |
| Crosses 15 kpc from centre | 3.67 Myr from now |
| Final frame (+7.96 Myr) | 22.5 kpc out, 1,697 km/s |

## Notes

- Starting distance: the bake starts from the paper's Galactic Centre
  origin distance, D_hel,GC = 8.884 kpc (Koposov et al. 2020, Table 1),
  because the paper's case for the kick rests on it and its errors are
  the tightest. In this repo's potential that starting state threads
  the star 8.5 pc from the centre 4.81 Myr ago at 1,793 km/s, against
  the paper's own ejection figure of 1,798.6 km/s, and its present
  speed of 1,721 km/s matches the paper's Galactic Centre origin speed
  of 1,717.4 km/s within 4 km/s. The paper's headline speed of 1,755
  km/s folds in its full distance posterior; the film states the
  Galactic Centre origin figures and SCRIPT.md says so.
- The direct-distance variant, disclosed in SCRIPT.md: the paper's
  spectro-photometric distance of 8.63 kpc, run through the same frame
  conversion and potential, gives a present speed of 1,687 km/s (the
  paper's own spectro-photometric total is also 1,687) and a closest
  pass of 329 pc, 4.82 Myr ago, at 1,751 km/s. The choice of starting
  distance is the whole difference.
- Camera deviation from the brief's top-down wording, stated in
  SCRIPT.md: the star's present position is dominated by its height
  below the plane (7.47 kpc below against 8.57 kpc from the centre), so
  a straight top-down view would hide the dive and understate its
  distance. The camera looks from above at 54 to 57 degrees of
  elevation, which keeps the disc, the Sun's circle, and the dive true
  at once.
- Preview pass 1: the opening camera at 10 units sat inside the bulge
  point cloud and the frame washed out; the Sun's label was missing in
  the early frames.
- Preview pass 2: the camera moved to the opposite side of the disc.
  That put the star, the centre, and the camera nearly in line, so the
  star projected onto the bulge for most of the film and the dive did
  not read. The Sun's label also slid under the panel pill, which is
  drawn after the layout solver's pass (the same trap film 9 recorded):
  fixed by shortening the Sun's label value to "8.2 KPC" and narrowing
  the panel from 676 to 620 px.
- Preview pass 3: with the panel narrower, its "KICKED FROM CENTRE"
  row label touched its own value; the label was shortened to "KICKED
  OUT".
- Preview pass 4: back on the first azimuth family with a wider open
  (17 units), the dive and trail read again. The centre's label now
  slid under the panel in the late frames; fixed by shortening its
  name to "CENTRE" (value "SGR A*") and narrowing the panel to 600 px.
- Preview pass 5: all labels clear of the panel in every preview frame;
  the panel rows all fit. Passed.
- Gate D fix: the clock's TODAY window was 5,000 years, narrower than
  one frame step at the 460,000 years-per-second stretch (15,333 years
  per frame), so no frame would have shown TODAY. The window was
  widened to 10,000 years; frame 495 now reads TODAY with the star at
  its measured present state (8.6 kpc, 1,721 km/s). The film was
  rebuilt and Gate C re-run in full after the fix.
- The Sun's label is out of frame during the tight opening (the first
  few seconds, while the camera is close on the centre) and appears
  once the camera pulls back; the Sun's circle is visible arcing
  through the frame from the start, and the Sun is labelled in every
  wide shot, where the scale reads.
- In the opening seconds the galaxy's own cyan reference rings cross
  the hook band. That is 3D geometry passing behind text that is drawn
  over it; the hook stays legible in every gated frame.
- The score is the kit's original minimalist piano and organ
  composition (C minor, 68 bpm, clock pulse on), per decision D1 the
  film is silent of narration in this build.
