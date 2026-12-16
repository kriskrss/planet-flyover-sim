# GATE — Europa Clipper's 2.9-Billion-km Detour (F2 sim #8)

Build date: 2026-12-10. Format 2 schematic sim, `silent_sim`, 30.0 s,
1080×1920, 30 fps. Template: `clipper_detour` (new v1 custom template).
Nothing posted; master held for Sai's verdict.

## Deliverable

- Mac: `films/europa-clipper-detour/out/ig.mp4`
  - 4,310,279 bytes, SHA-256
    `0e93bde202b8a87131096c87e1caba48385e12cf1ba9e925259cbbe0eb9e893e`
  - H.264 High, yuv420p, 1080×1920, 30 fps, 900 frames, 30.000 s
  - AAC stereo 48 kHz, integrated −16.0 LUFS, true peak −1.3 dBTP
  - moov before mdat
- Mac master: `films/europa-clipper-detour/out/master.mp4`, 7,170,234 bytes
- VM copy: `~/workspace/planet-flyover/films/europa-clipper-detour/master.mp4`
  - Pulled by base64 over macssh; SHA-256 verified identical to the Mac
    ig.mp4 (`0e93bde2…`), 4,310,279 bytes; ffprobe on the VM confirms
    1080×1920, 30 fps, 900 frames, 30.000 s.

## Fact check (live, 2026-12-10)

- Earth gravity assist re-checked against live NASA/JPL pages: completed
  3 Dec 2026, closest approach 20:14 UTC, altitude 3,228 km (2,006 mi),
  west of Africa; spacecraft healthy; all nine instruments on for
  calibration; Jupiter arrival still April 2030.
- Both assists are past events and are worded as such on screen and in
  SCRIPT.md. Mars assist 1 Mar 2025 at 884 km; 49 Europa flybys, closest
  25 km; route 2.9 billion km (NASA fact sheet).
- Earth–Jupiter distance at launch computed from DE421: 4.478 AU =
  669.9 million km; hook and card round to 670 million km. Route is
  about 4.3× the launch distance.

## Simulation

- True NASA JPL DE421 heliocentric ecliptic positions for Earth, Mars,
  Jupiter. Clipper's route is three prograde zero-revolution Lambert
  transfer ellipses through the published waypoints (launch
  2024-10-14 16:06 UTC → Mars 2025-03-01 → Earth 2026-12-03 20:14 UTC →
  Jupiter 2030-04-01). The Lambert solver scans the universal-variable
  time equation for all roots and picks the physical prograde
  zero-revolution root (leg 2 has multiple mathematical roots).
- Reconstructed route length 2.883 billion km vs published 2.9 billion
  km (0.6% under). Endpoint error 0.0 km at every waypoint. Legs:
  0.371 / 1.178 / 1.334 billion km. Departure/arrival v∞ values are
  physically sensible (launch 6.39 km/s; Mars 10.26/10.23; Earth
  11.57/11.77; Jupiter arrival 5.89).
- Planet orbit rings from true DE421 positions; calendar date clock in
  the HUD at 66.5 days/sec.

## Gates (no gate skipped)

- `make verify-spec`: PASS
- `make bake`: Gate B1 verify_truth PASS; Gate B0 verify_visibility PASS
  (900 frames, 0 occluded, 0 clipped, min hero diameter 80.01 px)
- `make score`: PASS (−16.0 LUFS, −1.3 dBTP; original minimalist
  piano/organ score, D minor, 72 bpm)
- `make preview`: Gate B2 HUD bounds PASS (900 frames, 0 overlaps,
  0 safe-zone violations, 0 behind-camera labels, min box gap 10.0 px,
  max slew 10.0 px)
- `make build` + `make verify`: verify_film PASS, 0 errors, 0 warnings;
  motion scan 900 frames, 0 frozen pairs, 0 black frames,
  min frame diff 0.12035
- Full pytest suite
  (`PATH=/Applications/Blender.app/Contents/MacOS:/opt/homebrew/bin:$PATH
  /opt/homebrew/bin/uv run pytest -q`): **372 passed**, 5 warnings
  (pre-existing ERFA dubious-year warnings), 73 s. Includes 3 new tests
  in `tests/test_clipper_detour.py` (spec/Gate A, Lambert route vs
  published values, bake summary and manifest dates).

## Visual check (by eye)

- Frame 0 (14 Oct 2024): hook and first card correct (670 million km),
  Clipper at Earth with a short trail, Jupiter label 4.48 AU, date clock
  correct.
- Mid-film (Jul 2027 gate frame): assists card correct (Mars 884 km,
  Earth 3,228 km, past tense), trail grown through legs 1–2 and into
  leg 3, labels consistent.
- Late film (30 Oct 2029 gate frame): arrival card correct (49 flybys,
  25 km), Jupiter and Clipper in frame at the left edge, trail complete
  to Clipper's dot, Jupiter label 0.52 AU.

## Bugs found in preview and fixed before delivery

1. Mixed-epoch launch distance: first bake computed Earth–Jupiter
   distance as Jupiter's arrival position minus Earth's launch position
   (943 million km). Fixed to both positions at launch (670 million km);
   hook, card, SCRIPT.md and tests updated; regression test added.
2. Trail growth: template searched relative dense times with absolute
   t_yr, so the full trail showed from frame 0. Fixed to relative time.
3. Framing: first full build had Jupiter and Clipper drifting out of
   frame for the last ~7 s (arrival off-screen), even though
   verify_visibility passed — that gate does not catch an off-frame
   hero. Caught from screen anchors and gate frames. Camera pull-back
   widened (dist 56 → 62 → 72); anchors now confirm 0 of 900 frames
   with Jupiter or Clipper out of frame (min margin 25 px). Full
   pipeline re-run after the fix.

## Honest caveats

- Patched-conic reconstruction, not the flown ephemeris. The real
  trajectory includes a deep-space maneuver, which is not modeled; the
  three Lambert legs still land on the published waypoints and the
  total route matches the published length within 0.6%.
- Assist altitudes (884 km, 3,228 km) are published planet-frame close
  approaches, not derived from the heliocentric legs.
- Mars waypoint time is a nominal 12:00 UTC on 1 Mar 2025 (date is the
  published fact; hour is not treated as published). Jupiter endpoint
  1 Apr 2030 stands in for the published "April 2030".
- Body disc sizes are enlarged for visibility (disclosed in SCRIPT.md);
  positions, dates and distances are to scale at 4.0 units/AU.
- Brief card fade seam at card boundaries (e.g. t = 7.5 s shows no card
  for a frame or two), same as the DART film's card behavior; Gate B2
  passed.
- Note for the driver: the shipped `mars_flyby` template appears to
  have the same absolute-vs-relative trail-time pattern fixed here
  (its truth npz has relative dense_t_yr 0–0.334 against absolute
  t_yr 2025.66–2025.99), which would draw the 3I/ATLAS comet trail in
  full from frame 0. Observed, not changed; that film is already
  delivered.

## Files

New: `sim_core/clipper_detour.py`, `blender_kit/templates/clipper_detour.py`,
`tests/test_clipper_detour.py`, `films/europa-clipper-detour/spec.yaml`,
`films/europa-clipper-detour/SCRIPT.md` (metadata pack included; YouTube
AI disclosure: No — plain sim).

Shared files patched additively: `sim_core/spec_schema.py`
(`ClipperDetourSpec`, `SubjectsSpec.clipper_detour`, validator text) and
`sim_core/bake.py` (import + dispatch). No existing template or film was
changed. The Mac repo had a large pre-existing uncommitted diff; nothing
unrelated was reverted.
