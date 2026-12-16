# GATE.md — Voyager 1 Crosses One Light-Day

**Slug:** `voyager-one-light-day`
**Film:** Week-slate sim 1 (Format 2, schematic sim), built 2026-12-09
**Mode:** silent_sim, 30.0 s, 30 fps, 1080x1920
**Master:** films/voyager-one-light-day/out/master.mp4
**File:** 5,852,893 bytes
**SHA-256:** b1bdd9e45818138bd173fbf8c53abc321208ef130b33252edb9628cde8747d64
**IG cut:** films/voyager-one-light-day/out/ig.mp4 — 3,558,924 bytes,
SHA-256 a5be3c7ae5ed23ce96978d006ea6759694cd69a5d747567fdc3a969ecb45b4ac

## Gate verdicts

- **Gate A (spec): PASS, 0 errors.** Planets resolved: Earth, Neptune.
- **Gate B1 (truth): PASS.** verify_truth 0 errors. The film computes a
  table of defined constants and cited values, not an integration; the
  bake reads Neptune's geocentric distance from the DE421 planets
  branch at the crossing epoch.
- **Gate B0 (visibility): PASS.** 900 frames, 0 clipped, 0 occluded,
  min hero diameter 16.36 px, fov_x 37.3 degrees.
- **Gate B2 (HUD bounds): PASS.** 900 frames, 0 overlaps, 0 safe-zone
  violations, 0 behind-cam labels, min box gap 10.0 px, max slew 7.5 px.
- **Score: -16.0 LUFS, LRA 1.6, TP -1.3 dBTP** (original code-generated
  minimalist piano and organ figure, D minor, 72 bpm).
- **Gates C/D (film): PASS.** Master and IG cut both h264 High yuv420p,
  1080x1920, 30 fps, 900 frames, 30.000 s, faststart; master loudness
  -16.0 LUFS, true peak -1.3 dBTP; 0 frozen pairs, 0 black frames,
  min frame diff 0.02891.
- **Tests: 313 passed, 0 failed** (baseline 302 at sim 20; 6 new
  light_ladder truth tests plus new cases in the shared template
  truth-key tests).

## Bake numbers (truth_summary.json)

- Crossing: 18 Nov 2026, 10:16:07 UTC (05:16:07 EST), JD 2461362.9279.
- One light-day: 25,902,068,371.2 km = 173.1446 AU = 16,094,799,105 miles.
- Moon rung: 384,400 km, 1.2822 light-seconds (printed 1.3).
- Sun rung: 1 AU, 499.0048 s, 8.3167 light-minutes (printed 8.3).
- Neptune rung: 29.2896 AU from Earth (DE421 at the crossing epoch),
  14,615.6 s, 4.0599 light-hours (printed 4.06).
- Voyager 1 rung: 86,400 s, 24.00 light-hours one way, 48 hours round trip.
- Voyager 1 recession: 16.92 km/s from the Sun, 3.5693 AU per year
  (printed as about 17 km/s, about 3.6 AU a year).
- Rung ring radii in scene units: Moon 1.10 (display stalk), Sun 2.079,
  Neptune 10.232, Voyager 1 15.480, under the declared
  solar_system_log_v1 map (3.0 times log1p of AU).

## Honest defects

- The scene occupies the middle band of the portrait frame. The bands
  above and below carry only the hook, the cards and the clock. This
  matches the staging of the earlier One Light-Day Away film.
- The Moon marker rides a declared display stalk at 1.10 scene units,
  because its true log-scale radius (0.0077 units) would sit inside
  the Earth disc. SCRIPT.md discloses this. Every printed value is true.
- Marker azimuths around Earth are display choices made for layout.
  The rings are distance rings, not the bodies' true directions at
  the crossing epoch. Neptune's distance is the true DE421 value; its
  direction on screen is chosen.
- All five labels dock in one column beside Earth, so the Voyager 1
  label sits far from its marker on the outer ring. A leader line
  connects them.
- Voyager 1 is drawn at its crossing-epoch position for the whole
  film. Its own travel during the staged signal day (about 1.5
  million km) is far below the log scale and is not shown.
- The end card fades in over its first 0.6 s (27.0 to 27.6 s of film)
  and is fully opaque for the last 2.4 s.
- The film clock is the signal's travel time under a staged mapping
  (four legs at four rates), stated in SCRIPT.md. The elapsed time
  printed at every frame is the true signal time under that mapping,
  and each rung is crossed at its true light time.

## Posting record

Not posted. Silent master delivered for Sai's verdict.
