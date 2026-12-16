# GATE.md — Sirius B: Half the Mass, Deeper Well

**Slug:** `sirius-b-deeper-well`
**Film:** Sim 19 of the Brief 46 slate (gravity-sheet films 18–20)
**Date:** 2026-12-09
**Mode:** silent_sim, 30.0 s, 30 fps, 1080x1920
**Master:** films/sirius-b-deeper-well/out/master.mp4
**File:** 10,716,165 bytes
**SHA-256:** adfa821a51c3691bb5eb0c97f1570630f6f976df87bbcb690c2bb678c2dc383d
**IG cut:** films/sirius-b-deeper-well/out/ig.mp4 — 6,182,652 bytes,
SHA-256 d9046399160b4adfbb5db772d0cdac095fa981dcfdaed177b1c9f1cfe67d04c9

## Gate verdicts

- **Gate A (spec): PASS, 0 errors.**
- **Gate B1 (truth): PASS.** verify_truth 0 errors. Energy/angular-momentum drift
  0.0 — the film computes constants, not a time integration, so per the sim 13
  precedent the gate enforces hard checks on the quantities the film actually
  prints (well depths, masses, radii, escape speeds).
- **Gate B0 (visibility): PASS.** 905 frames checked, min hero diameter
  45.81 px, 0 clipped, 0 occluded, fov_x 37.3°.
- **Gate B2 (HUD overlap): PASS.** 900 frames, 0 overlaps, 0 safe-zone
  violations, 0 behind-cam labels, min box gap 34.879 px, max slew 10.0 px.
- **Score: −16.0 LUFS, LRA 1.6, TP −1.3 dBTP.**
- **Gate C (render): PASS.** 900 frames in Blender 5.3.0. Gate frames 00, 07, 14
  viewed by eye: hook, mid-film card, end card, slope lines, docked labels,
  clock all correct and legible. The final frame holds Sirius B's white-hot
  disc centred at the bottom of its shaft with the 74.4° slope line running
  up-right from it.
- **Gate D (film): PASS.** verify_film 0 errors, 0 warnings. 30.000 s,
  1080x1920, 30 fps, H.264 High, AAC, moov before mdat. Loudness −16.0 LUFS,
  TP −1.3 dBTP. Motion scan 900 frames: 0 frozen pairs, 0 black frames,
  min frame diff 0.00274, min mean luma 19.035.
- **Full test suite: 296 passed / 0 failed** (291 baseline + 5 new
  Sirius B tests).

## Bake numbers (measured, printed on screen)

Truth summary: truth_frames.npz, 18,824 bytes,
SHA-256 4d1ce60e2a0988992a18ed920faba31c5f670ab0dcad0c032d85155710fc2544.

Moon reference: escape speed 2.375 km/s.

| Quantity | Earth | Sirius A | Sirius B |
|---|---|---|---|
| Radius | 6,371 km | 1,191,438 km (1.711 solar radii) | 5,844 km (0.0084 solar radii) |
| Mass | 5.9724e24 kg | 4.1022e30 kg (2.063 solar masses) | 2.0243e30 kg (1.018 solar masses) |
| Mass ratio vs Earth | 1.00 | 686,860 | 338,942 |
| Surface pull (g) | 9.8206 m/s² | 192.88 m/s² | 3,956,036 m/s² |
| Escape speed | 11.186 km/s | 677.94 km/s | 6,799.86 km/s |
| Well depth (ladder_depth units) | 2.2748 | 8.1832 | 11.5202 |
| Density | 5.51 g/cm³ | 0.58 g/cm³ | 2,421,339 g/cm³ |
| Drawn radius | 0.90 units | 3.60 units (override) | 0.8255 units |
| Slope at surface | 32.91° | 30.20° | 74.36° |

Ratios: Sirius A 2.03 Sirius B masses, 203.87 Sirius B widths; Sirius B sits
3.34 ladder units deeper than Sirius A and escapes 10.03 times faster.
Sirius B is 0.92 Earth widths; its surface pull is about 403,000 times
Earth's and its density about 439,000 times Earth's. Row half-extent 12.9
units; wide field radius 17.55 units (wide stops at distance 52); field
radius at the plunge end 4.73 units.

## Scale note (brief vs rig)

The brief's "fixed funnel depths per body" list — Moon 0.5, Earth 1.0, Jupiter
1.8, Sun 2.7, Betelgeuse 3.0, R136a1 3.4, Sagittarius A* 4.7, M87* 5.7,
TON 618 6.0 in units of body width — is the generation-prompt scale for the
AI-generated funnel films, not the rig's units. The film's depths are
ladder_depth units from the bake, Earth 2.27, Sirius A 8.18, Sirius B 11.52,
the same map the well-ladder uses.

Sirius A's disc is drawn at 3.60 units, 1/47 of its true size relative to
Earth: at true relative size it would be 187 Earth widths wide and no single
sheet could hold all three wells. Earth and Sirius B keep their true relative
sizes. Every funnel depth, mass, radius and escape speed is exact.

## Staging fixes applied this build

1. Gate B2 failed on the first preview: 273 overlapping frames. The docked
   labels are wide (escape-and-depth value text) and ride just above their
   hero discs; as the camera closed on Sirius A its disc grew and pushed its
   label up into the table card (the gap between the card's bottom edge and
   the disc's top edge is 53 px at frame 631, and the label needs 64 px with
   margins, so no placement fits). Fix: the docked labels on this film are
   names only — a new `label_values` flag on WellComparisonSpec (default true,
   so sim 18's labels are unchanged); the numbers live in the table cards
   alone. With name-only labels B2 passes with 0 overlaps and a 34.9 px
   minimum gap, and the camera keeps its dramatic close pass (distance 22
   over Sirius A, 14 at the plunge). An intermediate camera workaround
   (distance 32 over Sirius A) was tried first and discarded once the label
   fix landed.
2. A real code bug found by the tests and fixed: verify_visibility's
   `_extract_hero_targets` read `body_centre_xyz` frame-major
   (xyz[:, idx, :]) although the bake writes it body-major
   (n_bodies, n_frames, 3), so at the Sirius A keyframe it checked Sirius
   B's seat for Sirius A and failed the frame as clipped. It now detects the
   layout by shape using t_sec (body-major for `body_centre_xyz` as written
   by size_weight, eighty_jupiters and well_comparison; frame-major for
   `body_xyz` as written by kamo_oalewa). Sim 18 passed B0 by luck (its row
   check used the wrong body's seat but still fit horizontally); size_weight
   and eighty_jupiters carry the same latent mis-read. Regression test added.
3. The mid-film card carries mass, radius and escape speed (nine rows) and
   the end card carries escape speed, well depth and slope (nine rows), so
   the escape-speed comparison is on screen from the start and the full
   count lands with the plunge.

## New code

- `sim_core/spec_schema.py`: WellComparisonSpec gains `label_values`
  (bool, default True) and the `drawn_radius_units` / `emissive_strength`
  body fields, three-body support, and the spec-driven card rows.
- `sim_core/well_comparison.py`: three-body bake with drawn-radius override,
  body label text (empty when `label_values` is false), wide-field guard
  measured at the row-targeted keyframes, body anchors, emissive strengths.
- `blender_kit/templates/well_comparison.py`: sheet extent derived from the
  baked row, emissive body spheres, docked labels from `body_label_text`.
- `hud_overlay/cards.py`: well_comparison card branch is spec-driven (row
  kinds, titles, notes from the spec).
- `verify/verify_visibility.py`: hero-target layout detection (see fix 2).
- `tests/test_sirius_b_well.py` (5 tests): body stats, depth map and story
  checks, bake end to end, B0 regression, label-values default.

## Honest defects

- The scene band is thin with large empty starfield areas top and bottom in
  the wide shots. This is inherent to a wide row in portrait at a fixed
  distance; the hook, cards, labels and clock fill the top and bottom of the
  frame.
- The docked labels are names only — no escape speed or well depth on the
  labels themselves. That is the deliberate trade for the close camera pass
  (see fix 1); the numbers live in the table cards, which are on screen
  throughout.
- Each body reads as a glowing dome rather than a full ball: the sphere sits
  with its lower half inside its funnel's lowest point, so only the upper
  hemisphere shows. In the wide shot Sirius B is a small white crescent
  below the sheet edge at the bottom of its funnel threads; it is bright and
  labelled, but small.
- During the plunge's middle frames (around t = 27 s) Sirius B's disc is
  half-hidden behind the sheet's near rim while the camera target is still
  blending from Sirius A to Sirius B. By the final frame it sits centred
  and fully visible at the bottom of its shaft.
- The tangent slope lines are subtle in the wide shot: Earth's and Sirius
  A's lines are mostly hidden behind the sheet from the low wide angle and
  show only as a small gold tip. Sirius B's line reads clearly only in the
  plunge, where it runs up-right from the disc at 74.4°.
- Earth's leader line runs the full width of the frame (right-column docked
  label, Earth at the far left). Long, but thin and readable.
- The funnel grid arcs above Sirius A can read a bit like rings at a glance.
  This film draws no rings; the arcs are the sheet grid, not rings.
- The plunge frames are dark (minimum mean luma 19.0) — the sheet interior
  is near-black with the grid lines carrying the frame. Nothing is fully
  black (0 black frames).
- Sirius A's disc is drawn at 1/47 of its true relative size (disclosed on
  screen in SCRIPT.md and in the spec's drawn_radius_note). A viewer
  comparing its disc to Earth's sees it 47 times smaller than true scale;
  the printed radius, mass and escape speed are exact.
