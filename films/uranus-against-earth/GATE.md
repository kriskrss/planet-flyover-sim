# GATE.md — Deeper Well, Lighter Step: Uranus Against Earth

**Slug:** `uranus-against-earth`
**Film:** Sim 18 of the Brief 46 slate (gravity-sheet films 18–20)
**Date:** 2026-12-09
**Mode:** silent_sim, 30.0 s, 30 fps, 1080x1920
**Master:** films/uranus-against-earth/out/master.mp4
**File:** 10,791,115 bytes
**SHA-256:** 059c59255c5092ac0e208748e91e892c45703d61605c7ae485dea637dbfac4c4
**IG cut:** films/uranus-against-earth/out/ig.mp4 — 6,260,559 bytes,
SHA-256 0090a0c90c9da2d5101d970689ea41ef2d85a193fa6458252e3d93c768b731ed

## Gate verdicts

- **Gate A (spec): PASS, 0 errors.**
- **Gate B1 (truth): PASS.** verify_truth 0 errors. Energy/angular-momentum drift
  0.0 — the film computes constants, not a time integration, so per the sim 13
  precedent the gate enforces hard checks on the quantities the film actually
  prints (well depths, escape speeds, surface pulls).
- **Gate B0 (visibility): PASS.** 1,800 frames checked, min hero diameter
  64.39 px at camera distance 44, 0 clipped, 0 occluded, fov_x 37.3°.
  Sheet occlusion not tested by B0 (as with size_weight, the matte sheet's
  occlusion is covered by the preview eye-check, not B0).
- **Gate B2 (HUD overlap): PASS.** 900 frames, 0 overlaps, 0 safe-zone
  violations, min box gap 38.16 px, max slew 0.013 px.
- **Score: −16.0 LUFS, LRA 1.6, TP −1.3 dBTP.**
- **Gate C (render): PASS.** 900 frames in Blender 5.3.0. Gate frames 00, 07, 14
  viewed by eye: hook, mid-film card, end card, both slope lines, both docked
  labels, clock all correct and legible.
- **Gate D (film): PASS.** verify_film 0 errors, 0 warnings. 30.000 s,
  1080x1920, 30 fps, H.264 High, AAC, moov before mdat. Loudness −16.0 LUFS,
  TP −1.3 dBTP. Motion scan 900 frames: 0 frozen pairs, 0 black frames,
  min frame diff 0.01844, min mean luma 22.75.
- **Full test suite: 291 passed / 0 failed** (286 baseline + 5 new
  well_comparison tests).

## Bake numbers (measured, printed on screen)

Truth summary: truth_frames.npz, 18,164 bytes,
SHA-256 9c6731964795e6bf861e14e3270f8c6954605f88f2714abb22ba7d337b2cd134.

Moon reference: escape speed 2.3751 km/s (radius 1,737.4 km, mass 7.342e22 kg).

| Quantity | Earth | Uranus |
|---|---|---|
| Radius | 6,371 km | 25,559 km (equatorial, 1-bar) |
| Mass | 5.9724e24 kg | 8.681e25 kg |
| Surface pull (g) | 9.8206 m/s² | 8.8693 m/s² |
| Escape speed | 11.186 km/s | 21.293 km/s |
| Well depth (ladder_depth units) | 2.2748 | 3.1834 |
| Density | 5,513.6 kg/m³ (5.51 g/cm³) | 1,241.2 kg/m³ (1.24 g/cm³) |
| Drawn radius | 0.90 units | 3.6106 units |
| Funnel eps | 1.35 | 5.4158 |
| Centre z | −1.3748 | +0.4271 |
| Slope at 1-bar surface | 32.91° | 12.72° |

Ratios: Uranus 14.5352 Earth masses, 4.0118 Earth widths; slope ratio 2.867.
Row half-extent 11.11 units.
Uranus effective equatorial gravity with spin is 8.69 m/s² (footnote in
SCRIPT.md, not printed on screen).
Uranus density 1.24 g/cm³ uses the equatorial radius; the published 1.27 uses
the volumetric mean radius 25,362 km.

## Scale note (brief vs rig)

The brief's "fixed funnel depths per body" list — Moon 0.5, Earth 1.0, Jupiter
1.8, Sun 2.7, Betelgeuse 3.0, R136a1 3.4, Sagittarius A* 4.7, M87* 5.7,
TON 618 6.0 in units of body width — is the generation-prompt scale for the
AI-generated funnel films, not the rig's units. The film's depths are
ladder_depth units from the bake, Earth 2.27, Uranus 3.18, the same map the
well-ladder uses.

## Staging fixes applied this build

1. Camera distance 40 → 36 pushed Uranus's slope line off the right frame edge
   (its surface point is at x = 11.61, line runs to x = 14.05, past the 12.15
   half-width at dist 36). Fix: hold distance 44 throughout so the whole row
   plus both lines fit (line end at screen u ≈ 1051 of 1080).
2. At closing elevation 20°, Uranus's slope line was invisible — its surface
   point sits 2.64 units deep and the sight line from a 20° camera passes
   0.12 units *below* its funnel's near rim (needs elevation above
   atan(2.64/6) ≈ 24°; Earth's point, only 1.89 deep, cleared at 20°). Fix:
   closing elevation 25° (keyframes 32 → 29 → 26 → 25). The line is now
   visible as a short, nearly-flat gold bar below-right of Uranus's disc.
3. A real code bug found by the tests and fixed: the slope-line side sign was
   inverted (Earth's line ran toward +X); corrected to side = sign(x) so each
   line sits on its body's outer side.

## New code

Template family `well_comparison`: sim_core/well_comparison_math.py (pure
NumPy, Blender-loadable: body_stats, ladder_depth, funnel_z Plummer profile
with quintic rim taper, funnel_slope analytic, tangent_line,
smoothstep_ramp), sim_core/well_comparison.py (bake, hard checks, static
frame states, camera/field-radius guard, HYG background stars, frame manifest
with clock "ONE FIXED COMPARISON" / "NO TIME PASSES"), spec_schema.py
(WellComparisonBodySpec, WellComparisonSpec, SubjectsSpec.well_comparison),
sim_core/bake.py dispatch, hud_overlay/cards.py well_comparison branch,
verify/verify_visibility.py (well_comparison row alias; ring-factor fix: the
bake writes `body_ring_outer_factor` (1.0, 1.0 — this film draws no rings) and
B0 uses it when present, falling back to _RING_OUTER_FACTOR otherwise, so the
2.15× Uranus ring extent no longer forces a needlessly wide shot),
blender_kit/templates/well_comparison.py, tests/test_well_comparison.py
(5 tests).

## Honest defects

- The scene band is thin with large empty starfield areas top and bottom.
  This is inherent to a wide row in portrait at a fixed distance; the hook,
  cards, labels and clock fill the top and bottom of the frame.
- Uranus's slope line is a short stub, easy to miss at full-frame size. Its
  shallowness is the point of the film, but a viewer has to look for it.
- The funnel grid arcs above Uranus read a bit like rings or a halo, and can
  be mistaken for rings at a glance. Uranus has real rings, but this film
  draws none — the arcs are the sheet grid, not rings.
- Earth's well reads as a shallow dimple and the depth difference (2.27 vs
  3.18) does not read strongly from the well shapes. The card numbers and
  the slope lines carry the comparison, not the funnels.
- The marker spheres at the surface points are barely visible — tiny gold
  dots on the bodies.
