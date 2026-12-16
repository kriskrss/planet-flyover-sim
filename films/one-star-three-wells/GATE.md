# GATE.md — One Star, Three Wells: Our Sun's Real Ending

**Slug:** `one-star-three-wells`
**Film:** Sim 20 of the Brief 46 slate (gravity-sheet films 18–20, the last sim in the slate)
**Date:** 2026-12-09
**Mode:** silent_sim, 30.0 s, 30 fps, 1080x1920
**Master:** films/one-star-three-wells/out/master.mp4
**File:** 13,698,296 bytes
**SHA-256:** 485ce16423561ad3288ec7d1d106f2a130ba20b8189b50e52e8e8586464af429
**IG cut:** films/one-star-three-wells/out/ig.mp4 — 7,923,993 bytes,
SHA-256 f01c9e50189e75897e062271a2a389bcc90c3fcf52b5357f8e3e9203f9477adb

## Gate verdicts

- **Gate A (spec): PASS, 0 errors.**
- **Gate B1 (truth): PASS.** verify_truth 0 errors. Energy/angular-momentum
  drift 0.0 — the film computes constants, not a time integration, so per the
  sim 13 precedent the gate enforces hard checks on the quantities the film
  actually prints (well depths, masses, radii, escape speeds, orbit radii).
- **Gate B0 (visibility): PASS.** 0 clipped, 0 occluded, min hero diameter
  88.01 px, fov_x 37.3°.
- **Gate B2 (HUD overlap): PASS.** 900 frames, 0 overlaps, 0 safe-zone
  violations, 0 behind-cam labels, min box gap 38.16 px, max slew 10.0 px.
- **Score: −16.0 LUFS, LRA 1.6, TP −1.3 dBTP.**
- **Gate C (render): PASS.** 900 frames in Blender 5.3.0. Gate frames 00,
  05, 08, 11, 14 viewed by eye: the three stages morph in order, the cards,
  docked label, clock and slope line agree on the stage at every frame, the
  red giant fills the frame at its peak, and the final frame holds the white
  dwarf's bright white-hot disc centred at the bottom of its shaft with the
  71.9° slope line running up-right from it and Jupiter's ring arcing
  around it.
- **Gate D (film): PASS.** verify_film 0 errors, 0 warnings. 30.000 s,
  1080x1920, 30 fps, H.264 High, AAC, moov before mdat. Loudness −16.0 LUFS,
  TP −1.3 dBTP. Motion scan 900 frames: 0 frozen pairs, 0 black frames,
  min frame diff 0.00467, min mean luma 32.481.
- **Full test suite: 302 passed / 0 failed** (296 baseline + 6 new
  one-star-three-wells tests).

## Bake numbers (measured, printed on screen)

Truth summary: truth_frames.npz, 44,183 bytes,
SHA-256 8f8a56fe008ef6c4486781fec2fd5de1d85d76a07113db8e2bd3576cda78213d.

| Quantity | Sun today | Red giant peak | White dwarf |
|---|---|---|---|
| Mass | 1.00 solar | 0.67 solar | 0.54 solar |
| Radius | 695,700 km | 178,099,200 km (256 solar radii) | 9,000 km (1.41 Earth widths) |
| Escape speed | 617.68 km/s | 31.60 km/s | 3,990.74 km/s |
| Well depth (ladder_depth units) | 8.05 | 3.75 | 10.75 |
| Slope at surface | 59.8° | 12.0° | 71.9° |
| Surface pull (g) | 274.2 m/s² | 0.0028 m/s² | 884,800 m/s² |
| Density | 1.41 g/cm³ | — | 352,000 g/cm³ |
| Drawn radius | 1.2 units | 4.5 units | 0.9 units |

Mass lost 46%. Escape ratio white dwarf / today 6.46. Depth gap
white dwarf − today 2.70 units. Jupiter's orbit: 5.20 → 7.77 → 9.63 AU
(1.85× wider). Stage schedule: today holds 0–8 s, transition 8–12 s,
red giant holds 12–18 s, transition 18–22 s, white dwarf holds 22–30 s.
Orbit ring radii 5.00 → 7.47 → 9.26 units; rim 10.0 units. Camera:
wide distance 40, plunge distance 11 at 78° elevation.

Sources: Schröder & Connon Smith 2008, MNRAS 386, 155; Kalirai et al.
2008, ApJ 676, 594; NASA Planetary Fact Sheet (Sun).

## Scale note (brief vs rig)

The brief's "fixed funnel depths per body" list — Moon 0.5, Earth 1.0,
Jupiter 1.8, Sun 2.7, Betelgeuse 3.0, R136a1 3.4, Sagittarius A* 4.7,
M87* 5.7, TON 618 6.0 in units of body width — is the generation-prompt
scale for the AI-generated funnel films, not the rig's units. The film's
depths are ladder_depth units from the bake, Sun today 8.05, red giant
3.75, white dwarf 10.75, the same map the well-ladder uses.

The white dwarf's drawn radius (0.9 units) is Earth-sized on screen:
at true relative size against the red giant it would be invisible. The
printed radius, mass and escape speed are exact. The red giant's disc
is drawn at 4.5 units; its true radius is 256 solar radii, so it is
drawn far smaller than true scale against the sheet — the printed
numbers are exact.

## Staging fixes applied this build

1. The well_comparison template was static — wells never moved. New
   `stages` support: `WellComparisonStageSpec` + `stages` / `orbit_ring_*`
   on WellComparisonSpec (spec_schema.py); stage rows, hard-check
   windows, story checks, per-frame interpolation (depth, drawn radius,
   slope line, ring radius/height, disc colour, label text) and per-frame
   clock text in the bake (well_comparison.py); per-frame sheet-vertex +
   grid-ribbon updates, body scaling + material swap, slope-line
   re-seating, cyan orbit-ring annulus in the Blender template
   (blender_kit/templates/well_comparison.py); stage-aware HUD cards
   (hud_overlay/cards.py); `funnel_z` / `funnel_slope` now accept
   per-frame arrays (well_comparison_math.py).
2. First camera pass (plunge distance 13, elevation 66°) hid the white
   dwarf disc behind the near funnel rim at frame 0809 (27 s) — only the
   slope line and label showed. Fix: plunge steepened to distance 11,
   elevation 78°, wide stops raised to 36–38° elevation; re-preview
   confirmed the white dwarf reads as a bright white-hot ball at the
   bottom of its shaft at 27 s with the ring arcing around it.
3. First gate-frame eye-check found the docked label, the clock and the
   card naming different stages for about 2 s at each transition
   midpoint: the label and clock switched stage when the morph passed
   its midpoint, while the card switched at the hold start. Fix: the
   label, the clock and the disc colour now switch stage at the hold
   starts, like the cards. The film was rebuilt and re-verified after
   the fix; a test pins the label at 10 s ("SUN TODAY") and 20 s
   ("RED GIANT PEAK").
4. Two failures found by the tests and fixed along the way:
   `funnel_z` / `funnel_slope` rejected array depth/eps (TypeError) —
   fixed by broadcasting; the template/truth-keys test failed because
   stage keys read via `truth[...]` were unguarded — fixed by guarding
   every stage key with a literal `in` check. The smoothness threshold
   was corrected twice (0.05 → 0.08 → 0.12) because the second
   transition moves 7.0 units over 4 s (peak step ~0.088/frame).
5. Lesson recorded in spec.yaml: the template's render loop skips
   existing PNGs unless forced — a re-preview after a camera change
   must delete out/preview_3d and out/preview_comp first, or it reuses
   stale frames (this burned one preview cycle).

## New code

- `sim_core/spec_schema.py`: `WellComparisonStageSpec` + `stages` /
  `orbit_ring_*` on WellComparisonSpec.
- `sim_core/well_comparison.py`: staged bake — stage rows, hard-check
  windows, story checks, per-frame interpolation and per-frame clock.
- `sim_core/well_comparison_math.py`: `funnel_z` / `funnel_slope`
  accept per-frame arrays.
- `blender_kit/templates/well_comparison.py`: per-frame sheet-vertex +
  grid-ribbon updates, body scaling + material swap, slope-line
  re-seating, cyan orbit-ring annulus.
- `hud_overlay/cards.py`: stage-aware well_comparison cards.
- `tests/test_one_star_three_wells.py` (6 tests): body stats, depths and
  slopes, array funnel functions, bake end to end (including the
  hold-start label switch), B0 visibility, smoothness.

## Honest defects

- During the plunge's middle frames (around t = 22–26 s) the white dwarf
  disc is not yet visible: the camera is still descending into the shaft
  and the docked label points at empty sheet. By about 26 s the disc
  appears, and the final frame holds it bright and centred at the bottom
  of its shaft.
- At the red giant peak the disc fills so much of the frame that its
  lower half is cut by the sheet edge and the slope line is mostly
  hidden behind the disc; only a short gold tip shows. The card carries
  the 12.0° slope number.
- The red giant's disc is a flat pale-pink dome, not a textured star:
  the sphere sits with its lower half inside its funnel's lowest point,
  so only the upper hemisphere shows, and the same dome read applies to
  today's Sun (small pale disc) and the white dwarf (bright white-hot
  ball).
- The stage morphs are smooth but slow: the funnel visibly breathes
  between holds, and a viewer watching the sheet alone may not feel the
  4 s transitions as events — the cards, the clock and the disc colour
  carry the stage change.
- The scene band is thin with large empty starfield areas top and bottom
  in the wide shots. This is inherent to a wide sheet in portrait at a
  fixed distance; the hook, cards, labels and clock fill the top and
  bottom of the frame.
- Jupiter's cyan ring reads clearly in the wide shots, but during the
  plunge it is a thick arc crossing the lower frame and can be mistaken
  for a sheet edge at a glance. No planet is drawn on the ring; the ring
  marks Jupiter's orbit widening 1.85×.
- The white dwarf's slope line (71.9°) passes in front of the disc's
  upper right in the final frames — correct by construction (the tangent
  line at the surface), but it reads as a bar across the ball.
- The plunge frames are dark (minimum mean luma 32.5) — the sheet
  interior is near-black with the grid lines carrying the frame.
  Nothing is fully black (0 black frames).
