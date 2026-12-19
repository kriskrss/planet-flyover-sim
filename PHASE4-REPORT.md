# Rig v7 Phase 4 report

Branch `rig-v7-p4`, based on `rig-v7` at `3d01e01`. Plan:
`~/workspace/documentation/101-rig-v7-plan-carbon.md` Phase 4.
No posting. Proof films are buildable specs with Gate A, bake,
Gate B0 and claims checks; preview stills render locally under
software EEVEE.

## What was built

Stacked solar infographic:

- `vertical_solar_stack` layout: Sun limb cap plus Mercury to
  Neptune down the left column, one shared spin clock
  (1 sec = 6 hours), IAU 2018 periods and tilts, log-compressed
  drawn radii disclosed in the script.
- `stacked_infographic_v1` HUD: 9 persistent fact rows locked to
  screen anchors, leader ticks, Play Bold name plus Play Regular
  fact, progressive highlight sweep. Rows end at x 890 so the
  Reels icon stack stays clear below y 920. Anchor lock, safe
  zone and row overlap check in Gate B2; WCAG row contrast in
  the pixel gate.
- `vertical_stack_infographic` shot preset: body column at
  x_u 0.24, span inside the safe zone, slow drift.

Scale ladders:

- Real specs and scripts for planets (12 rungs), moons (12) and
  nebulae (9). The old copies of the star ladder are gone.
- Nebula builders draw: planetary shells with central white
  dwarf, O III core, H-alpha shell and cometary knots; Crab
  supernova remnant filament web with pulsar centre; H II
  complexes with layered emission clouds, OB cluster and dark
  dust pillars.
- Range truth: range rungs emit `{"min", "max"}` in truth, never
  a bare midpoint. TON 618 mass 40 to 66 billion Suns, shadow
  24 to 39 light-days. Stephenson 2-18 radius 1,900 to 2,150
  Suns, disputed, with a dashed envelope at the high bound over
  a solid low-bound body. WOH G64 is the largest confirmed red
  supergiant in the ladder. Kepler-22b and Crab Pulsar ranges
  keep range wording on cards.
- IC 1101 sorts by stellar diameter, 400,000 to 550,000 ly,
  midpoint 475,000 ly. The 2 to 4 million ly cD halo draws as a
  separate faint veil. The old 3 million ly halo midpoint is a
  logged rejected value. ESO 383-76 and NGC 6872 Condor sort
  after IC 1101 by stellar diameter.
- Side-by-side arc staging: adjacent rungs stand left and right
  on a shallow horizon arc, baked per frame, with 18-frame
  material cross-dissolves instead of 1-frame hide pops.
  Concentric staging stays the default for legacy films.

Catalogue: counts, sort order, one home rung, citations, display
units, range validity, disputed citations, nebula classes and
IC 1101 invariants checked in
`tools/check_catalogue_consistency.py`. Checksum updated.

## Proof films

- `solar-system-stacked-infographic`
- `scale-ladder-planets`
- `scale-ladder-moons`
- `scale-ladder-nebulae`
- `star-types-ladder`
- `black-holes-bh1-to-ton618`
- `galaxy-sizes-segue2-to-ic1101`

Gate A, bake, truth, Gate B0 visibility and claims pass for all
seven. BH shadow verifier passes on the black-hole ladder.
Catalogue consistency passes. Targeted tests
(`test_rig_v7_phase4.py`, `test_shot_design_v6.py`): 67 passed.

Preview-driven fixes (software EEVEE stills, samples 1):

- Stacked preview showed half-dark planet faces, Jupiter and
  Saturn globes overlapping, and a white Sun. Stack sun vector
  now points toward the camera (-Y), display radii shrank so
  adjacent globes and Saturn's ring clear the 1.0-unit row
  step, and the Sun draws with corona at lower strength.
- Planets hook frame showed Pluto's disc swallowing Ceres:
  arc spacing was 0.31 of the pair-radii sum. Incoming
  neighbours now stand at 0.55 of the pair sum (centre clears
  the active disc), outgoing rungs compress to 0.42 so the
  first rung stays unclipped through its Gate B0 window.
  Regression tests pin both.

## Caveats

- `make preview` verify-data leg fails in this VM: two Indic
  fonts are missing from the pinned data in the main checkout
  too. Catalogue consistency passes. Preview steps ran directly.
- Local preview renders use software EEVEE and run slow. Mac
  validation belongs to Phase 5 batch calibration.
- Preview evidence this pass: pre-fix stacked frames (0, 60,
  486) and planets frame 0 drove the fixes above; post-fix
  planets frame 0 renders with Ceres clear and Pluto's crescent
  beside it. Post-fix stacked, moons and nebulae stills did
  not render in this VM: Blender was OOM-killed repeatedly
  while other phase branches rendered in parallel (8 GB VM,
  libEGL had to be installed from the apt cache first).
  Phase 5 batch preview on the Mac must re-render all seven
  proof films and run visual craft before any posting.
- Nothing was posted.
