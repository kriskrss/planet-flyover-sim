# Rig v3

Built Dec 15, 2026. Plan by Carbon, implementation by JARVIS, review by Neon.
Decisions D1 to D10 at Carbon's recommended defaults.

## What changed

Phase 1, format engine:
- Spec v3: `schema_version: 3`, `packaging` with claims, `hook_opening`,
  `loop`, `variants`, `extends` series inheritance, `series_id`.
- `hud.format: five_cards_v1`: hook card at frame 0, three sparse beat
  cards with breathing gaps, Card 5 reference snapshot over live motion.
- Frame-0 trail pre-roll in the bake and scene runner.
- Direct-pipe compositor: RGB24 frames stream into ffmpeg, no PNG
  intermediates. Instagram copy skips re-encode when master is under 80 MB.
- Gate A2 claim check: `verify/verify_claims.py`, `make verify-claims`.
- Edits cue sidecar and telemetry manifest on every v3 bake.
- `tools/bootstrap_data.py`, `make bootstrap-data`, `make verify-data`.
  Galaxy disk checksum repaired to the shipped file.

Phase 2, hook and length:
- `sim_core/loop_solver.py`: periodic spline, hook epoch, synodic period.
- Gate B3: `verify/verify_hook_and_loop.py`.
- `sim_core/variants.py`: one bake, 30/45/60 second packages in
  `out/<dur>s/`, stride plan for 60 to 30 plate reuse.

Phase 3, cosmic zoom:
- `sim_core/multiscale.py`: log-shell map across 16 orders of magnitude,
  span readout, scale-window fades, home pin label handoff.
- Cosmic structure actors: heliosphere shell, galactic structure
  (Radcliffe Wave, Fermi Bubbles), Local Group field, Cosmic Web
  filament. Pinned data in `data/cosmic_structures_pinned.json`.
  D7 disclosure enforced in SCRIPT.md by Gate A.

Phase 4, scale journeys:
- `data/scale_ladders_pinned.json`: 12 galaxies, 12 black holes, 12 stars,
  ranges kept as ranges.
- `sim_core/scale_journey.py`, morphology builders in
  `blender_kit/morphology.py`.

Phase 5, news pegs and franchises:
- `sim_core/trajectory.py`: universal conic solver, hyperbolic included,
  pinned Horizons table interpolation.
- `tools/pin_object.py`, `tools/new_peg.py`, curve cloud and fov frame
  actors, four series bases in `series/`.

Phase 6, black hole truth:
- `verify/verify_bh_shadow.py`: horizon, shadow at 2.598 r_s, ISCO,
  comparison rings. `tools/solve_camera.py` framing solver.

Phase 7, debt and batch:
- Legacy v1 cards split into `hud_overlay/legacy_v1_cards.py`.
  `hud_overlay/cards.py` re-exports them.
- `tools/run_slate_variants.py` batch runner with dry-run and report.
- Repo hygiene tests: no tracked file over 2 MB, no masters, no secrets.

## Proof films

Seven v3 specs in `films/`: voyager-light-day-v3, dart-dimorphos-loop-v3,
our-cosmic-address-fermi-bubbles, galaxy-sizes-segue2-to-ic1101,
probes-mercury-parker-messenger, black-holes-bh1-to-ton618,
earth-in-the-cosmic-web. Each passes Gate A and Gate A2 after bake.

## Rules that did not change

Truth numbers come from the bake or pinned catalogue records.
Display scaling is declared in the spec and disclosed in SCRIPT.md.
Large data and rendered masters stay out of git.

## Production clearance, Dec 15, 2026

Spark review BLOCKED at 3021e4a, re-review BLOCKED twice on narrowing items, final items fixed and re-previewed. Mac suite 702 passed. All seven proof previews pass Gate A, A2, B0, B2, B3. Voyager full build passed Gate C/D, master 5,323,766 bytes.

Deferred to first use, written down: pinned catalogue contradictions (SMC, Fornax, M87 sizes across files, termination shock range vs Voyager 2 crossing), stale preview_3d frames compositing as current, Gate B2 not measuring label/pin boxes, runner radii computed inline (formula test-pinned to scale_journey_radii), dead inner_scale spec field.
