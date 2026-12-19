# Rig v7

Rig v7 deep phases 1-4 integrated into `rig-v7` Dec 18, 2026
(visual bar, hybrid, Voyager/Venus, stacked ladders), from base
3d01e01. Plan: `~/workspace/documentation/101-rig-v7-plan-carbon.md`.
No posting; Mac full rebuild not yet run.

## Phase 1: visual bar V1-V7, wired

A film opts in with top-level `visual_bar: v7`. It may not carry
`look.occupancy_waiver_reason` (schema error). Pre-v7 films keep
the old gates (plan D9 Option A).

- `verify/visual_bar_v7.py` measures V1 occupancy 4.5-58% at
  u=0/.25/.50/.85, V2 thumbnail contrast >=0.22 and hero area
  >=8% (single disc or occupied group footprint), V3 internal
  structure, V4 emissive halo 0.035-0.220 with decaying profile,
  V5 p99.5 >=0.62 and white_frac <=6% for awe/emissive films,
  V6 disc contrast >=0.12 plus swarm-tint separation >=0.10,
  V7 Mach banding <=0.02, card WCAG >=4.5, adjacent-frame
  occupancy jump <=0.08. Unmeasured checks are errors.
- Wiring: preview and build/verify run it through
  `verify_visual_craft.build_v7_report`; the pixel gate runs the
  same report on the master. The runner renders the exact sample
  frames plus each adjacent frame for v7 previews.
- Anchor metadata (`visual_kind`, `emissive`, `featured`,
  `visual_radius_scale`, `swarm_color_hex`) is written by the
  runner into `screen_anchors.json`. Off-frame annuli skip that
  sample instead of scoring a fake 0.000; the bar must measure
  at another sampled u.
- Preview banding measures post-dither pixels
  (`preview_banding_luma`): preview PNGs are undithered by
  design and the master encode TPDF-dithers, so raw preview
  banding scored 0.23-0.80 on cosmic shells that ship at 0.0000.
- A declared `payoff_frame_zero` hook skips the u=0 temporal
  pair (designed hook cut); u=.25/.50/.85 pairs still gate.

## Shader and builder fixes

- TON 618 disc: `look.disc_strength` (default 1.1, range
  0.4-1.6) replaces the hardcoded 0.35; MRI strand shells are
  radial bands spinning at true Kerr omega ratios (inner >0.7,
  outer <0.35 of ISCO rate), base annulus 0.40x disc strength.
  The runner's undefined-`look` BH bug is fixed.
- Fermi Bubbles are volumetric: three nested noise-modulated
  shells per lobe with interior alpha, six helical filaments,
  Galactic-centre collar, eROSITA veil. `look.hybrid_guide_boost`
  (1.0-2.5) scales shell-core emission for guide passes.
- Dense spiral: local-group home Milky Way uses 24,000
  depth-sized particles on v7 films.
- Moon stack: central body must be a textured hero (flat fill
  raises), regular moons orbit outside 1.65x planet radius,
  swarm tint is the system colour mixed 72% toward white
  (Neptune Guard), bake records `central_body`. Schematic stack
  films light from the declared +X fallback instead of along
  the stack axis (night-side discs, V6 0.02-0.07 before).
- Nested cosmic shells: Milky Way shell anchor is the emissive
  hero (visual radius scale 4.5, geometric-mean drawn extent);
  the Sun marker is not featured there.

## Calibrator parity

`tools/calibrate_proofs.py` measures with per-frame gate exclude
boxes, non-HUD black/white/p99.5, post-dither banding, v7
targets (occupancy 8-46%, thumbnail contrast 0.28, p99.5 0.72,
white 3%) and a disc-strength knob for V5.

## DEM pinning: derive-mac, still UNPINNED

`tools/fetch_dem.py derive-mac` decimates a USGS GeoTIFF source
to the 2048x1024 product, derives the normal map or mosaic,
verifies written bytes under cap, installs atomically and pins
with `pin.derived` provenance. It never downloads implicitly
(`--source-file` or `--download-source`, large sources need
`--allow-large-source`). Manifest validation rejects UNPINNED
products without reason/direct URL and derived pins without
provenance. As of Dec 18, 2026 all six products remain honestly
UNPINNED; derive-mac has run `--dry-run` plus a synthetic-TIFF
unit test. Pinning still needs the Mac run. See
`data/DEM_SOURCES.md`.

## Proof films

TON 618, four-moon-systems and cosmic-address declare
`visual_bar: v7`; cosmic's occupancy waiver is removed.
Gate A, bake, truth, B0 visibility, A2 claims and HUD bounds
pass on the VM for all three. Preview proofs ran on the VM at
`--samples 1` (software EEVEE; Mac default is 16) and all three
pass visual craft V1-V7: TON occupancy 14.2/8.7/40.2/10.6%,
four-moons 16.8/19.6/22.1/6.8% with hero footprint 8.4%,
cosmic 50.7/28.4/13.8/4.8% with hero footprint 31.1%; banding
0.0000 and WCAG 13.6-13.7 on all three. Targeted tests: 106
passed across phase1/calibrator/cosmic/DEM/render-polish/
morphology/claims, plus 45 pixel-gate/gates/cosmic/calibrator.
No posting, no Mac full rebuild. Mac preview/build validation
at default samples and the DEM derive-mac pinning run remain
open.

## Phase 3: galactic Voyager and Venus flower

Phase 3 (galactic probes and synodic chords) is implemented on
branch rig-v7-p3: pinned Horizons escape states with citations,
adaptive Galactic integration with encounter refinement,
multiscale_handoff_v1 with camera target handoff, separation
counters, auto-scale Star Clock, log-ramp time-compression gate,
accumulating synodic chord web with conjunction cusps, mandala
shot with declared top-down reason, and relative-frame trails.
The two Voyager escape records are tracked in git as an exception
to the data/horizons_pinned/ ignore rule, so a fresh clone can
bake and test the proof spec. tools/pin_object.py --horizons-escape
refetches them.

Proof results, Dec 18, 2026, VM preview at 1 sample. Both specs
pass Gate A, bake, Gate B1 truth, Gate B0 visibility, Gate A2
claims with 0 errors and 0 warnings, Gate B3 hook, and visual
craft. Targeted tests: 85 passed (test_rig_v7_phase3,
test_shot_design_v6, test_repo_hygiene). Golden stills are not
created yet. Both specs carry a measured occupancy waiver.

voyager-1-and-2-billion-years: 9 preview frames. Frame 0
occupancy 3.10%, mid 1.71%, thumbnail occupancy 3.26%,
thumbnail contrast 0.836. Bake truth: end separation 51,300 ly
at year 999,999,995. Voyager 1 passes Gliese 445 at 1.931 ly in
year 44,594. Voyager 2 passes Ross 248 at 1.749 ly in year
42,224. Frame 0 separation counter reads 0.003 ly.

venus-earth-five-petal-flower: 7 preview frames. Frame 0
occupancy 2.39%, mid 23.29%, thumbnail occupancy 2.75%,
thumbnail contrast 0.384. Bake truth: 488 chords at a 6 day
interval, 8 Earth orbits, 13.004 Venus orbits, 5 inferior
conjunctions, resonance drift 0.94 days.

Local note: make preview stops at verify-data in this worktree
because two Devanagari and Telugu font files and one soundfont
are missing locally (52 of 55 pinned files ready). The preview
steps above ran the Makefile steps directly. No posting. No Mac
full rebuild.

## Phase 4 (branch `rig-v7-p4`)

Deep implementation, see `PHASE4-REPORT.md`: stacked solar
infographic with 9 anchor-locked HUD rows, vertical stack
builder, real planets/moons/nebulae ladder specs, nebula
builders that draw, range truth, disputed envelope, IC 1101
stellar sort with halo veil, side-by-side arc staging with
18-frame cross-dissolves. Seven proof films pass Gate A, bake,
Gate B0 and claims. No posting.

Remaining after integration: DEM pinning (derive-mac on the Mac),
Phase 5 batch calibration preview numbers, and the Mac
validation stream. Hybrid transport and visual bar wiring are
integrated from Phases 1-2.

## Integration result, Dec 18, 2026

Merged sequentially into `rig-v7`: p1 `032a310`, p2 `8df9556`,
p3 `c58bc01`, p4 `e77a00e`, from base `3d01e01`. Conflicts:
cosmic spec (Phase 1 waiver removal kept, Phase 2 hybrid block
added), `tools/gate_record.py` (sorted nested waiver scan plus
hybrid fields, visual_bar and computed publish approval),
`RIG-V7.md` (all phase sections kept, stale blocked/scaffold
headers dropped), `blender_kit/scene_runner.py` ladder anchors
(Phase 4 arc position/pos_fn plus Phase 1 visual meta).
Semantic conflicts fixed after merge: Voyager and Venus keep
their measured occupancy waivers and drop `visual_bar: v7`
until staging earns the V1 floor (frame-0 occupancy 3.1% and
2.4%); TON 618 reference beat card now carries its 40 to 66
billion Sun mass range per the Phase 4 card rule.

Gate A passes on all 12 proof films and on all 129 film specs.
Targeted tests per phase pass (see integration report); the
four phase test files together: 83 passed.

Batch calibration preview numbers (dry run, not applied):
measured from existing Phase 1/3 preview_comp frames with gate
exclude boxes. Cosmic occ0 50.6%, mid 13.7%, contrast 0.808,
banding 0.0000, solver fill 0.67 to 0.58 (predicted 38.0% /
10.3%). Four-moons 16.8% / 22.1%, contrast 0.886, no change.
TON 618 14.3% / 39.9%, contrast 0.957, no change. Venus
2.4% / 23.3%, contrast 0.384, fill capped at 0.72, shot
redesign needed for frame 0. Voyager 3.1% / 2.3%, contrast
0.836, fill capped and zoom 6.0 to 1.44 predicted, shot
redesign needed. The seven Phase 4 ladder/stacked proofs have
no preview frames yet (VM Blender OOM in Phase 4), so the
batch is incomplete and no calibration change was applied;
apply once after the Mac preview batch measures all 12.

DEM: all six products remain UNPINNED. `derive-mac --dry-run`
lists Mars 2 GB, Mercury 506 MB, Venus 65 MB, Moon 5.5 GB,
Europa 184 MB, Titan 7.8 MB sources. Pinning needs the Mac
run (USGS egress and multi-GB sources); it was not run in this
integration, so the honest state stays UNPINNED. No posting,
no Mac full rebuild.

## Publish-gate binding fix, Dec 18, 2026

`out/gate_results.json` previously had no writer in the pipeline,
and `compile_pack` accepted any seven truthy values under any
names plus any `hybrid_report.json` claiming
`verification.passed`. A forged `g0`..`g6` record with a one-byte
master compiled `publish_approved: true`.

Now `tools/gate_results.py` is the only writer, run by
`make build` and `make verify` (or `make gate-results`) after the
master exists. It executes the real verifier modules and records
seven named gates (`spec_a`, `truth_b1`, `visibility_b0`,
`claims_a2`, `hud_b2`, `film_cd`, `visual_craft`) with per-check
commands and return codes, bound to the sha256 of `spec.yaml` and
`out/master.mp4`. Conditional checks (claims, BH shadow, hook)
record `not_applicable` only where the spec cross-check agrees.
`compile_pack` recomputes both hashes and fails closed with
`publish_blockers` on arbitrary names, stale spec or master, a
copied record, or a failed check. The hybrid report is bound the
same way (`hybrid_report/v1`): `build_hybrid` stamps spec and
master hashes only after the restyle is composited into that
master, so an uncomposited or stale hybrid claim never approves.
Caption, AI-label and posting-operations rubric checks still run
at posting time; `publish_approved` covers the automated gates on
this exact master and spec with zero waivers. Binding is
integrity, not a signature: write access to `out/` plus copying
the exact schema and current hashes can still fabricate a record.
Tests: `tests/test_gate_binding.py` (forged, stale, copied,
conditional-skip, hybrid-unbound, writer run and failure-replaces-
pass, Makefile wiring).

## Voyager and Venus restaged to visual_bar v7, Dec 18, 2026

Both proof films now declare `visual_bar: v7` with no occupancy
waiver and pass preview visual craft (VM software EEVEE,
`--samples 1`; no Mac full rebuild, no posting).

Voyager (`voyager-1-and-2-billion-years`) opens tight on the Sun
(hero 1.45 units, fill 0.66) with both probes crossing the
foreground, then pulls back 9.5x to the Galactic frame. Occupancy
by sample u=0/0.25/0.5/0.85: 33.5% / 14.0% / 5.8% / 6.0%
(frame 0 was about 3.1% before). Probe markers are saturated
emissive discs in their declared colours instead of pale
star-surface discs, so Voyager 1 reads against the Sun limb (V6);
spacecraft anchor metadata is plasma, non-emissive, featured.

Venus (`venus-earth-five-petal-flower`) opens tight on the Sun
(hero 1.85 units, fill 0.68, Sun radius 1.15) and pulls back 3.6x
while tilting to the polar mandala; the mandala preset is now a
pullback (zoom floor 2.5, default 3.0) instead of push-pull.
Occupancy by sample: 19.8% / 14.7% / 10.1% / 6.2% (frame 0 was
about 2.4% before). The chord web is dimmer (spec alpha 0.02,
runner strength 0.38, 0.9 px target, slower age grade), planet
trails are 3.5 px, the relative-frame trail material is dimmer
(head 1.1, tail 0.3, alpha 0.20) and its scale is 0.58, which
moves the rosette loops out of the Sun halo annulus.

Shared: Sun gains a decaying halo shell (`make_halo_shell_material`,
1.6x radius, alpha `(1 - Facing)^2`, strength 0.095) so V4 halo
excess lands in band without buying occupancy with bloom. Golden
stills for both films are still missing; they are created on the
Mac from an approved master.

## Phase 5: Mac validation, Dec 18, 2026

DEM derive-mac pinned all six products (Titan, Europa, Mercury,
Mars, Moon in the first sequence; Venus rerun after rasterio
1.5.2 landed in the Mac venv). `fetch_dem status` and `verify`
exit 0. Manifest sha256
3ed87a8be0019511611a82255d327bd427fec9e8bf7e30a243157eba63165a6c.
Derived hashes: Mars bf11c955, Mercury 0020df5f, Venus 37cabb9e,
Europa b3f001d7, Moon 748b9d3d, Titan 229efac3 (full hashes in
`data/dem_manifest.json`).

Preview batch measured all 12 proof films. First calibration
apply broke Gate A on 7 specs: the solver ignored shot preset
fill bands and zoom floors. Solver now clamps to the preset
band (inset 0.005) and zoom floor x1.05; specs were reverted
and the corrected calibration applied once (7 films changed,
all capped by preset bands, shot redesign still needed for
galaxy/voyager/venus frame 0 and ladder occupancy). Also fixed:
black-hole ladder rungs fell through to
`build_galaxy("relativistic_shadow")` and crashed the preview.

One Mac validation build stream ran all 12 films with
gate-record/upload_pack per film. All 12 builds exit 2 (fail):
stacked B3 hook, ladders/galaxy/voyager/venus Gate A under the
first (invalid) calibration, black-holes golden SSIM plus mid
occupancy 2.7%, TON V7 banding 0.0776, four-moons and cosmic
visual craft. Masters exist for stacked, star, black-holes,
TON, four-moons, cosmic. Corrected-calibration previews pass
for moons, Venus, Voyager; planets 69.2%, nebulae 69.9%,
galaxy 2.1%/1.6%, cosmic V1 u=0.85 3.3% still fail.

Goldens created on the Mac for stacked, four-moon-systems and
cosmic-address; checks pass for those three, fail or missing
for the other nine. Full suite: 1400 passed, 6 failed,
3 skipped; all 6 failures reproduce on clean HEAD 3a92085.
No posting.

## Phase 5 fixes: batch shot redesign, Dec 19, 2026

All 12 proof films pass `make preview` on the Mac (default
samples) in one batch, and Gate A passes on the 12. Fixes for
the Dec 18 Mac failures: arc ladders get incoming spacing 0.80
with incoming-only -y depth recede (outgoing depth clipped
Gate B0's hero 92 frames; +y depth pushed the incoming star
rung to 91.7% occupancy), opaque ladders zoom 11.0 log cruise,
BH/galaxy stepped rung log, galaxy morphology glow shells with
phone-size points (2.1% to passing occupancy), BH disc tilt
34-20 deg in arc staging (mid occupancy 2.7% to 5.8% golden),
stacked B3 persistent-row alpha 1.0 plus 24 deg orbit (motion
13.96 px/s), vignette 0.05 on v7 films for TON banding, cosmic
local-group radius 14.0 (V1 u=0.85 3.3% to 4.8%), dense home
spiral honours caller count 12k with dimmer strengths (V4 halo
0.264 to 0.184), Fermi/eROSITA shells dimmed, Earth night
lights plus radius 0.42 (V6 contrast 0.076 to passing), cosmic
golden re-approved on the Mac. Range truth emits ranges for
star/BH ladder endpoints; Segue 2 diameter floor stays 0.002
so the dwarf is not inflated. VM preview of cosmic OOM-kills
in software EEVEE; Mac is the preview route for that film.
No posting.

## Mac stream batch fix, Dec 19, 2026 (head 085e148)

One sequential Mac stream built all 12 proof films: stacked,
planets, moons, nebulae and galaxy publish approved; star and BH
ladders failed only golden mid SSIM (0.6473 / 0.5121, floor 0.88);
the five visual_bar v7 films failed Mach banding (TON 0.0722,
four 0.1011, cosmic 0.077, voyager 0.1499, venus 0.0616, ceiling
0.02); TON/four/cosmic claimed hybrid with no bound report; four
carried a group-framing waiver. Full suite on the Mac: 1421
passed, 3 skipped.

Banding was frame-0 only: u=0.25/0.50/0.85 passed on all five,
and preview banding (post-dither PNG) read near zero because the
master encode discarded the grain on the intra frame. Holistic
preview-first batch: captured the first 150 composited frames of
all five films on the Mac and encoded variants before any
rebuild. CRF 14, aq-strength 1.30, mbtree=0, vignette 0 and
vignette 0.15 did not fix frame 0. Preset slow plus +-6 LSB
dither in the five v7 specs scored frame-0 banding 0.0007..0.0121
with no HUD exclude boxes (gate scores run lower) at about 1.2x
master size. Shipped: MASTER_PRESET slow (composite, Makefile,
compilation), dither schema cap 6.0, five v7 specs at 6.0, CRF
stays 15, vignette stays 0.05.

Four-moon waiver removed by reframing, not by editing the gate:
new preset group_stack_pullback_orbit (pullback_hold, orbit 75
deg) pulls back the full 1.58 zoom before the first open knot
and holds, so the stack spans 0.43 of frame height mid-film and
fits the open window; constant FOV 34 deg keeps apparent zoom
1.58 so late occupancy holds. Waiver count 0.

Hybrid route made honest: TON/four/cosmic are rig-only cuts, no
generation restyle was run, so their specs declare
hybrid.enabled false and the pack compiles generation_route
rig_only with the Instagram AI label off. Re-enable only with a
bound hybrid_report.json from an actual restyle composite.

Goldens: star/BH re-approved and planets/moons/nebulae/galaxy/
voyager/venus created on the Mac from passing masters in the
rebuild stream. No posting.

Mac rebuild stream Dec 19, 2026 (06:35-09:52 PST, head 3e03f01):
all five v7 films rebuilt, golden batch updated/created for nine
films, verify batch rc 0, collect shows all 12 proof films
publish_approved true, generation_route rig_only, Instagram AI
label false, zero blockers. Gate banding after fix: TON 0.0036,
four 0.0, cosmic 0.0013, voyager 0.0022, venus 0.0009 (ceiling
0.02). Master sizes 79.8-116.5 MB for the five. Full suite on
Mac: 1423 passed, 3 skipped. No posting.
