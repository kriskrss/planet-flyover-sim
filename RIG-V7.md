# Rig v7

Spark BLOCKED Dec 18. Do not merge. Remaining: full Phase 1, 2
and 4 wiring, DEM pinning, hybrid transport, visual bar wiring,
batch calibration, validation stream.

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
