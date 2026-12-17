# Holistic proof calibration (Dec 17, 2026)

Sai direction, verbatim: "okay, take a step back and figure out a
holistic fix instead of so many iterations".

## Diagnosis

The loop that burned Dec 16-17: one film fails one gate value on a
full Mac rebuild (1-2 h), one spec number is nudged by hand, the
film rebuilds alone, the next value fails. The full render was being
used as the measuring instrument. Preview and gate frames already
carry every pixel metric the hard gates use, and the two gated
frames have two independent knobs: fill_frac sets frame 0 distance
(area scales fill^2), zoom_ratio moves mid-film only (area scales
near 1/zoom on hyperbolic skims). Hand iteration also double-counts:
TON 618 was measured at zoom 7, a zoom 9 fix landed, and any solver
reading current spec against old metrics would propose zoom 14.45.

## The fix: tools/calibrate_proofs.py

1. Measure every proof film first, from preview_comp / gate_frames
   copies (`--frames-root`) or metrics harvested from gate logs
   (`--metrics`, with `measured_spec` pinning the spec values the
   metrics were taken at).
2. Solve all spec changes in one batch against margin targets inside
   the unchanged gate bands: occupancy 7-50% (gate 4.5-58%),
   thumbnail contrast >= 0.20 (gate 0.15), banding <= 0.012
   (gate 0.02). Aim points: 42% pulling down, 12% pushing up.
3. Banding order: vignette down first (terrace source), dither up
   to the 4.0 schema cap second. Contrast shortfalls are notes, not
   ambient raises; the lighting contract stays.
4. `--apply` writes fill/zoom/vignette/dither into spec.yaml files
   preserving comments. Dry run is the default.
5. Then ONE Mac validation stream for all remaining films, suite,
   golden stills, merge. No single-film full rebuilds for gate
   values again; preview re-measure is the iteration step.

Make target: `make calibrate METRICS=<json>` or
`make calibrate FRAMES=<dir>`, add `APPLY=1` to write.

## Calibration table, remaining films (Dec 17, 2026 Mac data)

| Film | occ0 | occ mid | contrast | banding | Change | Predicted mid |
|---|---|---|---|---|---|---|
| ton618-kerr-strands-and-subrings | 15.4% | 67.4% | 0.937 | 0.0034 | zoom 7.0 -> 11.24 | 42.0% |
| three-body-bh-ns-wd-tidal-stream | 14.4% | 7.1% | 0.973 | 0.0191 | none | 7.1% |

Notes:
- TON 618 metrics measured at fill 0.52 / zoom 7.0. Coordinator
  already landed zoom 9.0 (4fceb3a), predicted mid about 52.4%,
  inside the gate but above the 50% margin target. Zoom 11.24
  supersedes it for margin; either passes the gate on the model,
  11.24 survives preview-to-master drift.
- Three-body latest Mac rebuild passed every gate (occupancy
  14.4/7.1, banding 0.0191). Banding sits over the 0.012 margin
  target with vignette 0.05 and dither at cap already; no
  calibration change. Watch it in the validation stream; a repeat
  over 0.02 needs a look change, not another nudge.
- The other 9 stream films passed; no changes.

## Coordinator merge steps

Branch `holistic-calibration` in worktree
`~/workspace/planet-flyover-sim-holistic`, based on rig-v6 4fceb3a.
Files: tools/calibrate_proofs.py, tests/test_calibrate_proofs.py,
Makefile calibrate target, this doc. No spec changes, no gate
threshold changes, so Spark CLEAR at 9510e51 stands (tooling only;
narrow Spark re-check only if gate code changes later).

1. In the rig-v6 tree: `git fetch` the worktree branch or
   `git cherry-pick <holistic-calibration head>`.
2. Decide TON 618 zoom: keep 9.0 or take solver 11.24 for margin.
   If taking it, run the calibrator with the metrics above and
   APPLY=1 so the change is recorded by the tool, not by hand.
3. Preview-measure every remaining film once
   (`make preview SLUG=...`, harvest gate frames), run
   `make calibrate FRAMES=...` dry, apply batch if anything moves.
4. One Mac validation stream: remaining proofs, full suite,
   golden stills, merge main, deliver proofs. No posting.
