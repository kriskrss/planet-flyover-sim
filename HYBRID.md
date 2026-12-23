# Generation hybrid pipeline (Rig v7 Phase 2 — Deprecated Scaffold)

> **Phase 0 status (Dec 22, 2026):** This `flow_pack` / `veo_api` manual-zip scaffold is scheduled for replacement in Phase 1 by a lean generated-video base + rig borderless counter/scale overlay route (`tools/gen_overlay.py` + `verify/verify_motion.py`). See [HYBRID-REPLACEMENT-PLAN.md](HYBRID-REPLACEMENT-PLAN.md) for the exact architecture and migration checklist. Kept in Phase 0 only because `Makefile:189-196` and gate-contract validators still reference it.

The rig owns 3D structure and motion. Generation restyles only the
wordless 3D pass. Cards and counters composite afterward. The AI
label is set in `upload_pack.json`. No stage posts anything.

## Spec block

```yaml
hybrid:
  enabled: true
  transport: flow_pack        # or veo_api
  style_preset: relativistic_plasma  # volumetric_gas | planetary_cinema
  protected_anchors: [Neptune, Uranus, Jupiter, Saturn]
  anchor_restore_alpha: 0.85
  guide_boost: true
  lobe_occupancy_min: 0.10
```

Typed in `sim_core/spec_schema.py` (`HybridSpec`, extra keys fail).
Proof specs: `ton618-kerr-strands-and-subrings`,
`four-moon-systems-polish-proof`, `cosmic-address-polish-proof`.
Since Dec 19, 2026 those three declare `hybrid.enabled: false`:
no generation restyle was run for their cuts, so the honest route
is rig_only with the Instagram AI label off. Declaring enabled
with no bound report blocked publish approval in the Mac stream
and claimed a restyle that never happened. Transport and style
parameters stay in the spec as the authored plan; re-enable only
in the same change that lands a bound hybrid_report.json from an
actual restyle composite of the exact master.

## Stages

1. `make hybrid-base SLUG=<slug>` needs `out/frames_3d/` from a
   render. Writes wordless `out/base_3d.mp4` (never `frames_comp`),
   first/last keyframes, and `out/subject_masks.npz`
   (`names`, `x_px`, `y_px`, `r_px`, `in_frame` per frame) from
   `screen_anchors.json`. `guide_boost` lifts faint translucent
   shells above the luma floor on the base pass only.
2. `make hybrid-restyle SLUG=<slug>`
   - `flow_pack`: writes `out/flow_pack/` plus `out/flow_pack.zip`
     with base clip, keyframes, masks, `prompt.txt`, and
     `shot_pack.json`. Upload to Flow by hand, export into
     `out/flow_pack/exports/`. No browser scraping.
   - `veo_api`: checks `budget_ledger.json` against
     `veo_credit_budget` and `veo_credits_per_clip`, writes
     `out/veo_request.json`, and spends nothing. Only a Python
     caller injecting an executor debits the ledger, after the
     clip returns.
3. `make hybrid-ingest SLUG=<slug>` normalizes Flow exports into
   `out/frames_restyled/` at exact resolution, fps, and frame count.
4. `make hybrid-build SLUG=<slug>` runs
   `verify/verify_hybrid_restyle.py`: frame/timing lock, Neptune
   Guard disc contrast at least 0.12 on protected anchors,
   envelope correlation at least 0.65, Fermi lobe occupancy at
   least 0.10, card-zone clean slate. A failed protected anchor
   gets a feathered 1.15 * r_px restore matte from `frames_3d`
   and is re-verified. Then `hud_overlay.composite
   --base-frames out/frames_restyled` draws cards after restyle,
   and `upload_pack.json` compiles with
   `generation_route: hybrid_restyle` and
   `instagram_ai_label: true`. The report is bound to the sha256
   of `spec.yaml` and the composited `out/master.mp4`
   (`hybrid_report/v1`); a skip-composite build leaves the master
   hash null. `publish_approved` stays false unless the bound
   named-gate record from `tools.gate_results` (run by
   `make build`/`make verify`) passes with zero waivers and this
   bound hybrid verification matches the current spec and master.
   The composite changes the master, so `make verify` must run
   after `hybrid-build` before anything is publish-approved.

## Checks run Dec 18, 2026

- Synthetic-frame tests: `tests/test_rig_v7_phase2.py`.
- Gate A (`verify.verify_spec`) passes on the three proof specs.
- Bake, truth, and visibility gates pass on the three proof specs.
- Preview renders and Flow restyles are Mac/Flow steps; none ran
  in this pass and nothing was posted.
