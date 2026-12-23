# Hybrid Pipeline Replacement Plan (Phase 0 -> Phase 1)

_Status: Plan only (Phase 0 deletion pass, Dec 22, 2026). Do not build in Phase 0._
_Source: Carbon rig review 2026-12-22, Section 6B._

## Why replace `tools/hybrid_restyle.py` + `verify/verify_hybrid_restyle.py`

1. **Zero adoption (`0/129` specs):** Every film spec in `films/*/spec.yaml` declares `hybrid.enabled: false` (or omits `hybrid`). No live film has ever shipped through `hybrid_restyle`.
2. **Unfinished transport (`~1,006 LOC` scaffold):** `flow_pack` requires manual zip export/import, and `veo_api` has no production executor wired (`budget_ledger.json` check only).
3. **Quality-degrading ingest/matte mechanics:** The current scaffold uses `tpad` frame cloning to stretch short clips, crops mismatched aspect ratios, and pastes feathered sticker mattes back over generated frames—degrading visual fidelity and risking frozen tail frames.
4. **Misaligned with Dec 22 narrated format:** Instead of rendering a full 3D EEVEE pass, restyling it through a manual zip round-trip, and stamping five-card panels over it, the winning route lets generated video (Muse / Veo / Flow) own organic, surface, or catastrophe shots and lets the rig composite clean, borderless physics counters and scale bars on top.

## Why kept during Phase 0

Dependency grep during Phase 0 proved active Makefile and gate-contract callers:
- `Makefile:189-196` defines `hybrid-base`, `hybrid-restyle`, `hybrid-ingest`, and `hybrid-build`, each invoking `python -m tools.hybrid_restyle`.
- `tools/hybrid_restyle.py:496,532` imports `verify.verify_hybrid_restyle`.
- `tools/gate_record.py:66-114` and `tools/gate_results.py:216-243` validate `hybrid_report.json` (`hybrid_report/v1`) and `generation_route == "hybrid_restyle"`.
- `sim_core/spec_schema.py` defines `HybridSpec`, referenced by three proof specs (`hybrid.enabled: false`).

Under Phase 0's zero-broken-live-caller rule, `tools/hybrid_restyle.py` and `verify/verify_hybrid_restyle.py` remain untouched until the replacement below lands and those callers migrate in Phase 1.

## Target Architecture (Phase 1)

Replace the 1,006-line `flow_pack`/`veo_api` restyle scaffold with two lean, strict modules:

### 1. `tools/gen_overlay.py` (~200 LOC)
Single-stage compositor that takes an externally generated base MP4 (from Muse / Veo / Flow) plus a rig `spec.yaml` + `truth_frames.npz` and produces `out/master.mp4` + `out/ig.mp4` + a hash-bound overlay report.

Hard contract requirements:
- **Aspect-matched ingest:** Probe the input MP4 with `ffprobe`. Require exact target aspect ratio (`9:16` / `1080x1920`, or declared spec resolution) within tolerance (`<= 0.5%` aspect delta). Refuse silent cropping, pillarbox padding, or non-uniform stretching.
- **No `tpad` frame cloning:** Never use ffmpeg `tpad` (or frame duplication) to pad a short generated clip to the spec duration.
- **Fail loud on length / frame-count mismatch:** Compare decoded duration and frame count against `spec.duration_sec` and `spec.fps`. If the generated base clip is shorter than required (or frame count disagrees beyond `+-1` frame at target fps), exit non-zero with a clear diagnostic naming exact expected vs actual duration/frames. Explicit trim (`--trim-to-spec`) may be allowed only when the base clip is *longer* than the spec duration; never pad short clips.
- **Borderless counter & scale overlay only:** Composite crisp tabular-numeral physics counters, live scale bars, and optional minimal tracked labels directly in float32 over the base video frames using `truth_frames.npz` timestamps (`t_yr`, `t_sec`, live physical readouts). No `five_cards_v1` rounded-rect textbox panels (per Carbon 6A Rule 1).
- **Honest AI provenance:** Set `generation_route: "gen_overlay"` and `instagram_ai_label: true` (plus `youtube_ai_synthetic_scene: true`) in `upload_pack.json`, bound to SHA-256 of `spec.yaml`, input base MP4, and composited `out/master.mp4`.

### 2. `verify/verify_motion.py`
Dedicated verifier for generated-base + rig-overlay masters:
- **Zero frozen / cloned frames:** Dense inter-frame pixel-diff scan asserting zero frozen frame pairs (catches accidental `tpad` or stalled generation output).
- **Duration & frame-rate lock:** Verifies `master.mp4` exact frame count, constant target fps, and audio/video duration sync (`<= 0.04 s`).
- **Safe-zone & legibility check on borderless overlays:** Asserts counters/scale bars stay within the dual-platform `1080x1920` safe zone and maintain local contrast against the underlying generated footage.
- **Hash-bound report:** Emits `out/gen_overlay_report.json` (`gen_overlay_report/v1`) bound to `spec_sha256`, `base_mp4_sha256`, and `master_sha256` for `tools/gate_record.py` and `tools/gate_results.py`.

## Migration & Deletion Checklist (Phase 1)

Execute in one atomic Phase 1 PR:
1. Implement `tools/gen_overlay.py` and `verify/verify_motion.py` with unit + synthetic MP4 tests (including fail-loud tests for short clip, aspect mismatch, and frozen frames).
2. Update `tools/gate_results.py` and `tools/gate_record.py` to validate `gen_overlay_report/v1` and accept `generation_route == "gen_overlay"`.
3. Replace `Makefile` targets `hybrid-base`, `hybrid-restyle`, `hybrid-ingest`, `hybrid-build` with `gen-overlay` and `verify-motion`.
4. Migrate or remove `HybridSpec` fields in `sim_core/spec_schema.py` (and update the 3 proof specs whose `hybrid.enabled: false` blocks reference `flow_pack`/`veo_api`).
5. Delete `tools/hybrid_restyle.py`, `verify/verify_hybrid_restyle.py`, `tests/test_rig_v7_phase2.py`, and retire `HYBRID.md` (linking the new `gen_overlay` docs).
6. Run full `pytest -q -p no:cacheprovider` and confirm zero references to `hybrid_restyle` remain.
