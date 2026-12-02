# Phase 3 status report

**Date:** December 2, 2026  
**Branch:** `phase3` (branched from `phase2`)  
**Status:** Phase 3 exit gate **PASS** (Hydrogen Gate D verdict: **PASS WITH NOTES**, zero hard fails).

## Phase 3 exit gate results

| Check | Outcome | Measured output |
|---|---|---|
| Full `uv run pytest -v` suite (Phases 1, 2, and 3) | **PASS** | `25 passed in 22.14 s` (re-verified after final clean: see final check below). Covers `test_sim_core.py` (7), `test_catalogues.py` (3), `test_integrators.py` (3), `test_milkyway.py` (5), `test_hud.py` (4), `test_projection.py` (2), and `test_audio.py` (1). |
| Gate A (`verify/verify_spec.py`) | **PASS** | `films/same-stars-every-night/spec.yaml` and `SCRIPT.md` validated with 18/18 tracked HYG v4.4 stars resolved, 0 wording or em/en-dash violations, scale disclosure present, and HYG CC BY-SA 4.0 credit present. |
| Gate B1 (`verify/verify_truth.py`) | **PASS** | `780` frames (`0.0` to `+6,819,303.29 YR`), `energy_drift_max = 7.204e-10`, `angmom_drift_max = 7.493e-15`, `max_frame0_hyg_err_ly = 5.230e-12 ly`, `max_frame0_ref_err_ly = 0.0491 ly`. `bg_stars_hyg.npz` holds `892` HYG stars within `2,000 ly` (`absmag <= 1.5`, excluding tracked stars). |
| Gate B2 (`verify/verify_hud_bounds.py`, 780 frames) | **PASS** | `frames_checked = 780`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 1.932 px`. |
| Gate C/D (`verify/verify_film.py`) | **PASS** | Exits `0` on `films/same-stars-every-night/out/master.mp4` and `out/ig.mp4`: `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `780` frames, `26.0 s` (`duration_delta_sec = 0.0 s`), `moov_before_mdat = true`, post-AAC integrated loudness `-16.0 LUFS` (`LRA = 1.5 LU`), post-AAC true peak `-2.0 dBTP` (`<= -1.0 dBTP`), `frozen_pairs = 0`, `black_frames = 0`, `min_frame_diff = 0.60477`, `min_mean_luma = 9.117`. |
| Em-dash and en-dash sweep across tracked files | **PASS** | 0 em-dash (`U+2014`) or en-dash (`U+2013`) characters across all tracked Python, YAML, Markdown, and Makefile files. |

## Hydrogen audit verdict

- **Auditor:** Hydrogen (`flash_lite`, read-only single pass)
- **Inputs inspected:** `films/same-stars-every-night/out/gate_frames/gate_00.png` through `gate_14.png` (`15` full-resolution `1080x1920` PNG frames extracted from `master.mp4`), `spec.yaml`, `SCRIPT.md`, and `out/truth_summary.json` against `SIMULATION-RUBRIC.md` and `SIMULATION-VERIFICATION.md`.
- **Verdict:** **PASS WITH NOTES** (zero hard fails, zero blockers).
- **Summary:**
  1. Crisp `Play` typography across hook text (`This is why you see / the same stars every night.`), right-column docked labels, anti-aliased leader lines, marker dots, and bottom Star Clock (`NOW (+0 YR)` ramping to `+6,819,303 YR`), with zero bloom bleed and zero label overlap.
  2. Dual-platform safe zones (`1080x1920` Shorts and Reels margins) respected across all 15 frames, clearing the lower-right icon stack.
  3. Observatory Dark palette (D2) verified: deep `#05070B` black space, smooth round B-V stars, golden Sun ahead of its coral trajectory ribbon, dark Sgr A* core with golden photon ring, cyan wave reference curves, and clean dark gradients without compression blocking.
  4. Numeric distances verified across early (`gate_00.png`), middle (`gate_07.png`), and late (`gate_14.png`) frames against `truth_summary.json` (`Sirius 8.6 -> 11.5 -> 415.3 ly`, `Alpha Centauri 4.3 -> 20.6 -> 771.2 ly`, `Vega 25.0 -> 19.0 -> 370.6 ly`, `Arcturus 36.7 -> 88.5 -> 2,669 ly`, `Deneb 1,412 -> 1,409 -> 1,281 ly`).
  5. Note: Hydrogen noted only that `SCRIPT.md` uses standard markdown tables matching repository conventions, with full compliance on plain language, dataset credits, and scale disclosures.

## Finished pilot film paths and sizes

- **Master MP4:** `films/same-stars-every-night/out/master.mp4` (`28,683,321` bytes, `27.355 MB`, SHA-256 `64ee5a1b71e8ab0f27701177820da254315541c98130199f078890832ff6aa9e`)
- **Instagram MP4:** `films/same-stars-every-night/out/ig.mp4` (`14,363,345` bytes, `13.698 MB`, SHA-256 `5068135b016a75dda0b168cf942a8df2369f5c1de26144fb782a808e750957de`)
- **Mode:** Silent continuous loop (`mode: silent_sim`, no narration per D1; ready for JARVIS narration pass after Sai's visual sign-off).

## What was built

1. **`sim_core/milkyway.py` and `sim_core/bake.py`:**
   - `LocalGalacticFrame` (`r0_pc = 8200.0` on `+x`, `v_circ_kms = 230.0` along `+y`, vertical oscillation `z_amp_pc = 68.0`, `z_period_myr = 64.0`).
   - `load_hyg_slice` (stars within `2,000 ly`, pre-filtered by `absmag`, deterministic sort).
   - `CameraAnchorInterpolator` (spherical PCHIP spline + quintic target blending over named anchors).
   - `build_frame_manifest`, `write_frame_manifest`, `load_frame_manifest`, and `format_rate_label`.
   - `sim_core/bake.py` updated to emit `sun_past_gc_kpc`, `sun_past_scene_xyz`, `bg_stars_hyg.npz`, and `frame_manifest.json`.
2. **`blender_kit/templates/galactic_orbit.py`, `solar_orbit.py`, and `galaxy_builder.py`:**
   - Implemented the `solar_orbit` / `galactic_orbit` end-to-end Blender 5.3 scene builder and renderer (`BLENDER_EEVEE` Metal GPU + `AgX - High Contrast` + `Fog Glow`, `08:03.767` for 780 full frames).
   - Added `GeometryNodeSetShadeSmooth` and configurable `star_subdivisions` / `star_radius_scale` in `blender_kit/galaxy_builder.py` so close foreground stars stay smoothly round.
3. **`hud_overlay/` and `Makefile`:**
   - Updated `format_distance` in `hud_overlay/draw_hud.py` to format distances `>= 1,000 ly` as rounded integers with commas (`1,412 ly`).
   - Fixed `hud_overlay/layout_solver.py` in `right_column_docked` mode to preserve previous frame vertical ordering and avoid single-frame rank-swap slew jumps.
   - Added parallel `ProcessPoolExecutor` compositing and CLI `main()` (`--preview` and full MP4 encode) in `hud_overlay/composite.py`, wired into `Makefile` `preview`, `build`, and `verify`.
4. **Pilot film and tests:**
   - `films/same-stars-every-night/spec.yaml`, `SCRIPT.md`, and `GATE.md`.
   - `tests/test_milkyway.py` (5 unit and Gate A tests).

## Blocked items

None. Phase 4 has not been started, and nothing has been uploaded anywhere.
