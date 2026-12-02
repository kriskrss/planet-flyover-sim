# Gate Report: same-stars-every-night

**Date:** December 2, 2026  
**Branch:** `phase3`  
**Template:** `solar_orbit` (`galactic_orbit` alias)  
**Mode:** `silent_sim` (26.0 s, 30 fps, 780 frames, 1080x1920, no narration per D1)  
**Overall Verdict:** **PASS WITH NOTES** (Hydrogen independent audit; zero hard fails)

## Per-Gate Summary

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| **Gate A** | `verify/verify_spec.py` + `SCRIPT.md` + Hydrogen wording/fact check | **PASS** | 18/18 stars resolved in HYG v4.4; 0 em/en dashes; 0 AI-slop/figurative hits; HYG CC BY-SA 4.0 credit and scale disclosure verified. |
| **Gate B1** | `verify/verify_truth.py` (`truth_frames.npz` + `truth_summary.json`) | **PASS** | `780` frames (`0.0` to `+6,819,303.29 YR`), `energy_drift_max = 7.204e-10`, `angmom_drift_max = 7.493e-15`, `max_frame0_hyg_err_ly = 5.230e-12 ly`, `max_frame0_ref_err_ly = 0.0491 ly`, SHA-256 verified (`27add909b880b948ebf1745228a5f9050533ab34582c2c0e53db5363943fca33`). |
| **Gate B2** | `verify/verify_hud_bounds.py` (100% of 780 frames) | **PASS** | `frames_checked = 780`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 1.932 px`. |
| **Gate C** | `verify/verify_film.py` (`master.mp4` + `ig.mp4` + `score.wav`) | **PASS** | `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `780` frames, `26.0 s` (`duration_delta_sec = 0.0 s`), `moov_before_mdat = true`, post-AAC integrated loudness `-16.0 LUFS` (`LRA = 1.5 LU`), post-AAC true peak `-2.0 dBTP` (`<= -1.0 dBTP`). |
| **Gate D** | Motion scan + 15-frame MP4 extraction + Hydrogen audit | **PASS WITH NOTES** | `frames_scanned = 780`, `frozen_pairs = 0`, `black_frames = 0`, `min_frame_diff = 0.60477`, `min_mean_luma = 9.117`. Hydrogen (`flash_lite`, read-only single pass) inspected `gate_00.png` through `gate_14.png` and returned **PASS WITH NOTES** (cosmetic note on standard markdown tables in `SCRIPT.md`; zero hard fails). |

## Finished Deliverables

| File | Size | SHA-256 |
|---|---|---|
| `films/same-stars-every-night/out/master.mp4` | `28,683,321` bytes (`27.355 MB`) | `64ee5a1b71e8ab0f27701177820da254315541c98130199f078890832ff6aa9e` |
| `films/same-stars-every-night/out/ig.mp4` | `14,363,345` bytes (`13.698 MB`) | `5068135b016a75dda0b168cf942a8df2369f5c1de26144fb782a808e750957de` |

## Hydrogen Spot Cross-Checks (`gate_00`, `gate_07`, `gate_14`)

- **`gate_00.png` (`0.2 s`, `+5 YR`, `HUMAN LIFETIME PACE 1 SEC = 25 YR`):** `Sirius 8.6 ly`, `Alpha Centauri 4.3 ly`, `Vega 25.0 ly`, `Arcturus 36.7 ly`, `Deneb 1,412 ly`.
- **`gate_07.png` (`13.0 s`, `+202,204 YR`, `STAR CLOCK 1 SEC = 61,200 YR`):** `Sirius 11.5 ly` (truth `11.52 ly`), `Alpha Centauri 20.6 ly` (truth `20.62 ly`), `Vega 19.0 ly` (truth `18.95 ly`), `Arcturus 88.5 ly` (truth `88.54 ly`), `Deneb 1,409 ly` (truth `1408.54 ly`).
- **`gate_14.png` (`25.8 s`, `+6,611,098 YR`, `STAR CLOCK 1 SEC = 1,248,100 YR`):** `Sirius 415.3 ly`, `Alpha Centauri 771.2 ly`, `Vega 370.6 ly`, `Arcturus 2,669 ly`, `Deneb 1,281 ly` (progressing smoothly toward `truth_summary.json` end frame `+6,819,303 YR`).
