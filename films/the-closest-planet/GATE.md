# Gate Report: the-closest-planet

**Date:** December 4, 2026
**Template:** `nearest_neighbor` (new template and bake module, this film)
**Mode:** `silent_sim` (30.0 s, 30 fps, 900 frames, 1080x1920, no narration per D1)
**Overall Verdict:** **PASS WITH NOTES** (zero hard fails)

## Per-Gate Summary

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| **Gate A** | `verify/verify_spec.py` + `SCRIPT.md` | **PASS** | 8/8 planets resolved in JPL DE421; 0 em/en dashes; 0 AI-slop hits; NASA/JPL credit, HYG CC BY-SA 4.0 credit, and scale disclosure verified. |
| **Gate B1** | `verify/verify_truth.py` | **PASS** | 900 frames, 7,306 daily samples (20 years from 1 January 2026), `energy_drift_max = 1.30e-9`, `angmom_drift_max = 1.04e-14`, truth SHA-256 verified. |
| **Gate B2** | `verify/verify_hud_bounds.py` (100% of 900 frames) | **PASS** | `frames_checked = 900`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 10.018 px`. |
| **Gate C** | `verify/verify_film.py` (`master.mp4` + `ig.mp4`) | **PASS** | `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `900` frames, `30.0 s`, `moov_before_mdat = true`, post-AAC loudness `-16.0 LUFS`, true peak `-1.3 dBTP`. Counter panel applied to all 900 frames from `share_pct_frame` truth. |
| **Gate D** | Motion scan + 15-frame MP4 extraction + visual gate of the 4 preview frames | **PASS WITH NOTES** | `frozen_pairs = 0`, `black_frames = 0`. Preview frames gated by eye at 0%, 25%, 60%, 90%: tether bright and on the correct planet, counters inside the safe zone, no label overlap, hook readable. |

## Truth results (day by day count, 7,306 days)

| Planet | Days nearest | Share | Mean distance from Earth |
|---|---|---|---|
| Mercury | 3,478 | 47.60% | 1.0385 AU |
| Venus | 2,640 | 36.13% | 1.1375 AU |
| Mars | 1,188 | 16.26% | 1.7299 AU |
| Jupiter | 0 | 0% | 5.2802 AU |
| Saturn | 0 | 0% | 9.4373 AU |
| Uranus | 0 | 0% | 18.8989 AU |
| Neptune | 0 | 0% | 29.8470 AU |

## Notes

- Neptune carries no label in the wide shot. The label column is capped at seven
  so the column does not re-pack and jump on the frame Neptune enters (a first
  build with eight labels failed Gate B2 slew at that frame, 30.4 px against a
  15 px limit). Neptune's sphere and orbit line stay on screen, and its numbers
  are in SCRIPT.md. The cap and the reason are recorded in SCRIPT.md.
- The counter panel reads Mercury 100.0% on frame 0. That is the true running
  share after day one. It settles toward the final shares within seconds.
- Leader lines pass behind the counter panel on some frames. The panel is drawn
  near-opaque after the HUD pass, so no text or counter is ever covered.
- `make sync` cannot run: `scripts/sync_to_channel.sh` does not exist in the repo
  (the Makefile reports it is not added until Phase 5). The deliverables were
  pulled to the Muse VM at `~/workspace/planet-flyover/films/the-closest-planet/`
  from the VM side instead, byte-checked against the Mac copies.

## Finished Deliverables

| File | Size |
|---|---|
| `films/the-closest-planet/out/master.mp4` | 11,272,452 bytes |
| `films/the-closest-planet/out/ig.mp4` | 6,222,508 bytes |

Master SHA-256: 1dd5c78215cebc7b888316df40f9394c59479cd08871d8f64e18a64badeaab44
IG SHA-256: 227adb1685814b0b6c65d4625ee346a088977270525dbed7ba0a7db39daa553b
