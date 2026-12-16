# Gate Report: the-moon-never-loops-back

**Date:** December 4, 2026
**Template:** `moon_path` (new template and bake module, this film)
**Mode:** `silent_sim` (30.0 s, 30 fps, 900 frames, 1080x1920, no narration per D1)
**Overall Verdict:** **PASS WITH NOTES** (zero hard fails)

## Per-Gate Summary

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| **Gate A** | `verify/verify_spec.py` + `SCRIPT.md` | **PASS** | Earth and Moon resolved in JPL DE421; 0 em/en dashes; 0 AI-slop hits; NASA/JPL credit, HYG CC BY-SA 4.0 credit, and scale disclosure verified. |
| **Gate B1** | `verify/verify_truth.py` | **PASS** | 900 frames, 4,966 dense samples at 6-hour steps (3.398 years from 1 January 2026), `energy_drift_max = 8.74e-14`, `angmom_drift_max = 1.29e-14`, truth SHA-256 verified. |
| **Gate B2** | `verify/verify_hud_bounds.py` (100% of 900 frames) | **PASS** | `frames_checked = 900`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 7.5 px`. Counter panel applied to all 900 frames from `loops_frame`, `waves_frame`, and `pull_ratio_mean` truth. |
| **Gate C** | `verify/verify_film.py` (`master.mp4` + `ig.mp4`) | **PASS** | `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `900` frames, `30.0 s`, `moov_before_mdat = true`, post-AAC loudness `-16.0 LUFS`, true peak `-2.4 dBTP`. |
| **Gate D** | Motion scan + 15-frame MP4 extraction + visual gate of the 4 preview frames | **PASS WITH NOTES** | `frozen_pairs = 0`, `black_frames = 0`. Preview frames gated by eye at 0%, 25%, 60%, 90%: Moon circling the Earth readable in the close phase, the wavy ring readable in the wide phase, no loop visible anywhere in the drawn path, counters inside the safe zone, no label overlap, hook readable. |

## Truth results (3.398-year bake, 4,966 samples at 6-hour steps)

| Measure | Value |
|---|---|
| Loops found (same-wave crossings plus longitude reversals) | 0 |
| Same-wave self-crossings | 0 |
| Longitude reversals | 0 |
| Samples bending away from the Sun | 0 of 4,964 |
| Completed Moon orbits of the Earth (waves) | 45 |
| Sun pull on the Moon divided by Earth pull, mean | 2.211 |
| Sun pull divided by Earth pull, range | 1.85 to 2.56 |
| Crossings with rings from earlier years (full span) | 104 |

## Notes

- The loop test is stated in full in SCRIPT.md. A loop is a local curl within one
  wave: a crossing with the path's own track from the same wave, or a step where
  the heliocentric longitude runs backwards. Traced over 3.4 years the path also
  crosses its own earlier rings 104 times, because each year re-traces almost the
  same ring with the wave phase shifted. Those are later passes over the same
  ground, counted separately and disclosed in SCRIPT.md.
- Gate B2 failed on the first camera plan (label slew 54.0 px and 22.5 px against
  the 15 px limit). The first plan let the Earth-Moon pair ride the top and bottom
  frame edges during the pull back, so labels dropped out and re-entered. The
  camera was re-planned so the pair stays in frame for all 900 frames (Earth
  anchor u 73 to 954, v 537 to 1434; Moon anchor u 62 to 966, v 520 to 1451), and
  the final layout passes with max slew 7.5 px.
- The Sun point light runs with shadows off, following the gravity_grid
  precedent. The light sits inside the Sun sphere; with shadows on, the sphere
  shaded the Earth and Moon to near black in the first preview.
- Mid-transition (about 18 s) the Earth-Moon pair sits near the top of the frame
  while the camera target slides from the Earth to the Sun. The pair stays in
  frame and on its path line throughout; the wide composition settles by 25 s.
- `make sync` cannot run: `scripts/sync_to_channel.sh` does not exist in the repo
  (the Makefile reports it is not added until Phase 5). The deliverables were
  copied to the Muse VM at `~/workspace/planet-flyover/films/the-moon-never-loops-back/`
  over the SSH route instead, byte-checked against the Mac copies.

## Finished Deliverables

| File | Size |
|---|---|
| `films/the-moon-never-loops-back/out/master.mp4` | 8,232,014 bytes |
| `films/the-moon-never-loops-back/out/ig.mp4` | 4,209,004 bytes |

Master SHA-256: aa5ed0225c0e0963c6167ffa90570eb3593e022d6bcc3114dc76197e20498a50
IG SHA-256: edc83a2b33a94f8efcca75bf9f6a07c5df2aed4b2eabc2301205bd8652013ffa
