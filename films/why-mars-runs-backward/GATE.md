# Gate Report: why-mars-runs-backward

**Date:** December 4, 2026
**Template:** `retrograde` (new template and bake module, this film)
**Mode:** `silent_sim` (30.0 s, 30 fps, 900 frames, 1080x1920, no narration per D1)
**Overall Verdict:** **PASS WITH NOTES** (zero hard fails)

## Per-Gate Summary

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| **Gate A** | `verify/verify_spec.py` + `SCRIPT.md` | **PASS** | Earth and Mars resolved in JPL DE421; 0 em/en dashes; 0 AI-slop hits; NASA/JPL credit, HYG CC BY-SA 4.0 credit, and scale disclosure verified. |
| **Gate B1** | `verify/verify_truth.py` | **PASS** | 900 frames, 1,728 dense samples at 12-hour steps (863 days from 2 December 2024), `energy_drift_max = 4.66e-14`, `angmom_drift_max = 5.39e-15`, truth SHA-256 verified. |
| **Gate B2** | `verify/verify_hud_bounds.py` (100% of 900 frames) | **PASS** | `frames_checked = 900`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 7.5 px`. Counter panel applied to all 900 frames from `apparent_backward_frame`, `synodic_days`, `marked_retro_days`, and `mars_helio_reversals` truth. |
| **Gate C** | `verify/verify_film.py` (`master.mp4` + `ig.mp4`) | **PASS** | `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `900` frames, `30.0 s`, `moov_before_mdat = true`, post-AAC loudness `-16.0 LUFS`, true peak `-1.3 dBTP`. |
| **Gate D** | 15-frame MP4 extraction + visual gate of the 4 preview frames and of composited frames 449 and 869 | **PASS WITH NOTES** | Preview frames gated by eye at 0%, 25%, 60%, 90%: both planets readable in phase one with the sight line running Earth, Mars, marker in one line; the apparent path and the Station 1 mark readable in phase two; counters inside the safe zone; no label overlap; hook readable. Frame 869 of the composited master shows the Station 2 mark and label up, with the panel back to FORWARD past the second station. |

## Truth results (863-day bake, 1,728 samples at 12-hour steps)

| Measure | Value |
|---|---|
| Station 1, 2024-25 run | 06 DEC 2024 |
| Opposition, 2025 | 16 JAN 2025 |
| Station 2, 2024-25 run | 24 FEB 2025 |
| Days between stations, 2024-25 run | 79.1 |
| Station 1, marked 2026-27 run | 10 JAN 2027 |
| Opposition, 2027 | 19 FEB 2027 |
| Station 2, marked 2026-27 run | 01 APR 2027 |
| Days between stations, marked run | 81.1 |
| Lap period, opposition to opposition | 764.6 days |
| Apparent longitude swing, marked run | 19.5 degrees backward |
| Apparent latitude range, marked run | 3.2 to 4.5 degrees north |
| Mars heliocentric longitude reversals | 0 |
| Earth heliocentric longitude reversals | 0 |

## Notes

- The brief's planning figures (about 780 days between oppositions, about 72
  days between stations) do not match this cycle. The bake measures 764.6 days
  and 81.1 days for the marked 2026-27 run. Every on-screen number comes from
  the bake, so the measured values are what the film states.
- The Moon rides in the integration and is never drawn. Earth's DE421 state
  carries the lunar wobble, so an integration of the Sun, Earth and Mars alone
  gives Earth a mean orbit about half a day per year too long, and the 2027
  station dates land about two days late. With the Moon included, every event
  in the table matches the same event sampled directly from DE421 to within
  0.01 days. SCRIPT.md discloses this.
- Apparent longitude is measured in the J2000 ecliptic frame, the frame the
  almanac station dates use. In the raw ephemeris frame the 2027 stations
  land about two days late against the almanac dates.
- The apparent path on the band is a flat S, not a closed loop: across the
  marked run the apparent latitude moves only 1.3 degrees while the longitude
  swings 19.5 degrees. On the band the marker reads as doubling back along
  its own track, which is the true shape. A closed loop shape appears only in
  a longitude-latitude sky plot, which this film does not draw.
- The camera took three plans. The first phase-two plan sat inside the band
  looking out and put Mars huge and cropped in a corner of the frame at the
  90% preview frame. The settled plan views the loop from outside the band,
  centred on the midpoint between the two station markers, with the whole
  system behind it.
- Station 2 lands at frame 855, past the last preview frame at 90%. It was
  gated on frame 869 of the composited master instead: the mark sits on the
  trail at the turn, its label reads "Station 2 / 01 APR 2027", and the
  apparent-motion row has returned to FORWARD.
- The Sun point light runs with shadows off, following the moon_path
  precedent, so the hero planets stay lit.
- `make sync` cannot run: `scripts/sync_to_channel.sh` does not exist in the
  repo (the Makefile reports it is not added until Phase 5). The deliverables
  were copied to the Muse VM at
  `~/workspace/planet-flyover/films/why-mars-runs-backward/` over the SSH
  route instead, byte-checked against the Mac copies.

## Finished Deliverables

| File | Size |
|---|---|
| `films/why-mars-runs-backward/out/master.mp4` | 7,754,765 bytes |
| `films/why-mars-runs-backward/out/ig.mp4` | 4,187,196 bytes |

Master SHA-256: a847f54ad79800b6f25c417313175c3e9fb56ee14c6bf3b0a799cc61e5225b80
IG SHA-256: 4c01304a82465c620ebac4a1427313b730cc92d7b7d586886b08b196ed729466
