# Gate Report: polaris-not-always

**Date:** December 4, 2026
**Template:** `precession` (new template and bake module, this film)
**Mode:** `silent_sim` (30.0 s, 30 fps, 900 frames, 1080x1920, no narration per D1)
**Overall Verdict:** **PASS WITH NOTES** (zero hard fails)

## Per-Gate Summary

| Gate | Check | Verdict | Measured Metrics |
|---|---|---|---|
| **Gate A** | `verify/verify_spec.py` + `SCRIPT.md` | **PASS** | Spec schema valid with the new `pole_stars` subject; 0 em/en dashes; 0 AI-slop hits; Hipparcos via SIMBAD credit, HYG CC BY-SA 4.0 credit, and scale disclosure verified. |
| **Gate B1** | `verify/verify_truth.py` | **PASS** | 900 frames, 68,015 dense samples at quarter-year steps (3000 BCE to 14,000 CE), `energy_drift_max = 0.0`, `angmom_drift_max = 0.0` (closed-form model, no integrator), truth SHA-256 verified. |
| **Gate B2** | `verify/verify_hud_bounds.py` (100% of 900 frames) | **PASS** | `frames_checked = 900`, `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, `min_box_gap_px = 10.0 px`, `max_slew_px = 7.5 px`. Panel applied to all 900 frames from `sep_deg_frame`, `closest_year`, `closest_sep_deg`, and `period_yr` truth. |
| **Gate C** | `verify/verify_film.py` (`master.mp4` + `ig.mp4`) | **PASS** | `1080x1920`, `h264` High `yuv420p`, `30.0 fps`, `900` frames, `30.0 s`, `moov_before_mdat = true`, post-AAC loudness `-16.0 LUFS`, true peak `-2.1 dBTP`, `0` frozen pairs, `0` black frames. |
| **Gate D** | Visual gate of the 4 preview frames plus composited frames 465 and 855 | **PASS WITH NOTES** | Frame 0: Thuban ringed and marked NORTH STAR, pole marker beside it on the circle, panel and clock readable. Frame 465 (2,108 CE): panel live row reads Polaris 0.46 DEG at the closest approach, ring up. Frame 855 (13,780 CE): Vega ringed and marked, panel live row reads Vega 4.83 DEG. Whole circle in frame in every wide shot; no label under the panel in any gated frame. |

Test suite: 81 passed (74 baseline after film 8, plus 7 new precession tests).

## Truth results (uniform precession bake, 68,015 samples at quarter-year steps)

| Measure | Value |
|---|---|
| Precession rate | 50.288 arcseconds per year |
| Period of one full circle | 25,771.6 years (stated on screen as 25,772) |
| Obliquity, held fixed | 23.4392911 degrees (J2000) |
| Thuban closest approach | 2,830 BCE, 0.199 degrees |
| Thuban marked window | Opens before 3000 BCE, closes 2527 BCE (frames 0 to 157) |
| Polaris closest approach | 2102.5 CE, stated 2,103 CE, 0.459 degrees |
| Polaris marked window | 1763 CE to 2442 CE (frames 374 to 556) |
| Vega closest approach | 13,789 CE, 4.828 degrees |
| Vega marked window | Opens 13,115 CE, still open at 14,000 CE (frames 769 to 899) |
| Pole to Thuban at the open, 3000 BCE | 0.97 degrees |
| Pole to Polaris in 2026, this model | 0.62 degrees |
| Pole to Vega at the last frame, 14,000 CE | 4.99 degrees |

## Notes

- The brief's planning figures were Thuban closest around 2800 BCE, Polaris
  closest around 2100 CE at roughly half a degree, and Vega around 13,700 CE
  at roughly 5 degrees. The bake gives 2830 BCE, 2102.5 CE at 0.459 degrees,
  and 13,789 CE at 4.828 degrees. Every on-screen number comes from the bake,
  so the measured values are what the film states.
- The brief's opening beat, today's sky with the pole beside Polaris, could
  not run as a time prologue. Gate B1 holds the film clock non-decreasing
  across frames, so a present-day opening followed by a jump back to
  3000 BCE fails the gate. The film runs forward from 3000 BCE instead. The
  stars on screen are today's fixed J2000 sky, and the pole's pass by
  Polaris, the present North Star, lands near 15 seconds and is marked the
  same way as the other two eras.
- The model is a stated simplification and SCRIPT.md says so in full: the
  precession rate and the obliquity are held constant, and proper motion is
  left out. Measured from J2000 to each closest year, proper motion would
  shift Thuban's figure by about 0.08 degrees, Polaris's by less than a
  hundredth of a degree, and Vega's by about 1.1 degrees. A fuller model also
  puts today's pole-to-Polaris distance near 0.74 degrees against this
  model's 0.62.
- The preview gate took three passes. First pass: the era halos were solid
  emissive spheres and read as moons at the opening's close range, and the
  pole's circle overflowed the frame at the wide keyframes. The halos became
  thin rings in each star's tangent plane, and the wide camera distances
  went from 43 to 46 units up to 66 to 76 units. Second pass: the wide star
  and pole labels dock with their right edge at x = 882 and the panel is
  drawn after the HUD pass, outside the layout solver's model, so the
  widest label boxes slid under the panel pill. The label values were
  shortened (the era label reads NORTH STAR and the panel carries the year;
  the pole label drops its NEAREST prefix) and the panel narrowed from 664
  to 556 px wide. Third pass was clean, and the full Gate B2 ran again
  after each fix.
- Thuban's marked window opens before the film starts and Vega's is still
  open when the film ends. Both facts are stated in SCRIPT.md.
- The clock lingers at each era (90, 110, and 150 years per second) and
  runs fast between them (750 and 2,650 years per second). The bottom
  readout states the live rate at every frame, so the changing pace is
  stated on screen, not hidden.
- `make sync` cannot run: `scripts/sync_to_channel.sh` does not exist in the
  repo (the Makefile reports it is not added until Phase 5). The deliverables
  were copied to the Muse VM at
  `~/workspace/planet-flyover/films/polaris-not-always/` over the SSH route
  instead, byte-checked against the Mac copies.

## Finished Deliverables

| File | Size |
|---|---|
| `films/polaris-not-always/out/master.mp4` | 7,395,527 bytes |
| `films/polaris-not-always/out/ig.mp4` | 3,807,582 bytes |

Master SHA-256: 657ff637de3baad98760c0098145f169c09915bde6c0d885ea0818ef44ad36d7
IG SHA-256: f4714bf3becf8d5e385dbb4de82b4466db578b5f529ac5c29e47f3ffbb7aed38
Truth SHA-256: 960665b1ef9f89913d03ccfcf8158e2177be0b850148caf2f9dde2e1d243d4f2
