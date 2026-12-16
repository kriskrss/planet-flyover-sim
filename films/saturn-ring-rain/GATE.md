# GATE.md: Saturn's Rings Are Raining Away at up to 2,870 kg/s

F2-23, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,307,956 bytes, SHA-256 `dba6e66edbc9e7e7918442417642c37ee1e8eab0cf4774f8a62b67122d2d4edc`
- IG cut: `ig.mp4`, 1,686,587 bytes, SHA-256 `8017fb90dc21fa1b51f58b36adf3cb99d104df7a2ad9f72f4c603b03c2c09f9d`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_saturn_ring_rain.py sit beside them, also hash-verified.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/saturn-ring-rain/` (spec.yaml, SCRIPT.md, out/, plus 3 tests in `tests/test_saturn_ring_rain.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 plus AAC, confirmed by ffprobe on the VM copy. Score loudness -16.0 LUFS, true peak -1.2 dBTP.

## Method and chosen figure

Composable v2, four kepler_bodies actors, integrated clock. One cited figure is used throughout, per the state file caution: 2,870 kg per second, the upper end of the 432 to 2,870 kg per second water influx O'Donoghue and colleagues (Icarus, 2019) inferred from Keck H3+ emission at mid-latitudes near 45 degrees north and 39 degrees south. The film is a chart of remaining ring mass against time. The orange line starts at the Cassini gravity ring mass, 1.54 x 10^19 kg (0.41 Mimas masses, Iess et al., Science, 2019), and falls in a straight line at a constant 2,870 kg per second to zero at 170 million years. The white dot is today, the gold dot is the model mass at 100 million years (0.63 x 10^19 kg), and the red dot is the zero crossing. A grey zero line and faint grid lines at 0.5, 1.0 and 1.5 x 10^19 kg sit behind it. Scene x is the time in million years minus 85, divided by 35. Scene y is the mass in 10^19 kg minus 0.77, divided by 0.45. Every dot shares one 24-year period, so the whole chart turns slowly as one rigid piece, 10 degrees over the film. The camera pushes in slowly. Space check before the build: OK (360.4 GB free, home 117.6 GB against the 125 GB bar).

## Number checks (the brief asked to verify every number)

All numbers re-checked against O'Donoghue et al. (Icarus, 2019), Waite et al. (Science, 2018) and Iess et al. (Science, 2019). Corrections to the brief:

- Rate units: the brief gave the Cassini INMS rate as 4,800 to 45,000 pounds per second. Waite et al. give kilograms per second, in a band near the equator. The film prints kg/s.
- The 2,877 figure: no source gives 2,877 kg/s. The closest published figure is 2,870 kg/s, the upper end of the O'Donoghue Keck mid-latitude range (432 to 2,870 kg/s). The title is corrected to 2,870 and that figure is used consistently, with its method and latitude named on the first card.
- Method spread: published values differ by method and latitude by more than an order of magnitude. The equatorial INMS influx (4,800 to 45,000 kg/s) is named on the third card for contrast only and is not mixed into the chart.
- Ring mass: (1.54 ± 0.49) x 10^19 kg, 0.41 ± 0.13 Mimas masses, confirmed in Iess et al.
- Lifetime: the chart's 170 million years is simple division of the Iess mass by the upper-end Keck rate. It is not a forecast; the rate need not stay constant. O'Donoghue's own ring-rain-only estimate was 292 million years with a wide range. SCRIPT.md states both.
- Ring age: 10 to 100 million years from Iess et al., model-dependent. The third card says so.

## Gates

- Gate A verify-spec: PASS, 0 errors.
- Bake plus verify-truth: PASS, 0 errors, 900 frames, 4 actors.
- Gate B0 verify-visibility: PASS, 0 occluded, 0 clipped (frames_checked 0 in this mode, as with other composable films; the preview frames were read by eye instead).
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 64 bpm, -16.0 LUFS, true peak -1.2 dBTP.
- Preview sheet read by eye at frames 0, 450 and 899: the orange line falls from the white today dot through the gold 100 million year dot to the red zero dot on the grey zero line. All three cards legible, all printed numbers correct. The third card is faded at the final frame, the standard cosine fade.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.00431, min mean luma 1.86.
- Tests: the film's 3 tests pass. Full suite 462 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). One test assertion first pointed at a near-origin curve dot and failed on motion size; it was repointed at the today dot and the full suite was re-run clean. No other lane's tests failed.

## Honest defects

- Motion is slow. The chart turns 10 degrees in 30 seconds and the camera pushes in gently, so the minimum frame difference is 0.00431. Nothing freezes, but second to second the picture barely changes. The cards carry the pace.
- The chart has no axis labels. Times and masses are carried by the cards and SCRIPT.md. A viewer sees the falling line, the zero line and the three marker dots, and reads the numbers off the cards.
- Time and mass use different scales, chosen so the line fills the frame. Slopes on screen carry no physical meaning. SCRIPT.md declares the mapping.
- The hook line is in the spec but is not drawn on screen in this hud mode, the same as the other schematic chart films. The first card carries the rate instead.
- Saturn and its rings are not drawn. This is a data chart in the schematic register, with large black bands above and below, the same framing as the other schematic sims.
- The line is one constant-rate division at the upper end of one method's range, not a measurement of the future. A viewer who reads only the red dot could take 170 million years as the prediction. The card order and the third card guard against that, but the risk is real.
