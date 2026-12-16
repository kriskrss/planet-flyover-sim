# GATE.md: Phobos Is Falling: 1.8 Metres Per Century

F2-22, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 4,418,717 bytes, SHA-256 `16fc04f815b1c9e72e007f288838d7554f4e05fd1f478523e121f438e619347c`
- IG cut: `ig.mp4`, 2,927,517 bytes, SHA-256 `f276fe26bdc230f1f8534dd59a8c0e2f09bdf41c15c62956ef40b066fc178895`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_phobos_falling.py sit beside them, also hash-verified.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/phobos-falling/` (spec.yaml, SCRIPT.md, out/, plus 3 tests in `tests/test_phobos_falling.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 plus AAC, confirmed by ffprobe on the VM copy. Score loudness -16.0 LUFS, true peak -1.2 dBTP.

## Method

Composable v2, five kepler_bodies actors, integrated clock. The film is a chart of the height of Phobos above Mars against time for the next 80 million years. The orange curve is the standard tidal decay model da/dt = -v0 (a/a0)^(-11/2), with v0 set to the measured drift of 1.8 metres per century and a0 set to 9,376 km, drawn as one dot per million years to the rigid Roche crossing. Gold dotted lines stand at 30 and 50 million years, the NASA breakup range. The red dotted line is the rigid Roche limit, 2,076.5 km up. The white dot is today at 5,986.5 km. Gold dots on the curve mark the model height at 30 million years (5,333.8 km) and 50 million years (4,676.8 km). The red dot is the model Roche crossing at 77.7 million years. A grey baseline sits at the surface, with faint grid lines at 2,000, 4,000 and 6,000 km. Scene x is the time in million years minus 40, divided by 10. Scene y is the height in km minus 3000, divided by 1400. Every dot shares one 24-year period, so the whole chart turns slowly as one rigid piece, 10 degrees over the film, starting 5 degrees back so it sits level mid-film. The camera pushes in slowly. Space check before the build: OK (360.9 GB free, home 117.6 GB against the 125 GB bar).

This is a different film from the earlier orbital Phobos sim (the-moon-that-is-falling-in). That one stages the spiral and breakup. This one is the height-against-time chart, with the grooves reading and the model gap stated on the cards.

## Number checks (the brief asked to verify every number)

All numbers re-checked against the NASA Mars moons facts and Phobos pages, the NASA release of 10 November 2015, the NASA Hubble Phobos release, Hurford et al. 2016, and Black and Mittal 2015. Corrections to the brief:

- Journal: the brief cited Hurford et al. as Icarus 2016. The paper is "Tidal disruption of Phobos as the cause of surface fractures", Journal of Geophysical Research: Planets 121, 1054 to 1065 (2016). SCRIPT.md cites it correctly.
- Drift: 1.8 metres per century confirmed on the NASA fact page. The NASA 2015 release rounds the same drift to about 2 metres per century. The film prints 1.8 and SCRIPT.md notes the rounding.
- Orbit: 7 hours 39 minutes confirmed (NASA Hubble release). Height about 6,000 km confirmed; the model value from 9,376 km orbit radius and 3,389.5 km Mars radius is 5,986.5 km.
- Breakup timing: 30 to 50 million years confirmed as the NASA estimate. It is model-dependent. Black and Mittal (2015) put the weakest material coming apart at 20 to 40 million years, with a ring lasting 1 to 100 million years. The rigid Roche model drawn here reaches its limit at 77.7 million years, later than the published range, because a weak rubble pile breaks earlier. The second card prints both numbers side by side and says the timing is model-dependent.
- Grooves: Hurford et al. found most prominent grooves line up with computed tidal stress directions, given a weak interior and a 10 to 100 metre elastic shell. That is an interpretation, not proof. Other groove ideas remain in play. The third card says so.

## Gates

- Gate A verify-spec: PASS, 0 errors.
- Bake plus verify-truth: PASS, 0 errors, 900 frames, 5 actors.
- Gate B0 verify-visibility: PASS, 0 occluded, 0 clipped (frames_checked 0 in this mode, as with other composable films; the preview frames were read by eye instead).
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 64 bpm, -16.0 LUFS, true peak -1.2 dBTP.
- Preview sheet read by eye at frames 0, 450 and 899: the orange curve falls gently, then steepens to the red Roche dot; the gold 30 and 50 million year lines cross the curve at the gold dots; the white today dot sits at the left end. All three cards legible, all printed numbers correct. A gate frame from the full build (about 15 s) was also read by eye and matches.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.01734, min mean luma 4.109.
- Tests: the film's 3 tests pass. Full suite 456 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). No other lane's tests failed.

## Honest defects

- Motion is slow. The chart turns 10 degrees in 30 seconds and the camera pushes in gently, so the minimum frame difference is 0.01734. Nothing freezes, and the turn is visible across the film, but second to second the picture barely changes. The cards carry the pace.
- The chart has no axis labels. Times and heights are carried by the cards and SCRIPT.md. A viewer sees the shape, the two gold lines and the red Roche line, and reads the numbers off the cards.
- Time and height use different scales, chosen so the curve fills the frame. Slopes on screen carry no physical meaning. SCRIPT.md declares the mapping.
- The hook line is in the spec but is not drawn on screen in this hud mode, the same as the solar maximum chart film. The first card carries the drift, orbit and height instead.
- Mars and Phobos themselves are not drawn. This is a data chart in the schematic register, with large black bands above and below, the same framing as the other schematic sims. The closing card fades over the last frames, the standard cosine fade.
- The curve is one model, not a measurement of the future. Its 77.7 million year Roche crossing sits outside the NASA 30 to 50 million year breakup range for the reason stated on the card: Phobos is weak inside. A viewer who reads only the curve end could take 77.7 as the prediction. The card order guards against that, but the risk is real.
