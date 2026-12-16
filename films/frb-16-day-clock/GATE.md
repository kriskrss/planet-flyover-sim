# GATE.md: A Repeating Fast Radio Burst With a 16.35-Day Clock

F2-24, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 3,303,448 bytes, SHA-256 `ad5e783b96aa246dfc7a38474f50fdc8635aaebe8c95ff63236ab8698e20c540`
- IG cut: `ig.mp4`, 2,671,067 bytes, SHA-256 `63146b592ae3b8e39e88eda116daa959e055c191ddce7d8fa1ff5a2923d9297b`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_frb_16_day_clock.py sit beside them, also hash-verified.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/frb-16-day-clock/` (spec.yaml, SCRIPT.md, out/, plus 3 tests in `tests/test_frb_16_day_clock.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 plus AAC, confirmed by ffprobe on the VM copy. Score loudness -16.0 LUFS, true peak -1.3 dBTP.

## Method

Composable v2, four kepler_bodies actors, integrated clock. One 16.35-day cycle is drawn as a clock face: angle around the ring is phase, 360 degrees per cycle. The gold arc at the top spans 110.1 degrees, the published 5-day active window. The dim arc is the remaining 11.35 quiet days. The 38 red dots inside the gold arc stand for the 38 bursts in the Nature sample, 19 inside the central 0.6-day slice and 19 across the rest of the window; their exact angles and radii are schematic and SCRIPT.md says so. The white marker sweeps the ring once in 30 seconds with a trail, crossing the gold arc in about 9.2 seconds and the quiet arc in about 20.8 seconds. The centre dot is a schematic marker for the source. The camera pushes in slowly. Space check before the build: OK (360.8 GB free, home 117.6 GB against the 125 GB bar).

## Number checks (the brief asked to verify every number)

All numbers re-checked against the CHIME/FRB Collaboration (Nature, 2020) and Marcote et al. (Nature, 2020). Corrections to the brief:

- Active window: the brief said about 4 days active and about 12 days quiet. The published Nature values are a 5-day active window, with half the bursts inside a 0.6-day window, so the quiet stretch is about 11.35 days. The film uses the published values throughout, including the title card. The 4-day figure comes from early reports on a smaller sample.
- Period: 16.35 ± 0.15 days confirmed. It was the first periodicity of any kind detected in an FRB source.
- Sample: 38 bursts, 16 September 2018 to 4 February 2020, chance alignment about 1 in 10 million. The film prints all three.
- Host and distance: star-forming region in a nearby massive spiral galaxy at redshift 0.0337 (Marcote et al.), about 500 million light-years away. The brief's 500 million light-years stands.
- Cause: still unknown. The film names the binary-wind and precession ideas as ideas, not as the answer.

## Gates

- Gate A verify-spec: PASS, 0 errors, after one fix. The first run failed on a missing plain-language scale disclosure phrase in SCRIPT.md; the sentence was added and Gate A passed clean.
- Bake plus verify-truth: PASS, 0 errors, 900 frames, 4 actors.
- Gate B0 verify-visibility: PASS, 0 occluded, 0 clipped (frames_checked 0 in this mode, as with other composable films; the preview frames were read by eye instead).
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 72 bpm, -16.0 LUFS, true peak -1.3 dBTP.
- Preview sheet read by eye at frames 0, 450 and 899, and master frames at 4 s and 15 s: at 4 s the white marker sits at the top centre of the gold arc, over the clustered red burst dots; at 15 s it is in the dim quiet arc with its trail behind it. All three cards legible, all printed numbers correct. The third card is faded at the final frame, the standard cosine fade.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.02102, min mean luma 3.716.
- Tests: the film's 3 tests pass. Full suite 468 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). No other lane's tests failed.
- Note: the build ran on the Mac while another lane's film rendered beside it, and the local shell session was interrupted by a runtime restart mid-build. The Mac build itself was confirmed still running, watched to completion, and then verified with a separate make verify run. Nothing was rebuilt or repeated.

## Honest defects

- The 38 red burst dots are schematic. Their count and their split, 19 in the central 0.6-day slice and 19 across the rest of the 5-day window, are the published values, but their exact positions are placed for legibility, not the recorded arrival times. SCRIPT.md declares this; a viewer could still read them as the real folded timestamps.
- The ring is a clock face, not the source. The centre dot and the gold and dim arcs are chart furniture. The host galaxy is not drawn.
- The hook line is in the spec but is not drawn on screen in this hud mode, the same as the other schematic chart films. The first card carries the on/off split instead.
- The marker's white trail grows over the whole cycle, so by the final seconds the full ring carries a white line and the gold-versus-dim contrast is weaker than at the start. The trail does show how far through the cycle the marker has come.
- Large black bands sit above and below the ring, the same framing as the other schematic sims. The camera distance was tightened once after the first preview; the ring size on screen barely changed because the framing auto-fits, though the dots read larger.
- The 5-day window is the window the bursts were seen in, folded on the period. It does not prove the source emits nothing in the quiet stretch, only that no bursts were detected then. The cards say "on" and "off", which is stronger than the data. SCRIPT.md states the careful version.
