# GATE.md — 2021 PH27: A 113-Day Year Inside Mercury's Neighbourhood

F2-12, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 4,926,300 bytes, SHA-256 `264617c2545ff7b73a957076bb99a7af610fcdbee77a89bc003fb63078ac9df5`
- IG cut: `ig.mp4`, 3,111,397 bytes, SHA-256 `d7e3b34d5e26bad8863461748ed6e29e4e0b85740acf02e99bb94f57835cf28a`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_ph27_shortest_year.py sit beside them.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/2021-ph27-shortest-year/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus 3 tests in `tests/test_ph27_shortest_year.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 High yuv420p plus AAC, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP.

## Method

Composable v2, one kepler_bodies actor: Sun, 2021 PH27, Mercury, Venus and Earth on published elements in three dimensions, three Earth years at 36.5 days per second. Space check before the build: OK (362.1 GB free, home 116.7 GB against the 125 GB bar). No shared files edited; new film folder and one test file only.

## Number checks (the brief asked to verify every number)

- Period: the refined value is 114.6 days (114.57 plus or minus 0.02, de la Fuente Marcos and de la Fuente Marcos 2021), not the 113 days of the discovery reports. The slate title keeps 113; the film's first card prints 114.6 days and notes the rounding, and the metadata pack title uses 114.6. Sai may want the title changed to match.
- Perihelion 0.133 AU, 19.9 million km from the Sun's centre, closer than Mercury's 0.307 AU perihelion. Aphelion 0.790 AU. Semi-major axis 0.4617 AU, eccentricity 0.7116, inclination 31.941 degrees (MPC / JPL elements).
- Surface about 500 degrees C at closest approach is Sheppard's discovery figure (around 900 degrees F, hot enough to melt lead). Later thermal models put the noon point above 1,000 K; SCRIPT.md states both.
- Size about 1 km; current estimate 1.2 plus or minus 0.5 km (Sheppard et al. 2025).
- Relativistic perihelion twist: about 54 arcseconds per century computed from the elements (Mercury 43 by the same calculation), the largest known. The discovery release rounded it to about one arcminute per century; the film card says only that its orbit twists most of any known object, and SCRIPT.md carries the numbers. Per lap the twist is 1.6 times Mercury's.
- Lap counts over three Earth years: 2021 PH27 9.6, Mercury 12.5, Venus 4.9, Earth 3. Mercury laps more often; the record is shortest year of any asteroid, second only to Mercury among known objects.

## Gates

- Gate A verify-spec: PASS, 0 errors.
- Bake plus verify-truth: PASS, 0 errors. Analytic Kepler propagation from published elements.
- Gate B0 verify-visibility: PASS, 900 frames, 0 occluded, 0 clipped, min hero diameter 29.48 px.
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 72 bpm, -16.0 LUFS.
- Preview frames read by eye (0, 450, 899). One fix: Mercury and Venus dots read too alike, both pale cream. Mercury darkened to grey and Venus saturated to gold-cream, preview directories deleted and re-rendered fresh (the stale-preview trap), then re-read.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.18174, min mean luma 3.396.
- Gate frames gate_03, gate_07 and gate_11 read by eye and match the preview: record card, closest-approach card, lap-count card with the coral dot near the Sun.
- Tests: the film's 3 tests pass. Full suite 399 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). The first full run failed one of this film's tests: the frame-gradient peak speed reads 103.7 km/s against the true 106.8 km/s because frames sit 1.22 days apart across the sharp perihelion peak. The test now checks the vis-viva value from the elements and only bounds the gradient loosely; the rendered master was not affected.

## Honest defects

- The title says 113 days; the true period is 114.6 days. The film itself prints 114.6 and explains the rounding on the first card. The metadata pack title already uses 114.6.
- Starting positions are set for a clear opening frame (2021 PH27 at aphelion), not tied to a calendar date. It is a lap-counting diagram on true elements, disclosed in SCRIPT.md.
- No body labels: bodies are identified by colour in the card notes (coral asteroid, grey Mercury, cream Venus, blue Earth), the composable hud.mode none pattern. The hook lines in the spec do not render in this mode, same as the Parker film; the first card carries the question's answer.
- The closing lap-count card fades over the last frames and is nearly gone on frame 899, the standard cosine fade.
- Mercury's dot still reads pale against Venus's gold; the trails separate them (grey against gold), but at a glance the two dots are similar. Internal spec names are "Mercury reference", "Venus reference" and "Earth reference" so the renderer draws bright markers instead of dark textured planets; the film calls them by their plain names.
- The composition leaves large black bands above and below the orbit rings, the same framing as the Parker film.
