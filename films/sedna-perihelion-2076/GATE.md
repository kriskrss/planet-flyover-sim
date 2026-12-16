# GATE.md: Sedna's 11,400-Year Orbit: Perihelion 2076

F2-13, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,251,938 bytes, SHA-256 `2d32b8af05422f8852876971f1307b171a66155896e8d4122e8fef39bc337085`
- IG cut: `ig.mp4`, 1,607,731 bytes, SHA-256 `dd168a096891377344418d9b83318e9c4db9f63ce2f2bf082ae31ac9e8454ccd`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_sedna_perihelion_2076.py sit beside them.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/sedna-perihelion-2076/` (spec.yaml, SCRIPT.md, out/, plus 3 tests in `tests/test_sedna_perihelion_2076.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 plus AAC. Score loudness -16.0 LUFS, true peak -1.2 dBTP.

## Method

Composable v2, one kepler_bodies actor: Sun, Sedna, Neptune and Pluto on published elements in three dimensions, one full Sedna orbit in 30 seconds at 380 years per second, starting and ending at aphelion with perihelion at the midpoint. Neptune and Pluto are the true-scale rings beside it. Space check before the build: OK (362.0 GB free, home 116.7 GB against the 125 GB bar). No shared files edited; new film folder and one test file only.

## Number checks (the brief asked to verify every number)

- Perihelion 76 AU (76.19 AU), aphelion about 937 AU, period about 11,400 years: all confirmed, as the barycentric set (a = 506.55 AU, e = 0.8496), which is the frame the film prints. Heliocentric JPL Small-Body Database elements give a longer period, about 12,680 years, and aphelion about 1,011 AU, because the Sun moves around the centre of mass; SCRIPT.md states both so the choice is on the record.
- Perihelion in 2076 confirmed (JPL Horizons puts it around July 2076). Sedna is inbound now, about 83 AU out in 2026, which the second card prints.
- Diameter 995 km confirmed as 995 plus or minus 80 km from Herschel thermal measurements (Pal et al. 2012). Later occultation work gives a similar size.
- Speeds from vis-viva on the elements: 4.6 km/s at perihelion, 0.4 km/s at aphelion, printed on the third card.
- Discovery: 14 November 2003, Brown, Trujillo and Rabinowitz at Palomar, ApJ 617, L43 (2004).

## Gates

- Gate A verify-spec: PASS, 0 errors (after one fix: em dashes removed from SCRIPT.md, which the wording gate forbids).
- Bake plus verify-truth: PASS, 0 errors. Analytic Kepler propagation from published elements.
- Gate B0 verify-visibility: PASS, 900 frames, 0 occluded, 0 clipped, min hero diameter 20.0 px.
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 66 bpm, -16.0 LUFS.
- Preview frames read by eye (0, 450, 899). One fix: the ellipse sat small in the lower half and the Neptune and Pluto rings merged into the Sun's disc. Camera moved in (dist 52 to 40) and the Sun and reference dots shrunk, preview directories deleted and re-rendered fresh, then re-read. The rings now read as two small loops around a small Sun.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.02571, min mean luma 0.979. The low luma and frame difference are the truth of the scene: one thin ellipse and a slow dot on black.
- Gate frames gate_03, gate_07 and gate_11 read by eye and match the preview: orbit card with Sedna at the far end, perihelion card with the red dot at closest approach beside the rings, red-world card on the climb back out.
- Tests: the film's 3 tests pass. Full suite 405 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). The first full run failed one of this film's tests: it expected Pluto's mean distance to equal its semi-major axis, but the time-mean for an eccentric orbit is a(1 + e^2/2), about 40.7 AU. The test now checks that value; the rendered master was not affected.

## Honest defects

- The film starts Sedna at aphelion so one whole orbit fits 30 seconds. The real Sedna is near the perihelion end of its orbit right now. It is a one-lap diagram on true elements, disclosed in SCRIPT.md, and the second card states the real current distance.
- Sedna moves very slowly for most of the film, because that is what an e = 0.85 orbit does: it spends most of 11,400 years near the far end. The perihelion swing at the midpoint is brief. This is true, and it is also the film's pacing risk.
- No body labels: bodies are identified by colour in the card notes (red Sedna, tiny Neptune and Pluto rings), the composable hud.mode none pattern. The hook lines in the spec do not render in this mode; the first card carries the answer. Internal spec names are "Neptune reference" and "Pluto reference" so the renderer draws bright markers instead of dark textured planets.
- Neptune and Pluto lap 69 and 46 times in the film span, so their dots blur around their rings and the two rings read as one bright double loop at a glance. The rings are the scale point; the individual dots are not trackable.
- Sedna's dot reads pale pink-white at the core with a red glow, not deep red. The trail behind it is clearly red.
- The composition leaves large black bands above the card and below the ellipse, the same framing as the other schematic sims. The closing card fades over the last frames and is nearly gone on frame 899, the standard cosine fade.
