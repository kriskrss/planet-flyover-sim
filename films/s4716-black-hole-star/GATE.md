# GATE.md: S4716: Four Years Around a Black Hole at 8,000 km/s

F2-14, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,340,778 bytes, SHA-256 `810ecdc57f3cd0623e8b9afdc74548ce8499b85825cc3d7342eb435ff2b7c418`
- IG cut: `ig.mp4`, 1,676,783 bytes, SHA-256 `503994166276062f3153ba55fbd462fa578040587df3f8b3a535053e1d5f24bb`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_s4716_black_hole_star.py sit beside them.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/s4716-black-hole-star/` (spec.yaml, SCRIPT.md, out/, plus 3 tests in `tests/test_s4716_black_hole_star.py`).
- Duration 30.0 s, 1080x1920, 30 fps, 900 frames, H.264 plus AAC. Score loudness -16.0 LUFS, true peak -1.3 dBTP.

## Method

Composable v2, one kepler_bodies actor: Sagittarius A* marker, S4716 and S2 on Kepler ellipses at one linear scale (1 unit = 100 AU). The film runs 16 years in 30 seconds, so S4716 completes four orbits while S2 completes one. Both stars start at periapsis, so each return of the cyan dot to the centre marks another four years. Space check before the build: OK (361.9 GB free, home 116.7 GB against the 125 GB bar). No shared files edited; new film folder and one test file only.

## Number checks (the brief asked to verify every number)

- Period 4.0 years, periapsis about 100 AU, peak speed about 8,000 km/s (2.7 percent of light speed), shortest period known around a supermassive black hole at publication: all confirmed against Peissker et al., ApJ 933, 49 (2022) and the July 2022 university releases. The card says "shortest period known when found, 2022", not a current record.
- Semi-major axis 405 AU follows from Kepler's third law for 4.0 years around a 4.15-million-solar-mass black hole; e = 0.753 then gives periapsis 100 AU and apoapsis 710 AU. Vis-viva speed at periapsis on these elements is 8,034 km/s, printed as the published 8,000 km/s. Apoapsis speed about 1,100 km/s.
- S2: 16-year period, a = 970 AU, e = 0.885, periapsis 112 AU, apoapsis 1,828 AU, the same elements as the earlier S2 film. One honest inconsistency: a = 970 AU with a 16-year period implies a black hole mass of about 3.6 million Suns, an older estimate, not the 4.15 million used for S4716's axis. The printed period and distances are the published ones; the test file states the implied mass openly.
- Black hole mass printed as "4 million Suns", rounded from 4.15 million.

## Gates

- Gate A verify-spec: PASS, 0 errors.
- Bake plus verify-truth: PASS, 0 errors. Bake events confirm S4716 periapsis at 7.5, 15.0 and 22.5 s at 100.02 AU, four laps in the span.
- Gate B0 verify-visibility: PASS, 0 occluded, 0 clipped (frames_checked 0 in this mode, as with other composable films; the preview and gate frames were read by eye instead).
- Gate B2 verify-hud-bounds: PASS, 900 frames, 0 overlaps, 0 safe-zone violations.
- Score: original minimalist piano and organ, D minor, 72 bpm, -16.0 LUFS.
- Preview frames read by eye (0, 450, 899) across three framing passes. First pass: S2's ellipse ran behind the card and its dot hid behind the card at apoapsis. Second pass (ellipses rotated horizontal) clipped S2 at the frame edge. Final framing rotates both ellipses diagonal and pulls the camera back: both ellipses sit fully in frame, clear of the card, in all three preview frames. The black hole marker was changed from white to violet so it does not read as a third star.
- Build verify-film: PASS, 0 errors, 0 warnings, and again on a separate make verify run. Motion scan: 0 frozen pairs, 0 black frames, min frame difference 0.01899, min mean luma 1.26. The low luma is the truth of the scene: two thin ellipses and three dots on black.
- Gate frames gate_03, gate_07 and gate_11 read by eye and match the preview: four-years card with S4716 outbound and S2 climbing, 100 AU card with S4716 at periapsis beside the violet centre and S2 at apoapsis, four-laps card with both trails complete.
- Tests: the film's 3 tests pass. Full suite 411 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings). One test assertion was corrected during the build: it first demanded Kepler consistency for S2's elements at 4.15 million Suns, which the earlier film's elements do not satisfy; the test now states the implied older mass. The rendered master was not affected.

## Honest defects

- Both stars start at periapsis so the lap count reads cleanly. That is a diagram choice, not today's positions, and SCRIPT.md says so.
- The two orbital planes are tilted a few degrees apart and rotated diagonal for framing. The exact orientation on the sky is not claimed; periods, distances and speeds are the true values.
- S2's elements mix a published period and distances with an axis from the earlier film, implying an older black hole mass than the one used for S4716 (see Number checks). Nothing printed on screen is wrong, but the two ellipses are not drawn from one self-consistent mass.
- No body labels: bodies are identified by colour in the first card's notes (cyan S4716, violet centre, gold S2), the composable hud.mode none pattern. The hook lines in the spec do not render in this mode; the first card carries the answer.
- S4716's cyan dot reads pale cyan-white at the core with a cyan trail, and the violet centre marker reads pale lavender. Both are still clearly distinct from the gold S2 dot.
- The composition leaves large black bands above the card and below the ellipses, the same framing as the other schematic sims. The closing card fades over the last frames and is nearly gone on frame 899, the standard cosine fade.
- S4716 spends most of each lap moving slowly near apoapsis, because that is what an e = 0.75 orbit does. The periapsis whip past the centre is brief, four times over. This is true, and it is also the film's pacing shape.
