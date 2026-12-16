# GATE.md — 2025 PN7: The Quasi-Moon Nobody Saw for 60 Years

F2-10, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 3,526,767 bytes, SHA-256 `a6c556e3fa6649296943bf0515db7520d1d1c44af1df72bd3dd6ffef4b1aeffb`
- IG cut: `ig.mp4`, 2,460,862 bytes, SHA-256 `593ed6d0929a0621d37646b9da1fc5908cf2f8e8f06b3b12d786dbcd67faed8a`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival (make sync does not work).
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/2025-pn7-quasi-moon/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus 6 tests in `tests/test_pn7_quasi_moon.py`).

## Method

The kamo_oalewa template generalised for this asteroid. Shared-file edits are additive only: new optional spec fields (elements, published period and eccentricity, Hill and distance thresholds, period tolerance, card notes, orbit credit) default to the Kamo'oalewa values, the bake reads them when present, the HUD cards take the asteroid name and notes from the spec, and the Blender template takes the label name from the bake's body_names. The existing Kamo'oalewa film's spec and output are unchanged, and its tests still pass inside the full suite.

Three years of Sun-Earth-2025 PN7 N-body motion (IAS15, rtol 1e-12) from the JPL Small-Body Database osculating elements at epoch JD 2461200.5 (9 June 2026), with Earth's state from the DE421 ephemeris. First half heliocentric, then a three-second blend into Earth's co-rotating frame, where the yearly overtake-and-lag winds into a closed loop around Earth. Space check before the build: OK (362.2 GB free, home 114.4 GB against the 125 GB bar).

## Gate A: spec and wording

PASS. verify_spec passed with 0 errors. Numbers re-checked against live sources at build time (Dec 10, 2026): de la Fuente Marcos and de la Fuente Marcos, Research Notes of the AAS 2025 (doi:10.3847/2515-5172/ae028f) — discovered 2 August 2025 by Pan-STARRS 1 at Haleakala, absolute magnitude 26.4, seventh known quasi-satellite of Earth, residence about 128 years against about 381 for Kamo'oalewa, in step since the mid-1960s and leaving around 2083. JPL Small-Body Database elements at epoch JD 2461200.5: a 1.00137 AU, e 0.10819, i 1.97686 degrees, node 112.19471 degrees, argument of perihelion 79.90863 degrees, mean anomaly 54.04586 degrees, period 366.01 days. Size about 19 metres from the magnitude, with published estimates of about 14 to 31 metres. The slate's "a 1.001 AU, period about 366 days" checks out against the current solution.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. Energy drift 7.3e-15, angular momentum drift 3.8e-15 over 900 frames.

| Quantity | Value |
|---|---|
| Published period (osculating) | 366.01 days |
| Measured period (perihelion passage to passage) | 362.45 days |
| Published eccentricity | 0.10819 |
| Measured eccentricity | 0.11012 |
| Perihelion | 0.88732 AU |
| Aphelion | 1.10692 AU |
| Closest to Earth in the window | 4.5 million km |
| Farthest from Earth in the window | 59.9 million km |
| Closest approach | 3.0 times outside Earth's Hill sphere |
| Loop closure after one Earth year | 0.026 AU, 3.9 million km |
| Loop size | 0.377 AU |
| Simulated span | 3.00 years at 36.525 days per second |

The measured passage interval runs 3.56 days under the published osculating period because Earth's pull shifts each perihelion passage, and this asteroid passes 4.5 million km from Earth inside the window. The bake's period check therefore uses a declared 1.5 percent tolerance for this film (the Kamo'oalewa film used 0.2 percent). The closing card prints the measured 362.45 days, and SCRIPT.md states the published 366.01 days beside it with the reason.

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors, 0 warnings. 811 frames checked, 0 occluded, 0 clipped, min hero diameter 33.2 px, fov_x 37.3 deg.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 33.0 px, max label slew 10.0 px.

## Preview gate: the look frames, read by eye

PASS. Frame 0: hook up, first card up ("TWO ORBITS, ALMOST ONE", 09 JUN 2026, 10.9 million km from Earth, 7.3 times outside the Hill sphere, with the 60-years-unseen notes), Sun at the focus, the two nearly overlapping ellipses, Earth and the asteroid together at the bottom. Frame 330 (11 s): "CHANGING FRAMES" card, coral trail drawn around most of the ellipse. Frame 420 (14 s): frame locked to Earth, Earth centred with the gold Hill ring, asteroid labelled "2025 PN7 36.6 M KM FROM EARTH", co-rotating badge up. Frame 720 (24 s): the loop wound around Earth, asteroid on the loop at 33.2 million km. Frame 899: closing card up ("2025 PN7: THE FULL COUNT", one orbit 362.45 days, closest 4.5 million km, farthest 59.9 million km, closest approach 3.0 times outside the Hill sphere, kept step since the mid-1960s, stay until about 2083, 128 years in all), loop closed around Earth.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings, on both the build's own verify step and a separate make verify run. H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.02707, minimum mean luma 5.529. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit. Two finished-film gate frames were read by eye: gate_07 (08 DEC 2027, in Earth's frame, 50.1 million km, 33.4 times outside) and gate_14 (01 JUN 2029, full count card, loop closed around Earth).

## Tests

The film's 6 tests pass inside the full suite: 388 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings in the apophis, clipper and yr4 tests). No failures. The Kamo'oalewa tests pass unchanged, which covers the shared-file generalisation.

## Honest defects

- The closing card prints "One orbit 362.45 days". That is the measured perihelion-to-perihelion interval in this three-year window. The published orbital period is 366.01 days. SCRIPT.md and the narration-ready facts carry the published value and the reason for the difference, but a viewer who only reads the card sees the smaller number.
- The asteroid's trail arc exits the right edge of the frame during the co-rotating half. That is the trail history from before the frame blend, drawn by the template. The Kamo'oalewa film has the same behaviour at the bottom right. The loop itself stays in frame and closes around Earth.
- Earth reads smaller than in the Kamo'oalewa film. This loop is bigger (0.377 AU against about 0.28 AU), so the camera sits at 24 units instead of 14 to keep the loop in frame.
- In the heliocentric half, the asteroid's label is suppressed while it rides within one label height of Earth, by the template's label rule. The two dots and their trails still read, and the panel carries the live distance.
- The Hill ring is drawn at five times the true 1.50-million-km radius, so the drawn ring reaches 7.5 million km. The asteroid's closest pass is 4.5 million km, which is inside the drawn ring and still 3.0 times outside the true boundary. A viewer could read the trail crossing the gold ring as a capture. It is not one. The panel's live clearance number is the true value, and the scaling is disclosed in SCRIPT.md. All body discs are also enlarged for visibility.
- The 128-year residence and the mid-1960s entry are published integration results, not something this three-year film integrates. The cards and script attribute them as published values.
