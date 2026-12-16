# GATE.md — 2024 PT5: A Mini-Moon for Exactly 56.6 Days

F2-11, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,114,289 bytes, SHA-256 `073e0595097eaa7ee35a9510f867050aa0264317d4ff3ab615b051052f4a0208`
- IG cut: `ig.mp4`, 1,599,633 bytes, SHA-256 `43925b0bccbb2a3f9f0682e924f0cba8dc78d63b87363c8a4a706a758ae431bf`
- Both pulled from the Mac by base64 over macssh, SHA-256 verified on arrival against the Mac hashes (make sync does not work). spec.yaml, SCRIPT.md and test_pt5_mini_moon.py pulled the same way.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/2024-pt5-mini-moon/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus 5 tests in `tests/test_pt5_mini_moon.py`).

## Method

Continued from the previous builder, which had left spec.yaml, SCRIPT.md, score and preview frames on the Mac but no master. The kamo_oalewa template in its capture variant: Sun, Earth and 2024 PT5 integrated as a three-body system (IAS15, rtol 1e-12) from 1 September 2024, Earth from the DE421 ephemeris and the asteroid from its JPL Horizons heliocentric state that day (solution JPL#70). 110 days at 3.67 days per second. First the two heliocentric orbits, then a three-second blend into Earth's co-rotating frame, where the bound arc bends around Earth and then lets go. Space check before the build: OK (361.6 GB free, home 114.4 GB against the 125 GB bar).

Three fixes were made to the inherited preview before building, all read off the preview sheet by eye:

- The capture trail was drawn in scene coordinates, so Earth's own travel across the scene drew a straight coral bar across the Earth-centred view. The trail now plots each past point at its Earth-relative offset, so it reads as the arc around Earth.
- Earth's disc nearly filled the true-size Hill ring (radius 0.19 against the ring's 0.2005 units), so the arc hugged the surface. Earth is now 0.135 units — the smallest the visibility gate allows in the wide opening shot — and the co-rotating camera sits at 3.6 units.
- Most of the Earth–PT5 separation is out of the ecliptic plane, so the top-down camera foreshortened it and the rock sat on Earth's limb. The co-rotating camera now tilts to 40 degrees during the frame blend, so the separation and the arc read true. The Hill ring reads as an ellipse at that tilt; it is still drawn at its true 1.50-million-km radius, no exaggeration.

## Gate A: spec and wording

PASS. verify_spec passed with 0 errors. Numbers as stated in SCRIPT.md: negative geocentric energy for 56.6 days, 29 September 20:02 UTC to 25 November 10:33 UTC 2024 (de la Fuente Marcos and de la Fuente Marcos, Research Notes of the AAS 2024, doi:10.3847/2515-5172/ad781f); about 10 metres across; spectrum matches lunar rock, likely ejected by an impact a few thousand years ago (Kareta et al., ApJL, 14 January 2025); NASA's count stated beside it — about nine times farther than the Moon, never captured by Earth's gravity, not quite a mini-moon; January 2025 pass at 1.8 million km; next return November 2055.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. Energy drift 8.7e-15, angular momentum drift 4.7e-15 over 900 frames.

| Quantity | Value |
|---|---|
| Days bound, measured in this integration | 56.8 days, 30 Sep to 26 Nov 2024 |
| Days bound, published | 56.6 days, 29 Sep to 25 Nov 2024 |
| Closest while bound | 3.5 million km |
| Farthest while bound | 4.0 million km |
| Sweep around Earth while bound | 27.6 degrees of 360 |
| Closest to Earth in the window | 1.97 million km (1.3 times outside the Hill sphere) |
| Earth's Hill sphere | 1.50 million km, drawn at true size |
| Orbital period, published | 372.02 days |
| Eccentricity, measured / published | 0.021477 / 0.021477 |
| Simulated span | 110 days at 3.67 days per second |

The measured episode runs about a day later than the published window at both ends because this film integrates three bodies where the published work used the full planetary ephemeris. The length matches to 0.2 days. The closing card prints the measured 56.8 days with the published 56.6-day count and dates directly under it.

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors, 0 warnings. 811 frames checked, 0 occluded, 0 clipped, min hero diameter 6.18 px, fov_x 37.3 deg.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 33.0 px, max label slew 10.0 px.

## Preview gate: the look frames, read by eye

PASS after the three fixes above. Frame 0: hook up, first card up ("ONE ORBIT, ALMOST EARTH'S", 01 SEP 2024, 2.0 million km from Earth, 1.3 times outside the Hill sphere), Sun at the focus, the two nearly overlapping ellipses. Frame 135 (4.5 s): "CHANGING FRAMES" card. Frame 269: bound card up (03 OCT 2024, 3.6 million km, 3.6 days bound so far, 2.4 times outside), Earth centred inside the gold Hill ring, rock and coral arc above it, well outside the ring. Frame 471: 28 OCT 2024, 4.0 million km, 28.3 days bound. Frame 734: released card (29 NOV 2024, 56.8 days bound in all, January 2025 pass and November 2055 return notes). Frame 899: closing card up ("2024 PT5: THE FULL COUNT", 56.8 days, 3.5 to 4.0 million km, Hill sphere 1.50 million km, sweep 28 degrees of 360, published count and NASA's not-quite-a-mini-moon line under it), full coral arc above Earth.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings, on both the build's own verify step and a separate make verify run. H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.00149, minimum mean luma 3.774. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit. Four finished-film gate frames were read by eye (gate_03 frame-change, gate_07 bound at 26 OCT, gate_11 bound at 26 NOV, gate_14 full count) and match the preview.

## Tests

The film's 5 tests pass inside the full suite: 393 passed, 5 warnings (the pre-existing ErfaWarning dubious-year warnings in the apophis, clipper and yr4 tests). No failures. The first full run failed one drift-guard test: the template read the capture keys under an `is_capture` condition the guard could not see, so the older Kamo'oalewa and 2025 PN7 truths failed. The two reads now carry explicit key guards — a guard-only change made after the build, with no effect on the rendered master — and the full suite then passed.

## Honest defects

- The closing card prints "56.8 days". That is the measured episode in this three-body integration. The published count is 56.6 days, 29 Sep to 25 Nov 2024, printed on the same card directly under the measured value, and the title and narration-ready facts carry the published number. A viewer who reads only the headline row sees 56.8.
- The bound arc sits above Earth rather than around it in screen terms, because most of the separation is out of the ecliptic plane. That is the true geometry at the 40-degree tilt, and the sweep counter carries the 28-degrees-of-360 count, but it does not look like an orbit around Earth — which is also the film's point: it never completed one.
- Earth still reads large inside the Hill ring. The disc is 0.135 units against the ring's 0.2005-unit radius, the smallest the visibility gate allows for the opening wide shot. The ring is true size and the rock's arc stays clearly outside it, but a viewer could still read the gap between surface and ring as small. The panel's live clearance number is the true value, and SCRIPT.md discloses the disc scaling.
- In the heliocentric opening the asteroid is a small dot riding near Earth on the shared ellipse; its label is suppressed while it sits within one label height of Earth, by the template's label rule. The panel carries the live distance.
- The January 2025 pass and the November 2055 return are published values, not integrated in this 110-day film. The cards and script attribute them as published.
