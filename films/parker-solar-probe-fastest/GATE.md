# GATE.md — Parker Solar Probe: 692,000 km/h at 6.1 Million km

F2-6, Planet Flyover week slate. Format 2 schematic sim, silent master for Sai's verdict. Not posted.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,098,166 bytes, SHA-256 `a73857c368d49e948f81b051278a19f8739cb6bf5d5c5e9306bdad1dc0cd634c`
- IG cut: `ig.mp4`, 1,498,239 bytes, SHA-256 `438f8a53a45f94a9f34a8103ef165f7c14b93f9d013786a601ad22838f2eda4b`
- Both pulled from the Mac by scp over the same SSH link, SHA-256 verified on arrival (the base64 route was not needed: scp carried the files intact).
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/parker-solar-probe-fastest/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus 3 tests in `tests/test_parker_speed.py`).

## Gate A: spec and wording

PASS. verify_spec passed with 0 errors. Numbers re-checked against the live NASA release (27 Dec 2024) and Johns Hopkins APL pages at build time (10 Dec 2026): 24 December 2024, 06:53 EST, 3.8 million miles (6.1 million km) above the surface at 430,000 mph (692,000 km/h, 192 km/s), fastest human-made object, 22nd close pass. One fix was made at this gate: SCRIPT.md contained em dashes, which verify_spec forbids; all six were replaced with commas.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. Analytic Kepler propagation from the published elements (no integrator drift to measure). The bake was checked directly by the film's own tests:

| Quantity | Value |
|---|---|
| Period | 88.0 d (0.2409309 yr) |
| Semi-major axis | 0.387194 AU |
| Eccentricity | 0.88197 |
| Perihelion distance | 0.0457 AU from centre, 6.14 million km above the surface |
| Aphelion distance | 0.728687 AU |
| Speed at perihelion, from the sim's elements | 191.1 km/s (688,000 km/h) |
| Speed at perihelion, published | 192 km/s (692,000 km/h) |
| Speed at aphelion, from the sim's elements | 12.0 km/s (43,200 km/h) |
| Speed ratio, perihelion to aphelion | 15.9 |
| Simulated span in the film | 88.0 d at 2.933 d per second |
| Perihelion time in the film | 15.0 s, frame 450 of 900 |
| Laps completed, Parker | 1.00 |
| Laps completed, Mercury | 1.00 (87.969 d period) |
| Mercury | semi-major axis 0.387098 AU, eccentricity 0.2056, drawn true |

The sim's own perihelion speed (191.1 km/s) sits 0.5 percent under the published 192 km/s, because the published perihelion distance (6.1 million km) and period (88 days) are rounded. The film holds the published elements exact and carries the published 692,000 km/h in its cards.

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors, 0 warnings. 900 frames checked, 0 occluded, 0 clipped, min hero diameter 32.95 px, fov_x 37.3 deg.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, max label slew 10.0 px. The film uses hud.mode "none" with three staged cards only, because the stock Star Clock captions are year-scale and would be wrong for this 88-day film, and because the composable bake emits no per-frame speed array for a live speedometer. The cards carry every on-screen number.

## Preview gate: the three look frames, read by eye

PASS, after two fixes. Frame 0 (t=0): Parker cyan dot at aphelion on the left, Mercury bright at the top of its orbit, Sun glowing at the centre, first card up ("Top speed 692,000 km/h / Closest to the Sun 6.1 million km"). Frame 450 (t=15 s, perihelion): Parker cyan dot visible grazing the Sun's edge with the cyan trail sweeping around it, Mercury bright at the bottom, second card up ("Speed far from the Sun about 43,000 km/h / Speed at closest 692,000 km/h"). Frame 899 (t=30 s): Parker back at aphelion with its full trail loop, Mercury bright at the top, third card fading out ("One lap 88 days / Mercury's year 88 days too").

Fix 1: the first preview hid Parker behind the Sun at perihelion, because the Sun was drawn at radius 1.0 units while perihelion is only 0.46 units out. The Sun was shrunk to 0.35 units and Parker to 0.3, so the dot stays visible as it grazes the Sun. The small Sun is disclosed in SCRIPT.md.

Fix 2: the first preview rendered Mercury as a near-black textured ball, because the name "Mercury" matches a known planet in PLANET_TEXTURES, so the renderer builds it with the textured-planet material, which stays dark under schematic_matte with no light source. The body was renamed "Mercury reference" (internal name only; every card and SCRIPT.md still call it Mercury), so it renders as a bright emissive marker like Parker.

Trap found on the re-run: `make preview` reuses the existing `out/preview_3d` frames and does not re-render them, so the second preview composited new HUD cards onto the stale first-run 3D frames (byte-identical PNGs). The preview_3d and preview_comp directories were deleted and the preview re-run, and the fresh frames were verified by hash before being read.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.01384, minimum mean luma 1.024. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit. Two finished-film gate frames were read by eye: gate_07 (mid-film) shows Parker grazing the Sun at perihelion with the "FALLING TOWARD THE SUN" card; gate_14 (near the end) shows Parker back at aphelion with its full trail loop and the "EVERY 88 DAYS" card.

## Tests

The film's 3 tests pass. The full suite is 351 passed, 1 failed: `tests/test_ligeia_mare.py::test_bake_smoke` fails with `TypeError: column_stack() takes 1 positional argument but 3 were given` at `sim_core/ligeia_mare.py:199` (a NumPy 2.x API break). Both files are untracked, added by another lane for Titan's Ligeia Mare (F3-5) prep; this run did not touch them and the failure is unrelated to Parker. The 2 warnings are the pre-existing ErfaWarning about a dubious year in the apophis and yr4 bake smoke tests.

## Shared-file check

This run made no edits to shared files. The film uses the composable v2 path (schema_version 2, template composable): one kepler_bodies actor, linear_v1 scale map, hud.mode none with staged cards. No new template, bake module or registry entry was needed. New files only: `films/parker-solar-probe-fastest/` (spec.yaml, SCRIPT.md, GATE.md, out/) and `tests/test_parker_speed.py`. The F3 Enceladus lane building in the same repo at the same time was not touched.

## Honest defects

- The sim's perihelion speed is 191.1 km/s, 0.5 percent under the published 192 km/s, because the published perihelion distance and period are rounded. The cards carry the published 692,000 km/h.
- There is no live speedometer: the composable bake emits no per-frame speed array, so the speeds appear in staged cards rather than ticking live. The sixteen-fold speed change is shown by the dot's motion instead: it crawls near aphelion, races through perihelion, and climbs back out.
- The closing card ("EVERY 88 DAYS") fades out over the last frames and is nearly invisible on frame 899. That is the standard cosine fade, the same as the DART film.
- At perihelion the Parker dot overlaps the Sun's glowing edge (dot centre 0.46 units out, Sun drawn at 0.35). It stays visible and reads as grazing the Sun.
- Mercury's internal spec name is "Mercury reference" so the renderer draws it as a bright marker; the film calls it Mercury everywhere a viewer can see.
- The full pytest suite is not green: 1 unrelated failure in the Ligeia Mare bake module (see Tests).
