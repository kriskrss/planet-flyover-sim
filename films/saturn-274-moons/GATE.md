# GATE.md - Saturn's 274 Moons, Counted Around the Rings

Format 3 (sim with generation), stage A plain sim master for Sai's verdict. Not posted. The generation cut is built separately in gen/GEN.md.

## Deliverables (VM film folder)

- Master: `master.mp4`, 37,684,907 bytes, SHA-256 `27081cffeeeb15feed0597de0ebe3f81d36205d2139669d3f61f174d632e9305`
- Pulled from the Mac's `out/ig.mp4` by base64 over macssh, SHA-256 verified on arrival, byte for byte (make sync does not work).
- VM ffprobe: H.264, 1080x1920, 30 fps, 900 frames, 30.000 s video, 30.000 s AAC audio.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/saturn-274-moons/` (spec.yaml, SCRIPT.md, out/, plus the Mac `out/master.mp4` at 72,098,104 bytes, SHA-256 `56a116ef7844e89ee5883bdefcb2dcc3e6f48d6ac373e82270bd10a6d36d3428`).
- No new template: this film reuses the proven `saturn_moons` catalogue bake and template from F2 #2, restaged for the versus count (tilted camera, card opens on the other planets' 142, closing card states the Titan-to-shard size range). No shared repo files were edited by this run.

## Gate A: spec and wording

PASS, verify_spec 0 errors. Hook: "Can one planet have more moons than all the others together?" Every printed number is a published value or measured from the bake. Marker sizes are display sizes, disclosed in SCRIPT.md.

## Gate B1: physics truth bake

PASS. verify_truth 0 errors. 274 moons on true catalogue Kepler orbits (NASA/JPL mean elements), 146 before and 128 recognised on 11 March 2025, 19 later 2026 moons excluded from the snapshot, S/2009 S 1 added from its published orbit.

| Quantity | Value |
|---|---|
| Saturn before / new / after | 146 / 128 / 274 |
| All other planets combined | 142 (Jupiter 95, Uranus 28, Neptune 16, Mars 2, Earth 1) |
| New moons retrograde / prograde | 97 / 31 |
| Regular / irregular prograde / irregular retrograde | 22 / 55 / 197 |
| Saturn mu, catalogue median vs JPL | 37,935,935.1 vs 37,931,207 km3/s2 |
| Farthest moon | S/2020 S 44, 27.26 million km |
| Widest apocenter | S/2023 S 5, 40.91 million km |
| Field radius | 2.0 to 29.91 million km, pull-back 14.945x |
| Energy / angular momentum drift | 1.68e-14 / 3.85e-15 |

## Gate B0: visibility

PASS, 0 errors, 0 warnings, 6,667 hero-frame checks, min hero diameter 6.23 px, 0 occluded, 0 clipped.

## Gate B2: HUD bounds

PASS, 0 errors. All 900 frames: 0 overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 10.0 px.

## Preview and finished-film frames, read by eye

PASS. Preview sheet and finished frames at 2, 10, 17.5, 22.5, 27 and 29.5 s (gen/gate_frames/sim-sheet.jpg): opening card "EVERY OTHER PLANET: 142 MOONS", Saturn 146, Jupiter 95, Titan's orbit labelled 1.2 M KM; mid-film "COUNTING SATURN'S MOONS" with the counter rising against 142 as coral trails fill the tilted swarm; closing card "274 AGAINST 142", Titan 5,150 km, smallest new moons about 2 to 4 km. Clock runs 11 MAR 2025 through the day.

## Gate C and D: finished film

PASS. verify_film 0 errors, 0 warnings, run inside make build and again as make verify, both RC 0. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen pairs, 0 black frames. Score: original, minimalist piano and organ, D minor, 72 bpm.

## Tests

Full pytest suite: 393 passed, 5 warnings in 69.52 s. Warnings are pre-existing ErfaWarning dubious-year notes. No failures.

## Honest defects

- This is a dated snapshot. Saturn's count has grown since 11 March 2025 (19 more moons announced in 2026 in the pinned catalogue, excluded here). The film dates itself on screen and in the script; it does not claim 274 is today's total.
- The 128 light up innermost first between 6 and 24 s. That order is a display choice; the count is exact.
- Moon markers are display sizes. Titan (5,150 km) and a 2 to 4 km shard cannot share a true marker scale; the printed diameters are the published values.
- The widest orbit tips reach past the frame edge late in the film.
- Grey trails of the older irregulars cross the top of the frame in the opening seconds. They are true orbits passing through the field, not artefacts, but they are visually busy behind the hook.
