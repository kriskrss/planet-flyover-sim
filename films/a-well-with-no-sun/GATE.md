# Gate record: A Well With No Sun

## Verdict

PASS. All gates green on the final build. Nothing posted or uploaded.

## Master

- File: films/a-well-with-no-sun/out/master.mp4 (Mac repo)
- Size: 17,764,393 bytes
- SHA-256: 0fc435ca14f7d57e5f4b21200e09caf21380181651a8c69ed933291446291556
- Format: 1080 x 1920, 30 fps, 900 frames, 30.0 s, silent simulation with the repo score at -16.0 LUFS integrated.

## Gates

- Test suite: 145 passed (138 baseline after film 19, plus 7 new tests for this bake in tests/test_rogue_well.py).
- Gate A (verify-spec): passed.
- Gate B1 (verify_truth, inside make bake): passed.
- Gate B2 (verify_hud_bounds, inside make preview and make build): 900 frames checked, 0 overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 156.4 px, max slew 2.16 px on the final build.
- make verify: passed. 1080x1920, 30.0 fps, video 30.0 s, audio 30.0 s, duration delta 0.0, -16.0 LUFS, 0 frozen pairs, 0 black frames, moov before mdat.
- Score: repo audio kit, C minor, 56 bpm, -16.0 LUFS, LRA 1.8 LU, true peak -1.5 dBTP.

## Eye check

Preview frames and full-build frames were read by eye at 0 s, 7.5 s, 12.5 s, 15 s, 15.5 s, 18 s and 27 s. The Sun sits lit at the bottom of its funnel; the planet sits at the lowest point of its own well in both views; the rogue sheet runs flat and level to every edge; the mid-swing frames cross open dark between the two sheets, as staged.

## Build history

Three full builds. Builds 1 and 2 each passed every automated gate; both were rejected on the eye check, at the same frame: the end of the bound push-in (12.5 s).

- Build 1 (master 17,162,456 bytes): the push-in ended at distance 17, elevation 29. The frame filled with sheet surface at close range; neither the planet nor its well read.
- Build 2 (master SHA-256 f1a3f34bd156eb7360bb27f2480556ec1d183b88034f0ee3c71d63114322b8ea): the push-in ended at distance 23, elevation 32. The well read as a bowl, but the planet stayed hidden. A sight-line check against the baked sheet field found the cause: on the side away from the Sun, the Sun funnel's taper zone holds the sheet about 1.0 unit below flat at the planet rim's distance, and the sight line to the seat crossed that rim about 0.85 units under the surface. The seat was occluded, not misplaced: the projection record puts the seat at frame centre (540, 960) in both builds.
- Build 3 (the shipped master): the push-in ends at distance 21, elevation 38. The sight line clears the rim, and the planet sits visibly at the lowest point of its well on the Sun's slope. All gates re-run in full on this build.

Preview iterations before build 1, each re-gated: funnel widths widened (Sun eps 3.0 to 4.2, planet eps 1.15 to 3.5, both declared display choices; depths unchanged), the rogue sheet's accent light cut from 26000 to 2500 after it washed the sheet white, the opening widened to distance 40 so both bodies hold the frame, and the rogue settled keys raised to elevation 34 to 35 so the planet clears its own rim there.

## Disclosures

Carried in SCRIPT.md: the depth measure is the well ladder scale with funnel widths as display choices; body sizes follow the ladder power map; the drawn seat sits 18 units from the Sun's centre as a layout distance while the panel prints the computed values at a true 1 AU (drawn profile readings at the seat: sink 1.83 units, slope 0.10 units per unit); the planet is a matte sphere in a deep red stand-in colour; the discovery paper's two age sets are named, with the 12 Myr set declared.
