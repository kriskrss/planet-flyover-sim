# GATE.md - The Great Red Spot, Measured Shrinking for 145 Years

Format 3 (sim with generation), stage A plain sim master for Sai's verdict. Not posted. The generation cut is built separately afterwards.

## Deliverables (VM film folder)

- Master: `master.mp4`, 2,953,844 bytes, SHA-256 `8682a84e55f04accf3506ee057eb0458c06aca66b0bcc2566d3d6dafbdb9b029`
- Pulled from the Mac's `out/ig.mp4` by base64 over macssh, SHA-256 verified on arrival, byte for byte (make sync does not work).
- VM ffprobe: H.264, 1080x1920, 30 fps, 900 frames, 30.000 s video, 30.000 s AAC audio, 2,953,844 bytes.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/great-red-spot-shrinking/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus the Mac `out/master.mp4` at 4,675,418 bytes, SHA-256 `75b35dec7dea80f81bfc4c51e853bd506f791d9a3c257fa8e5105bad816779fc`).
- The score lives in the master's own audio; no separate score file was pulled.
- New template `great_red_spot`: `sim_core/great_red_spot.py`, `blender_kit/templates/great_red_spot.py`, `tests/test_great_red_spot.py`, plus wiring in `sim_core/spec_schema.py` (GreatRedSpotSpec) and `sim_core/bake.py` (import and dispatch). No other shared files were edited by this run. Other slate films were building in the same repo during the render and the test run.

## Gate A: spec and wording

PASS after one wording fix. The first verify_spec run failed on a missing plain-language scale disclosure in SCRIPT.md; the disclosure now states parts are scaled for visibility, and verify_spec passed with 0 errors. The hook is "Watch a storm shrink from three Earths wide to one". Every printed number is a published measurement or measured from the bake. The interpolation between the 1879 and 2014 endpoints, the schematic short axis, and the sixfold depth-slab thickness are disclosed in SCRIPT.md and in the spec header.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. This is a measurement chart, not a fluid simulation: the bake holds the published widths and checks them at the phase boundaries.

| Quantity | Value |
|---|---|
| Width in 1879 | 41,000 km, 3.218 Earth diameters |
| Width in 2014 (Hubble, 21 April 2014) | 16,500 km |
| Hubble 2023-24 cycle | 90 days, red-ellipse major axis 12,881 to 14,233 km |
| Width printed for the cycle | 12,900 to 14,200 km |
| Final width (cycle mean) | 13,557 km, 1.064 Earth diameters |
| Depth (Juno gravity, 2021) | 300 plus or minus 100 km, no deeper than 500 km; printed 300 to 500 km |
| Earth diameter | 12,742 km |
| Chart scale | 1 scene unit per 5,000 km |
| Film clock | 1879 to 2014 in 18 s, settle to 20 s, one 90-day cycle in 5 s, depth hold to 30 s |

Sources verified live at build time, Dec 10, 2026: NASA/ESA Hubble release, 15 May 2014 (41,000 km late 1800s, 16,500 km in 2014); Simon et al., Planetary Science Journal 5:223, 2024, Table 3 (12,881 to 14,233 km over December 2023 to March 2024); Parisi et al., Science 374:964-968, 2021 (300 plus or minus 100 km, no deeper than 500 km); Bolton et al., Science, 2021 (microwave, over 350 km).

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors and 0 warnings. The camera target is the chart centre ("focus"), which resolves to no hero body, so the gate's per-hero checks do not apply (frames_checked 0, the ligeia_mare pattern).

## Gate B2: HUD bounds

PASS. verify_hud_bounds passed with 0 errors. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 25.75 px.

## Preview gate: the look frames, read by eye

PASS after look fixes. First preview: black gaps showed between the wavy band strips, and the HUD clock sat on the middle Earth outline. Fixes: band edges share one wave phase with a small overlap, the Earth row and depth slab moved up, the camera pulled back, and the depth slab thickness cut from tenfold to sixfold exaggeration. The slab reveal was also rebuilt so it grows in place instead of sliding in from the origin, and the cloud-top line now appears only with the slab. Final preview sheet and finished-film frames (2, 10, 17.5, 22.5, 27 and 29.5 s) were read by eye:

- 2 s (YEAR 1894): card "THREE EARTHS WIDE, THEN SHRINKING", Width 40,160 km, Earths across 3.15. The red oval nearly fills the ghost ring. Three Earth outlines sit under the bands.
- 10 s (YEAR 1954): Width 26,717 km, Earths across 2.10. The oval has shrunk well inside the white 1879 ghost ring.
- 17.5 s (YEAR 2010): Width 16,556 km, Earths across 1.30, closing on the 2014 Hubble value.
- 22.5 s (DAY 45 OF 90): card "HUBBLE WATCHED IT JIGGLE", Width 12,881 km, the cycle minimum, One cycle 90 days.
- 27 and 29.5 s (JUNO DEPTH, 2021): card "WIDE, BUT ONLY A PANCAKE DEEP", Depth 300 to 500 km, Width 13,557 km. The red depth slab sits under the Earth row.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings, run twice (once inside make build, once as make verify, both RC 0). H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.04222, minimum mean luma 39.255. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit.

## Tests

The full pytest suite passes: 382 passed, 5 warnings in 67.76 s. The warnings are pre-existing ErfaWarning dubious-year notes in other films' bake tests. The count includes the 4 new great_red_spot tests and any parallel slate films' tests present at run time. No failures.

## Honest defects

- The width between the 1879 and 2014 measured endpoints is a smooth film interpolation, not a year-by-year measurement series. SCRIPT.md and the spec header say so; the film itself does not print the caveat.
- The oval's short axis is schematic (15,000 to 12,900 to 9,900 km), following the reported oval-to-rounder change. Only the long axis is measured frame by frame.
- The depth slab's thickness is exaggerated sixfold so the 300 to 500 km depth can be seen. At true chart scale it would be a hairline. Its width keeps the final spot width at scale.
- The depth slab sits low in the frame and the HUD rate line ("DEPTH 300 TO 500 KM") prints across its top edge in the closing seconds. The slab and the card still read clearly.
- The bands, white ovals and wake blobs are flat chart furniture, not a view of Jupiter. The Earth outlines are empty blue discs at chart scale.
- The 41,000 km starting width is the late-1800s historical gauge reported by NASA/ESA in 2014, printed at the 1879 start of the continuous record. It is an "about" value, as SCRIPT.md states.
