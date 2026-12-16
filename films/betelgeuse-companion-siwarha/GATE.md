# GATE.md - Betelgeuse's Companion Siwarha

Format 3 (sim with generation), stage A plain sim master for Sai's verdict. Not posted. The generation cut is built separately afterwards.

## Deliverables (VM film folder)

- Master: `master.mp4`, 3,012,538 bytes, SHA-256 `2d0dc16955399ca6827eafb1d009d6bc65bc22a1231622aad33bfb5f40c51507`
- Pulled from the Mac's `out/ig.mp4` by base64 over macssh, SHA-256 verified on arrival, byte for byte (make sync does not work).
- VM ffprobe: H.264, 1080x1920, 30 fps, 900 frames, 30.000 s video, 30.000 s AAC audio, 3,012,538 bytes.
- Mac film dir: `/Users/test/workspace/planet-flyover-sim/films/betelgeuse-companion-siwarha/` (spec.yaml, SCRIPT.md, GATE.md, out/, plus the Mac `out/master.mp4` at 4,807,871 bytes, SHA-256 `925e9e59842ec229ad9c228cc55504e3a0b4a4a31f4375ccd9eaeb3d93a15fbd`).
- The score lives in the master's own audio; no separate score file was pulled.
- New template `betelgeuse_companion`, extending the white_dwarf_transit pattern: `sim_core/betelgeuse_companion.py`, `blender_kit/templates/betelgeuse_companion.py`, `tests/test_betelgeuse_companion.py`, plus wiring in `sim_core/spec_schema.py` (BetelgeuseCompanionSpec) and `sim_core/bake.py` (import and dispatch). No other shared files were edited by this run. A parallel film (europa-clipper-detour) was building in the same repo during the render and the test run.

## Gate A: spec and wording

PASS. verify_spec passed with 0 errors. The hook is "What star orbits inside another star's atmosphere?" The Gemini detection is probable, so the hook, cards, labels, script and metadata say "probably" and "astronomers think" wherever they name Siwarha. Period spread and mass spread are stated in SCRIPT.md: 2,110 days used (MacLeod et al. 2025), 2,170 days in Goldberg et al. 2024, about 2,100 days in Dupree et al.; mass about 1.5 Suns used (Howell et al. 2025), 0.6 plus or minus 0.14 Suns in MacLeod et al.

## Gate B1: physics truth bake

PASS. verify_truth passed with 0 errors. Energy drift max 6.43e-16, angular momentum drift max 3.50e-16 over 900 frames.

| Quantity | Value |
|---|---|
| Period | 2,110 days, 5.7769 years |
| Orbit radius | 2.3 stellar radii |
| Betelgeuse radius | about 700 Suns, 3.2553 AU, drawn 1.0 units |
| Separation from centre | 7.4873 AU |
| Height above surface | 4.2319 AU, printed about 4 AU |
| Clock | 0 to 2,110 days in 30 s, 70.3333 days per second |
| Front crossing | day 1,055.0, at 15.0 s |
| Wake start | frame 450 of 900, the front crossing |
| Orbits counter | 0 at start, 1 at the end |
| Implied system mass, not printed | 12.578 Suns from the rounded inputs |
| Companion speed, derived, not printed | 38.6 km/s |

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors, 0 warnings. 900 frames checked, 0 occluded, 0 clipped, min hero diameter 307.74 px, fov_x 37.3 deg. The checked hero is the Betelgeuse disc, the camera target.

## Gate B2: HUD bounds

PASS. verify_hud_bounds passed with 0 errors. All 900 frames checked: 0 label overlaps, 0 safe-zone violations, 0 behind-camera labels, min box gap 38.16 px, max label slew 10.0 px.

## Preview gate: the look frames, read by eye

PASS after two look fixes. First preview: the disc washed out pale peach and the atmosphere band read as a solid brown ring with a hard edge. Fixes: deeper orange disc at lower emission, atmosphere band rebuilt with a radial fade to no hard edge, camera pulled back, companion marker toned down. Final preview sheet and the finished-film gate frames were read by eye:

- Frame 0 (gate_00, +14 days): hook, first card "A STAR INSIDE THE ATMOSPHERE", One orbit 2,110 days, Orbits completed 0, "Astronomers think Siwarha is probably there. It starts behind Betelgeuse." Siwarha sits at the top edge of the disc, behind it, labelled "PROBABLY THERE, 2.3 RADII OUT". Clock +14 DAYS, 1 SEC = 70.3 DAYS.
- Mid first half (gate_04, +610 days): Siwarha on the left of the orbit ring, no wake yet. Correct: the wake forms only after the front crossing.
- Front crossing (gate_07, +1,055 days): second card "IN FRONT: THE WAKE FORMS", Orbit radius 2.3 star radii, Orbits completed 0, Hubble wake notes. Siwarha crosses the lower face of the disc and the wake is just starting behind it.
- Second half (gate_10, +1,503 days): Siwarha on the right with a pale mint wake arc trailing behind it along the orbit.
- End (gate_14, +2,096 days): closing card "ONE ORBIT, THEN THE FALL", Orbits completed 1, Swallowed within about 10,000 years, 650 light-years and 700 Suns notes. Siwarha nears the top of the disc again, wake trailing.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings, run twice (once inside make build, once as make verify, both RC 0). H.264 High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black frames, minimum frame difference 0.07667, minimum mean luma 8.226. Score: original, minimalist piano and organ, D minor, 72 bpm, generated by the repo audio_kit.

Build note: the first make build lost its SSH session at frame 725 of 900. The render continued on the Mac to frame 837, then stopped. A second make build, run detached on the Mac, skipped the existing frames, rendered the rest, composited, encoded and verified. No frame was re-rendered with different settings; spec, script and truth were unchanged between the two runs apart from the look fixes made before the first build.

## Tests

The full pytest suite passes: 372 passed, 5 warnings in 79.94 s. The warnings are pre-existing ErfaWarning dubious-year notes in other films' bake tests. The count includes the parallel europa-clipper-detour tests and the 3 new betelgeuse_companion tests. No failures.

## Honest defects

- The closing card shows Orbits completed 1 from 24 s as the full count of the film. The bake counter itself reaches 1 only on the final frame interval, at the loop point where the orbit closes. The first two cards show the live counter at 0.
- The atmosphere band is a flat diagram band in the orbital plane. Its near side crosses the lower face of the disc and leaves a faint horizontal chord line across the disc.
- The companion marker is enlarged for visibility and its core blows out white with a cyan halo. Its size is not to scale. SCRIPT.md discloses this.
- Betelgeuse is a flat emissive disc with no surface granulation. The film is an orbit diagram and the disc reads as a diagram disc.
- When Siwarha is behind the disc near the start and the end, its label leader line is long and the marker itself is partly hidden by the disc edge. The label stays readable and verify_hud_bounds reports 0 overlaps.
- The separation, radius and period are rounded published values. The system mass they imply, about 12.6 Suns, is recorded in the bake summary and is not printed as the mass of Betelgeuse.
