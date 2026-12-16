# Rig v6

Approved by Sai Dec 16, 2026, 12:18 AM PT. D1-D10 Option A defaults, phase order as proposed. Plan: Carbon rig v6 plan plus camera, script, competitor performance, and visual look brainstorms.

## Phase 1: camera, lighting, sky, gate fix

- Six named shot types in sim_core/shot_design.py compile to ContinuousOrbitRig keyframes. Raw keyframes stay valid (D1).
- Three zoom curves: log_exp_cruise, periapsis_hyperbolic, stepped_rung_log. Zoom floors 4x to 6x pullback, scale ladder higher.
- Author subject fill fraction, distance solved. Hero 38-72% frame width at frame 0, card-aware framing, thirds, elevation bands, lens per shot, zoom rate and dwell caps, angular cap 12 deg/s.
- SunLight always present from true heliocentric direction. HYG starfield default on (D2). Atmosphere rim masked by sun incidence. Ambient emission 0.01. Two-tier bloom. Vignette 0.15.
- Ladder star smooth shading and emission link fixed. Ring backscatter declared.
- Home pin placed first, 4-direction dodge, labels dodge pin. Zero overlaps by construction.
- Gate C2: native-res 2D Mach detector, WCAG contrast in active card boxes, float32 dither, crf16 dark-space encode. Golden still infrastructure in tests/golden_frames, stills created from Mac masters (D3).
- Script contract Gate A2 opt-in hard gate packaging.script_contract: v6. Card 1 rules, one hero number, time compression factor disclosed.
- Proofs re-shot: probes-saturn-cassini periapsis skim 4.8x, voyager-light-day-v3 home anchor 4.2x at 26 degrees.

Deferred to Mac verification: golden stills, banding hard ceiling calibration on decoded masters, rendered pixel checks (VM has no libEGL), frame 0 stills old against new for Sai before Phase 2.

Later phases: 2 star glow, black holes, galaxies, halo. 3 DEM, hero worlds. 4 pulsar perturber, Geminids. 5 compilations, Indic, re-cuts.
