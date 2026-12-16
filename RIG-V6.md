# Rig v6

Approved by Sai Dec 16, 2026, 12:18 AM PT. D1-D10 Option A defaults, phase order as proposed. Plan: Carbon rig v6 plan plus camera, script, competitor performance, and visual look brainstorms.

## Phase 1: camera, lighting, sky, gate fix

- Six named shot types in sim_core/shot_design.py compile to ContinuousOrbitRig keyframes. Raw keyframes stay valid (D1) and get the same gate floors: schema v3 raw films need zoom 2x or more, elevation 60 deg or less, dex and angular caps, or an explicit camera.raw_keyframe_waiver_reason counted in Gate B0 metrics. Twelve legacy v3 specs carry that waiver, re-shot in Phase 2/3.
- Three zoom curves: log_exp_cruise, periapsis_hyperbolic, stepped_rung_log. Zoom floors 4x to 6x pullback, scale ladder higher.
- Author subject fill fraction, distance solved. Hero 38-72% frame width at frame 0, card-aware framing, thirds, elevation bands, lens per shot, zoom rate and dwell caps, angular cap 12 deg/s. Card-read dex cap 0.08 applies in every card window. Hero/awe presets declare foreground_element or foreground_none_reason. Frame 0 thumbnail test at 270x480 in the visual craft gate.
- SunLight always present from true heliocentric direction. HYG starfield default on (D2). Atmosphere rim masked by sun incidence. Ambient emission 0.01. Two-tier bloom. Vignette 0.15.
- Ladder star smooth shading and emission link fixed. Ring backscatter declared.
- Home pin placed first, 4-direction dodge, labels dodge pin. A pin with no clean slot is dropped by the renderer and Gate B2 fails that frame with the overlap area. B2 measures placement with the active card box as avoid box, same as composite.
- Gate B0 shot films: hero and secondary anchors must resolve, zero featured frames fails shot films too. Non-hero bodies stay out of diameter and clipping checks during a reveal pullback.
- Gate C2: native-res 2D Mach detector, hard ceiling 0.02, caller-stricter values enforced, unmeasurable contrast or banding is an error, flat-field banding warns by name. Calibration Dec 16, 2026, crf16 aq encode decoded: staircase 0.78 to 0.81, TPDF-dithered dark glow 0.000 to 0.002. WCAG contrast in active card boxes, float32 dither, crf16 dark-space encode.
- Visual craft gate wired into make preview, make build, and make verify: occupancy and frame 0 thumbnail hard-fail, golden SSIM 0.88 when goldens exist. Golden stills created on the Mac from approved masters (D3), missing goldens warn by name.
- Script contract Gate A2 hard gate for packaging.script_contract: v6 films and for every schema v3 five-card film with camera.shot. Legacy raw five-card films warn as migration debt. Card 1 rules, one hero number, time compression factor disclosed in SCRIPT.md.
- Proofs re-shot and contract-clean: probes-saturn-cassini periapsis skim 4.8x, Card 1 "Cassini flew 3 mission segments at Saturn", factor 63,115.2x. voyager-light-day-v3 home anchor 4.2x at 26 degrees, Card 1 "Voyager 1 is 24 light-hours away", factor 1,577,880x.

Spark review Dec 16, 2026 blocked commit 40d5535 on seven findings: banding ceiling, script contract opt-in, raw keyframe floors, B0 featured filtering, pin overlap, unwired visual craft, foreground and thumbnail and card-read cap gaps. All seven fixed in the follow-up commit on branch rig-v6.

Deferred to Mac verification: golden stills from approved masters, rendered pixel checks (VM has no libEGL), Cassini and Voyager proof masters, frame 0 stills old against new for Sai before Phase 2.

Later phases: 2 star glow, black holes, galaxies, halo. 3 DEM, hero worlds. 4 pulsar perturber, Geminids. 5 compilations, Indic, re-cuts. 6 per Carbon Phase 6 plan.
