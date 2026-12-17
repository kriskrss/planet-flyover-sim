# Rig v6

Approved by Sai Dec 16, 2026, 12:18 AM PT. D1-D10 Option A defaults, phase order as proposed. Plan: Carbon rig v6 plan plus camera, script, competitor performance, and visual look brainstorms.

## Phase 1: camera, lighting, sky, gate fix

- Six named shot types in sim_core/shot_design.py compile to ContinuousOrbitRig keyframes. Raw keyframes stay valid (D1) and get the same gate floors: schema v3 raw films need zoom 2x or more, elevation 60 deg or less, dex and angular caps, or an explicit camera.raw_keyframe_waiver_reason counted in Gate B0 metrics. Nine legacy v3 specs still carry that waiver (dart-dimorphos-loop-v3, earth-in-the-cosmic-web, g5-solar-storm, galaxy-sizes-segue2-to-ic1101, ladder-stars-data-only, our-cosmic-address-fermi-bubbles, peg-visitor-data-only, probes-mercury-parker-messenger, sky-eclipse-track); black-holes-bh1-to-ton618, inside-europa-ocean and star-types-ladder were re-shot with named shots in Phase 2/3 and carry no waiver. tests/test_shot_design_v6.py scans the specs on disk so the waiver list cannot go stale.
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

## Phase 2: star glow, black holes, galaxies, halo

Implemented on branch rig-v6 (a3a62f5). Star glow and BH disc materials, galaxy morphology, Milky Way halo pinned data, phase2 truth checks. Proof films: black-holes-bh1-to-ton618 and star-types-ladder re-shot as scale_engulf_pullback, milky-way-halo-to-andromeda new. Tests: tests/test_phase2_materials_v6.py, test_phase2_truth_v6.py, test_phase2_wiring_v6.py.

## Phase 3: DEM, hero worlds

Implemented on branch rig-v6 (fbdfae3). Hero Earth/Europa worlds, solid cutaway, magnetosphere and eclipse builders, DEM pin tooling (tools/fetch_dem.py, data/dem_manifest.json, data/DEM_SOURCES.md). Proof films: g5-solar-storm, sky-eclipse-track, inside-europa-ocean (re-shot oblique_cutaway_orbit). Honest gap: all six DEM/mosaic products are UNPINNED. Real catalogue direct GeoTIFFs were located Dec 16, 2026 and recorded in the manifest with sizes (7.8 MB to 5.5 GB); every one is over the 4 MiB derived-product cap and is not a 2048x1024 product, and VM egress to planetarymaps.usgs.gov returned 403, so pinning waits on a Mac download plus offline derive/downsample. No spec claims a real DEM surface map. make verify-data prints the UNPINNED state. Tests: tests/test_phase3_dem_v6.py, test_phase3_wiring_v6.py, test_phase3_worlds_v6.py.

## Phase 4: pulsar perturber, Geminids, sparkline

Implemented on branch rig-v6 (836da8c, 5705e9b, f2f81ce). Pulsar perturber bake, ATNF pulsar pinned data, meteor-shower series, sparkline axis. Proof films: pulsar-flyby-ejects-uranus, geminids-phaethon-stream. Tests: tests/test_phase4_pulsar_v6.py, test_phase4_proofs_v6.py, test_phase4_sparkline_v6.py.

## Phase 5: compilations, Indic, re-cuts

Implemented on branch rig-v6 (0ae263f, d45c097). Compilation execute concat in tools/build_compilation.py (dry-run default, bridge cards, one continuous -16 LUFS score; make compilation EPISODES=<json> [EXECUTE=1]), Indic Hindi/Telugu/wordless variants, re-cut nominations and proofs (halley-turns-around-recut-v6, same-stars-every-night-recut-v6, voyager-light-day-v3 variants). Tests: tests/test_phase5_compilation_v6.py, test_phase5_indic_v6.py, test_phase5_recut_v6.py.

## Phase 6: POV, script shapes, BH optics, encounters, vector field, pulsar beams

Implemented on branch rig-v6 (ab7d527). P6.1/P6.2 POV and script shapes, P6.3 Kerr/geodesics/subrings (23.1x factor now also derived from integrated geodesics in tests, deflection continuity pinned), P6.4/P6.5 encounters and vector field, P6.6 pulsar magnetosphere beams. Proof films: earthset-over-lunar-limb, gravity-no-down-prem-earth, planet-day-lengths-spin-race, planets-at-moon-distance-horizon, pulsar-lighthouse-light-cylinder, tde-jet-from-earth-night-sky, three-body-bh-ns-wd-tidal-stream, ton618-kerr-strands-and-subrings, ton618-vs-1000-pulsars. Tests: tests/test_phase6_p61_p62_v6.py, test_phase6_p63_p66_v6.py, test_phase6_p64_p65_v6.py.

## Status Dec 16, 2026

Phases 1-6 are implemented on branch rig-v6, not merged to main and not posted. Spark review findings are being fixed in follow-up commits on the same branch. Still deferred: Mac verification (golden stills, rendered pixel checks, proof masters and previews; VM has no libEGL), DEM pinning (above), and Sai's verdicts on proof films before any posting.

## Sonification unit: orbit-event drum to pitch (Dec 16, 2026)

Implemented on branch rig-v6, uncommitted at Sai's order, Mac
validation separate. Reference: Ordo Mirabilis reel
instagram.com/reel/DfGEeI5j35z (58.3 s, drum per circuit, 1 s =
3.5 days, side view, fifty million times into E2/E3/E4,
Lissajous figures, then Beethoven). Proof film
films/jupiter-moons-laplace-resonance records the reference in
its SCRIPT.md and states the honest offset the reference rounds
away: at 50,930,000x, Ganymede 82.4 Hz, Europa 166.0 Hz
(about 13 cents sharp of the octave), Io 333.2 Hz (about
19 cents sharp of two octaves). Periods Io 1.769 d, Europa
3.551 d, Ganymede 7.155 d.

- Actor orbit_event_trigger (sim_core/orbit_events.py): one
  baked phase-crossing event list drives the drum audio sample,
  the radial beat-marker line in the runner (one line at the
  trigger phase crossing every orbit where its beat is generated;
  that orbit's segment blinks slightly, alpha 0.34 to 0.64, when
  its moon reaches the line; no whole-ring flash), a muted pulse
  dot flare, and the
  truth claims. Tempo holds 302,400x to 14 s, ramps in log
  speedup to 50,930,000x at 34 s. 247 drum events at or under
  24 Hz (Io 95, Europa 79, Ganymede 73). Laplace angle held at
  180 degrees. Moon dots fade past frame sampling; rings and
  the Lissajous inset (hud_overlay/lissajous.py, ratios 2.007:1
  and 2.015:1) carry the ratio.
- Sonification mode orbit_event_drum_pitch: drum bursts stamped
  at event samples, tone phase from the same phase integral,
  crossfade 4 to 24 Hz, stem written beside the score and mixed
  dry at the declared gain. Sound is the content, so the proof
  is the named exception to the licensed audio route: no
  full-volume licensed track over the drums.
- Seventh shot preset top_down_to_side_tracking: 82 degrees to
  8 degrees, target locked on Jupiter at the barycentre,
  top_down_reason required by schema and Gate A2.
- Schema and Gate A2 mirror guards pair the actor with the stem
  mode both ways. Tests: tests/test_sonification_jupiter_v6.py.
- Deferred to Mac: rendered marker-line blink and Lissajous inset,
  FluidSynth house score render (VM has no fluidsynth; the
  45 s stem rendered and measured -12.8 LUFS, peak -1.0 dBTP),
  proof preview and Sai's listen. The Ode to Joy section of the
  reference is not implemented.
