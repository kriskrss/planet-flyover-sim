# Phase 2 status report

**Date:** December 1, 2026  
**Branch:** `phase2` (branched from `phase1`)  
**Status:** Phase 2 exit gate **PASS**.

## Phase 2 exit gate results

| Check | Outcome | Measured output |
|---|---|---|
| Full `uv run pytest -v` suite (Phase 1 + Phase 2) | **PASS** | `20 passed in 20.65 s` (0 failed, 0 skipped): 13 Phase 1 tests (`test_sim_core.py`, `test_catalogues.py`, `test_integrators.py`) and 7 Phase 2 tests (`test_projection.py`, `test_hud.py`, `test_audio.py`). |
| 3D-to-2D projection parity (`test_projection.py`, limit `<= 1.5 px`) | **PASS** | Rendered 5 emissive markers in headless Blender 5.3 (`1080x1920`); measured pixel centroids against `screen_anchors.json`: max error **`0.5207 px`**, mean error **`0.3355 px`** (`center: 0.1999 px`, `upper_left: 0.5207 px`, `upper_right: 0.2733 px`, `lower_left: 0.4896 px`, `lower_right: 0.1942 px`). Behind-camera marker returned `z_cam <= 0` and `in_frame: false`. |
| HUD collision, safe-zone, and temporal slew (`test_hud.py`, `verify_hud_bounds.py`) | **PASS** | 60-frame, 18-star crossing stress test passed in both `right_column_docked` and `radial_callout` modes with `overlap_count = 0`, `safe_zone_violations = 0`, `behind_cam_labels = 0`, and `max_slew_px <= 15.0`. 4-frame test sheet passed Gate B2 with `overlap_count = 0`, `safe_zone_violations = 0`, `min_box_gap_px = 10.0 px`, and `max_slew_px = 10.167 px`. |
| Tabular `Play` numerals and 2x supersampled HUD (`test_hud.py`) | **PASS** | `Play-Regular` and `Play-Bold` tabular digit cells hold `< 1e-6 px` width variance across `0` to `9`; 2x supersampled `2160x3840` RGBA render downscales via Lanczos to `1080x1920` strictly inside dual-platform safe margins (`y in [180, 1540]`, `x >= 64`, `x <= 1016` upper, `x <= 890` below `y = 920`). |
| Original score + EBU R128 loudness + `verify_film.py` (`test_audio.py`) | **PASS** | 6.0 s FluidSynth (`UprightPianoKW-20220221.sf2`) + organ pad + clock tick WAV normalized to **`-16.0 LUFS`**, `LRA = 0.9 LU`, **`-1.8 dBTP`** (ceiling `-1.2 dBTP`), `0.0 s` silence gaps. Muxed `1080x1920` `30 fps` H.264 High `yuv420p` MP4 passed `verify_film.py`: post-AAC loudness **`-16.0 LUFS`**, post-AAC true peak **`-1.8 dBTP`** (`<= -1.0 dBTP`), `moov` before `mdat`, `180/180` frames, `0` frozen pairs, `0` black frames, `15` extracted PNGs. |
| Em-dash and en-dash sweep across codebase | **PASS** | 0 em-dash (`U+2014`) or en-dash (`U+2013`) violations across all Python, Markdown, and Makefile files. |

## Hydrogen visual audit verdict

- **Auditor:** Hydrogen (`flash_lite`, read-only single pass)
- **Inputs inspected:** `out/phase2_audit/frame_0.png` through `out/phase2_audit/frame_3.png` (`1080x1920`) and `out/phase2_audit/test_sheet_4up.png`
- **Verdict:** **PASS**
- **Audit summary:**
  1. **Crisp typography:** `Play` hook lines, star/planet labels, tabular distance digits, anti-aliased leader lines, and marker dots are sharp with zero bloom bleed or halo smudging.
  2. **Bloom discipline:** Blender 5.3 Compositor `Fog Glow` renders strictly on bright emissive 3D sources (Sun, bright galactic core, photon ring, bright stars) against the clean `#05070B` Observatory Dark space background.
  3. **Zero overlap and safe zones:** All hook lines, right-column docked labels, leader lines, and bottom Star Clock boxes stay separated with zero overlap and clear the lower-right Reels/Shorts icon stack (`x <= 890` below `y = 920`).
  4. **Observatory Dark palette (D2):** Deep black space (`#05070B`), warm gold spiral galaxy core (`#FFD27D`) with visible dark central Sgr A* marker and golden photon ring, cyan reference wave and rings (`#4CC9F0`), coral tapered motion ribbon (`#FF5964`), 2K textured Earth and Saturn in frame 0, white labels (`#F4F7FA`), and pale mint hook text (`#A8E6CF`).
  5. **Wording compliance:** Plain literal language on screen with zero em dashes, figurative filler, or banned AI phrasing.
- **Look-dev notes carried into Phase 3 templates:**
  - Use `subdivisions=2` with smaller close-up radii (`<= 0.09`) on foreground `HYG_Starfield` points so near stars stay round rather than showing low-poly facets up close.
  - Angle hero planets slightly off the Sun-camera axis (or add subtle fill) when opened at close range so the lit day-side 2K NASA surface map faces the camera instead of sitting backlit.

## What was built

1. **`blender_kit/`:**
   - `blender_kit/__init__.py`
   - `blender_kit/compat_53.py`: Blender 5.3 `BLENDER_EEVEE` + `AgX - High Contrast` setup, `#05070B` world background, GPU Compositor `Fog Glow` (`CompositorNodeTree`), `surface_render_method` wrapper, and linear color helpers.
   - `blender_kit/materials.py`: Ballesteros B-V star color converter, per-point star shader, 2K NASA planet PBR materials with real axial tilts (`PLANET_AXIAL_TILT_DEG`), Saturn dithered alpha ring builder, Catmull-Rom parallel-transport tube geometry, and tapered emissive trail ribbon shader (`trail_factor` attribute).
   - `blender_kit/galaxy_builder.py`: HYG point-cloud attribute generator, Geometry Nodes instanced starfield builder, procedural 4-arm golden spiral galaxy, dark Sgr A* black-hole core with glowing gold photon ring, and cyan `#4CC9F0` concentric ring and vertical wave reference curves.
   - `blender_kit/camera_rigs.py`: pure-NumPy C1 monotone PCHIP spherical camera rig (`ContinuousOrbitRig`) with quintic target blending and view-layer-synced Blender camera pose helper.
   - `blender_kit/project_2d.py`: `world_to_camera_view` pixel projector (`u`, `v`, `z_cam`, `in_frame`) and `screen_anchors.json` reader/writer.
2. **`hud_overlay/` and `verify/verify_hud_bounds.py`:**
   - `hud_overlay/__init__.py`
   - `hud_overlay/safe_zones.py`: `1080x1920` Shorts and Reels dual-platform safe-zone polygon, `BBox` geometry helpers, and reserved vertical layout bands.
   - `hud_overlay/layout_solver.py`: `HudLayoutSolver` supporting `right_column_docked` (1D isotonic PAV spacing + alternating slew projection) and `radial_callout` (2D separation + constrained fallback) with temporal smoothing and behind-camera culling.
   - `hud_overlay/draw_hud.py`: 2x supersampled Pillow renderer (`2160x3840` downscaled via Lanczos to `1080x1920`), fixed-advance tabular digit renderer for `Play-Regular` and `Play-Bold`, anti-aliased leader lines, marker dots, and alpha-over compositor.
   - `hud_overlay/composite.py`: FFmpeg H.264 High `yuv420p` `+faststart` master encoder and exact-duration `apad=whole_dur` Instagram copy encoder.
   - `verify/verify_hud_bounds.py`: Gate B2 100%-frame HUD collision, safe-zone, slew-rate, behind-camera, and `truth_frames.npz` parity verifier.
3. **`audio_kit/`:**
   - `audio_kit/__init__.py`
   - `audio_kit/score_gen.py`: original minimalist arpeggiated piano MIDI rendered via FluidSynth (`UprightPianoKW-20220221.sf2`), bar-aligned stereo organ pad, optional clock pulse tick, and loop-friendly cosine fades.
   - `audio_kit/loudness.py`: FFmpeg `ebur128` loudness/true-peak parser, iterative `alimiter` normalizer (`-1.2 dBTP` pre-AAC ceiling), and audio stem duration/silence/click checker.
4. **`verify/verify_film.py`, `Makefile`, `scripts/`, and `tests/`:**
   - `verify/verify_film.py`: Gate C/D verifier checking `1080x1920` H.264 High `yuv420p`, `moov` before `mdat`, video/audio duration sync, post-AAC LUFS and dBTP, PNG sequence integrity, zero frozen/black frames, and 15-frame PNG extraction.
   - `Makefile`: top-level targets (`test`, `verify-spec`, `bake`, `score`, `preview`, `build`, `verify`, `sync`, `clean`).
   - `scripts/render_phase2_test_sheet.py`: 4-frame `1080x1920` composite test sheet renderer used for the Hydrogen audit.
   - `tests/test_projection.py`, `tests/test_hud.py`, `tests/test_audio.py`: automated Phase 2 test suite.

## Blocked items

None. Phase 3 has not been started, as instructed.
