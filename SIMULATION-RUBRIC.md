# Planet Flyover simulation film rubric
_Draft v1, Dec 1, 2026. This rubric sets the creative, visual, data, and language rules for Planet Flyover physics-simulation films. It sits beside KIT.md, which continues to govern narrated world-flyover films._

## Purpose and format
Simulation films answer one concrete astronomy or physics question in one continuous shot, driven by real catalogues and a real numerical integrator. The viewer watches physical motion unfold while live numbers update on screen.

- **Default mode (silent simulation):** 24 to 35 seconds, vertical 1080x1920 at 30 fps, one continuous camera move, no spoken narration, no end card, and original instrumental music. When the video ends, it loops cleanly back to the opening frame on Shorts and Reels.
- **Optional narrated mode:** 45 to 60 seconds when Sai orders spoken narration for a topic that needs voice explanation. Narrated simulations follow the voice, pace, Attenborough register, and end-card rules in KIT.md in addition to this rubric.
- **One question per film:** Every film starts from one clear question or physical surprise, such as why night-sky constellations hold their shape over a human life while the Sun races around the Milky Way, how far Earth travels in one human lifetime, or which star will pass closest to our Solar System.

## Visual look
Simulation films use a dark schematic data-cinema look rather than synthetic camera footage. Space trajectories, gravity wells, and galactic orbits are invisible to a real camera, so the scene draws them cleanly and honestly.

- **Space background:** Deep neutral black (`#05070B`) with catalogue-positioned point stars sized and tinted from real magnitude and colour index. Never use blotchy painted nebula backdrops that muddy text contrast.
- **Primary bodies:** Emissive gold-white stars and galactic cores (`#FFD27D` to `#FFF6E5`) with restrained compositor fog glow. When planets or moons appear close to the camera, they use public NASA surface maps at hero scale with accurate axial tilt and terminator lighting, never flat untextured balls.
- **Motion trails and reference geometry:** Smooth bevelled 3D curves with alpha or emission taper along trail age so recent motion reads bright and older motion fades cleanly. Use distinct functional colours: warm coral or amber (`#FF5964` or `#F7A072`) for the primary trajectory, cool cyan (`#4CC9F0`) for reference planes, wave curves, or coordinate grids, and soft silver-white for secondary orbits.
- **Glow discipline:** Bloom applies only to emissive 3D light sources in the Blender pass before 2D text is composited. Glow never bleeds onto text, numbers, or leader lines.

## Camera choreography
- **One continuous shot:** No cuts, dissolves, or jump zooms inside a simulation film.
- **Motivated reveal:** The camera follows one smooth spline with eased velocity and a tracked target. A standard arc opens close enough to establish the moving subject within the first 2 seconds, tilts or rotates to reveal the geometry of the motion between seconds 4 and 12, and pulls back to show the full trajectory pattern while holding a stable composition for the final seconds so viewers can read the updating numbers.
- **Constant motion:** Static camera holds fail. Even during the closing readout phase, the simulation continues to advance and the camera maintains a slow, steady drift or orbit.

## Truth and scale honesty
True astronomical distances and body radii span nine to twelve orders of magnitude and cannot render to literal pixel scale in one frame. In simulation films, physical truth means real positions, real relative speeds, and a real integrator, paired with declared display scaling.

- **Two-layer separation:** Every film separates its physics ledger (`sim_truth`) from its 3D display mapping (`scene_map`).
  - `sim_truth` runs in real physical units (astronomical units, parsecs, light years, kilometres per second, and Julian or simulated years) from cited catalogues and equations of motion.
  - `scene_map` converts `sim_truth` coordinates into 3D Blender scene units using explicit scale formulas written down in the film's `spec.yaml`.
- **Honest numbers on screen:** Every distance, speed, angle, or year printed on screen comes directly from `sim_truth` at that exact simulation timestamp, never from compressed 3D render coordinates.
- **True starting epoch:** When a film opens at the present day (`0 YR` or `NOW`), every star and planet readout at frame 0 must match its current standard reference value (for example, Sirius at 8.6 ly and Alpha Centauri at 4.4 ly). If a film starts in the past or future, the clock readout at frame 0 states that epoch plainly so a viewer never mistakes a future drifted distance for today's sky.
- **Time multiplier clarity:** If the rate of simulated time changes during the shot (for example, holding near human timescales first and then accelerating to millions of years), the clock readout shows both the cumulative elapsed years and the live clock rate (`STAR CLOCK x1,000` or `1 SEC = 2,500 YR`).
- **Range honesty:** Quantities that astronomy knows only as a measured range, such as the Sun's galactic orbital period (225 to 250 million years) or galactic speed (about 230 km/s), are stated as ranges or rounded figures in captions and text, never with false decimal precision.
- **Scale disclosure:** Every simulation film's description and `SCRIPT.md` carry one plain line stating the data sources and noting that body sizes and orbital spacings are scaled for visibility.

## On-screen text, labels, and safe zones
Text on screen is sparse: one hook sentence at the top, tracked data labels in the frame, and the simulation clock at the bottom. No subtitles, logos, watermarks, or calls to action appear inside a silent simulation film.

- **Channel language rules bind every word:** Every hook line, label, counter caption, video title, description, and pinned comment obeys Planet Flyover's literal-truth and anti-slop rules (RUBRIC.md hard fails 12 and 13). Use plain, literal English. No figurative filler, no negative parallelism, no announcement openers, no AI vocabulary, no clickbait hyperbole, and no em dashes. If a hook line could sit unchanged on a generic motivational reel, rewrite it around the specific physical fact on screen.
- **Hook text:** Two short lines maximum at top centre, set in `Play Bold`, high contrast pale mint (`#A8E6CF`) or clean white (`#F4F7FA`), readable within 1.5 seconds on a phone screen.
- **Tracked object labels:** Rendered in a crisp 2D vector overlay pass driven by exact 3D camera-space coordinates from Blender. Each tracked star or planet shows a clean marker dot, a thin anti-aliased leader line, its standard proper name in `Play Regular`, and its live physical readout (for example, `Sirius  8.6 ly`).
- **Tabular digits:** All live counters and updating distances use tabular (fixed-width) numerals so digits never jitter sideways as numbers change from frame to frame.
- **Zero overlap:** Labels never overlap each other, never cross the hook text or bottom clock, and never flicker on and off rapidly. When tracked stars cluster in 3D projection, the 2D layout solver docks labels into a clean vertical column with leader lines pointing to each star's exact projected dot.
- **Dual-platform safe zone (1080x1920):** All text and counters stay inside the area clear of both YouTube Shorts and Instagram Reels player overlays:
  - Top `y >= 180 px`
  - Bottom `y <= 1540 px`
  - Left `x >= 64 px`
  - Right `x <= 1016 px` above `y = 920 px`, and `x <= 890 px` below `y = 920 px` (clearing the right-side Like, Comment, and Share icon stack).

## Music and sound
- **Original, claim-free score:** Every film uses an original instrumental composition generated or rendered for that film in Planet Flyover's house space palette: minimalist felt or grand piano arpeggios, warm organ pad underneath, and a subtle clock pulse where rhythmic time-passing helps the visual.
- **No copyrighted covers:** Recordings or covers of Hans Zimmer's *Interstellar* score or other copyrighted compositions are never baked into master files, even if available inside Instagram's in-app picker, because Planet Flyover publishes every master to both YouTube Shorts and Instagram Reels.
- **Musical pacing:** Camera phase changes (such as the tilt reveal or the wide galactic pull-back) align with bar boundaries in the score, and the ending resolves cleanly so looping playback feels natural.

## Quality scorecard (used during look development)
Before a new scene template enters routine rotation, judge it across five plain questions:
1. **Two-second clarity:** Watching on a phone with sound muted, can a viewer tell what object they are looking at and what is moving within the first 2 seconds?
2. **Physical grip:** Do orbital speeds, trail curvatures, and distance changes visibly obey gravity and geometry, with inner bodies lapping outer bodies and trails curving smoothly without polygonal kinks?
3. **Readability at arm's length:** Are planets, stars, trails, and every digit legible on a 6-inch phone screen without zooming in?
4. **Visual restraint:** Are blacks clean, glow restricted to real light sources, and active labels capped (8 to 16 named stars maximum at one time) so the frame reads as an observatory instrument rather than clutter?
5. **Replay pull:** Does the frame hold enough live, checkable motion that a viewer watches a second loop to follow a different planet or star label?

## Gravity sheet films (added Dec 2, 2026, Carbon gravity sheet plan)

- **Purpose and format:** silent builds run 24 to 35 seconds as standalone loops, or 45 to 55 seconds as slate masters sized to receive spoken narration plus the 8.21 second end card (56 to 62 seconds finished).
- **Visual look (Option 4B dual-palette standard):** Two formal palettes apply by film type, both rendered on one unified multi-focus mesh with exact analytic vertex normals and subtle 2-unit horizontal equipotential depth contours below `z = -6.0`:
  - **`matte_grey` (1-to-3-body physics explainers):** matte slate-grey elastic sheet (`#5A5E66`, Roughness `0.78`) with subtle anti-aliased world-space grid lines and full-range depth darkening down to `z = -17.0` over dark charcoal space (`#080A0E`), soft grazing area key light, muted 2K NASA planet spheres casting soft dimple shadows, and black holes rendered strictly as open `#000000` vertical throats, never as solid balls.
  - **`neon` (multi-rung scale ladders):** single-mesh open emissive wireframe (`#2563EB` blue on the flat plane easing smoothly to `#FFFFFF` white inside funnels over `#010103` space), with bodies and accretion rings visible cleanly through the wireframe cones.
- **Truth and scale honesty (analogy disclosure):** every gravity_grid film's SCRIPT.md and upload description states plainly that the sheet is a 2D height diagram of gravitational potential, not a physical fabric in space; that orbits run frictionlessly from real gravitational equations; and that well depths, body sizes, and spacings are scaled for visibility.
- **On-screen text (hud.mode):** full (hook, leader-line labels, clock), minimal_readout (one bottom safe-zone pill with active subject mass and escape speed, zero leader lines), none (clean wordless image for narrated-slate films; channel wording rules still bind SCRIPT.md and metadata).

## Standing Rules (Carbon Report 2026-12-22, Section 6A)

_Verbatim standing rules from Carbon rig review report (`2026-12-22`), Section 6A (also enforced in `SIMULATION-VERIFICATION.md`):_

### 6A. Stop Doing Immediately (Process & Design Anti-Patterns)
1. **STOP building silent 5-card textbox reels as the default rig workflow.** All 12 Dec 19 v7 proofs still burned 4.6 hours rendering `five_cards_v1` rounded-rect panels that spoil the answer on frame 0—directly opposite to Dec 22's winning narrated format.
2. **STOP fighting Mach banding with `±6 LSB` full-sky grain + `CRF 15 slow`.** It bloats files to `80–111 MB`, contaminates V1 occupancy, slows encoding 3×, and gets completely wiped out whenever `master.mp4 > 80 MB` triggers `CRF 23` `ig.mp4` re-encoding. Use adaptive gradient-only dither (`±1.5 LSB`) or 10-bit masters.
3. **STOP masking bad 3D renders with HUD cards or occupancy hacks.** `ton618/spec.yaml:138-140` literally moved Card 2 earlier (`u=0.20`) *"so the card covers any remaining dark frames"*; `venus` dimmed its defining 5-petal chord web to `alpha: 0.02` (making it nearly invisible!) just to stay inside V4 halo bounds. Fix the 3D shot/shader, never game the gate.
4. **STOP rendering photoreal black holes, nebulae, or planetary catastrophes with EEVEE translucent UV spheres, `POLY` sticks, and realized icosphere confetti.** Use either real ray-marched Kerr (`mlx`) / OpenVDB Volumes (Cycles Metal) OR let Muse video generation own organic/surface shots and composite rig counters on top.
5. **STOP chasing 6-hour full-rebuild calibration loops on `fill_frac` / `zoom_ratio` without locking `camera_rigs.py` and fixing preview speed first.**

## Approved optional formats (Dec 23, 2026)

A film can use any of these by setting `format_trial` in its spec (the key keeps its
name from the trial). Films that do not set one follow the default rules above. Every
film still has to pass every gate.

| Flag | What it allows | Limits |
|---|---|---|
| `text_only` | A minimal text film with no voice | No narration track in the same film |
| `near_still` | A camera that barely moves | At most 1.35x zoom and 2 degrees per second |
| `planned_cuts` | Hard cuts between set camera angles | Black hole films only, each shot at least 3 seconds |
