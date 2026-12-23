# Planet Flyover simulation verification rubric
_Draft v1, Dec 1, 2026. Adapted from Planet Flyover's Gates A-D (RUBRIC.md v2) for Python + Blender physics-simulation films. A simulation film ships only on a full run of this rubric. A targeted recheck clears one named defect only; it never re-passes a film._

## Verdicts
- **PASS.** Every check in Gates A through D holds, with no notes.
- **PASS WITH NOTES.** No hard fail; every minor flaw is written into the film's `GATE.md` and named in the delivery message to Sai. Notes are strictly cosmetic and marginal, such as a leader line coming within 4 px of another leader line without touching text, or a true peak within 0.1 dB of the `-1.0 dBTP` ceiling.
- **FAIL.** Any hard fail below. A failed film is fixed in code or spec, re-rendered as needed, and run through the full A-D gate sequence again from the top. A failed film never goes to Sai as done and never enters the upload queue.

## Hard fails (any one fails the film immediately)
1. **Physics or catalogue mismatch:** Any on-screen distance, speed, orbital period, or star position disagrees with the cited catalogue (`HYG v4.4`, `JPL DE421` / `Horizons`, or textbook galactic parameters) at the stated simulation epoch beyond rounding (`+-1` in the last displayed digit). Checking Sirius at `t = 0 YR` and reading anything other than `8.6 ly` (`8.60 ly`) fails immediately.
2. **Clock-to-motion drift:** The bottom time counter (`YR` or `STAR CLOCK`) is keyframed independently of the physics step rather than driven by the exact `t_yr[frame]` array used to integrate body positions.
3. **Integrator blow-up or kinked trails:** Closed Kepler test orbits drift in total mechanical energy beyond tolerance (`|dE / E0| > 1e-4` over the film span in symplectic runs), planets orbit in the wrong sense or wrong period ratio, or trajectory curves show sharp polygonal corners from coarse step sampling.
4. **Sub-pixel or invisible hero subjects:** Primary bodies named by the film's hook or labels render as unresolvable 1-to-2 pixel specks during their featured camera phase, repeating the Nov 16 `solar_helix` v1 defect.
5. **Undeclared scale compression:** The film compresses distances, enlarges body radii, or accelerates time without recording the exact mapping in `spec.yaml` and stating the plain-language scale disclosure in `SCRIPT.md` and the upload description.
6. **Label collision, safe-zone violation, or digit jitter:** Any two text bounding boxes overlap on any frame, any text or counter crosses outside the 1080x1920 dual-platform safe zone (`x < 64`, `x > 1016` upper / `x > 890` lower-right icon zone, `y < 180`, `y > 1540`), or updating numbers jump horizontally because proportional digits were used instead of tabular numerals.
7. **Detached 3D tracking:** A label's marker dot drifts off the rendered 3D star or planet position by more than `3 px`, or stays visible on screen when its target object is behind the camera (`z_cam <= 0`).
8. **Bloom bleed on typography:** Compositor glow smears or halos the hook text, star labels, leader lines, or bottom clock. All 2D typography must be composited clean over the graded 3D render.
9. **Cuts, stalls, or dropped frames:** A silent simulation film contains a camera cut, a frozen stretch where consecutive frames are byte-identical while the simulation is active, a corrupt PNG frame in the sequence, or an output container whose duration or frame count mismatches `num_frames / fps`.
10. **Figurative filler in on-screen text or metadata (channel rule, RUBRIC.md hard fail 12):** Any hook line, label caption, title, description, or pinned comment uses vague metaphor where a literal fact belongs. Every written line must state a checkable fact, a measured comparison, or a plain observation.
11. **AI-slop phrasing in on-screen text or metadata (channel rule, RUBRIC.md hard fail 13):** Any text on screen or in the upload pack contains negative parallelism ("not X, it's Y", "not just X, but Y"), reflexive rule-of-three lists, announcement openers ("here's the thing", "let's dive in"), significance inflation ("highlighting its scale", "pivotal"), AI vocabulary ("delve", "tapestry", "intricate", "underscore", "seamless", "robust", "vibrant", "leverage", "serves as", "boasts"), or em dashes. If a hook line could sit in any video about any topic, it fails.
12. **Copyrighted or Content-ID-unsafe audio:** The score uses any Hans Zimmer melody, any unlicensed cover, or any Meta/Instagram in-app library track baked into the video file.
13. **Loudness or true-peak violation:** Final muxed MP4 integrated loudness sits outside `-14.0` to `-18.0 LUFS` (for instrumental simulation films; `-15.0` to `-17.0 LUFS` if narrated), or true peak exceeds `-1.0 dBTP` measured on the finished `.mp4` after AAC encoding.
14. **Missing dataset attribution:** A film using HYG, Gaia, or NASA/JPL data omits the required source credit line in `SCRIPT.md` and the video description (for example, `"Star data: HYG Database (Astronexus), CC BY-SA 4.0. Ephemerides: NASA JPL."`).
15. **Stale end card (narrated mode only):** When optional narrated mode includes the channel end card, failing to clear cached `card.mp4` after any card edit or failing to verify the card on extracted tail frames fails the build (RUBRIC.md hard fail 11).

## Gate A: spec, data, and wording check (before 3D rendering)
Run deterministically by `verify/verify_spec.py` plus a single read-only audit pass:
- `spec.yaml` validates against schema: duration, `30 fps` (or declared fps), frame count, camera spline waypoints, tracked object IDs, starting epoch, time-step schedule, and explicit `scene_map` scale parameters are all present.
- `SCRIPT.md` lists every factual claim, hook line, star/planet readout range, title, YouTube description, two-sentence Instagram caption, pinned comment, scale disclosure, and dataset attribution.
- Every catalogue object ID in `spec.yaml` resolves cleanly in local `HYG v4.4` or `JPL DE421` / cached Horizons data with no NaN positions, parallaxes, or velocities.
- Wording audit runs across hook text, labels, title, description, caption, and pinned comment against hard fails 10 and 11.

## Gate B: physics bake, HUD bounds, and look stills (before full render)
Split into automated math verification across all frames plus 4 full-size look stills:
- **Physics truth check (`verify/verify_truth.py`).**
  - Asserts frame-0 values in `truth_frames.npz` match standard reference values within tolerance (for example, Earth orbital period `365.256 +- 0.05 d`, Sirius distance at J2000/now `8.60 +- 0.05 ly`, Alpha Centauri `4.37 +- 0.05 ly`).
  - Asserts conservation laws on pure N-body / Kepler segments (`|dE / E0| <= 1e-4`, `|dL / L0| <= 1e-4`) and monotonic or declared `t_yr` progression with zero NaNs.
- **All-frame HUD geometry check (`verify/verify_hud_bounds.py`).**
  - Projects tracked 3D coordinates through the Blender camera rig across 100% of frames (`0 .. N-1`) without rendering heavy shaders.
  - Asserts zero bounding-box overlaps between any two labels, hook lines, or clock readouts across every frame of the film.
  - Asserts 100% safe-zone compliance (`1080x1920` dual-platform margins) on every frame.
  - Asserts every formatted label string matches `truth_frames.npz` at that frame.
- **Four-frame look check (rendered at full 1080x1920 with HUD composited).**
  - Sampled at `0%` (frame 0, thumbnail/opening), `25%` (initial reveal), `60%` (mid-flight transition), and `90%` (wide closing readout).
  - Visually inspected at full 1080x1920 resolution: primary bodies are clearly visible (never dots), colours match the Observatory Dark palette, bloom stays on light sources with crisp unblurred text, and leader dots sit dead-centre on their 3D targets.

## Gate C: full sequence render, composite, and audio mix
Run deterministically by `verify/verify_film.py`:
- **Sequence completeness.** Every 3D PNG frame `0000 .. N-1` and every composited frame exists on disk, is non-zero size, and decodes cleanly without read errors before `ffmpeg` encodes the master.
- **Container probe (`ffprobe`).**
  - Master MP4: `1080x1920`, `h264` (`yuv420p`, High profile), constant `30 fps` (or declared fps), valid `moov` atom (`+faststart`), exact frame count `N`, video and audio stream durations matching within `0.04 s`.
  - Instagram copy (built automatically if master exceeds 85 MB, or at 1080p/720p under the 100 MB cap): uses `apad=whole_dur=<exact_seconds>` (never bare `apad`), verified under 95 MB with matching audio/video duration.
- **Audio stem and master measurement (`ffmpeg -af ebur128`).**
  - Original score WAV checked for silence gaps, clicks at start/end, and duration match.
  - If silent-simulation mode (music only): integrated loudness `-14.0` to `-18.0 LUFS`, true peak `<= -1.0 dBTP` measured on the encoded `.mp4` (not the pre-mux WAV).
  - If narrated mode: narration stem near `-23 LUFS`, music ~`14 dB` below narration, final mix `-15.0` to `-17.0 LUFS`, true peak `<= -1.0 dBTP` on the encoded `.mp4`.

## Gate D: whole-film audit (before delivery or upload queue)
Combines full-timeline automated scanning with an independent visual inspection pass:
- **Dense 15-frame extraction and inspection:** Extract at least 15 full-resolution `1080x1920` PNG frames evenly spaced from `0.2 s` to `duration - 0.2 s` directly from the finished `master.mp4` (never from pre-encode intermediates).
- **Motion continuity scan:** Automated pixel-diff check across consecutive frames asserts zero unintended frozen frame pairs and zero all-black dropped frames.
- **Independent visual and data audit (Hydrogen gate pass):**
  - Inspects all 15 extracted MP4 frames at full resolution in a clean verifier context.
  - Cross-checks at least 3 star/planet numeric labels on early, middle, and late extracted frames against `truth_summary.json` to confirm live updates match the physics bake in the final encoded pixels.
  - Verifies hook legibility, trail smoothness, safe-zone clearance, and absence of compression blocking in dark gradients.
- **Metadata word-by-word check:** Title, YouTube description, Instagram two-sentence caption, and pinned comment checked word for word against `SCRIPT.md`, including data credits and scale disclosure.
- **Gate record:** `GATE.md` is written in full with exact metrics (`sha256`, byte size, frame count, duration, LUFS, dBTP, energy drift, HUD overlap count = `0`, and per-gate verdicts) before the film is marked ready.

## Launch and archive checks (standing channel operations)
Once `GATE.md` records `PASS` or `PASS WITH NOTES` and the master syncs from the M4 Max Mac to the Muse VM (`~/workspace/planet-flyover/films/<slug>/`), Planet Flyover's standing launch and archive rules apply unchanged:
- Space guard (`~/workspace/space_check.py`) passes on the Muse VM before staging.
- YouTube upload runs through the existing signed-in Studio session via the channel switcher (no `krishnakrss@gmail.com` account hint), duplicate title checked first, AI synthetic-scene checkbox set per Sai's ruling on simulation CGI, visibility Public (or scheduled per channel window), and pinned comment posted and verified live.
- Instagram Reel posts via `ig_batch.py` using the two-sentence caption rule, verified on the live profile and recorded in `ig-posted.json`.
- Local master and IG copy stay on the Muse VM until both YouTube and Instagram posts are verified live, then enter the 3-hour Drive archive batch (`Agent work` folder, verified by name, byte size, and `sha256`, ownership transfer invited via Drive web UI) before local cleanup. On the M4 Max Mac, `frames_3d/` and `frames_comp/` PNG sequences are deleted immediately after `GATE.md` passes so per-film disk footprint stays under 50 MB.

## Gravity sheet hard fails (added Dec 2, 2026)

- **Hard fail 16 (sheet clipping, floating bodies, or closed black hole floor):** any planet, moon, or star clips through the sheet mesh or floats detached above its dimple, or a black hole throat renders as a lit or closed floor instead of a dark open void.
- **Hard fail 17 (inverted well-depth order or broken Hill/ISCO physics):** on any shared sheet, a lighter body makes a deeper well than a heavier one (Moon < Earth < Jupiter < Sun < black hole must hold), moons drift outside their planet's dimple or intersect the planet sphere, or a stable black-hole test orbit sits inside 3 r_s.
- **Hard fail 18 (faceted dimples, torn funnel triangles, or exposed sheet border):** visible triangle creases or grid-crawl shimmer on moving planet dimples, stretched triangles across a black hole throat, or an unintended outer edge of the sheet entering the camera frame.

## Standing Rules — Stop Doing Immediately (Carbon Report 2026-12-22, Section 6A)

_Verbatim standing rules from Carbon rig review report (`2026-12-22`), Section 6A. Mandatory across all rig workflows and gate reviews._

### 6A. Stop Doing Immediately (Process & Design Anti-Patterns)
1. **STOP building silent 5-card textbox reels as the default rig workflow.** All 12 Dec 19 v7 proofs still burned 4.6 hours rendering `five_cards_v1` rounded-rect panels that spoil the answer on frame 0—directly opposite to Dec 22's winning narrated format.
2. **STOP fighting Mach banding with `±6 LSB` full-sky grain + `CRF 15 slow`.** It bloats files to `80–111 MB`, contaminates V1 occupancy, slows encoding 3×, and gets completely wiped out whenever `master.mp4 > 80 MB` triggers `CRF 23` `ig.mp4` re-encoding. Use adaptive gradient-only dither (`±1.5 LSB`) or 10-bit masters.
3. **STOP masking bad 3D renders with HUD cards or occupancy hacks.** `ton618/spec.yaml:138-140` literally moved Card 2 earlier (`u=0.20`) *"so the card covers any remaining dark frames"*; `venus` dimmed its defining 5-petal chord web to `alpha: 0.02` (making it nearly invisible!) just to stay inside V4 halo bounds. Fix the 3D shot/shader, never game the gate.
4. **STOP rendering photoreal black holes, nebulae, or planetary catastrophes with EEVEE translucent UV spheres, `POLY` sticks, and realized icosphere confetti.** Use either real ray-marched Kerr (`mlx`) / OpenVDB Volumes (Cycles Metal) OR let Muse video generation own organic/surface shots and composite rig counters on top.
5. **STOP chasing 6-hour full-rebuild calibration loops on `fill_frac` / `zoom_ratio` without locking `camera_rigs.py` and fixing preview speed first.**
- Gate A validates the sheet schema and the analogy disclosure. Gate B1 asserts monotonic well depths, sphere seating tolerances, the Galilean Laplace relation, and ISCO plunge behaviour. Multi-act sheet films render 6 preview stills (2, 25, 55, 70, 88, 96 percent) so every act is checked before the full render.
