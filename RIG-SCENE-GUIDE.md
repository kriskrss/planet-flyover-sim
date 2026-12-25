# Adding a new scene film to the rig

Start with `AGENTS.md`. Use this guide only when a film needs a **new kind of scene**, such as a simulation or a new effect. If stars, planets, black holes, orbits, trails, the grid or a galaxy backdrop are enough, use `VISUAL-KIT.md` instead: it needs no new code.

Quality bars: the approved films in `RIG-BUILD-LIST.md`, shown in `references/approved/`.

## Pattern to copy

One scene is two modules, one spec and one check. Copy `sun_voyage` (particles, trails, galaxy) or `well_grid` (curved grid, stars, black holes).

| Piece | Where |
|---|---|
| Facts, positions, `bake_*`, `screen_track` | `sim_core/<scene>.py` |
| Drawing (MLX and Metal), `render_*_film` | `sim_core/<scene>_render.py` |
| Actor class, `ActorSpec` union, one-actor rule | `sim_core/spec_schema.py` |
| Bake branch and on-record disclosure | `sim_core/composable_bake.py` |
| Dispatch | `render_spec_frames` in `sim_core/kerr_raytracer_mlx.py` |
| Add both modules to the hash list | `blender_kit/render_stamp.py` |
| Scene check, called from `verify_visibility` | `verify/verify_visibility.py` |
| Black hole films only: add the actor kind | `tools/gate_results.py`, `verify/verify_bh_shadow.py` |
| Tests | `tests/` |
| Film | `films/<slug>/spec.yaml`, `SCRIPT.md` |

## Parts to reuse

- `VoyageRenderer`: `splat` (GPU points), `_line` (trails), `planet`, `rings`, `smooth_layers`; `make_galaxy` for a spiral galaxy.
- `WellGridRenderer`: `star` (any star colour), `hole` (ray-traced black hole in a window), `sheet` (curved grid), `sparkle`.
- `sim_core/repeat_bites.py`: a repeating cycle on one long orbit. `film_clock` keys are (second, lap, time from that pass), so it is slow at each pass and jumps the quiet part; `days_to_bite` is the countdown; `launch` gives gas its own orbit from any moment.
- `sim_core/cosmic_web_render.py`: 40,000 real galaxies, streams worked out from their pull, glowing crowds with name tags, two whole spiral galaxies up close. Wide soft points are painted at a quarter size, which made it many times faster. `sim_core/cosmic_web.py` has the map and the pull. The map itself is not in git: see `data/SOURCES.md`.
- `sim_core/norma.py`: gas pushed out of a spiral by a wind (`Gas.to(when)` gives any moment), new stars born in the tail, and galaxies on orbits in a cluster. `sim_core/norma_render.py` draws a turning spiral that loses its blue stars as its gas goes, and hundreds of galaxies that stay smooth up close. Needs the galaxy map in `data/local-only`.
- `sim_core/far_future_render.py`: two small galaxies torn into ribbons around ours, the Andromeda merger, then a pull back into the real galaxy map, which stretches, reddens and goes dark. `StretchedWeb` draws the map at any time from now. `sim_core/far_future.py` has the small galaxies' paths, `stretch` (how much farther apart galaxies are later), and `far_position`, a second camera that looks the same way from thousands of times farther back.
- `sim_core/trojans_render.py`: thousands of real asteroid orbits as glowing points that turn into sunlit rocks near the camera, with guide lines. `sim_core/trojans.py` has the orbits and a picture frame that rides with Jupiter and then stops.
- `sim_core/earth_laps_render.py`: the Earth at night or by day, from 400 km up to far away: sharp NASA maps with smaller copies for distance, thin air at the edge, a rising Sun with glare, and a path drawn over the turning ground. `sim_core/earth_laps.py` has the station's orbit and a picture frame that rides along and then stops.
- `sim_core/ground_flight_render.py`: real ground from space down to a few hundred metres up, with true shadows, dusty air, mist and stones. `sim_core/carve.py` adds the gullies, dunes and small craters a map is too coarse to show. `sim_core/ground_film.py` makes it a film: the camera follows `Guide`, a point that glides through the landscape. Maps come from `tools/fetch_ground.py`; a new place is a few lines in `data/ground_sites.json` and `WORLDS`.
- `sim_core/ring_flight_render.py`: from far above Saturn down between thousands of tumbling ice boulders. The camera's lane is kept free of ice. Film part: `sim_core/ring_film.py`.
- `sim_core/jupiter_flight_render.py`: from space through three layers of thick, sunlit clouds, with lightning. Film part: `sim_core/jupiter_film.py`, with a true thermometer.
- `sim_core/lava_flight_render.py`: an invented lava world, one formula from space down to the crust, with a giant star that rises at the end. Film part: `sim_core/lava_film.py`, which refuses a sunrise before the answer.
- `sim_core/storm_flight_render.py`: a blue gas planet from space down to its cloud tops, then glass flying sideways. Film part: `sim_core/storm_film.py`, which refuses glass before the answer. The same engine draws Kepler-16 b (`world: two_suns`), where a second, red sun slides out from behind the first. To add another gas world, add its colours to `LOOKS`.
- `sim_core/swirls.py`: a real fluid simulation that makes repeating maps of swirling cloud. The first run takes about a minute, then it is kept.
- `sim_core/saturn_rain_render.py`: Saturn and its rings close up, with the shadow each casts on the other, lumps of ice near the camera, and threads of light that follow curved lines. `ring_left` in `sim_core/saturn_rain.py` thins the rings away over time.
- `sim_core/neutron_stars.py`: two stars spiralling together with every real lap (`left_at` is the real time left, `angle` the laps turned). `sim_core/neutron_stars_render.py` has a grid whose waves leave the pair twice a lap, a flash, two jets, and a two-colour cloud whose particles fly straight out at `growth(t)`, so any moment can be drawn on its own.
- `KerrRaytracerMLX.render_frame_raw` returns light and a captured mask.

## Order of work

1. Check facts and sources. Say "may" or "about" where papers disagree.
2. Render a few small stills from a scratch script while the scene takes shape, then some at 1080x1920, which show flaws small ones hide.
3. Register the new scene everywhere it is needed. Search for `planet_birth` to see each place: the actor class, `ActorSpec` union and one-actor rule in `sim_core/spec_schema.py`; the bake branch in `sim_core/composable_bake.py`; `render_spec_frames` in `sim_core/kerr_raytracer_mlx.py`; the file list in `blender_kit/render_stamp.py`; `SCENES` and `open_scene` in `tools/preflight.py`; its own check in `verify/verify_visibility.py`; tests in `tests/test_format_trials_and_new_scenes.py`. Films with a black hole also need `tools/gate_results.py` and `verify/verify_bh_shadow.py`.
   - `anchors(t)` must report whatever fills the first frame, even a cloud, or the first-frame check fails.
   - Captions accept `\n` for a chosen line break.
   - Keep dense gas underexposed, or it turns into one flat blob. Judge glow at full 1080 width.
   - If a push-in and a shrinking subject cancel out, the picture stands still. Let the subject drift steadily across the frame as well.
4. `make preflight SLUG=<slug>` until nothing fails, and look at `out/preflight/stills.png` each time. Lit picture limit is 4.5% to 58%, and camera swing limit is 12 degrees per second (height and sideways angle added together), and the camera can be at most 60 degrees above the scene.
5. `make build SLUG=<slug>` in the background, 10 to 15 minutes. Exit 0 from `make` itself means every gate passed; confirm it in `GATE.md`.
6. `make review SLUG=<slug>`, then fill in `out/review/SCORECARD.md` honestly.
7. `make handoff SLUG=<slug>` for the silent, Muse and review copies (Muse gets the full-quality picture; the review copy is small enough to send), then write `out/MUSE-EDIT-NOTES.md` (copy the layout of an earlier film).

## Rules learned the hard way

- Never edit rig files or the spec while a film renders: the stamp check throws the render out.
- One render at a time: they share the GPU.
- Fix the shot, never the check.
- Text-only films set `format_trial: {text_only: true}`. The script needs "scaled for visibility" when sizes change, and the film says "Not to scale" on screen.
- Keep far bodies hidden until their moment, and keep real black in the frame. Haze fails the occupancy check. Only a Mars ground flight and the Jupiter fall, which end under a bright sky, get another rule for the middle frame (the user approved it on Dec 25, 2026): at most 2% burnt white, light and dark at least 0.30 apart, and a typical brightness of 0.60 or less. Their first frame still needs black space. The scene decides, so there is no setting for it. Don't add other scenes without the user's yes.
- Run tests in parallel parts. `test_sharded_render_jobs2_and_sync_dry_run` fails here because it needs a video from another film.

## Working rules for every film chat

- Work only in `/Users/test/workspace/planet-flyover-sim-zoom` (branch `rig-v10-zoom-ladder`). Do not change the original `planet-flyover-sim` folder. Another chat may be running: check `git status` and running renders first, and never use bare `git stash`.
- Do not commit, push or publish unless the user asks.
- Film format: 1080x1920, 30 fps, 30 to 35 s, text only, one continuous camera move. One question in the first frame, five to seven short text beats, and the answer in the last quarter.
- Reference frames in `/Users/test/workspace/planet-flyover-sim/camera-reference-frames-dec23/` are for structure only. Never copy a creator's branding or claims.
- Finish with: all gates passed, the full test suite run, the state updated in `RIG-BUILD-LIST.md`, and the review video, a silent copy under 30 MB and the Muse notes sent to the user.
