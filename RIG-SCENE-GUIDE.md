# Adding a new scene film to the rig

Read this first when building a film from the ideas in `RIG-BUILD-LIST.md`. Quality bars: `sun-around-milky-way` (approved) and `weight-grid-ladder`.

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
- `KerrRaytracerMLX.render_frame_raw` returns light and a captured mask.

## Order of work

1. Check facts and sources. Say "may" or "about" where papers disagree.
2. Render ten small stills from a scratch script and look at them. Then five at 1080x1920, which show flaws small ones hide.
3. Measure before the full render: `scene_occupancy` at 0 s and mid film (limit 4.5% to 58%, aim under 54%), and `analyze_motion_frames` at 2 fps (no Ken Burns hits).
4. `make bake SLUG=<slug>`. Stop if it fails. Camera swing limit is 12 degrees per second.
5. `make build SLUG=<slug>` in the background, 10 to 15 minutes. Exit 0 means every gate passed.
6. Look at a contact sheet. Check that no text or counter covers a body.
7. Make a silent copy, a review copy under 30 MB, and `out/MUSE-EDIT-NOTES.md` (copy the layout of an earlier film).

## Rules learned the hard way

- Never edit rig files or the spec while a film renders: the stamp check throws the render out.
- One render at a time: they share the GPU.
- Fix the shot, never the check.
- Text-only films set `format_trial: {text_only: true}`. The script needs "scaled for visibility" when sizes change, and the film says "Not to scale" on screen.
- Keep far bodies hidden until their moment, and keep real black in the frame. Haze fails the occupancy check.
- Run tests in parallel parts. `test_sharded_render_jobs2_and_sync_dry_run` fails here because it needs a video from another film.

## Working rules for every film chat

- Work only in `/Users/test/workspace/planet-flyover-sim-zoom` (branch `rig-v10-zoom-ladder`). Do not change the original `planet-flyover-sim` folder. Another chat may be running: check `git status` and running renders first, and never use bare `git stash`.
- Do not commit, push or publish unless the user asks.
- Film format: 1080x1920, 30 fps, 30 to 35 s, text only, one continuous camera move. One question in the first frame, five to seven short text beats, and the answer in the last quarter.
- Reference frames in `/Users/test/workspace/planet-flyover-sim/camera-reference-frames-dec23/` are for structure only. Never copy a creator's branding or claims.
- Finish with: all gates passed, the full test suite run, the state updated in `RIG-BUILD-LIST.md`, and the review video, a silent copy under 30 MB and the Muse notes sent to the user.
