Build the film "Voyager's escape" (slug `voyagers-escape`) in `/Users/test/workspace/planet-flyover-sim-zoom`, branch `rig-v10-zoom-ladder`, ready for my approval.

Read `AGENTS.md` first and follow its steps and its Never list. Then read `VISUAL-KIT.md` (split view, the galaxy, `trails_from`, tags), `films/rippling-galaxy/`, `films/split-view-example/`, `references/split-view.jpg` and `references/approved/*.jpg`. For structure only, look at `/Users/test/workspace/planet-flyover-sim/camera-reference-frames-dec24/03-thereasonroom-voyager1/`: never copy its branding, words or claims, and never publish its frames. Its weakness is a tiny spacecraft, so give Voyager big moments. Change nothing in the original checkout. Go ahead without a plan review; ask me only if a choice changes the story.

**Story, about 32 seconds.** One question in the first frame, the answer in the last quarter with the best picture.
1. Voyager 1 leaves Earth (1977) as one thin bright trail, bending past Jupiter (1979) and Saturn (1980).
2. Out past the planets and through the edge of the Sun's bubble, the heliopause (2012).
3. Split view: its path seen from the Sun, and seen from the galaxy, where the Sun and Voyager travel around the Milky Way together.
4. Pull back: after almost 50 years it is still very close to home compared with the nearest star.

**Rig work, kept small and general**
- A body that follows a table of real dated positions, with a trail and a year counter.
- The Sun's bubble as a faint glowing shell.
- A recognisable Voyager for close shots, drawn in code.
- Add it to the visual kit, explain it in `VISUAL-KIT.md`, add tests to `tests/test_visual_kit.py`, and list any new source file in `blender_kit/render_stamp.py`.
- Existing films must draw the same: compare a few frames of `rippling-galaxy` and `saturns-backward-moons` before and after.

**Check before writing any text**
- Use the NASA/JPL Horizons path for Voyager 1, and for the planets on the flyby dates. Save it as a small pinned file with a script in `tools/`, the way `tools/pin_saturn_moons.py` does.
- Check, don't remember: today's distance and speed, the heliopause date and distance, the direction, and whether it has passed one light-day. Older films `voyager-light-day-v3` and `voyager-one-light-day` may help, but recheck their numbers.
- Say it left the Sun's bubble, not the solar system: the Oort cloud is still far ahead. The bubble's shape is debated, so call the drawing illustrative.
- Say on screen when sizes, distances or speeds are changed.

**Care**
- Split view has only been tested with stills and preflight. This is its first full build.
- Keep my name, email and project out of every web request. Ask before downloading pictures, models or other media.

**Done when:** the build passes, you have watched the finished video, the scorecard is filled in honestly, the tests are run (one known failure: `test_sharded_render_jobs2_and_sync_dry_run`, a missing black hole video), and you have sent me the review video, the full computer paths of the silent video for Muse and the Muse edit notes, your score with its weakest moment, and source links. Do not commit until I say so.
