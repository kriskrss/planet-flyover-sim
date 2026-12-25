# Start here

This project makes short vertical space films (1080x1920, 30 fps, 30 to 35 seconds). Every model and person working here follows this page.

The bar: a film must look at least as good as the approved ones. Look at `references/approved/*.jpg` before you design anything.

## Which path

| The film needs | Read | Who |
|---|---|---|
| Stars, planets, black holes, orbits, trails, the grid, a galaxy behind | `VISUAL-KIT.md`. Copy `films/starter-kit-scene` and edit its settings. No new code | Any model |
| A flight from space down to the real ground of Mars, the Moon or Pluto | The first lines of `tools/ground_flight.py`. Copy a file in `data/flights/` and change its path. No new code | Any model |
| A flight into Saturn's rings, Jupiter's clouds, over a lava world, into a glass storm or under two suns | Copy `films/how-thick-are-saturns-rings`, `films/what-is-under-jupiters-clouds`, `films/a-year-that-lasts-18-hours`, `films/could-you-live-on-this-blue-planet` or `films/why-does-this-planet-have-two-sunsets` and change its text, and its `path.yaml` with `tools/flight_path.py`. No new code | Any model |
| A simulation or a new visual effect | `RIG-SCENE-GUIDE.md` | A strong model |
| Voice, music, final edit | The film's `out/MUSE-EDIT-NOTES.md` and silent video | Muse |

All planned work is in `BACKLOG.md`: update it whenever work starts, finishes or comes up. Film ideas and their details are in `RIG-BUILD-LIST.md`. Prompts are in `prompts/next-films/`. To study a reference reel, run `.venv/bin/python -m tools.reel_reader <reel folder>` and read the brief it writes in `strategy/reel-briefs/`; when the rig learns something new, update `data/rig_abilities.json`. The `PHASE*`, `RIG-V*` and `HYBRID` files are history: skip them.

## Steps

1. Check that nobody else is working: `git status`, and no `render_sharded` process running. In a new worktree, first run `bash tools/get_shared_data.sh <another worktree>`.
2. Write the question, the answer and five to seven short text lines. Find a source for every number.
3. Build the scene. Run `make preflight SLUG=<slug>` after every change (one to four minutes). Open `out/preflight/stills.png` and look at it every time.
4. Fix everything under "Fix before building". Look at each moment under "Check these by eye".
5. `make build SLUG=<slug>` in the background (10 to 15 minutes). Only exit 0 from `make` itself means every check passed, so do not hide it behind another command. Confirm with "Publish approved: Yes" in `films/<slug>/GATE.md`. Change no rig file and no film settings while it runs.
6. `make review SLUG=<slug>`. Look at every moment it flags in `out/review/watch.md`. Compare with the approved films and fill in `out/review/SCORECARD.md`. Under 3 on any line means fix the shot and go back to step 3.
7. Run the tests, then `make handoff SLUG=<slug>`, and write `out/MUSE-EDIT-NOTES.md`. Then run `bash tools/with_chip.sh make postpack SLUG=<slug>`: it finds every credit the post needs and makes three covers. Look at `out/post-pack/covers-in-the-grid.jpg`. Copy any it calls missing into the notes. A new data file needs a rule in `data/credits.json`.
   To test another start for a finished film, write `films/<slug>/opening-b.yaml` and run `tools/second_opening.py` (its first lines show how). It never touches the approved film, and the new version needs its own approval.
8. Send the user the review video, and the full paths of the silent video and the notes. Show your scorecard, weakest moment included.

**The goal of the channel: get people interested in this science through our art.** The beauty stops them. Then one true, surprising idea makes them curious enough to ask, share or look up more.

## What makes these films good

- One question in the first frame. The answer comes in the last quarter, with the best picture.
- One continuous camera move. Something real is always moving.
- Hide each new thing until its moment, then show it large.
- Real black around glowing things. No grey haze. Films that end under the sky of Mars or Jupiter need strong light and dark instead.
- Few words: at most about eight per line, never on top of a body.
- Beauty may bend the facts a little (size, distance, colour, speed, extra dust or ice), with a few small words on screen or one line in the post. What we say in words must be true. Use real values with sources, "about" or "may" where experts disagree, and say on screen when sizes or speeds are changed.

## Never

- Weaken a check, or set a waiver, to make a film pass. Fix the shot.
- Commit, push, publish or send anything outside this computer unless the user asks.
- Run two renders at once. When other sessions are working too, start every drawing job with `bash tools/with_chip.sh`, for example `bash tools/with_chip.sh make build SLUG=<slug>`: it waits for its turn.
- Use bare `git stash`: other chats share it.
- Copy another creator's branding, words or claims.
- Say a film is finished without having looked at the finished video.

## When stuck

After three tries at the same flaw, stop. Tell the user what you tried, show the still, and suggest handing that part to a stronger model.
