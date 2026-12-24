Build the film "Birth of the Solar System" (slug `birth-of-the-solar-system`) in `/Users/test/workspace/planet-flyover-sim-zoom`.

Read `AGENTS.md` first, then `RIG-SCENE-GUIDE.md`, and follow both. This film needs new scene code. Run `make preflight` before every full build and `make review` after it. Then look at the closest finished film, `films/sun-around-milky-way`, for the quality to match or beat. Go ahead without a plan review; ask me only if a choice changes the story.

**Question:** Where did all this come from?
**Answer at the end:** One cloud of gas and dust, 4.6 billion years ago.

**Shots**
1. Drift through a dark, glowing cloud, lit from inside.
2. The cloud falls inward, spins faster and flattens into a disc.
3. The young Sun switches on in the centre and lights the disc gold.
4. Low over the disc as dust gathers into clumps and rings.
5. Growing planets carve dark gaps, with spiral wakes on both sides.
6. The haze clears and the planets are left circling. End on a view that matches the rings of the opening disc.

**How to make it**
- The most volumetric film so far. Ray march the cloud and disc with soft shadows and light scattered from the young Sun, on the GPU.
- Disc gaps and wakes should follow each planet's real position and grow with its mass. Add 1 to 2 million dust grains on real orbits for sparkle and motion.
- Planets, rings and trails from `sim_core/sun_voyage_render.py`; the Sun from `star` in `sim_core/well_grid_render.py`.
- On-screen clock in millions of years.

**Check before writing any text**
- Age of the solar system (about 4.57 billion years), how long gas discs last (a few million years), and that Jupiter formed early.
- Use the real ringed disc HL Tau (ALMA 2015) as the visual guide for the gaps, without copying the image.
- Say on screen that sizes are enlarged and that this shows the leading picture, not a recording.

**Done when:** every gate passes, the tests are run, and you have sent me the review video, a silent copy under 30 MB for Muse, and the Muse edit notes. Do not commit until I say so.
