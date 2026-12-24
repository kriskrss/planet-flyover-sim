Build the film "Stars Racing Around Our Black Hole" (slug `stars-around-our-black-hole`) in `/Users/test/workspace/planet-flyover-sim-zoom`.

Read `RIG-SCENE-GUIDE.md` first and follow it, including its working rules. Then look at the closest finished film, `films/sun-around-milky-way`, for the quality to match or beat. Go ahead without a plan review; ask me only if a choice changes the story.

**Question:** What are these stars circling?
**Answer at the end:** A black hole as heavy as 4.3 million Suns.

**Shots**
1. A swarm of bright stars looping around an empty, dark point. Do not show the black hole yet.
2. Orbits draw themselves as glowing trails until they form a tangled flower.
3. Pick out the star S2. The camera falls in beside it.
4. Ride along as it whips around at top speed, with the counter racing up.
5. The black hole appears, ray traced, with its true tiny size next to the orbit shown honestly.
6. Pull back to every orbit around that one point.

**How to make it**
- Use measured orbits for all the stars you can source (period, size, stretch, tilt), solved exactly. No made-up stars among the named ones.
- Trails from `_line` in `sim_core/sun_voyage_render.py`; the black hole from `hole` in `sim_core/well_grid_render.py`.
- Live counter: the speed of S2 in km per second.
- See `films/sixteen-years-around-nothing` and `films/s4716-black-hole-star` for data already in the project, and do not repeat those films.

**Check before writing any text**
- S2: about 16 years per lap, closest pass about 120 times the Earth-Sun distance, top speed about 7,700 km per second (just under 3% of light speed). Source: GRAVITY Collaboration papers and Gillessen et al. 2017.
- Mass of Sagittarius A* (already in `data/scale_ladders_pinned.json`).
- If the black hole or stars are enlarged, say so on screen. Any faint background stars are decorative.

**Done when:** every gate passes, the tests are run, and you have sent me the review video, a silent copy under 30 MB for Muse, and the Muse edit notes. Do not commit until I say so.
