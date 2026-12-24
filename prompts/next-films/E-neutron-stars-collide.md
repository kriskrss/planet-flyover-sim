Build the film "Two Neutron Stars Collide" (slug `neutron-stars-collide`) in `/Users/test/workspace/planet-flyover-sim-zoom`.

Read `AGENTS.md` first, then `RIG-SCENE-GUIDE.md`, and follow both. This film needs new scene code. Run `make preflight` before every full build and `make review` after it. Then look at the closest finished film, `films/weight-grid-ladder`, for the quality to match or beat. Go ahead without a plan review; ask me only if a choice changes the story.

**Question:** Where does gold come from?
**Answer at the end:** Some of it came from crashes like this.

**Shots**
1. Close on a gold ring or a plain gold nugget, glowing softly, then dive into it until it dissolves into sparks. If this looks weak, open on the two stars instead.
2. Two tiny, brilliant blue-white stars circle each other on the curved grid.
3. They spiral closer and faster, sending ripples out across the grid.
4. They touch, stretch and merge in a flash.
5. Two narrow jets fire out, and a cloud of debris expands, turning from blue to red.
6. Pull back as gold sparks spread into space and drift toward a young solar system.

**How to make it**
- The orbit shrinks by the real gravitational wave formula, slowed down for the eye. Ripples on the grid must match the orbit: two waves per lap, spreading outward.
- Extend the `sheet` grid in `sim_core/well_grid_render.py` with the travelling ripple, and reuse its small bright star for each neutron star.
- Debris as 1 to 2 million glowing particles that expand and cool. The flash must not turn the whole frame white for more than a few frames.
- Live counter: laps per second.

**Check before writing any text**
- The real event GW170817: seen on 17 August 2017, about 130 million light years away, about 100 seconds in the detectors, total weight about 2.7 Suns. Sources: LIGO and Virgo 2017.
- How much gold is made is very uncertain, and other events such as rare supernovae may also make gold. Say "some", never "all", and never give an exact amount.
- Each star is about 20 to 25 km wide. Say on screen that the ripples are hugely exaggerated and the motion is slowed.

**Done when:** every gate passes, the tests are run, and you have sent me the review video, a silent copy under 30 MB for Muse, and the Muse edit notes. Do not commit until I say so.
