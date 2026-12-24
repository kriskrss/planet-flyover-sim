Build the film "A Star Torn Apart by a Black Hole" (slug `star-torn-apart`) in `/Users/test/workspace/planet-flyover-sim-zoom`.

Read `AGENTS.md` first, then `RIG-SCENE-GUIDE.md`, and follow both. This film needs new scene code. Run `make preflight` before every full build and `make review` after it. Then look at the closest finished film, `films/weight-grid-ladder`, for the quality to match or beat. Go ahead without a plan review; ask me only if a choice changes the story.

**Question:** What happens when a star gets too close?
**Answer at the end:** Half of it escapes. Half feeds the black hole.

**Shots**
1. Close on a calm, glowing Sun-like star. Something dark hides the stars ahead.
2. The black hole comes into view as the star speeds up.
3. The star stretches into an egg, then a long glowing ribbon.
4. The ribbon whips around the hole. One half flies outward, the other curls back.
5. The returning stream hits itself, flares and settles into a bright disc.
6. Pull back to show the escaping arc and the glowing disc together.

**How to make it**
- Simulate it. Start with gas particles in a self-gravitating star and a relativistic-style pull toward the hole. If that is too slow, use the standard method: at closest approach give each particle its own orbit by its energy, and say so in the script.
- 1 to 3 million particles, coloured by temperature and density, drawn as smooth glowing gas rather than dots.
- Star surface from `star` and black hole from `hole` in `sim_core/well_grid_render.py`. The disc must grow from the returning gas; fade the ray-traced disc in only as it arrives.
- Check `sim_core/tidal_disruption.py` and `films/three-body-bh-ns-wd-tidal-stream` for maths already in the project, and beat their look.

**Check before writing any text**
- The distance at which a Sun-like star is torn apart, for the black hole mass you choose (about 1 million Suns works well). It must be outside the horizon.
- That about half the gas escapes, and how long the first gas takes to return (weeks to about a month). Sources: Rees 1988 and a recent review.
- Show a clock, and say on screen if time is sped up or sizes are changed.

**Done when:** every gate passes, the tests are run, and you have sent me the review video, a silent copy under 30 MB for Muse, and the Muse edit notes. Do not commit until I say so.
