Build the film "Milky Way Meets Andromeda" (slug `milky-way-meets-andromeda`) in `/Users/test/workspace/planet-flyover-sim-zoom`.

Read `RIG-SCENE-GUIDE.md` first and follow it, including its working rules. Then look at the closest finished film, `films/sun-around-milky-way`, for the quality to match or beat. Go ahead without a plan review; ask me only if a choice changes the story.

**Question:** What happens if our galaxy hits Andromeda?
**Answer at the end:** They may become one. Our Sun would probably survive.

**Shots**
1. Low over the Milky Way's disc, with Andromeda as a small smudge ahead. Mark the Sun as one gold point.
2. Pull back as Andromeda grows until both spirals fill the frame.
3. First pass: the discs swing through each other and throw out long, curved tails of stars.
4. They separate, slow down and fall back together.
5. Final merge into one glowing, rounded galaxy, with the Sun's gold trail still visible inside it.

**How to make it**
- Really simulate it. Two heavy centres with dark matter halos and friction, plus 2 to 3 million light test stars, integrated on the GPU and saved as compact snapshots. The tails must come from gravity, not be drawn in.
- Start from `make_galaxy` and the star, gas and dust layers in `sim_core/sun_voyage_render.py`.
- Follow real star positions between snapshots so motion stays smooth, and check that the discs are stable on their own before colliding them.
- On-screen clock in billions of years.

**Check before writing any text**
- The chance of a merger. Recent work (look for Sawala et al. 2025) puts it at about half within 10 billion years, so say "may".
- Distance (about 2.5 million light years), closing speed (about 110 km per second), masses, and tilt of both discs.
- Why stars almost never hit each other. This film shows one possible path; say so on screen.

**Done when:** every gate passes, the tests are run, and you have sent me the review video, a silent copy under 30 MB for Muse, and the Muse edit notes. Do not commit until I say so.
