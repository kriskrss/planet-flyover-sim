# Where Will Our Galaxy End Up One Day?

First called "Will We Ever Reach the Great Attractor?". Changed Dec 24, 2026 because another channel already uses that exact title. The folder name stays.

Started Dec 24, 2026. Follows `what-pulls-our-galaxy`.

**Question:** Where will our galaxy end up?
**Answer:** Probably alone. Space stretches faster than we fall.

Not to scale: galaxies are drawn bigger and closer together than they are, scaled for visibility. Time runs at a changing speed, shown by the counter.

## Shots, 34 seconds, one camera move

Counter all through: BILLION YEARS FROM NOW.

| Time | Picture | Text |
|---|---|---|
| 0-5 s | Our galaxy, large, with the gold stream running ahead to an orange glow far away | Where will our galaxy end up? |
| 5-10 s | In close: the Sagittarius dwarf is drawn out into a ribbon of stars around us | Now: we're tearing apart a small galaxy |
| 10-15 s | The Large Magellanic Cloud swings in and is swallowed | In about 2 billion years: a bigger one |
| 15-21 s | Andromeda comes in with long tails of stars, and the two become one | Andromeda: about a 50-50 chance |
| 21-25 s | Pull back: the orange glow is farther away than when we started | Meanwhile, the Great Attractor got farther away (not to scale) |
| 25-34 s | Best picture: thousands of galaxies stream outward, redden and go dark, until one golden galaxy glows alone | Probably alone. Space stretches faster than we fall. |

## Facts and sources

- **Sagittarius dwarf:** being pulled apart now, probably gone within about a billion years. arXiv 2006.02929.
- **Large Magellanic Cloud:** merges in about 2.4 billion years, range 1.6 to 3.6. Cautun et al. 2019, arXiv 1809.09116.
- **Andromeda:** close to 50% chance of no merger in the next 10 billion years. Sawala et al. 2025, arXiv 2408.00064. We show the merger, so the text must say it is a chance.
- **We don't even merge with Virgo:** Nagamine and Loeb 2003, arXiv astro-ph/0204249.
- **Alone in the end:** the counter ends at 100 billion years. Everything beyond our own merged group is carried out of reach in "on the order of 100 billion years" (Krauss and Scherrer 2007, arXiv 0704.0221). Nagamine and Loeb 2003 put the last one, Virgo, at about 88 billion years from now. A review, arXiv gr-qc/0305068, repeats their result as "100 Gyr later". This means out of reach, not that the last light has faded: that takes far longer, trillions of years. So never say "invisible after 100 billion years".
- **Where the small galaxies start:** Sagittarius (17.5, 2.5, -6.5) kpc and (238, -24, 209) km/s, arXiv 2006.02929; the Large Magellanic Cloud (-0.6, -41.3, -27.1) kpc and (-64, -214, 207) km/s, arXiv 2009.10726. Their pull on our galaxy is left out.
- **Our own rough sum:** the Great Attractor is about 220 million light years away and moving off at about 4,700 km/s, while our motion through space is about 620. With steady dark energy it is about 730 million light years away in 20 billion years and 2.4 billion in 40. Even with five times the mass we first tried (1e16 Suns), it never gets closer. This is a simple sum, not a simulation: say "about".

Be careful with:
- "Probably alone", not "alone". It assumes dark energy stays steady. DESI (2025) has hints, not proof, that it is weakening: https://newscenter.lbl.gov/2025/03/19/new-desi-results-strengthen-hints-that-dark-energy-may-evolve/. Put this in the post's description.
- The Great Attractor is a region, not one object.
- Galaxies fade because their light is stretched and weakened, not because they burn out all at once. How fast they fade here is illustrative.
- Tight groups of galaxies stay together in truth. Here every galaxy moves apart from every other.

## Rig work

- Reuse: the Andromeda merger simulation (`galaxy_merger`), the real galaxy map and streams (`cosmic_web`, map on this computer only), the counter and name tags.
- New: two small galaxies torn apart around ours, and the galaxies streaming away, reddening and fading.
- Don't repeat `milky-way-meets-andromeda`: use a new angle and keep the merger under 6 seconds.
