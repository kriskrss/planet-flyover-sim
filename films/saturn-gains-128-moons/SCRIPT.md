# Saturn Gains 128 Moons in One Day

Hook: How does a planet gain 128 moons without anything arriving?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. One continuous fifteen-fold pull-back over Saturn's moon system at one constant clock rate of 1 day per 30 seconds (1 second of film is 48 minutes), covering a single day, 11 March 2025. The camera opens close on Saturn's rings and Titan's orbit and pulls back from a field radius of 2.0 million km to 30.0 million km while the 128 moons recognised that day light up one by one in coral, innermost first, and the confirmed-moons counter ticks 146 to 274 in step with them. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- Every moon is propagated on its own Kepler orbit from the NASA/JPL Solar System Dynamics mean elements in the pinned catalogue (data/jpl_satellites_v1.npz): semi-major axis, eccentricity, inclination, node, argument of periapsis, mean anomaly at epoch and period.
- The catalogue holds 292 Saturnian moons. The bake splits them by announcement date, verified against the published record: 145 catalogue moons were confirmed before 11 March 2025; 128 were recognised that day in three circulars (MPEC 2025-E153, 2025-E154, 2025-E155, 61 plus 34 plus 33); 19 were announced later in 2026 and are left out of the film. With S/2009 S 1, a 300 m B-ring moonlet the JPL elements page does not carry, added from its published semi-major axis (116,914 km) and period (0.47203 days), the film plots 146 moons at the start and 274 at the end.
- The 128 new moons are identified by designation from the announcement record: S/2023 S 1 to 50, S/2020 S 11 to 44, S/2019 S 22 to 44, S/2004 S 54 to 61, S/2005 S 6 and 7, S/2006 S 21 to 29, S/2007 S 10 and 11. They were found by Ashton, Gladman, Alexandersen and Petit using the Canada-France-Hawaii Telescope, stacking images from 2019 to 2023 and revisiting the same sky fields for three months in 2023.
- The new moons are a few kilometres across. The published sizes run about 3 km, with the smallest in the Mundilfari subgroup under 4 km. Nothing arrived: the moons were always there, too faint to see in any single image until the stacked exposures brought them out.
- On 11 March 2025 the other planets together had 142 confirmed moons: Jupiter 95, Uranus 28, Neptune 16, Mars 2, Earth 1. Saturn's 274 is more than all of them combined.
- The bake derives Saturn's gravitational parameter from the catalogue itself: the median of n squared a cubed over the moons is 37,935,935 km3/s2, within 0.02 percent of the JPL value 37,931,207 km3/s2, and no moon's value strays more than 1.51 percent from that median. S/2009 S 1's published semi-major axis and period imply the same value within 1 percent.
- The direction of every moon is checked, not assumed: the sign of each moon's orbital angular momentum matches its catalogue retrograde flag for all 274 moons.
- The regular moons stay flat: their largest distance out of the shared plane over the whole film is 2.8 percent of their orbit radius (Mimas, inclination 1.6 degrees).
- The farthest moon is S/2020 S 44 at 27.26 million km. The widest orbit reaches 40.91 million km at its farthest point (S/2023 S 5). The closing field radius of 30.0 million km holds the farthest moon's orbit; the widest orbit tips reach past the frame edge late in the film, and this script says so.
- In the one day the film covers, Titan circles Saturn about 22.6 degrees, while the outer moons drift about 0.3 degrees, a slow crawl whose direction the coral trails carry.
- The sampled states conserve energy and angular momentum to better than one part in a million across the film.

## Results of the bake

| Quantity | Value |
|---|---|
| Moons confirmed before 11 Mar 2025 | 146 |
| New moons recognised 11 Mar 2025 | 128 |
| Moons in the film at the end | 274 |
| Catalogue moons left out (announced 2026) | 19 |
| Regular moons in the film | 22 |
| Irregular prograde moons | 55 |
| Irregular retrograde moons | 197 |
| New moons, prograde | 31 |
| New moons, retrograde | 97 |
| Saturn mu, catalogue median | 37,935,935 km3/s2 |
| Saturn mu, JPL value | 37,931,207 km3/s2 |
| Farthest moon | S/2020 S 44, 27.26 million km |
| Widest apocenter | S/2023 S 5, 40.91 million km |
| Field radius, opening | 2.0 million km |
| Field radius, closing | 29.9 million km |
| Pull-back ratio | 14.9 times |
| Clock rate | 1 day per 30 seconds |
| Days covered | 1.0 day |

## Narration-ready facts

- On 11 March 2025 Saturn gained 128 moons in a single announcement, taking its confirmed count from 146 to 274.
- Nothing arrived. The moons were always there, a few kilometres across and about 100 million times fainter than anything visible to the naked eye. Stacking many long exposures brought them out of the noise.
- The new moons are irregular moons: distant, tilted, and mostly retrograde, orbiting opposite to the direction Saturn spins. Most belong to the Norse group, and the largest cluster is the Mundilfari subgroup, fragments of a moon broken apart less than 100 million years ago.
- Saturn's 274 moons are more than all the other planets combined, which had 142 on that date: Jupiter 95, Uranus 28, Neptune 16, Mars 2, Earth 1.
- The count has kept growing since: 11 more moons in March 2026 and 7 more in April 2026, taking Saturn to 292, plus a tiny ring moonlet in June 2026.

## Scale disclosure

The orbits are drawn true: their shapes, sizes and tilts all use one linear scale of 1 scene unit per 1,000,000 km, with Saturn at the origin, and the drawn ellipses are the true catalogue orbits (eccentricity exaggeration 1.0). Saturn's disc, its ring and the moon markers are scaled for visibility, and the ring is a flat display ring, not a to-scale rendering of the real ring system. The 128 new moons light up innermost first between 6 and 24 seconds; that order is a display choice, the count is exact. The widest orbit tips reach past the frame edge late in the film. S/2009 S 1's position on its ring orbit is a display choice; its semi-major axis and period are the published values. Every printed number is the true value from the bake.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Moons: NASA/JPL Solar System Dynamics, Planetary Satellite Mean Elements (pinned catalogue data/jpl_satellites_v1.npz); Ashton et al., Planetary Science Journal (2025); IAU Minor Planet Center MPEC 2025-E153, 2025-E154, 2025-E155 (11 March 2025); S/2009 S 1 orbit from its published semi-major axis and period.
- The 128 designations: the year-announced column of the Moons of Saturn list, cross-checked against the IAU announcement of 11 March 2025.
- Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Metadata pack

Title: Saturn Gains 128 Moons in One Day

Description: On 11 March 2025 Saturn gained 128 moons in a single announcement, taking its confirmed count from 146 to 274, more than all the other planets combined. Nothing arrived: the new moons are a few kilometres across and were always there, too faint to see until stacked telescope images brought them out. This simulation pulls back fifteen-fold over Saturn's moon system while the 128 light up one by one, innermost first, and the counter ticks in step. Moons: NASA/JPL Solar System Dynamics mean elements; Ashton et al., Planetary Science Journal (2025); IAU Minor Planet Center MPEC 2025-E153, 2025-E154, 2025-E155.

YouTube AI disclosure: No.

Instagram caption: On 11 March 2025 Saturn gained 128 moons in one announcement, from 146 to 274. Nothing arrived. The new moons are a few kilometres across and were always there, too faint to see until stacked images brought them out. Watch them light up one by one.

Pinned comment: Film 2 of the new week slate. Saturn's 274 moons are more than all the other planets combined, which had 142 that day. Which planet's moon count should we count next?
