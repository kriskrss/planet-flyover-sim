# Jupiter's Two-Way Moon Cloud

Hook: Why do most of Jupiter's outer moons orbit backward?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. One continuous fifteen-fold pull-back over Jupiter's moon system at one constant clock rate of 0.25 days per second (1 second of film is 6 hours), covering 7.5 days. The camera opens close on the eight inner regular moons and pulls back from a field radius of 1.9 million km to 28.0 million km while the outer irregular moons' tilted orbit trails fade in. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- Every moon is propagated on its own Kepler orbit from the NASA/JPL Solar System Dynamics mean elements in the pinned catalogue (data/jpl_satellites_v1.npz): semi-major axis, eccentricity, inclination, node, argument of periapsis, mean anomaly at epoch and period for all 115 known moons of Jupiter.
- The catalogue counts, measured by the bake: 8 inner regular moons, 15 irregular prograde moons and 92 irregular retrograde moons, 115 in total. Prograde 23, retrograde 92. The outer 107 are the irregular moons beyond 7 million km.
- The bake derives Jupiter's gravitational parameter from the catalogue itself: the median of n squared a cubed over the 115 moons is 126,656,941 km3/s2, within 0.02 percent of the JPL value 126,686,534 km3/s2, and no moon's value strays more than 1.54 percent from that median.
- The direction of every moon is checked, not assumed: the sign of each moon's orbital angular momentum matches its catalogue retrograde flag for all 115 moons.
- The inner eight stay flat: their largest distance out of the shared plane over the whole film is 1.93 percent of their orbit radius (Thebe, inclination 1.10 degrees).
- The farthest moon is Kore at 24.20 million km. The widest orbit reaches 34.16 million km at apocenter (Aoede). The closing field radius of 28.0 million km holds the farthest moon's orbit and most of the swarm; the widest apocenters reach past the frame edge late in the film and the HUD says so.
- In the 7.5 days the film covers, Io circles Jupiter about 4.2 times, Europa about 2.1 times, Ganymede about 1.05 times and Callisto about 0.45 times. The outer moons drift about 3.9 degrees, a slow crawl whose direction the arrowheads on their trails and the HUD counters carry.
- The sampled states conserve energy and angular momentum to better than one part in a million across the film.

## Results of the bake

| Quantity | Value |
|---|---|
| Moons in the catalogue | 115 |
| Inner regular moons | 8 |
| Irregular prograde moons | 15 |
| Irregular retrograde moons | 92 |
| Prograde total | 23 |
| Retrograde total | 92 |
| Outer irregular moons | 107 |
| Jupiter mu, catalogue median | 126,656,941 km3/s2 |
| Jupiter mu, JPL value | 126,686,534 km3/s2 |
| Farthest moon | Kore, 24.20 million km |
| Widest apocenter | Aoede, 34.16 million km |
| Field radius, opening | 1.87 million km |
| Field radius, closing | 27.96 million km |
| Pull-back ratio | 15.0 times |
| Clock rate | 0.25 days per second |
| Days covered | 7.5 days |

## Narration-ready facts

- Jupiter has 115 known moons. The inner eight formed with Jupiter in a flat disc and orbit in the direction Jupiter spins.
- Beyond 7 million km the irregular moons occupy tilted ellipses. Over 70 of Jupiter's more than 100 moons orbit backward.
- The backward moons are captured objects, broken into collisional families named for their largest member: Himalia, Ananke, Carme and Pasiphae.
- The farthest moon, Kore, circles at 24.2 million km. The widest orbit reaches 34.2 million km at its farthest point.
- In the 7.5 days this film covers, Io laps Jupiter more than four times while the outer moons crawl about 4 degrees.

## Scale disclosure

The orbits are drawn true: their shapes, sizes and tilts all use one linear scale of 1 scene unit per 1,000,000 km, with Jupiter at the origin, and the drawn ellipses are the true catalogue orbits (eccentricity exaggeration 1.0). Jupiter's disc and the moon markers are scaled for visibility, and the outer trails fade in as the camera pulls back so the swarm does not hide the inner disc at the start. Every printed number is the true value from the bake.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Moons: NASA/JPL Solar System Dynamics, Planetary Satellite Mean Elements and Discovery Circumstances (pinned catalogue data/jpl_satellites_v1.npz); Sheppard and Jewitt, Nature 423, 261-265 (2003).
- Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Metadata pack

Title: Jupiter's Two-Way Moon Cloud

Description: Jupiter has 115 known moons. The inner eight circle in one flat disc, in the direction Jupiter spins. The outer 107 spread through a tilted cloud, and 92 of them orbit backward. This simulation pulls back fifteen-fold, from 1.9 million km to 28 million km, on one steady clock, so the direction contrast is real: the flat disc turns one way and the cloud turns the other. Moons: NASA/JPL Solar System Dynamics mean elements; Sheppard and Jewitt, Nature 423, 261-265 (2003).

YouTube AI disclosure: No.

Instagram caption: Jupiter has 115 known moons. The inner eight circle in one flat disc, in the direction Jupiter spins, while 92 of the outer 107 orbit backward. One steady clock, fifteen-fold pull-back: watch the disc turn one way and the cloud turn the other.

Pinned comment: Film 16 of the new flyover slate. Jupiter's inner eight moons orbit in one flat disc; 92 of its 107 outer moons orbit backward. Which moon cloud should we fly over next?
