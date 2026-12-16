# 3I/ATLAS: Eccentricity 6.1, It Cannot Stay

Hook: What single number proves a comet is from another star?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. One passage of 3I/ATLAS through the inner Solar System, from 6 AU out to perihelion and back out to 6 AU, drawn from the published JPL Small-Body Database elements (eccentricity 6.123, perihelion 1.356 AU, inclination 175.11 degrees, node 322.16 degrees, argument of perihelion 128.01 degrees). The comet is integrated as a two-body N-body flyby from its exact hyperbolic state at the 6 AU window edge, so its path is the JPL hyperbola, not a drawn curve. Comet Encke's closed ellipse is drawn beside it from its published elements as the bound contrast: Encke returns every 3.3 years, 3I/ATLAS never returns. The bodies are drawn as flat glowing markers in the schematic style, since this is a diagram of orbits, not a lit scene. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- 3I/ATLAS was found on 1 July 2025 by the ATLAS survey at Rio Hurtado, Chile. It is only the third interstellar object known, after 1I/'Oumuamua in 2017 and 2I/Borisov in 2019.
- Its eccentricity is 6.123 (JPL Small-Body Database solution; the discovery paper gives 6.133 plus or minus 0.016). Anything above 1 is unbound: the Sun cannot hold it, and it will leave the Solar System forever.
- Perihelion was 1.356 AU on 29 Oct 2025 at 11:45 UT, just inside the orbit of Mars. Closest to Earth was 1.8 AU, about 270 million km, on 19 Dec 2025. It was never a threat.
- Its hyperbolic excess speed is 58 km/s: that is the speed it still has when the Sun's pull has faded to nothing. At perihelion it moved at 68 km/s, about 246,000 km/h. The local escape speed at perihelion is only 36 km/s, so at every point on its path it moves faster than escape speed.
- The hyperbola bends its path by about 19 degrees as it passes the Sun.
- The nucleus is 0.44 to 5.6 km across (Hubble images, Aug 2025). Later estimates are narrower; the film carries the published Hubble range.
- For contrast: 1I/'Oumuamua had e 1.20 and 2I/Borisov e 3.36, both also unbound. Halley, the famous bound comet, has e 0.967 and returns every 76 years. Comet Encke, drawn here, has e 0.848 and returns every 3.3 years.
- Inclination 175.11 degrees: nearly in the ecliptic plane but retrograde, moving opposite to the planets.

## Results of the bake

| Quantity | Value |
|---|---|
| Eccentricity | 6.123 |
| Perihelion distance | 1.356 AU |
| Perihelion date | 29 Oct 2025, 11:45 UT |
| Hyperbolic excess speed | 57.89 km/s |
| Speed at perihelion, from the sim's elements | 68.26 km/s (245,800 km/h) |
| Speed at perihelion, published | about 68 km/s (about 246,000 km/h, NASA) |
| Escape speed at perihelion | 36.17 km/s |
| Speed at the 6 AU window edge | 60.39 km/s |
| Path bend past the Sun | 18.8 degrees |
| Simulated span in the film | 329.9 d at 11.0 d per second |
| Perihelion time in the film | 15.0 s, frame 450 of 900 |
| Encke | semi-major axis 2.214 AU, eccentricity 0.848, period 3.2943 yr |

The sim's own perihelion speed (68.26 km/s) matches the published 68 km/s, and its excess speed (57.89 km/s) matches the published 58 km/s, because both come from the same JPL elements. The N-body integration holds energy and angular momentum to the drift reported in GATE.md.

## Narration-ready facts

- One number decides the whole story. 3I/ATLAS has an eccentricity of 6.12, and anything above 1 can never stay.
- It came from another star, swung past the Sun at 68 km/s, and it is leaving at 58 km/s, a speed it will keep forever.
- Even at its closest, 1.36 AU from the Sun, it moved nearly twice as fast as escape speed.
- Comet Encke, with an eccentricity of 0.85, is bound to the Sun and comes back every 3.3 years. 3I/ATLAS does not come back.
- It passed closest to Earth at 1.8 AU, about 270 million km, on 19 Dec 2025. It was never a threat.

## Scale disclosure

Positions are drawn true: the Sun at the centre, both orbits in the ecliptic frame at one linear factor (1 scene unit = 0.5 AU), so the 6 AU window edge draws at 12 units and perihelion at 2.71 units. Body discs are scaled up for visibility: the Sun is drawn at 0.55 units against a true radius of 0.00465 AU, the 3I/ATLAS dot at 0.3 units, and Encke at 0.3 units, since the true discs would not cover one pixel. The 3I/ATLAS nucleus is only 0.44 to 5.6 km across, so its dot is a marker, not its size. The orbit curves are the published elements, drawn at the film's scale. Every printed number is the true value from the bake or the cited published source.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Orbital elements and perihelion: NASA JPL Small-Body Database, heliocentric solution for 3I/ATLAS (C/2025 N1): eccentricity 6.123, perihelion 1.356 AU, perihelion 29 Oct 2025 11:45 UT. Discovery paper (Seligman et al. 2025): e 6.133 plus or minus 0.016, q 1.3559 AU, v infinity 57.94 km/s.
- Speed at perihelion and closest approach to Earth: NASA, 3I/ATLAS pages: about 68 km/s (about 246,000 km/h) at perihelion; closest to Earth 1.8 AU on 19 Dec 2025; no threat.
- Nucleus size: Hubble Space Telescope images, Aug 2025: 0.44 to 5.6 km.
- Discovery: ATLAS survey, Rio Hurtado, Chile, 1 July 2025. Third interstellar object after 1I/'Oumuamua (e 1.20) and 2I/Borisov (e 3.36).
- Encke elements: NASA JPL Small-Body Database, 2P/Encke: semi-major axis 2.214 AU, eccentricity 0.848, period 3.30 yr.
- Ephemeris kernel: NASA JPL DE440s. Hyperbolic propagation: repo sim_core/hyperbolic.py, solving the hyperbolic Kepler equation from the JPL elements.

## Metadata pack

Title: 3I/ATLAS: Eccentricity 6.1, It Cannot Stay

Description: One number proves 3I/ATLAS came from another star: its eccentricity is 6.12, and anything above 1 can never stay. This simulation draws its full passage past the Sun, from 6 AU out to perihelion at 1.36 AU and back out again, at 68 km/s past the Sun and 58 km/s forever after, against the closed loop of Comet Encke, which returns every 3.3 years.

YouTube AI disclosure: No.

Instagram caption: One number proves 3I/ATLAS came from another star. Its eccentricity is 6.12, and anything above 1 can never stay.

Pinned comment: Film 7 of the new week slate. 3I/ATLAS passed the Sun at 68 km/s on 29 Oct 2025 and keeps 58 km/s forever. Which record should we fly next?
