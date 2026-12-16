# Bernardinelli-Bernstein: A 137-km Comet on a 3-Million-Year Orbit

Hook: How big is the biggest comet ever found?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. Stage A of a Format 3 film (sim with generation); the generation cut is built separately on the VM afterwards. The film draws the last 24.9 years of the comet's fall: from 24 AU inbound, through perihelion, and back out to 24 AU. The comet is integrated as a two-body N-body passage from its exact state at the 24 AU window edge, computed from the inbound barycentric elements (semi-major axis about 21,000 AU, perihelion 10.95 AU, eccentricity 0.99948, inclination 95.466 degrees, node 190.003 degrees, argument of perihelion 326.280 degrees), so its path is the true near-parabolic orbit, not a drawn curve. Saturn's and Uranus's closed orbits are drawn from their published elements as the scale rings. The bodies are drawn as flat glowing markers in the schematic style, since this is a diagram of orbits, not a lit scene. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- C/2014 UN271 (Bernardinelli-Bernstein) has the largest comet nucleus ever measured: 137 plus or minus 17 km across, from ALMA thermal measurements (Lellouch et al., Astronomy and Astrophysics, 2022). Hubble imaging gave a consistent size and a mass estimate of about 500 trillion tonnes (Hui et al., ApJL, 2022; NASA).
- The nucleus is about ten times the width of Halley's nucleus and nearly twice as large as Hale-Bopp's. Its surface is charcoal-dark, with a geometric albedo of about 5 percent.
- It was already showing cometary activity at almost 24 AU from the Sun, far beyond where water ice can sublimate; the activity is driven by more volatile ices such as carbon monoxide.
- The inbound barycentric orbit has a semi-major axis of about 21,000 AU, an aphelion of about 42,000 AU, and a period of about 3 million years (JPL Horizons barycentric elements). The orbit is tilted 95.5 degrees to the ecliptic, nearly perpendicular to the planets' plane.
- Perihelion is 10.95 AU in January 2031, just outside Saturn's orbit at 9.6 AU. The comet never comes inside Saturn's orbit and stays far too faint to see without a large telescope.
- The film window, 24 AU in to perihelion and back out to 24 AU, spans 24.9 years at 0.83 years per second. Perihelion falls at 15.0 s, the middle of the film.

## Results of the bake

| Quantity | Value |
|---|---|
| Nucleus diameter | 137 plus or minus 17 km |
| Mass estimate | about 500 trillion tonnes |
| Activity first seen | almost 24 AU from the Sun |
| Inbound semi-major axis | about 21,000 AU |
| Inbound period | about 3 million years |
| Aphelion, inbound | about 42,000 AU |
| Perihelion distance | 10.95 AU |
| Perihelion date | January 2031 |
| Saturn's orbit | 9.6 AU |
| Inclination | 95.466 degrees |
| Simulated span in the film | 24.9 yr at 0.83 yr per second |
| Perihelion time in the film | 15.0 s, frame 450 of 900 |

## Narration-ready facts

- The biggest comet ever found is already on its way in.
- Its solid nucleus is about 137 kilometres across, roughly ten times the width of Halley's nucleus.
- It was already shedding gas 24 times farther from the Sun than Earth.
- It has been falling inward for about three million years.
- At its closest, in January 2031, it will still be 10.95 AU from the Sun, just outside Saturn's orbit.

## Scale disclosure

Positions are drawn true: the Sun at the centre, all orbits in the ecliptic frame at one linear factor (1 scene unit = 2 AU), so the 24 AU window edge draws at 12 units, Saturn's orbit at 4.8 units, Uranus's at 9.6 units and perihelion at 5.5 units. The comet's full 42,000 AU ellipse is not drawn; only the 24.9-year window around perihelion is shown, and its trail is the integrated path inside that window. Body discs are scaled up for visibility: the Sun is drawn at 0.55 units against a true radius of 0.00465 AU, the comet dot at 0.34 units, Saturn at 0.3 units and Uranus at 0.26 units, since the true discs would not cover one pixel. The comet's 137 km nucleus is a marker, not its size. Saturn's and Uranus's starting positions on their rings are schematic; their ring sizes and periods are the published values. Every printed number is the true value from the bake or the cited published source.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Nucleus size and albedo: Lellouch et al. 2022, Astronomy and Astrophysics, ALMA thermal measurement: diameter 137 plus or minus 17 km, albedo 5.3 plus or minus 1.2 percent, activity already at almost 24 AU.
- Mass and Hubble size: Hui et al. 2022, ApJL; NASA Hubble release: nucleus about 500 trillion tonnes, charcoal-dark.
- Orbital elements: JPL Small-Body Database and JPL Horizons barycentric inbound elements: perihelion 10.95 AU in January 2031, semi-major axis about 21,000 AU, period about 3 million years, inclination 95.466 degrees, node 190.003 degrees, argument of perihelion 326.280 degrees.
- Saturn and Uranus elements: published mean elements, semi-major axes 9.58 and 19.2 AU, periods 29.45 and 84.0 years.
- Ephemeris kernel: NASA JPL DE440s.

## Metadata pack

Title: Bernardinelli-Bernstein: A 137-km Comet on a 3-Million-Year Orbit

Description: The biggest comet ever found is already on its way in. Its nucleus is about 137 kilometres across, roughly ten times the width of Halley's nucleus, and it was already shedding gas 24 times farther from the Sun than Earth. This simulation draws the last 24.9 years of its three-million-year fall, through its closest point in January 2031 at 10.95 AU, just outside Saturn's orbit.

YouTube AI disclosure: No.

Instagram caption: The biggest comet ever found is already on its way in. Its nucleus is about 137 kilometres across, roughly ten times the width of Halley's nucleus.

Pinned comment: Film 8 of the sim-with-generation lane. Bernardinelli-Bernstein reaches its closest point in January 2031 and never comes inside Saturn's orbit. Which record should we fly next?
