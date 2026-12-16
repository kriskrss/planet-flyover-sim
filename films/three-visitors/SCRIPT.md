# Three Visitors From Other Stars

## Description

Three objects from other stars have been seen crossing our Solar System. Each one moved too fast for the Sun's gravity to capture, so each one bent once around the Sun and left forever. The film shows the three passages in the order they came: 1I/'Oumuamua in 2017, 2I/Borisov in 2019 and 3I/ATLAS in 2025. Each passage is drawn from that visitor's published orbit. While a visitor crosses, the panel shows its live distance from the Sun and its live speed, and the clock counts that visitor's own days from its perihelion. When a visitor leaves, its open path stays on screen in faint silver. At the end, the three excess speeds sit side by side.

## Data sources

- Orbital elements: NASA JPL Small-Body Database heliocentric solutions, propagated in this repo by solving the hyperbolic Kepler equation (sim_core/hyperbolic.py). Speeds come from the vis-viva equation with the Sun's mass alone.
- 1I/'Oumuamua: eccentricity 1.20113, perihelion distance 0.255912 AU, inclination 122.7417 degrees, longitude of ascending node 24.5969 degrees, argument of perihelion 241.8105 degrees. Perihelion on 9 September 2017.
- 2I/Borisov: eccentricity 3.3571, perihelion distance 2.00662 AU, inclination 44.0535 degrees, longitude of ascending node 308.1500 degrees, argument of perihelion 209.1244 degrees. Perihelion on 8 December 2019.
- 3I/ATLAS: eccentricity 6.144, perihelion distance 1.3570 AU, inclination 175.1135 degrees, longitude of ascending node 322.164 degrees, argument of perihelion 128.007 degrees. Perihelion on 29 October 2025.
- The propagation is two-body gravity only. It leaves out the small non-gravitational push measured on 1I/'Oumuamua, so the path drawn is the published gravitational orbit.
- Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Scale disclosure

Scene scale: ecliptic positions at one linear factor, 2.6 scene units per AU, as declared in the spec. Body sizes are scaled for visibility: the Sun and each visitor are drawn far larger than their true size, and the trail and ring thicknesses are set for visibility. The rings around the Sun are reference circles at each planet's mean distance from the Sun: Mercury, Venus, Earth, Mars and Jupiter. Earth's ring is drawn in cyan. Every distance and speed printed on screen is the true value from the bake.

## Narration-ready facts

- 1I/'Oumuamua came first, in 2017. Its closest pass was 0.256 AU from the Sun, inside Mercury's orbit, at a peak speed of 87.4 km/s. It spent 62 days inside Earth's orbit distance of 1 AU. Its excess speed, the speed it keeps forever, is 26.4 km/s.
- 2I/Borisov came in 2019. Its closest pass was 2.01 AU, outside Earth's orbit, at a peak speed of 43.9 km/s. It never came inside 1 AU; it spent 203 days inside 3 AU. Its excess speed is 32.3 km/s.
- 3I/ATLAS came in 2025, the fastest of the three. Its closest pass was 1.36 AU at a peak speed of 68.3 km/s. It never came inside 1 AU; it spent 148 days inside 3 AU. Its excess speed is 58.0 km/s.
- At perihelion, each visitor moved faster than the Sun's escape speed at that same distance: 87.4 against 83.3 km/s for 'Oumuamua, 43.9 against 29.7 km/s for Borisov, and 68.3 against 36.2 km/s for ATLAS. The same holds at every distance: each visitor's speed squared is the local escape speed squared plus its excess speed squared, so its speed stayed above the local escape speed at every point of the passage. That is why none of the three could stay.
- Each visitor's leg of the film covers its passage inside 6 AU and runs 10 seconds. The clock rates differ because the passages took different lengths of time: 56 days per second for 'Oumuamua (558 days inside 6 AU), 53 days per second for Borisov (529 days), and 33 days per second for ATLAS (329 days). The rate on screen is always the active visitor's own rate.
- The three passages happened in different years. The film plays them one after another in a single shot; the panel names the active visitor and its perihelion year throughout.
