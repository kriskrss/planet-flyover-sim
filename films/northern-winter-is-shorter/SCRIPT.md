# Why Northern Winter Is Nearly Five Days Shorter Than Summer (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: seasons. One continuous shot from near the top of Earth's orbit, with
  the Sun at the focus of the drawn ellipse. A translucent gold wedge shades the
  area swept since the current season began and resets at each equinox and
  solstice. Four thin spokes on the orbit mark the season boundaries.
- Clock: the film covers one full year, from the March equinox of 2026 to the
  March equinox of 2027, 365.25 days at one constant rate of 12.2 days per
  second. The bottom readout shows the calendar date and the live rate.
- Hook, held at the top for the whole film: "Are all four seasons / the same
  length?"
- Labels: the Earth label shows its live distance from the Sun in millions of
  kilometres, one decimal.
- Counter panel, left side: the current season's name, the live Sun distance in
  million kilometres, the live orbital speed in kilometres per second, and the
  days counted into the current season. When a season ends, the panel records
  its measured length. The closing card lists all four season lengths.

## What the simulation holds true

- Earth's position and speed at every instant come from the NASA JPL DE421
  ephemeris, sampled every 6 hours across the year, 1,469 samples. Nothing is
  integrated and nothing is fitted: the path on screen follows the ephemeris
  samples, and the season boundaries are read from the same samples.
- A season boundary is a crossing of the Sun's apparent ecliptic longitude
  through 0, 90, 180 or 270 degrees, measured in the J2000 ecliptic frame and
  refined by bisection on the ephemeris. The five crossings of this year fall
  on 20 March 2026, 21 June 2026, 23 September 2026, 22 December 2026 and
  21 March 2027.
- Season lengths are the gaps between those crossings, measured by the bake:
  spring 92.75 days, summer 93.65 days, autumn 89.85 days, winter 89.00 days.
  Northern winter runs 4.65 days shorter than northern summer.
- Perihelion and aphelion inside the year are measured on the same grid with
  parabolic refinement. Earth passes closest to the Sun in early January at
  147.10 million kilometres, moving at 30.29 kilometres per second, and
  farthest in early July at 152.09 million kilometres, moving at
  29.29 kilometres per second. Perihelion falls inside northern winter, so
  Earth covers the winter quarter of its orbit at its fastest.
- Conservation check: the two-body energy and angular momentum of Earth alone
  wobble across the year because the Moon carries Earth around the Earth-Moon
  barycentre once a month. The bake measures the drift on the barycentre's
  heliocentric state instead, where it stays at the 1e-5 level, set by the
  planets' pull.

## Results of the 2026 to 2027 bake

| Measure | Value |
|---|---|
| March equinox 2026 | 20 MAR 2026 |
| June solstice 2026 | 21 JUN 2026 |
| September equinox 2026 | 23 SEP 2026 |
| December solstice 2026 | 22 DEC 2026 |
| March equinox 2027 | 21 MAR 2027 |
| Spring length | 92.75 days |
| Summer length | 93.65 days |
| Autumn length | 89.85 days |
| Winter length | 89.00 days |
| Summer minus winter | 4.65 days |
| Perihelion | 147.10 million km, 30.29 km/s |
| Aphelion | 152.09 million km, 29.29 km/s |

## Narration-ready facts

- The four seasons are not the same length. In this bake northern summer lasts
  93.65 days and northern winter lasts 89.00 days, a gap of 4.65 days.
- The cause is Kepler's second law. Earth passes closest to the Sun in early
  January, in the middle of northern winter, and a planet moves fastest at its
  closest point. Earth covers the winter quarter of its orbit at its highest
  speeds, so the season ends sooner.
- At perihelion Earth sits 147.10 million kilometres from the Sun and moves at
  30.29 kilometres per second. At aphelion it sits 152.09 million kilometres
  away and moves at 29.29 kilometres per second.
- The wedge on screen is the area swept since the season began. Equal areas
  take equal times, so the wedge grows fastest while Earth is near perihelion
  and slowest near aphelion.
- Spring and autumn sit between the two extremes: 92.75 days and 89.85 days in
  this bake.

## Scale disclosure

Planet sizes and orbital eccentricity are scaled for visibility. Heliocentric
positions sit at one linear factor, 26 scene units per AU. Every sample keeps
the true direction of the DE421 position; the drawn radius follows an ellipse
with the measured semi-major axis and the measured eccentricity multiplied by
5, with Earth placed at its true anomaly for each instant, so the Sun stays at
the focus of the drawn ellipse. The Sun disc and the Earth disc are enlarged
so they stay readable. Distances, speeds, dates and season lengths printed on
the labels and in the counter panel are the true values from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio kit.
Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target
minus 16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Score and simulation: Planet Flyover simulation
base.

## Metadata pack (for the narrated posting)

Title: Why Northern Winter Is Nearly Five Days Shorter Than Summer

Description: Are all four seasons the same length? They are not. This film
runs one true year of Earth's orbit, from the March equinox of 2026 to the
March equinox of 2027, and counts the days in each season from the ephemeris
itself. Northern summer lasts 93.65 days. Northern winter lasts 89.00 days.
Earth passes closest to the Sun in early January, in the middle of northern
winter, and a planet moves fastest at its closest point, so the winter
quarter of the orbit takes 4.65 fewer days to cross. The gold wedge shades
the area swept since the season began: equal areas take equal times, so it
grows fastest near perihelion. Positions come from the NASA JPL DE421
ephemeris. Planet sizes and orbital eccentricity are scaled for visibility;
every printed number is the true value.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #Earth #Seasons #Orbits #Kepler #Simulation #Space

YouTube AI disclosure: No.

Instagram caption: The four seasons are not the same length. Northern winter
runs 4.65 days shorter than northern summer, because Earth moves fastest at
its early January closest point to the Sun. New flights on YouTube, link in
bio. #PlanetFlyover #Earth #Seasons #Orbits #Kepler #Simulation #Space

Pinned comment: Summer measured 93.65 days and winter 89.00 days in the same
orbit. The gap comes from one cause: Earth moves fastest in January. Which
season would you make longer? Tell us in the comments.
