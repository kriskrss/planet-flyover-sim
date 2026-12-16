# Forty-Two Years of Daylight on Uranus (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: uranus_daylight. One continuous shot from near the top of Uranus's
  orbit, with the Sun at the focus of the drawn ellipse. Uranus runs one full
  equinox-to-equinox orbit while its spin axis stays pointed at one fixed spot
  in space: the cyan axis arrow never moves, the rings stay in the equatorial
  plane, and the lit half of the globe swings around as the planet travels, so
  the south pole faces the Sun at the 1985 solstice, the Sun crosses the
  equator at the 2007 equinox, and the north pole faces the Sun at the 2030
  solstice. The day and night sides are shaded by a real directional light
  from the Sun, not a painted terminator.
- Clock: the film covers one full orbit, 84.02 years, at one constant rate of
  2.8 years per second. The bottom readout shows the calendar date and the
  live rate.
- Hook, held at the top for the whole film: "What would it be like to live /
  where one day lasts 42 years?"
- Labels: the Uranus label shows its live distance from the Sun in millions of
  kilometres, one decimal.
- Counter panel, left side: the live subsolar latitude, how long each pole has
  spent in its current state of daylight or darkness, the Sun distance and the
  orbital speed. When a season marker passes, the panel records it. The
  closing card lists the full count: the orbital period, the tilt, the farthest
  the Sun climbs from the equator, and each pole's daylight span.

## What the simulation holds true

- Uranus's position and speed at every instant come from the NASA JPL DE421
  ephemeris, sampled every day across the orbit, 30,690 samples. Nothing is
  integrated and nothing is fitted: the path on screen follows the ephemeris
  samples, and the orbital period is read from the same samples.
- The film runs from the equinox of 27 January 1966 to the equinox of
  1 February 2050, one full orbit of 30,686.51 days, 84.02 years. It starts
  at the 1966 equinox because DE421 covers 1899 to 2053: a full 84-year orbit
  ending after 2053 cannot be sampled from DE421 at all, and the 1966 to 2050
  span holds all three of the brief's markers inside it.
- The equinoxes are the crossings of the subsolar latitude through zero,
  refined by bisection on the ephemeris and the IAU pole. The solstices are
  the extrema of the subsolar latitude, refined by a parabola through the
  dense grid. The southern solstice falls on 28 September 1985, when the Sun
  stands 82.23 degrees south of the equator; the northern solstice falls on
  11 April 2030, when the Sun stands 82.23 degrees north. The brief's 2028
  date for the northern solstice was wrong: the bake measures 11 April 2030.
  The brief's 1986 date for the southern solstice was the flyby year, not the
  solstice: the solstice itself was 28 September 1985, and Voyager 2 flew by
  on 24 January 1986, four months later, when the Sun still stood 82.11
  degrees south.
- Uranus's spin axis stays tilted 97.77 degrees to its orbit, from the IAU
  2018 rotation elements (Archinal et al., Celestial Mechanics and Dynamical
  Astronomy 130, 22, 2018), and points at one fixed spot in space for the
  whole orbit, because the IAU pole has no precession term for Uranus. The
  pole direction on screen is the IAU pole rotated into the ecliptic frame.
- Each pole's daylight span is the gap between the two equinoxes that bound
  its time in sunlight. The south pole is lit while the subsolar latitude is
  negative, from the 1966 equinox to the 2007 equinox: 41.86 years. The north
  pole is lit while it is positive, from the 2007 equinox to the 2050
  equinox: 42.16 years. Each pole then spends the same span in darkness.
- One spin of Uranus takes 17 hours 14 minutes and runs backward
  (retrograde). The spin itself is not drawn: the globe is nearly
  featureless, and a 17-hour spin against an 84-year clock would be a blur.
  The axis direction is exact, and the spin period is stated here and in the
  counter panel's closing card.
- Perihelion and aphelion inside the orbit are measured on the same grid with
  parabolic refinement. Uranus passes closest to the Sun on 10 August 2050 at
  2,735.11 million kilometres, moving at 7.14 kilometres per second, and
  farthest on 27 February 2009 at 3,006.74 million kilometres, moving at
  6.50 kilometres per second.
- Conservation check: the two-body energy of Uranus's heliocentric DE421 state
  is not conserved at the 1e-4 level across an 84-year orbit, and that is the
  physics, not an error: Jupiter and Saturn pull on Uranus, so its osculating
  two-body energy wanders by 5.4e-3 across the span (the osculating
  semi-major axis ranges 19.13 to 19.32 AU). The bake reports that drift
  openly and does not present it as the gate's conservation check. What the
  bake enforces instead is the fidelity of the ephemeris read: the measured
  equinox-to-equinox period agrees with the published mean orbital period to
  3.6e-5, the tilt against the orbit normal agrees with the published 97.77
  degrees, and the two solstice latitudes are equal and opposite at 82.23
  degrees. The bake reads DE421 directly; nothing is integrated, so there is
  no numerical drift to accumulate.

## Results of the 1966 to 2050 bake

| Measure | Value |
|---|---|
| Opening equinox | 27 JAN 1966 |
| Southern solstice | 28 SEP 1985 |
| Middle equinox | 07 DEC 2007 |
| Northern solstice | 11 APR 2030 |
| Closing equinox | 01 FEB 2050 |
| One full orbit | 30,686.51 days, 84.02 years |
| Axial tilt | 97.77 degrees |
| Sun farthest south | -82.23 degrees |
| Sun farthest north | +82.23 degrees |
| South pole daylight | 41.86 years |
| North pole daylight | 42.16 years |
| One spin (retrograde) | 17 hours 14 minutes |
| Perihelion | 2,735.11 million km, 7.14 km/s |
| Aphelion | 3,006.74 million km, 6.50 km/s |

## Narration-ready facts

- Uranus is tipped on its side. Its spin axis leans 97.77 degrees to its
  orbit, so the axis lies almost in the plane of the orbit itself.
- Each pole gets about 42 years of unbroken daylight followed by about 42
  years of unbroken night. The south pole is lit from 1966 to 2007, 41.86
  years; the north pole is lit from 2007 to 2050, 42.16 years.
- Only a narrow strip around the equator gets a rapid day and night. One
  spin of Uranus takes 17 hours 14 minutes, and it runs backward.
- The axis never moves. It stays pointed at one fixed spot in space while
  the planet circles the Sun, so the sunlight swings from pole to pole.
- At the southern solstice of 28 September 1985 the Sun stood 82.23 degrees
  south of the equator. Voyager 2 flew by four months later, on 24 January
  1986, and saw the south pole still almost facing the Sun.
- At the equinox of 7 December 2007 the Sun crossed the equator and the
  rings stood edge-on to the Sun. At the northern solstice of 11 April 2030
  the Sun stood 82.23 degrees north.
- One full orbit takes 84.02 years. The film runs it in 30 seconds, at
  2.8 years per second.

## Scale disclosure

Planet size and orbital eccentricity are scaled for visibility.
Heliocentric positions sit at one linear factor, 2.0 scene units per AU.
Every sample keeps the true direction of the DE421 position; the drawn
radius follows an ellipse with the measured semi-major axis and the
measured eccentricity multiplied by 5, with Uranus placed at its true
anomaly for each instant, so the Sun stays at the focus of the drawn
ellipse. The Sun disc and the Uranus disc are enlarged so they stay
readable, the axis arrow is a drawn marker 8.0 scene units long, and the
rings are drawn in the equatorial plane; they mark directions only. The
17-hour spin is not drawn, for the reason stated above. Distances, speeds,
dates, latitudes and daylight spans printed on the labels and in the
counter panel are the true values from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio kit.
Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target
minus 16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Rotation: IAU Working Group on
Cartographic Coordinates and Rotational Elements (Archinal et al. 2018).
Background stars: the HYG Database (Astronexus), CC BY-SA 4.0. Score and
simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Forty-Two Years of Daylight on Uranus

Description: What would it be like to live where one day lasts 42 years?
Uranus is tipped on its side: its spin axis leans 97.77 degrees to its
orbit and stays pointed at one fixed spot in space while the planet takes
84.02 years to circle the Sun. This film runs one full orbit, from the
equinox of January 1966 to the equinox of February 2050, and counts how long
each pole spends in sunlight. The south pole is lit from 1966 to 2007, 41.86
years; the north pole from 2007 to 2050, 42.16 years. At the southern
solstice of September 1985 the Sun stood 82.23 degrees south of the equator,
and Voyager 2 flew by four months later to find the south pole still almost
facing the Sun. Positions come from the NASA JPL DE421 ephemeris and the
tilt from the IAU 2018 rotation elements. Planet size and orbital
eccentricity are scaled for visibility; every printed number is the true
value.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #Uranus #Seasons #Orbits #Voyager2 #Simulation #Space

YouTube AI disclosure: No.

Instagram caption: Uranus is tipped on its side, so each pole gets about
42 years of daylight followed by 42 years of night. This film runs one full
84-year orbit and counts it. New flights on YouTube, link in bio.
#PlanetFlyover #Uranus #Seasons #Orbits #Voyager2 #Simulation #Space

Pinned comment: The south pole was lit for 41.86 years and the north pole
for 42.16 years in the same orbit. Which pole would you live on? Tell us in
the comments.
