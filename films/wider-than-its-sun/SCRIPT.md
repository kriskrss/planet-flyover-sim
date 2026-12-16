# A Planet Seven Times Wider Than Its Sun (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: white_dwarf_transit. One continuous shot. The camera sits just
  above the orbit plane on the near side and pushes in slowly while the
  planet runs six full orbits.
- Clock: the film covers 8.448 days of simulated time at 6.8 hours per
  second. The bottom readout shows the elapsed days and the live rate.
- Hook, held at the top for the whole film: "This planet is seven times /
  wider than its sun".
- Labels: the star label shows its radius in Earth radii, and the planet
  label shows its radius in Earth radii. The label column holds at most
  two labels.
- Panel, left side: the two radii and the ratio they make, the share of
  the star's disc the planet covers at that moment, and the planet's
  speed. In the final five seconds the panel settles to the full count:
  the radii, the ratio, the period, how long a full crossing lasts, and
  how long the star stays fully covered inside one.

## What the simulation holds true

- The system is WD 1856+534 and its planet WD 1856+534 b, the first
  intact planet found transiting a white dwarf, spotted by the TESS
  spacecraft in 2019 and published by Vanderburg et al. in 2020. Every
  system value in the film comes from that paper: period 1.407939217
  days, semi-major axis 0.0204 AU, white dwarf mass 0.518 solar masses,
  white dwarf radius 0.01310 solar radii, planet radius 10.4 Earth
  radii, and an orbit consistent with a circle.
- The bake propagates the orbit by solving Kepler's equation on a grid
  of 5 simulated seconds across the whole span, 145,987 samples, with
  frame positions sampled from the same propagation. Positions follow
  the published period and semi-major axis. Speeds follow the published
  central mass through the vis-viva equation.
- The published set is rounded and not exactly self-consistent. The
  period and the axis alone imply a central mass of 0.571 solar
  masses, against the published 0.518 plus or minus 0.055. The implied
  figure sits inside the published range, at its top edge. The two
  speed readings show the same rounding: the vis-viva speed from the
  published mass is 150.1 kilometres per second, and the mean speed
  implied by the period and the axis is 157.6 kilometres per second.
  The film prints the vis-viva figure, and both are recorded here.
- Transit geometry: the drawn orbit is edge-on, with its plane
  holding the line of sight. The share of the star's disc the planet
  covers is the exact overlap area of the two discs at their
  sky-plane separation, counted only while the planet is on the near
  side. The bake measures each crossing from first touch to last
  touch, and the stretch inside it where the star is covered whole.
- The crossings in the film are head-on, and the real ones are not.
  The measured orbit tilts at 88.78 degrees, so the planet's centre
  passes 8.3 star radii from the star's centre and the telescopes
  record a grazing dip 56 percent deep and 8 minutes long. The film
  draws the head-on case because the head-on case is what the sizes
  mean: a disc 7.28 times wider than the star covers the whole star
  when it crosses centre. The grazing figures are the observed ones,
  and they are printed here so the difference is on the record.
- A later re-analysis (Xu et al. 2021) revised the star's radius down
  to 0.0121 solar radii, which would widen the ratio to about 7.9.
  The film uses the discovery paper's set throughout, so every number
  on screen comes from one source.
- Integrator check on this bake: energy drift 5.7e-16, angular
  momentum drift 5.2e-16, both relative over the whole span. The
  propagated states are Kepler states, so both hold by construction
  and the bake measures them to prove it.

## Results of the bake

| Measure | Value |
|---|---|
| Star radius | 0.01310 solar radii, 9,114 km, 1.43 Earth radii |
| Planet radius | 10.4 Earth radii, 66,332 km, 0.93 Jupiter radii |
| Width ratio, planet to star | 7.28 to 1 |
| Orbital period | 1.407939217 days |
| Semi-major axis | 0.0204 AU, about 3.05 million km |
| Planet speed (vis-viva, published mass) | 150.1 km/s |
| Full crossing, first touch to last | 16.0 minutes |
| Star fully covered inside a crossing | 12.1 minutes |
| Deepest coverage of the star's disc | 100 percent |
| Crossings in the film span | 6 |

- The crossing durations are means over the six crossings in the
  span. The orbit is a circle, so all six agree to within the
  sampling grid: full crossing 15.96 minutes, full coverage 12.10
  minutes.

## Narration-ready facts

- WD 1856+534 b is a Jupiter-size planet with a radius of 10.4 Earth
  radii. Its star is a white dwarf with a radius of 1.43 Earth radii,
  barely wider than Earth. The planet is 7.28 times wider than the
  star it orbits.
- The planet circles the white dwarf once every 1.408 days at
  0.0204 AU, about 3.05 million kilometres out, at 150 kilometres
  per second.
- When the planet crosses the star head-on, its disc covers the
  whole star. The full crossing lasts 16.0 minutes, and the star
  stays covered whole for 12.1 of them.
- The crossings telescopes see are grazing ones, 56 percent deep and
  8 minutes long, because the orbit tilts a little off edge-on. The
  size ratio is what makes even a grazing pass eat half the star's
  light.
- A white dwarf is the leftover core of a star like the Sun. This
  one holds 0.518 solar masses inside its 1.43 Earth radii.

## Scale disclosure

Orbit spacing is compressed for the frame: the orbit radius is drawn
at 120 scene units per AU. The two discs are scaled for visibility:
both are drawn enlarged by one shared factor of 11.3, so the planet
and the star grow by the same amount and their size ratio on screen
is the true 7.28 to 1 from the cited radii. The planet wears the kit's Jupiter
texture as a stand-in for a cold Jupiter-size world. Distances and
sizes printed on the labels and in the panel are the true values
from the bake and the cited radii.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key A minor, 68 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

System values: Vanderburg et al. 2020, Nature 585, 363 (WD 1856+534).
Background stars: the HYG Database (Astronexus), CC BY-SA 4.0. Textures:
NASA imagery via Solar System Scope, CC BY 4.0. Score and simulation:
Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: A Planet Seven Times Wider Than Its Sun

Description: A planet seven times wider than its sun. WD 1856+534 b is a
Jupiter-size planet with a radius of 10.4 Earth radii, and its star is a
white dwarf with a radius of 1.43 Earth radii, so the planet is 7.28
times wider than the star it orbits. This film propagates the published
orbit (period 1.408 days, distance 0.0204 AU) and runs six full turns.
At each head-on crossing the planet's disc covers the whole star: the
full crossing lasts 16.0 minutes and the star stays covered whole for
12.1 of them. The crossings telescopes record are grazing ones, 56
percent deep and 8 minutes long, because the real orbit tilts a little
off edge-on. System values come from Vanderburg et al. 2020. The two
discs are drawn enlarged by one shared factor, so their size ratio on
screen is the true one.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. System values: Vanderburg et al. 2020.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #WhiteDwarf #Exoplanet #Transit #Simulation #Space

Instagram caption: A planet seven times wider than its sun. The planet
WD 1856+534 b has a radius of 10.4 Earth radii and its white dwarf star
has a radius of 1.43 Earth radii, a ratio of 7.28 to 1. Crossed
head-on, the planet covers the whole star for 12.1 minutes. New
flights on YouTube, link in bio. #PlanetFlyover #WhiteDwarf
#Exoplanet #Transit #Simulation #Space

Pinned comment: The planet is 7.28 times wider than its star, and a
head-on crossing covers the whole star for 12.1 minutes. Did you
expect a planet could outsize its sun? Tell us in the comments.
