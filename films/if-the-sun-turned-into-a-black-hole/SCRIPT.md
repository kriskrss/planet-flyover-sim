# If the Sun Turned Into a Black Hole (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: black_hole_swap. One continuous shot. The camera starts close over
  the inner planets and pulls back to Neptune's orbit, the same framing as
  The Closest Planet.
- Clock: the film covers 8 years of simulated time at 3.2 months per second,
  starting 1 January 2026. The bottom readout shows the elapsed years and the
  live rate.
- Hook, held at the top for the whole film: "If the Sun became a black hole, /
  Earth would not fall in".
- The swap: at the midpoint of the span, 4.0 years in and 15.0 seconds into
  the film, the Sun is replaced by a black hole of exactly the same mass. On
  screen the Sun goes out and a small black disc with a thin photon ring
  takes its place at the same centre, and the planets' lit faces go dark.
  Their paths run straight through the swap.
- Labels: each planet in frame shows its live distance from the centre in AU,
  two decimals. The label column holds at most eight labels.
- Panel, left side: the header names the central body for the frame's half
  (the Sun before the swap, a black hole after it, one solar mass either
  way). The rows track Earth's live distance from the centre and Earth's
  year as measured over that half of the bake. In the final five seconds the
  panel settles to the full count: Earth's year before and after, Earth's
  orbit size before and after, and how many of the eight orbits the swap
  changed.

## What the simulation holds true

- Planet positions start from the NASA JPL DE421 ephemeris on 1 January 2026
  (JD 2461041.5) and run forward with the simulation base N-body integrator,
  sampled once per simulated day for 2,923 days (8 years). Frame positions
  are sampled from the same integration at the exact frame timestamps.
- The swap is a label and drawing change at day 1,461, the midpoint. The
  integrator runs straight through that day with the same mass array, the
  same states and the same step schedule. Nothing in the physics changes at
  the swap, because the pull of a body at any distance outside it depends on
  its mass alone, and the mass is the same one solar mass before and after.
  That is the honest construction of this film, stated plainly: the film
  measures the orbits either side of the swap inside one unbroken run.
- Orbit size means the semi-major axis, measured each day from the planet's
  heliocentric position and velocity (the osculating axis), then averaged
  over each half of the run. The year that goes with it comes from Kepler's
  third law with the central mass. For Earth the bake also measures the
  year directly, from the rate at which Earth's heliocentric ecliptic
  longitude sweeps around the centre; Earth completes whole turns inside
  each half, so the sweep measure is clean for Earth. It is not quoted for
  the other planets: Mars completes about two turns per half and Jupiter
  about a third of a turn, and a sweep rate over a part turn is not the
  planet's year.
- The swap-jump test: for each planet the bake compares the step in orbit
  size across the swap (the mean of the 90 days after against the mean of
  the 90 days before) with the largest step of the same kind the planet
  makes across any other 90 day boundary in the run. A planet counts as
  changed only if the swap step beats every ordinary step.
- The black hole's Schwarzschild radius is computed from the Sun's mass
  with the astropy constants: 2.953 kilometres. No planet comes anywhere
  near it; Mercury, the closest, circles at 0.387 AU.
- Integrator check on this bake: energy drift 1.1e-9, angular momentum
  drift 1.1e-14, both relative over the whole 8 years.

## Results of the bake

| Planet | Orbit size before (AU) | Orbit size after (AU) | Difference | Year before (days) | Year after (days) | Difference |
|---|---|---|---|---|---|---|
| Earth | 0.999195 | 0.999193 | 0.00012% | 364.815 | 364.815 | 0.00018% |
| Mars | 1.523676 | 1.523681 | 0.00033% | 686.969 | 686.973 | 0.0005% |
| Jupiter | 5.202893 | 5.203088 | 0.00374% | 4332.700 | 4332.943 | 0.0056% |

- Earth's year measured directly by the longitude sweep: 365.035 days
  before the swap and 365.035 days after it. The two Earth year figures
  differ because they measure different things: the sweep counts Earth's
  trips around the centre of the whole moving system, and the Kepler
  figure reads the year off the orbit's size alone. Both are printed
  here, and the panel shows the sweep figure.
- The swap-jump test counts zero changed orbits out of eight. Earth's
  step across the swap is 0.00144% of its orbit size, and Earth makes
  ordinary steps up to 0.00288% elsewhere in the run. Every planet's
  swap step sits below its own largest ordinary step.
- The outer planets' orbit sizes drift slowly through the whole run
  because the planets pull on each other: Neptune's half-to-half year
  difference is the largest at 0.48%, and Saturn's is 0.12%. That drift
  runs straight through the swap at the same rate on both sides; it is
  in the table's method, it is not an effect of the swap, and the jump
  test above is what separates the two.
- All eight planets, half to half: Mercury's year differs by 0.00011%,
  Venus by 0.00009%, Earth by 0.00018%, Mars by 0.0005%, Jupiter by
  0.0056%, Saturn by 0.124%, Uranus by 0.445%, Neptune by 0.482%. The
  first five sit at the level of the integrator's own noise and the
  planets' daily element wander; the last three carry the slow
  planet-on-planet drift described above.

## Narration-ready facts

- If the Sun became a black hole of the same mass, Earth would keep its
  orbit: same size, same year. The pull at Earth's distance depends on
  the mass, and the mass has not changed.
- In the bake, Earth's orbit size measures 0.999195 AU before the swap
  and 0.999193 AU after it, a difference of 0.00012 percent. Earth's
  year by the longitude sweep is 365.035 days on both sides.
- Mars and Jupiter agree the same way: Mars's year moves by 0.0005
  percent across the swap, Jupiter's by 0.0056 percent.
- The swap-jump test counts zero changed orbits out of eight. No planet
  steps at the swap by more than it steps on its own elsewhere in the
  run.
- The black hole the Sun would make has a Schwarzschild radius of 2.953
  kilometres, about the width of a town. Earth would circle it at the
  same 1 AU it circles the Sun now.
- What ends is the light. With no sunlight the planets' lit faces go
  dark, as the film shows, and Earth would freeze in the dark on the
  same orbit it has today.

## Scale disclosure

Planet sizes and orbit spacings are scaled for visibility. Orbit radii are
log-compressed so Mercury and Neptune fit in one frame, and planet spheres
are enlarged so they stay readable on a phone screen. The black hole disc
and its photon ring are drawn enlarged for visibility: the true
Schwarzschild radius is 2.953 kilometres, far too small to draw at this
scale, and the ring stands for the light trapped at the edge. Distances
printed on the labels and in the panel are the true values from the day by
day record, in AU. Planet positions come from the NASA JPL DE421
ephemeris.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key C minor, 66 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Planet positions: NASA JPL DE421 ephemeris. Background stars: the HYG
Database (Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar
System Scope, CC BY 4.0. Score and simulation: Planet Flyover simulation
base.

## Metadata pack (for the narrated posting)

Title: If the Sun Turned Into a Black Hole

Description: If the Sun became a black hole, Earth would not fall in. A
black hole with the Sun's exact mass pulls exactly as the Sun does at
every distance outside it, so Earth would keep the same orbit and the
same year, in the dark. This film runs the test: a day by day simulation
of the Sun and all eight planets across 8 years, with the Sun swapped
for a black hole of the same mass at the midpoint. Earth's orbit size
measures 0.999195 AU before the swap and 0.999193 AU after it, and
Earth's year reads 365.035 days on both sides. Mars and Jupiter agree,
and a jump test across the swap counts zero changed orbits out of
eight. The black hole the Sun would make has a Schwarzschild radius of
2.953 kilometres. What ends is the light, not the orbit. Planet
positions come from the NASA JPL DE421 ephemeris. Planet sizes and
orbit spacings are scaled for visibility.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #BlackHole #Sun #Earth #Orbits #Simulation #Space

Instagram caption: If the Sun became a black hole, Earth would not fall
in. Same mass, same pull, same orbit, same year: in an 8 year day by day
simulation the swap changes zero of the eight orbits. What ends is the
light. New flights on YouTube, link in bio. #PlanetFlyover #BlackHole
#Sun #Earth #Orbits #Simulation #Space

Pinned comment: Earth's year measured 365.035 days before the swap and
365.035 days after it. Did you expect Earth to fall in, or to fly off?
Tell us in the comments.
