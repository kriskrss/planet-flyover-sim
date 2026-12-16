# Venus's Two Different Days (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: venus_days. One continuous shot from near the top of Venus's orbit, with
  the Sun at the focus of the drawn ellipse. Two vectors ride on Venus at once: a
  cyan meridian arrow locked to the prime meridian, one fixed spot on the surface,
  and a warm amber noon line that always points at the Sun. The arrows start
  together at solar noon, drift apart as the spin runs backward against the orbit,
  and meet again when noon returns.
- Clock: the film covers one full star-to-star spin, 243.02 days, at one constant
  rate of 8.1 days per second. The bottom readout shows the calendar date and the
  live rate.
- Hook, held at the top for the whole film: "How can one spin of Venus / take
  longer than its year?"
- Labels: the Venus label shows its live distance from the Sun in millions of
  kilometres, one decimal.
- Counter panel, left side: the days counted so far, and the three day lengths
  this run measures: solar noon to solar noon, one full orbit, and one
  star-to-star spin. When solar noon returns, the panel records it. The closing
  card lists all three measured lengths.

## What the simulation holds true

- Venus's position and speed at every instant come from the NASA JPL DE421
  ephemeris, sampled every 6 hours across the spin, 980 samples. Nothing is
  integrated and nothing is fitted: the path on screen follows the ephemeris
  samples, and the orbit period is read from the same samples.
- Venus's spin comes from the IAU 2018 rotation elements (Archinal et al.,
  Celestial Mechanics and Dynamical Astronomy 130, 22, 2018). The prime meridian
  turns at minus 1.4813688 degrees per day, so the spin runs backward and one
  star-to-star turn takes 243.02 days. The spin is shown at its true rate
  against the clock; it is not slowed or damped.
- The film opens at a solar noon: 3 September 2026, when the prime meridian
  faces the Sun. The bake checks this from the ephemeris and the IAU model:
  the subsolar longitude at the start is 0.00 degrees.
- The solar day is the next return of solar noon, found as the next crossing
  of the subsolar longitude through zero and refined by bisection on the
  ephemeris and the IAU rate. In this run noon returns on 29 December 2026,
  after 116.73 days.
- The orbital period is the next return of Venus's heliocentric ecliptic
  longitude to its starting value, refined the same way: 224.70 days, ending
  16 April 2027.
- The spin period is 360 degrees of prime-meridian turn from the IAU
  elements: 243.02 days, ending 4 May 2027. The bake checks that the meridian
  direction returns to its starting direction after one spin, and it does,
  to 0.00 degrees.
- The three periods satisfy the retrograde relation 1/T_solar =
  1/T_sidereal + 1/T_orbit on their mean values: 1/243.02 + 1/224.70 gives
  a mean solar day of 116.75 days, and the bake's residual on that relation
  is 0.00 days.
- The measured noon-to-noon interval in this run, 116.73 days, sits 0.02
  days under the mean of 116.75 days. The interval varies through the year
  because Venus speeds up near perihelion and slows near aphelion; across
  2026 the intervals run from 116.71 to 116.85 days. This run starts one day
  before aphelion and ends four days after perihelion.
- Perihelion and aphelion inside the spin are measured on the same grid with
  parabolic refinement. Venus passes closest to the Sun on 25 December 2026
  at 107.48 million kilometres, moving at 35.26 kilometres per second, and
  farthest on 4 September 2026 at 108.94 million kilometres, moving at
  34.78 kilometres per second.
- The two arrows coincide in the top view at the start and again at the noon
  return: their in-plane separation is 0.05 degrees at both instants. In
  three dimensions they sit 2.5 degrees apart, because the noon line tilts
  out of Venus's equatorial plane with the orbit's inclination; the film is
  a top view, so the arrows read as meeting.
- Conservation check: the two-body energy and angular momentum of Venus's
  heliocentric DE421 state drift by 1.41e-05 and 6.84e-06 across the spin
  (limit 1e-4), set by the other planets' pull.

## Results of the 2026 to 2027 bake

| Measure | Value |
|---|---|
| Opening solar noon | 03 SEP 2026 |
| Solar noon returns | 29 DEC 2026 |
| Solar day, this run | 116.73 days |
| Mean solar day | 116.75 days |
| One full orbit ends | 16 APR 2027 |
| Orbital period | 224.70 days |
| One star-to-star spin ends | 04 MAY 2027 |
| Sidereal spin period | 243.02 days |
| Perihelion | 107.48 million km, 35.26 km/s |
| Aphelion | 108.94 million km, 34.78 km/s |

## Narration-ready facts

- Venus takes 243.02 days to spin once against the background stars, longer
  than its 224.70-day year around the Sun.
- The spin runs backward. Because it turns against the orbital motion, the
  Sun comes back to local noon after only 116.73 days in this run, about half
  a year.
- The cyan arrow stays locked to one spot on Venus, the prime meridian. The
  amber line always points at the Sun. They start together at noon, drift
  apart, and meet again when noon returns.
- One spin outlasts one whole year, yet noon still comes back first. That is
  the retrograde relation: 1 over the solar day equals 1 over the spin plus
  1 over the orbit.
- The noon-to-noon interval is not fixed. Venus moves faster near perihelion
  and slower near aphelion, so the interval runs from 116.71 to 116.85 days
  across 2026. The mean is 116.75 days.
- At perihelion Venus sits 107.48 million kilometres from the Sun and moves
  at 35.26 kilometres per second. At aphelion it sits 108.94 million
  kilometres away and moves at 34.78 kilometres per second.

## Scale disclosure

Planet size and orbital eccentricity are scaled for visibility.
Heliocentric positions sit at one linear factor, 26 scene units per AU.
Every sample keeps the true direction of the DE421 position; the drawn
radius follows an ellipse with the measured semi-major axis and the
measured eccentricity multiplied by 5, with Venus placed at its true
anomaly for each instant, so the Sun stays at the focus of the drawn
ellipse. The Sun disc and the Venus disc are enlarged so they stay
readable, and the two arrows are drawn markers 4.0 scene units long,
set so they read at phone size; they mark directions only. Distances,
speeds, dates and day lengths printed on the labels and in the counter
panel are the true values from the bake. The spin is shown at its true
rate against the clock.

## Score

Original minimalist piano and organ score from the simulation base audio kit.
Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target
minus 16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Rotation: IAU Working Group on
Cartographic Coordinates and Rotational Elements (Archinal et al. 2018).
Background stars: the HYG Database (Astronexus), CC BY-SA 4.0. Spin period
cross-check: Margot et al., Nature Astronomy 5, 676 to 683 (2021). Score and
simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Venus's Two Different Days

Description: How can one spin of Venus take longer than its year, while noon
to noon takes only half a year? This film runs one full spin of Venus on its
true orbit, from the solar noon of 3 September 2026, and counts three days at
once. One star-to-star spin takes 243.02 days. One full orbit takes 224.70
days. Yet solar noon returns after only 116.73 days, because the spin runs
backward against the orbit. The cyan arrow stays locked to one spot on Venus
while the amber line always points at the Sun: they start together at noon,
drift apart, and meet again when noon returns. Positions come from the NASA
JPL DE421 ephemeris and the spin from the IAU 2018 rotation elements. Planet
size and orbital eccentricity are scaled for visibility; every printed number
is the true value.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #Venus #Rotation #Orbits #Retrograde #Simulation #Space

YouTube AI disclosure: No.

Instagram caption: Venus takes 243.02 days to spin once, longer than its
224.70-day year. Yet noon returns after only 116.73 days, because the spin
runs backward against the orbit. New flights on YouTube, link in bio.
#PlanetFlyover #Venus #Rotation #Orbits #Retrograde #Simulation #Space

Pinned comment: One spin measured 243.02 days and one year 224.70 days in
the same run, yet noon came back after 116.73 days. Which day would you live
by, the spin or the noon? Tell us in the comments.
