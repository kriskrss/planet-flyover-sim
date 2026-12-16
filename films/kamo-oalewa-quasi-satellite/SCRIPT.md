# The Asteroid That Circles Earth Without Being Caught (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: kamo_oalewa. One continuous shot from near the top of the
  Sun-Earth plane. The first half holds the Sun at the focus while Earth
  and Kamo'oalewa run their nearly overlapping heliocentric ellipses.
  Then the camera locks to Earth and pulls in close while the frame
  blends over three seconds into Earth's co-rotating frame, so the
  asteroid's yearly overtake-and-lag winds into a closed kidney-bean
  loop around Earth at the centre. The loop closes once per Earth year.
- Clock: the film covers three years, from 31 March 2024 to 31 March
  2027, at one constant rate of 36.5 days per second. The bottom
  readout shows the calendar date and the live rate.
- Hook, held at the top for the whole film: "An asteroid shares Earth's
  orbit / and is never caught. Why?"
- Labels: the Earth label shows its live distance from the Sun in AU,
  the Kamo'oalewa label shows its live distance from Earth in millions
  of kilometres, and the Sun label marks the focus. The gold ring around
  Earth is Earth's Hill sphere, drawn at five times its true radius.
- Counter panel, left side: the date, the live distance from Earth, and
  the Hill-sphere clearance in times outside. When the frame changes,
  the panel records it. When the loop closes, the panel records it. The
  closing card lists the full count: the orbital period, the closest and
  farthest distances from Earth, the Hill sphere, and the closest
  approach in times outside it.

## What the simulation holds true

- The Sun, Earth and 469219 Kamo'oalewa are integrated as a three-body
  system with the Phase 3 A2 IAS15 integrator (order 15, rtol 1e-12)
  from their states at the SBDB epoch JD 2460400.5 (31 March 2024).
  Earth's state comes straight from the NASA JPL DE421 ephemeris at
  that epoch; the asteroid's comes from its SBDB osculating elements
  at the same epoch (a 1.00094 AU, e 0.10269, i 7.79605 degrees, node
  65.7907 degrees, perihelion 305.0478 degrees, mean anomaly 175.153
  degrees). Nothing is fitted: the orbital period is read from
  successive perihelion passages of the integrated orbit, the
  eccentricity from the measured perihelion and aphelion distances,
  and the Earth-relative distance range and Hill-sphere clearance from
  the integrated states. The measured period is 365.34 days, while the
  published osculating period is 365.772 days: the osculating value is
  the two-body period of the orbit fitted at the epoch, and Earth's pull
  shifts each perihelion passage in the real three-body system, so the
  time between passages runs 0.43 days shorter. The film prints the
  measured period and states the published value beside it.
- The film runs three years at one constant rate, 36.525 days per
  second, so the loop has time to close once in the co-rotating half:
  the frame locks at 14 seconds, one Earth year later the asteroid
  sits almost where it sat at the lock, and the loop closes at 24
  seconds, one second before the closing card starts.
- Kamo'oalewa's orbit is almost Earth's, but never the same. It takes
  365.34 days to circle the Sun, against Earth's 365.25, and it stays
  between 16.5 and 42.5 million kilometres from Earth. That near match
  is what keeps it free: inside Earth's orbit it moves faster and
  overtakes, outside it moves slower and falls behind, and the two
  motions wind into a loop that returns to where it started.
- Earth's Hill sphere has a radius of 1.50 million kilometres. The
  asteroid stays at least 11.0 times outside it, so it is never
  caught, and it never leaves: its farthest distance from Earth is
  42.5 million kilometres, about 28 times the Hill radius.
- Conservation check: the integrated three-body energy and angular
  momentum are the gate's check at the 1e-4 tolerance, and the IAS15
  integrator holds them near 1e-10 over three years. The osculating
  elements are cross-checked against the published SBDB values
  instead: the measured period agrees with the published 365.772 days
  to 0.2 percent and the measured eccentricity with 0.10269 to 0.005.

## Results of the 2024 to 2027 bake

| Measure | Value |
|---|---|
| Start (SBDB epoch) | 31 MAR 2024 |
| End | 31 MAR 2027 |
| Span | 3.00 years, 1,095.75 days |
| Clock rate | 36.525 days per second |
| One orbit (measured) | 365.34 days |
| One orbit (published, osculating) | 365.772 days |
| Perihelion | 0.89847 AU, 04 OCT 2024 |
| Aphelion | 1.10373 AU, 04 APR 2024 |
| Eccentricity (measured) | 0.10252 |
| Closest to Earth | 16.5 million km |
| Farthest from Earth | 42.5 million km |
| Earth's Hill sphere | 1.50 million km |
| Closest approach | 11.0 times outside the Hill sphere |
| Farthest approach | 28.3 times outside the Hill sphere |
| Loop closes | 24.0 seconds into the film |
| Loop closure | 0.010 AU, 1.51 million km |

## Narration-ready facts

- 469219 Kamo'oalewa is a quasi-satellite of Earth: it shares Earth's
  orbit around the Sun, but it is not a moon, because it is never
  caught by Earth's gravity.
- It takes 365.34 days to circle the Sun, against Earth's 365.25 days.
  That tenth-of-a-day difference is the whole story. The published
  osculating period is 365.772 days; Earth's pull shifts each perihelion
  passage, so the measured time between passages runs 0.43 days shorter.
- It stays between 16.5 and 42.5 million kilometres from Earth, and
  Earth's Hill sphere reaches only 1.50 million kilometres. At its
  closest it is still 11.0 times outside the Hill sphere.
- Inside Earth's orbit it moves faster and overtakes; outside it moves
  slower and falls behind. In Earth's own frame those two motions wind
  into a closed kidney-bean loop, once a year.
- The film runs three years of its real motion, integrated from the JPL
  Small-Body Database orbit, first from the Sun and then locked to
  Earth so the loop reads.
- Kamo'oalewa was found in 2016 by the Pan-STARRS survey. Its orbit is
  stable as a quasi-satellite for centuries, and it is a candidate
  target for a future visit because it is so close and so slow to reach.

## Scale disclosure

Planet size and the Hill ring are scaled for visibility. Heliocentric
positions sit at one linear factor, 20.0 scene units per AU. Every
sample keeps the true direction of the integrated position; the drawn
radius follows an ellipse with the measured semi-major axis and the
measured eccentricity times 1.0, with each body placed at its true
anomaly for each instant, so the Sun stays at the focus of both drawn
ellipses and the near-overlap of the two orbits reads true. The Sun
disc, the Earth disc and the asteroid disc are enlarged so they stay
readable, and the Hill ring is drawn at five times its true radius so
it reads at phone size; the ring marks the true boundary scaled, not
the asteroid's path. Distances, speeds, dates and clearances printed
on the labels and in the counter panel are the true values from the
bake.

## Score

Original minimalist piano and organ score from the simulation base audio kit.
Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target
minus 16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Orbit: NASA/JPL Small-Body Database,
469219 Kamo'oalewa (2016 HO3). Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Score and simulation: Planet Flyover
simulation base.

## Metadata pack (for the narrated posting)

Title: The Asteroid That Circles Earth Without Being Caught

Description: 469219 Kamo'oalewa shares Earth's orbit around the Sun, but
it is not a moon. Its orbit is almost Earth's: it takes 365.34 days to
circle the Sun, against Earth's 365.25, and it stays between 16.5 and 42.5
million kilometres from Earth, at least eleven times outside Earth's Hill
sphere. That near match is what keeps it free. In Earth's own frame, the
asteroid winds a closed kidney-bean loop around us once a year,
overtaking on the inside and falling behind on the outside, and returning
to where it started. This film runs three years of its real motion,
integrated from the JPL Small-Body Database orbit, first from the Sun and
then locked to Earth so the loop reads. Positions come from the NASA JPL
DE421 ephemeris and the JPL Small-Body Database. Planet size and the Hill
ring are scaled for visibility; every printed number is the true value.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #KamoOalewa #QuasiSatellite #Earth #Orbits #Simulation #Space

YouTube AI disclosure: No.

Instagram caption: 469219 Kamo'oalewa shares Earth's orbit around the Sun,
but it is not a moon. Its orbit is almost Earth's, and that near match is
what keeps it free. New flights on YouTube, link in bio.
#PlanetFlyover #KamoOalewa #QuasiSatellite #Earth #Orbits #Simulation #Space

Pinned comment: Kamo'oalewa is not a moon. It shares Earth's orbit and is
never caught. Which companion should we fly over next? Tell us in the
comments.
