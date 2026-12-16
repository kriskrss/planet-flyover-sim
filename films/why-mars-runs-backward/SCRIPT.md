# Why Mars Runs Backward (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: retrograde. One continuous shot in two phases. The camera opens on the
  true top-down view of the Sun, the Earth and Mars, with the sight line drawn from
  the Earth through Mars to the marker on the star band. At 19 seconds the camera
  settles on the star band for the sky view while the marker draws its apparent
  path and turns at the two station points.
- Clock: the film covers 863 days starting 2 December 2024. The first phase runs
  at 41.0 days per second. The rate then eases down to 8.2 days per second for the
  marked retrograde. The bottom readout shows the calendar date and the live rate.
- Hook, held at the top for the whole film: "Why does Mars run backward / across
  our sky?"
- Labels: the Earth label shows its live distance from the Sun in AU, two
  decimals. The Mars label shows its live distance from the Earth in AU, two
  decimals. From the first station onward, a Station 1 label marks the turn point
  with its date. From the second station onward, a Station 2 label does the same.
- Counter panel, left side: the live apparent motion state (FORWARD or BACKWARD),
  the measured lap period between the two oppositions in the span, the measured
  days between the marked retrograde's stations, and the true-view proof line.

## What the simulation holds true

- Positions of the Sun, Earth, Moon and Mars start from the NASA JPL DE421
  ephemeris on 2 December 2024 and run forward with the simulation base N-body
  integrator, sampled every 12 hours for 863 days, 1,728 samples.
- The Moon rides in the integration and is never drawn. Earth's path around the
  Sun is set by the Earth-Moon barycenter. An integration that starts from
  Earth's own DE421 state without the Moon gives Earth a mean orbit about half
  a day per year too long, and the 2027 station dates land about two days late.
  With the Moon included, every event below matches the same event sampled
  directly from DE421 to within 0.01 days.
- Apparent longitude and latitude are measured from the Earth-to-Mars vector
  rotated into the J2000 ecliptic frame, the frame the almanac station dates
  use. A station is a sign change of the apparent longitude's rate, refined by
  interpolation between the samples that bracket it. An opposition is a
  crossing of the apparent longitude difference, Mars minus Sun, through 180
  degrees.
- True-view proof. The bake counts the samples in which Mars's heliocentric
  ecliptic longitude runs backward across the whole span. The count is zero.
  The same count for the Earth is also zero. In the true view neither planet
  ever reverses. The backward motion exists only in the apparent longitude,
  the view from the moving Earth.
- The sight line is one straight line at every frame: the marker sits where
  the line from the Earth through Mars meets the star band sphere, so the
  Earth, Mars and the marker stay in line by construction.

## Results of the 863 day bake

| Measure | Value |
|---|---|
| Station 1, 2024-25 run | 06 DEC 2024 |
| Opposition, 2025 | 16 JAN 2025 |
| Station 2, 2024-25 run | 24 FEB 2025 |
| Days between stations, 2024-25 run | 79.1 |
| Station 1, marked 2026-27 run | 10 JAN 2027 |
| Opposition, 2027 | 19 FEB 2027 |
| Station 2, marked 2026-27 run | 01 APR 2027 |
| Days between stations, marked run | 81.1 |
| Lap period, opposition to opposition | 764.6 days |
| Apparent longitude swing, marked run | 19.5 degrees backward |
| Apparent latitude range, marked run | 3.2 to 4.5 degrees north |
| Mars heliocentric longitude reversals | 0 |
| Earth heliocentric longitude reversals | 0 |

## Narration-ready facts

- Mars seems to run backward across our sky for about ten weeks at a time. In
  this bake the marked run lasts 81.1 days, from 10 January 2027 to 1 April
  2027, and Mars's apparent longitude swings 19.5 degrees backward inside it.
- Nothing out there reverses. The bake counts zero backward steps in Mars's
  heliocentric longitude across all 1,728 samples of the 863 day span.
- The backward run is Earth's overtaking viewpoint. Earth travels the inner
  track and laps Mars once every 764.6 days in this cycle, measured from the
  opposition on 16 January 2025 to the opposition on 19 February 2027. Each
  lap produces one backward run.
- The sight line in the film is the literal line of sight from the Earth
  through Mars. Where it lands on the star band is where Mars appears against
  the stars. As Earth comes up on the inside and passes, that landing point
  slows, stops at the first station, slides backward for 81.1 days, stops at
  the second station, and runs forward again.
- The 2024-25 run at the film's open is shorter, 79.1 days between its
  stations on 6 December 2024 and 24 February 2025. Run lengths vary from
  cycle to cycle because Mars's orbit is eccentric.

## Scale disclosure

Planet sizes and orbital spacings are scaled for visibility. Heliocentric
positions sit at one linear factor, 11 scene units per AU. The star band is a
sphere of 30 scene units around the Sun, drawn so the sight line from the
Earth through Mars meets it inside the frame. The Sun, Earth and Mars discs
are enlarged so they stay readable. Distances printed on the labels and in
the counter panel are the true values from the bake. Planet and Moon
positions come from the NASA JPL DE421 ephemeris.

## Score

Original minimalist piano and organ score from the simulation base audio kit.
Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target
minus 16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar System Scope,
CC BY 4.0. Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Why Mars Runs Backward

Description: Mars seems to run backward across our sky for about ten weeks at
a time. Nothing out there reverses: Earth, on its faster inner track,
overtakes Mars, and the backward loop is our changing viewpoint. The film
opens on the true view from above, where a sight line runs from the Earth
through Mars to a marker on the star band. The marker is where Mars appears
against the stars. As Earth laps Mars, the marker slows, stops, and slides
backward. The camera then settles on the band and watches the marker draw
its apparent path through the 2027 run, turning at the stations on
10 January 2027 and 1 April 2027, 81.1 days apart. Across the whole
863 day bake, Mars's own longitude around the Sun runs backward zero times.
Positions come from the NASA JPL DE421 ephemeris. Planet sizes and orbital
spacings are scaled for visibility.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #Mars #Earth #Retrograde #Orbits #Simulation #Space

Instagram caption: Mars seems to run backward for about ten weeks at a time.
Nothing out there reverses: Earth overtakes Mars, and the loop is our
changing viewpoint. New flights on YouTube, link in bio. #PlanetFlyover
#Mars #Earth #Retrograde #Orbits #Simulation #Space

Pinned comment: Mars ran backward zero times in the true view across
863 days. The backward loop is the view from the moving Earth. Did the
marker surprise you? Tell us in the comments.
