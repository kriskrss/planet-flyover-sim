# The Closest Planet (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: nearest_neighbor. One continuous shot. The camera starts close over the
  inner planets and pulls back to Neptune's orbit in the second half.
- Clock: the film covers 20 years of simulated time at 8 months per second, starting
  1 January 2026. The bottom readout shows the elapsed years and the live rate.
- Hook, held at the top for the whole film: "Which planet is closest / to Earth most
  of the time?"
- Labels: each planet in frame shows its live distance from Earth in AU, two
  decimals. The label column holds at most seven labels. Neptune is last into the
  frame in the wide shot and carries no label there. Its orbit line and sphere stay
  on screen, and its numbers are in the results table below.
- Counter panel, left side: the running share of days Mercury, Venus, and Mars have
  each been the planet nearest to Earth, plus the line that Jupiter and the outer
  planets hold 0 days.

## What the simulation holds true

- Planet positions start from the NASA JPL DE421 ephemeris on 1 January 2026 and run
  forward with the simulation base N-body integrator, sampled once per simulated day
  for 7,306 days (20 years).
- For each day the bake records which planet is nearest to Earth. The counter panel
  shows the running share of days from that record. Every number on screen comes
  from this day by day record.
- The bright tether runs from Earth to the planet nearest to Earth on that day. It
  moves to a new planet on the day the nearest planet changes.
- Integrator check on this bake: energy drift 1.3e-9, angular momentum drift 1.0e-14.

## Results of the 20 year count

| Planet | Days nearest | Share of days | Mean distance from Earth (AU) | Closest approach (AU) |
|---|---|---|---|---|
| Mercury | 3,478 | 47.6% | 1.04 | 0.55 |
| Venus | 2,640 | 36.1% | 1.14 | 0.27 |
| Mars | 1,188 | 16.3% | 1.73 | 0.38 |
| Jupiter | 0 | 0% | 5.28 | 3.95 |
| Saturn | 0 | 0% | 9.44 | 8.03 |
| Uranus | 0 | 0% | 18.90 | 17.38 |
| Neptune | 0 | 0% | 29.85 | 28.81 |

Full precision from the bake: Mercury mean 1.0385 AU, Venus mean 1.1375 AU, Mars mean
1.7299 AU. Shares at two decimals: Mercury 47.60%, Venus 36.13%, Mars 16.26%.

## Narration-ready facts

- Mercury is the planet closest to Earth most of the time. It is the nearest planet
  on 3,478 of 7,306 days, a share of 47.6 percent.
- Venus is second, nearest on 2,640 days, a share of 36.1 percent. Mars is third,
  nearest on 1,188 days, a share of 16.3 percent.
- Jupiter, Saturn, Uranus, and Neptune are never the nearest planet. Their count is
  0 days in 20 years.
- Venus makes the closest single approach of any planet, 0.27 AU. Mercury never
  comes closer than 0.55 AU, and Mars never closer than 0.38 AU.
- Mercury still wins the count because its orbit is small. It circles the Sun every
  88 days at 0.39 AU, so it passes through the part of its orbit near Earth often.
  Venus swings wider and spends long stretches on the far side of the Sun, which
  pulls its average distance up to 1.14 AU, above Mercury's 1.04 AU.
- The same count run over a longer span gives the same order. Mercury is also the
  closest planet on average to every other planet in the Solar System.

## Scale disclosure

Planet sizes and orbit spacings are scaled for visibility. Orbit radii are
log-compressed so Mercury and Neptune fit in one frame, and planet spheres are
enlarged so they stay readable on a phone screen. Distances printed on the labels
and in the counter panel are the true values from the day by day record, in AU.
Planet positions come from the NASA JPL DE421 ephemeris.

## Score

Original minimalist piano and organ score from the simulation base audio kit. Key
D minor, 72 beats per minute, with a subtle clock pulse. Loudness target minus
16 LUFS.

## Credits

Planet positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar System Scope, CC BY 4.0.
Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: The Closest Planet

Description: Mercury is the planet closest to Earth most of the time. In a day by
day count across 20 years, Mercury is the nearest planet on 47.6 percent of days,
Venus on 36.1 percent, and Mars on 16.3 percent. The film starts the count on
1 January 2026 and checks every one of the 7,306 days. A bright line runs from Earth
to the nearest planet each day, and the counters on the left keep the running score.
Venus makes the closest single pass at 0.27 AU, but it spends long stretches on the
far side of the Sun. Mercury's small orbit keeps it near Earth more often, and its
mean distance of 1.04 AU is the lowest of any planet. Jupiter, Saturn, Uranus, and
Neptune are nearest on zero days. Planet positions come from the NASA JPL DE421
ephemeris. Planet sizes and orbit spacings are scaled for visibility.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus), CC BY-SA 4.0.
Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in the comments
which object you want flown over next.

#PlanetFlyover #SolarSystem #Mercury #Earth #Planets #Simulation #Space

Instagram caption: Mercury is the planet closest to Earth most of the time. In a day
by day count across 20 years, Mercury is the nearest planet on 47.6 percent of days,
Venus on 36.1 percent, and Mars on 16.3 percent. New flights on YouTube, link in bio.
#PlanetFlyover #SolarSystem #Mercury #Earth #Planets #Simulation #Space

Pinned comment: Mercury holds the title on 47.6 percent of days. Which planet did
you expect? Tell us in the comments.
