# The Moon That Is Falling In (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: phobos_decay. One continuous shot. Mars sits large in frame and
  Phobos circles it close and fast in its equatorial plane, on a spiral that
  tightens over the film's clock. A gold ring marks the Roche limit. In the
  last stretch Phobos crosses the ring, breaks into a stream of pieces, and
  the pieces spread into a ring around Mars.
- Clock: one constant rate, 1 second of film for about 3.24 million years,
  stated on screen. The film covers 97.17 million years. The model's Roche
  crossing falls at 77.73 million years, which is 24.0 seconds into the film.
- Hook, held at the top for the whole film: "Mars has a moon that is falling
  in. / One day it will be a ring."
- Labels: Mars shows its radius. Phobos shows its live orbit radius from the
  model. The Roche limit ring shows its distance from Mars's centre. After
  the breakup, a label marks the ring the pieces form.
- Panel, left side: the model's orbit radius and period at each frame, the
  measured drift, and the Roche limit. In the final five seconds the panel
  settles to the outcome: the crossing time under the model, the period at
  the end, the height at breakup, and the ring that is left, with the
  published estimate range in the notes.

## What the simulation holds true

- Phobos is Mars's larger moon. Its mean radius is 11.27 km and its mass is
  1.0659 x 10^16 kg, with a mean density of 1,876 kg per cubic metre. Mars
  has a radius of 3,389.5 km, a mass of 6.4171 x 10^23 kg and a mean density
  of 3,933 kg per cubic metre (NASA Mars Fact Sheet and JPL values).
- Today Phobos orbits 9,376 km from Mars's centre, 5,986.5 km above the
  surface. From Mars's mass the bake computes its period: 7.66 hours, about
  7 hours 39 minutes, at a speed of 2.14 km per second.
- Mars turns once in 24.6229 hours. An orbit that takes 24.6229 hours would
  sit 20,428 km from the centre, the synchronous orbit, computed in the
  bake. Phobos circles far inside it, so the tide Phobos raises on Mars
  lags behind the moon and drags on it, and the orbit shrinks. The measured
  drift today is 1.8 metres per century inward.
- The bake carries the orbit with the standard tidal decay model: the
  inward rate steepens as the orbit shrinks, following
  da/dt = -v0 (a/a0)^(-11/2) with v0 set to the measured drift. Under this
  model the fall speeds up. The period shortens from 7.66 hours today to
  3.41 hours at the Roche limit, and the speed rises from 2.14 to
  2.80 km per second.
- The Roche limit drawn in the film is the rigid-body limit, computed from
  the two published densities: 1.26 times Mars's radius times the cube root
  of the density ratio, which gives 5,466 km from Mars's centre, 1.61 Mars
  radii, or 2,076.5 km above the surface. The fluid limit from the same
  densities is 10,585 km. Phobos already orbits inside the fluid limit and
  holds together because it is a rigid body; the rigid limit is the line
  where Mars's tides pull a body like Phobos apart.
- Under the model, Phobos reaches the rigid limit 77.73 million years from
  now. Published estimates put the breakup at roughly 30 to 50 million
  years (NASA, 2015; Black and Mittal 2015). Those estimates treat Phobos
  as a weak rubble pile that starts to come apart earlier and farther out
  than a rigid body would. The film prints the model's own number, 77.7
  million years, and this file records both.

## Results of the bake

| Measure | Value |
|---|---|
| Orbit radius today | 9,376 km from Mars's centre |
| Height above the surface today | 5,986.5 km |
| Period today | 7.66 hours (7 hours 39 minutes) |
| Speed today | 2.14 km/s |
| Measured inward drift today | 1.8 m per century |
| Synchronous orbit radius | 20,428 km |
| Rigid Roche limit | 5,466 km from the centre, 2,076.5 km up |
| Fluid Roche limit | 10,585 km from the centre |
| Crossing time under the model | 77.73 million years |
| Published breakup estimates | 30 to 50 million years |
| Period at the Roche limit | 3.41 hours |
| Speed at the Roche limit | 2.80 km/s |

- The drift sounds small and the model still finishes the fall: holding
  today's drift constant would take about 217 million years to cover the
  same ground, so the steepening in the model is what brings the crossing
  in to 77.73 million years.
- Mars's gravitational parameter in the bake is 42,829.7 km^3/s^2, computed
  from the published mass with the SI gravitational constant. The published
  JPL value is 42,828.4 km^3/s^2; the small gap is the rounding in the
  published mass, and it moves no printed number at the precision shown.

## Narration-ready facts

- Phobos orbits Mars 9,376 km from the centre, only about 6,000 km above
  the surface, and it completes one turn in 7.66 hours.
- Mars takes 24.62 hours to turn once, so Phobos circles Mars more than
  three times for every Martian day, rising in the west and setting in the
  east.
- Because Phobos orbits faster than Mars turns, the tide it raises on Mars
  drags it inward. The measured drift is 1.8 metres per century today, and
  the drag steepens as the orbit shrinks.
- The rigid Roche limit for Phobos is 5,466 km from Mars's centre, about
  2,077 km above the surface. Phobos already orbits inside the fluid Roche
  limit of 10,585 km and holds together because it is rigid.
- Under the standard tidal model fed with the measured drift, Phobos
  crosses the rigid limit in 77.73 million years. Published estimates that
  treat Phobos as a weak rubble pile put the breakup sooner, at 30 to 50
  million years.
- When it crosses, Mars's tides pull Phobos apart and the pieces spread
  into a ring around Mars. Mars will gain a ring, and in time the ring's
  material rains down or gathers into a smaller new moon.

## Scale disclosure

Mars and Phobos's orbit are drawn at one shared scale of 0.0004906143
scene units per kilometre, so their sizes keep the true ratio: Mars drawn
at 1.663 units of radius, the orbit at 4.600 units and the Roche ring at
2.682 units. Phobos itself is drawn scaled for visibility, enlarged about
29 times over its true size at this scale, since at the orbit scale its
0.0055 units of radius would be a speck. At the film's clock, Phobos's
true circling is far too fast to draw (about 124 million turns pass in
one film frame), so Phobos is drawn circling at a slowed display rate: one
turn in 2.4 seconds of film at today's orbit, quickening in the same
proportion as the true period, to about 1.07 seconds of film per turn at
the Roche limit. The drawn orbit radius at every frame is the model's
true radius for that frame's year, and the spiral ribbon traces that
drawn path. The breakup is a staged drawing of the published outcome,
not an integration: at the crossing Phobos shrinks away over two seconds
while 110 seeded pieces, whose sizes, places and lags come from the
film's seed and carry no individual values, spread from its place around
the circle into a ring at the Roche radius. Every number printed on the
labels and in the panel is a true value from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key D minor, 62 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Mars and Phobos values: NASA Mars Fact Sheet and JPL. Inward drift of 1.8
metres per century as reported by NASA and JPL. Breakup estimates of 30
to 50 million years: NASA (2015) and Black and Mittal 2015. Background
stars: the HYG Database (Astronexus), CC BY-SA 4.0. Score and simulation:
Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: The Moon That Is Falling In

Description: Mars has a moon that is falling in. Phobos orbits only
9,376 km from Mars's centre, about 6,000 km above the surface, and it
circles Mars in 7.66 hours, faster than Mars turns. The tide it raises
on Mars drags it inward, at a measured 1.8 metres per century today,
and the drag steepens as the orbit shrinks. This film runs the standard
tidal decay model from the published values: Phobos's period shortens
from 7.66 hours to 3.41 hours as it falls, and it crosses the rigid
Roche limit, 5,466 km from Mars's centre, 77.73 million years from now.
Published estimates that treat Phobos as a weak rubble pile put the
breakup sooner, at 30 to 50 million years; the film prints the model's
number and the notes carry both. Past the limit, Mars's tides pull
Phobos apart and its pieces spread into a ring. Mars and Phobos values
are from the NASA Mars Fact Sheet and JPL. Mars and the orbit are drawn
under one shared scale factor, so their size ratio on screen is true;
Phobos itself is enlarged so it stays readable.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Mars and Phobos values: NASA and JPL fact sheets.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #Phobos #Mars #RocheLimit #Simulation #Space

Instagram caption: Phobos circles Mars in 7.66 hours, faster than Mars
turns, so the tides drag it in at 1.8 metres per century and rising. In
77.7 million years under the standard tidal model it crosses the Roche
limit and breaks into a ring. New flights on YouTube, link in bio.
#PlanetFlyover #Phobos #Mars #RocheLimit #Simulation #Space

Pinned comment: Phobos will end as a ring around Mars. Did you know Mars
is gaining a ring, and losing its biggest moon to do it? Tell us in the
comments.
