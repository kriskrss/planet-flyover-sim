# Outside the Sun (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: barycenter. One continuous shot looking down on the Sun and the
  barycenter. The camera starts wide enough to hold the Sun's whole loop, then
  pushes in slowly during the second half and keeps a slow drift to the end
  while the counters settle.
- Clock: the film covers 66 years of simulated time at 2.2 years per second,
  starting 1 January 2026. The bottom readout shows the elapsed years and the
  live rate.
- Hook, held at the top for the whole film: "Where is the Solar System's /
  true center?"
- The barycenter marker: a fixed cyan diamond with a thin ring, held at the
  centre of the frame. The Sun loops around it.
- The Sun is drawn to true scale against its own offsets. Its radius on screen
  is 2.6 scene units under the declared scale, the same scale that places its
  centre up to 4.69 units from the barycenter.
- Trail: a coral ribbon draws the Sun centre's path over the trailing 2,200
  days, about 6 years, fading as it ages.
- Panel, left side: the live distance from the Sun's centre to the barycenter
  in solar radii, the state line INSIDE THE SUN or OUTSIDE THE SUN, and the
  running share of days the barycenter has spent outside the Sun so far.

## What the simulation holds true

- Positions of the Sun and the eight planets start from the NASA JPL DE421
  ephemeris on 1 January 2026, given relative to the Solar System barycenter,
  and run forward with the simulation base N-body integrator, sampled once
  per simulated day for 24,108 days (66 years).
- For each day the bake computes the barycenter from the nine bodies and the
  standard masses, then measures the distance from the Sun's centre to the
  barycenter. Distances are printed in solar radii, with the Sun's radius at
  695,700 km.
- A day counts as outside when the distance is greater than 1.00 solar radii,
  which places the barycenter beyond the Sun's surface.
- The barycenter of the nine bodies holds still in the frame because the
  integrator conserves total momentum. Integrator check on this bake: energy
  drift 1.28e-9, angular momentum drift 2.27e-14.
- Every number on screen comes from this day by day record.

## Results of the 66 year count

| Measure | Value |
|---|---|
| Days counted | 24,108 |
| Days with the barycenter outside the Sun | 14,598 (60.55%) |
| Days with the barycenter inside the Sun | 9,510 (39.45%) |
| Greatest distance from the Sun's centre | 1.8054 solar radii, in year 35.29 |
| Mean distance | 1.1128 solar radii |
| Smallest distance | 0.1343 solar radii |
| Crossings of the Sun's surface | 7 in 66 years |
| Longest stretch outside | 5,070 days (13.88 years) |
| Longest stretch inside | 3,276 days (8.97 years) |
| Distance on day one, 1 January 2026 | 1.3606 solar radii (outside) |

## Narration-ready facts

- The barycenter is the balance point of the whole Solar System. Every body
  in the system orbits it, the Sun included.
- The barycenter sits outside the Sun on 14,598 of 24,108 days, a share of
  60.6 percent. It spends more days outside the Sun than inside it.
- Jupiter's pull does most of the dragging because Jupiter is the most
  massive planet, at about 1/1047 of the Sun's mass. Saturn is next, at
  about 1/3498 of the Sun's mass.
- The farthest the barycenter gets from the Sun's centre in this span is
  1.81 solar radii. The closest it comes is 0.13 solar radii, deep inside
  the Sun.
- The barycenter crosses the Sun's surface only seven times in 66 years.
  One stretch outside lasts 13.9 years, and one stretch inside lasts
  9.0 years.
- On 1 January 2026 the barycenter already sits outside the Sun, at 1.36
  solar radii from the Sun's centre.

## Scale disclosure

The Sun's disc and the barycenter offsets are drawn at one true scale for
display. One scene unit stands for the same distance in every direction,
and the Sun's radius on screen is its true radius of 695,700 km under that
scale. The Sun is not enlarged and the offsets are not stretched. The
planets lie far outside this close frame at the same scale and are not
drawn. Planet positions come from the NASA JPL DE421 ephemeris.

## Score

Original minimalist piano and organ score from the simulation base audio kit. Key
E minor, 68 beats per minute, with a subtle clock pulse. Loudness target minus
16 LUFS.

## Credits

Planet positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar System Scope, CC BY 4.0.
Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Outside the Sun

Description: The Solar System's balance point sits outside the Sun more often
than inside it. In a day by day count across 66 years, the barycenter spends
60.6 percent of days beyond the Sun's surface, and it reaches as far as 1.81
solar radii from the Sun's center. The film starts the count on 1 January 2026
and checks every one of the 24,108 days. A fixed marker holds the barycenter
while the Sun loops around it, and the panel on the left prints the live
distance, the state, and the running share of days outside. Jupiter's pull does
most of the dragging, with Saturn next, because Jupiter is the most massive
planet and Saturn the second most massive. The barycenter crosses the Sun's
surface only seven times in the 66 years, and one stretch outside lasts 13.9
years. Planet positions come from the NASA JPL DE421 ephemeris, and the masses
are the standard JPL values. The Sun's disc and its offsets are drawn at one
true scale for display, with the Sun's radius at 695,700 km.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus), CC BY-SA 4.0.
Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in the comments
which object you want flown over next.

#PlanetFlyover #SolarSystem #Barycenter #Sun #Jupiter #Simulation #Space

Instagram caption: The Solar System's balance point sits outside the Sun more often
than inside it. In a day by day count across 66 years, the barycenter spends
60.6 percent of days beyond the Sun's surface, and it reaches as far as 1.81
solar radii from the Sun's center. New flights on YouTube, link in bio.
#PlanetFlyover #SolarSystem #Barycenter #Sun #Jupiter #Simulation #Space

Pinned comment: The true center sits outside the Sun on 60.6 percent of days.
Did you expect it to stay inside?
