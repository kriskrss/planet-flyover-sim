# Pluto and Charon's Shared Saddle (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: pluto_charon. One continuous shot from above the pair's orbit
  plane. Both bodies circle a marked empty point between them, Pluto on a
  small circle and Charon on a wide one, and the two circles are drawn.
  A small gold ring and marker sit on the balance point itself.
- Clock: one constant rate, 1 second of film for 12.0 hours, stated on
  screen. The film covers 14.98 days, which is 2.35 shared turns.
- Hook, held at the top for the whole film: "Pluto does not sit still
  while Charon circles it. / Both of them circle a point in empty space."
- Labels: Pluto and Charon each show their distance from the point. The
  point itself is labelled Barycenter and shows its height above Pluto.
- Panel, left side: each body's distance from the point, the point's
  height above Pluto's surface, and the shared period. In the final five
  seconds the panel settles to the separation, the two speeds, the mass
  ratio, and the locked faces.

## What the simulation holds true

- Pluto has a radius of 1,188.3 km and a mass of 1.303 x 10^22 kg, with a
  mean density of 1,854 kg per cubic metre computed from those two.
  Charon has a radius of 606 km and a mass of 1.586 x 10^21 kg, with a
  mean density of 1,701 kg per cubic metre computed the same way (NASA
  Pluto Fact Sheet and NASA Charon Fact Sheet values).
- The two bodies stand 19,596 km apart, centre to centre. Charon's mass
  is 0.1217 of Pluto's, about one eighth, so Pluto carries 8.22 times
  Charon's mass.
- The bake splits the separation in the inverse mass ratio to place the
  shared balance point, the barycenter. It stands 2,126.4 km from
  Pluto's centre and 17,469.6 km from Charon's centre. Pluto's radius
  is 1,188.3 km, so the point sits 938.1 km above Pluto's surface, in
  open space, outside the body. From Charon's surface it is 16,863.6 km
  away.
- Kepler's third law on the total mass and the separation gives the
  shared period: 6.3870 days. The published period is 6.387 days
  (Brozovic et al. 2015, the New Horizons orbit solution), so the
  published masses and separation and the published period agree, and
  the film runs on the computed value.
- Both bodies ride the same 6.3870-day beat. Pluto circles the point at
  2,126.4 km with a speed of 0.0242 km per second, 24 metres per
  second. Charon circles it at 17,469.6 km with a speed of 0.1989 km
  per second, 199 metres per second. Their relative speed is 0.2231 km
  per second.
- The pair stays on opposite sides of the point at every moment, and
  each body keeps the same face turned toward the other, as the pair
  does in truth. The total energy and angular momentum of the pair
  hold steady across the bake to machine precision.

## Results of the bake

| Measure | Value |
|---|---|
| Pluto radius and mass | 1,188.3 km, 1.303 x 10^22 kg |
| Charon radius and mass | 606 km, 1.586 x 10^21 kg |
| Mass ratio, Charon to Pluto | 0.1217 (Pluto is 8.22 times Charon) |
| Separation, centre to centre | 19,596 km |
| Shared period, computed | 6.3870 days |
| Barycenter from Pluto's centre | 2,126.4 km |
| Barycenter above Pluto's surface | 938.1 km |
| Barycenter from Charon's centre | 17,469.6 km |
| Pluto's speed around the point | 0.0242 km/s (24 m/s) |
| Charon's speed around the point | 0.1989 km/s (199 m/s) |
| Pluto mean density, computed | 1,854 kg/m^3 |
| Charon mean density, computed | 1,701 kg/m^3 |
| Film span | 14.98 days, 2.35 shared turns |

- The 938 km figure in the brief is confirmed by the bake: the
  computed height is 938.1 km. No planning figure needed a correction.
  The published masses and separation return the published period to
  the precision printed, which is a second check on the set.
- Pluto's gravitational parameter in the bake is 869.7 km^3/s^2 and
  Charon's is 105.9 km^3/s^2, each computed from the published mass
  with the SI gravitational constant; the total the period runs on is
  975.5 km^3/s^2.

## Narration-ready facts

- Pluto and Charon are a double world. Charon is half Pluto's width
  and carries about an eighth of its mass, and that is enough to pull
  the pair's balance point out of Pluto altogether.
- The balance point stands 2,126 km from Pluto's centre, 938 km above
  its surface. Nothing sits there. Both bodies circle empty space.
- Pluto swings around the point on a circle 2,126 km wide in radius,
  moving at 24 metres per second. Charon's circle is 17,470 km in
  radius, at 199 metres per second.
- One shared turn takes 6.387 days, and the two bodies keep the same
  faces toward each other the whole way round, locked face to face.
- Pluto's heart, Sputnik Planitia, sits on the line through the pair
  on the far side of Pluto from Charon, and the lock holds it there.
- A moon this large next to its planet is rare. Among the planets and
  dwarf planets, no other pair puts its balance point outside the
  larger body by this much.

## Scale disclosure

Both bodies, their two circles and their separation are drawn at one
shared scale of 0.0004592774 scene units per kilometre, so every size
and distance on screen keeps its true ratio: the separation drawn at
9.0 units, Pluto at 0.5458 units of radius, Charon at 0.2783, Pluto's
circle at 0.9766 units of radius and Charon's at 8.0234. Nothing is
enlarged; each body is drawn at its true size against the separation.
Two small patches are drawn markers, scaled for visibility, that ride
the bodies to show the locked faces: a dark patch on Charon's
Pluto-facing side, and a pale patch on Pluto's far side standing for
Sputnik Planitia, the heart, which sits on the line through the pair
on the far side from Charon. The gold ring and marker on the balance
point are drawn markers too; the point itself is empty space. The
published orbit eccentricity is about 0.0002, so the bake carries the
orbit as a circle; the radial swing that leaves out is under 4 km,
far below one pixel at the film's scale. Every number printed on the
labels and in the panel is a true value from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key A minor, 56 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Pluto values: NASA Pluto Fact Sheet. Charon values: NASA Charon Fact
Sheet. Separation and period: Brozovic et al. 2015, the New Horizons
orbit solution, as carried by NASA and JPL. Background stars: the HYG
Database (Astronexus), CC BY-SA 4.0. Score and simulation: Planet
Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Pluto and Charon's Shared Saddle

Description: Pluto does not sit still while Charon circles it. Charon
carries about an eighth of Pluto's mass, so the pair's balance point
stands outside Pluto's body, 938 km above its surface, and both worlds
circle that empty point. This film runs a two-body Kepler propagation
from the published values: Pluto, radius 1,188.3 km and mass 1.303 x
10^22 kg; Charon, radius 606 km and mass 1.586 x 10^21 kg; separation
19,596 km. The bake places the barycenter 2,126 km from Pluto's
centre, gives the shared period as 6.3870 days against the published
6.387, and reads Pluto's speed around the point as 24 metres per
second against Charon's 199. The two bodies keep the same faces
toward each other all the way round. Both bodies and their circles
are drawn under one shared scale factor, so their sizes and distances
on screen keep the true ratios.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Pluto and Charon values: NASA fact sheets; separation
and period from Brozovic et al. 2015.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #Pluto #Charon #Barycenter #DoublePlanet #Simulation #Space

Instagram caption: Charon is heavy enough next to Pluto that their
balance point floats in open space, 938 km above Pluto's surface.
Both worlds circle it on the same 6.387-day beat, Pluto at 24 metres
per second, Charon at 199. New flights on YouTube, link in bio.
#PlanetFlyover #Pluto #Charon #Barycenter #DoublePlanet #Simulation #Space

Pinned comment: The balance point of Pluto and Charon sits in empty
space, 938 km above Pluto's surface, and both worlds circle it. Did
you know Pluto moves too? Tell us in the comments.
