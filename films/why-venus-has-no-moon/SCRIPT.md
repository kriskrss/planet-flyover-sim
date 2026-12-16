# Why Venus Has No Moon (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: hill_spheres. One continuous shot. The camera sits with Venus
  inside its small Hill sphere, then pulls back and swings across to Pluto,
  whose sphere is far larger and holds a whole system of moons at its centre.
- Clock: no simulated time passes. The film is one fixed comparison with a
  moving camera, and the bottom readout states that plainly on every frame.
- Hook, held at the top for the whole film: "Pluto, far out in the dark,
  keeps five moons. / Venus, close to the Sun, keeps none."
- Labels: Venus with its radius, the stable zone marked as empty, Venus's
  sphere rim with its radius, and Pluto and its five moons with their
  distances. Pluto's sphere rim carries no label, because its top point
  projects into the settled panel's corner; both panel forms print its
  radius instead. The label column holds at most nine labels.
- Panel, left side: the Venus count while the camera sits on Venus, then the
  Pluto count while it sits on Pluto. In the final five seconds the panel
  settles to the four Hill radii, the Moon's share of Earth's sphere,
  Hydra's share of Pluto's, and the stable-zone rule with its source.

## What the simulation holds true

- A planet holds moons only inside its Hill sphere, the region where its
  own gravity beats the Sun's tides. The bake computes each sphere's radius
  from published values with one formula: the planet's mean distance from
  the Sun, times the cube root of its mass over three times the Sun's mass.
  The Sun's mass is 1.9885 x 10^30 kg (NASA Sun Fact Sheet).
- Mercury: mass 3.301 x 10^23 kg at 0.387 AU. Its Hill radius computes to
  220,615.5 km, the smallest of the four, and Mercury holds no moon.
- Venus: mass 4.867 x 10^24 kg at 0.723 AU. Its Hill radius computes to
  1,010,652.5 km. Its stable zone reaches half of that, 505,326.3 km, and
  the whole sphere stands empty. Venus holds no moon.
- Earth: mass 5.972 x 10^24 kg at 1.000 AU. Its Hill radius computes to
  1,496,521.8 km. The Moon circles at 384,400 km, which is 25.7 percent of
  the way out, well inside the stable zone.
- Pluto: the sphere is computed from the mass of the whole Pluto system,
  Pluto and Charon together at 1.4616 x 10^22 kg, because the five moons
  circle the pair and not Pluto alone. At 39.48 AU its Hill radius computes
  to 7,962,139.5 km, about 7.9 times Venus's. Pluto's mass alone would give
  7,663,051.5 km. The film prints the system figure and states the choice
  here.
- All five of Pluto's moons circle deep inside the sphere. From the centre
  out: Charon at 17,469.6 km (0.22 percent of the sphere), Styx at
  42,656 km (0.54 percent), Nix at 48,694 km (0.61 percent), Kerberos at
  57,783 km (0.73 percent) and Hydra at 64,738 km (0.81 percent). Every one
  of the five sits inside one percent of the sphere's radius.
- The stable zone: a moon on a prograde orbit holds within about half of
  its planet's Hill radius. Domingos, Winter and Yokoyama (2006) put the
  prograde limit at 0.49 Hill radii for circular orbits. The film draws the
  zone at one half of each sphere and states the rule on the settled panel.
- The pair at the centre is treated as film 16 treated it. The bake splits
  the published 19,596 km separation in the inverse mass ratio, so the
  balance point stands 2,126.4 km from Pluto's centre and Charon rides its
  circle at 17,469.6 km. The pair is drawn at one frozen moment, on
  opposite sides of the point.
- Masses and distances for Mercury, Venus and Earth, Venus's radius of
  6,051.8 km, and the Moon's distance are from the NASA Planetary Fact
  Sheets. Pluto's and Charon's masses and radii are from the NASA Pluto
  and Charon Fact Sheets, the same values film 16 declared. The small
  moons' distances from the system barycenter are from Showalter and
  Hamilton 2015.

## Results of the bake

| Planet | Mass (kg) | Mean distance (AU) | Hill radius (km) | Stable zone (km) |
|---|---|---|---|---|
| Mercury | 3.301e23 | 0.387 | 220,615.5 | 110,307.7 |
| Venus | 4.867e24 | 0.723 | 1,010,652.5 | 505,326.3 |
| Earth | 5.972e24 | 1.000 | 1,496,521.8 | 748,260.9 |
| Pluto (system) | 1.4616e22 | 39.48 | 7,962,139.5 | 3,981,069.8 |

- Earth's Moon: 384,400 km out, 25.69 percent of Earth's Hill radius.
- Pluto's moons as shares of Pluto's Hill radius: Charon 0.22 percent,
  Styx 0.54 percent, Nix 0.61 percent, Kerberos 0.73 percent, Hydra
  0.81 percent.
- Pluto's sphere against Venus's: 7.88 times wider, from masses that differ
  the other way. Venus outweighs the whole Pluto system about 333 times,
  and holds the far smaller sphere, because it sits 55 times closer to
  the Sun.

## Planning figures checked

- Mercury's sphere: the brief said about 220,000 km. The bake gives
  220,615.5 km. Match.
- Venus's sphere: the brief said about 1,010,000 km. The bake gives
  1,010,652.5 km. Match.
- Earth's sphere: the brief said about 1,500,000 km, with the Moon at
  about a quarter of it. The bake gives 1,496,521.8 km and a Moon share
  of 25.69 percent. Match.
- Pluto's sphere: the brief said about 6 to 7 million km. The bake gives
  7,962,139.5 km from the published system mass and Pluto's mean
  distance, and 7,663,051.5 km from Pluto's mass alone. Both sit above
  the brief's range, so the film prints the computed 7,962,139.5 km and
  this note records the correction.
- Hydra's distance: the brief said about 65,000 km and about one percent
  of the sphere. The published distance used is 64,738 km, and its share
  computes to 0.81 percent.

## Narration-ready facts

- Venus's Hill sphere reaches 1,010,652.5 km and its stable zone
  505,326.3 km. No moon circles anywhere inside it.
- Pluto's Hill sphere reaches 7,962,139.5 km, about 7.9 times wider than
  Venus's, far out where the Sun's pull is weak.
- Earth's Moon sits at 384,400 km, which is 25.7 percent of Earth's Hill
  radius. Pluto's outermost moon Hydra sits at 64,738 km, which is
  0.81 percent of Pluto's.
- Mercury's Hill sphere is the smallest of the four at 220,615.5 km, and
  Mercury holds no moon either.
- Prograde moons hold within about half of a Hill sphere. Domingos,
  Winter and Yokoyama measured the limit at 0.49 Hill radii in 2006.
- Pluto and Charon circle their shared balance point at the centre of the
  system, 2,126.4 km from Pluto's centre, as film 16 showed.

## Scale disclosure

The two Hill spheres are drawn scaled for visibility under one shared
factor, so their sizes on screen keep the true ratio: Pluto's sphere is
drawn 9.00 units in radius and Venus's 1.14 units, a ratio of 7.88, the
same as the true radii. Venus itself is drawn enlarged, 0.34 units in
radius, about 49.7 times wider than the sphere scale, because at the
shared scale it would measure 0.0068 units and vanish. The Pluto system
at the centre of its sphere is drawn enlarged as well: its orbit rings
use a scale about 21.9 times the sphere scale, and the rings keep the
moons' true distance ratios. Pluto and Charon are drawn at 0.19 and
0.097 units, which keeps their true size ratio. The four small moons are
drawn as small matte spheres at declared display sizes, because their
true widths are a few tens of kilometres. The moons stand at fixed
angles on their rings, one frozen arrangement, and the film states that
no time passes. Venus wears its NASA texture. Pluto, Charon and the
small moons have no texture in the kit, so they are drawn as matte
colours. Every number printed on the labels and in the panel is the
true value from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key C minor, 58 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Body values: NASA Sun Fact Sheet; NASA Planetary Fact Sheets; NASA Pluto
and Charon Fact Sheets; Brozovic et al. 2015 for the Pluto and Charon
separation; Showalter and Hamilton 2015 for the small moons' distances;
Domingos, Winter and Yokoyama 2006 for the stability limit. Background
stars: the HYG Database (Astronexus), CC BY-SA 4.0. Textures: NASA
imagery via Solar System Scope, CC BY 4.0. Score and simulation: Planet
Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Why Venus Has No Moon

Description: Venus has no moon, and the reason is room. A planet holds
moons only inside its Hill sphere, the region where its own gravity
beats the Sun's tides, and stable moons sit within about half of it.
This film computes the spheres from the published masses and distances.
Venus's Hill sphere reaches 1,010,653 km and its stable zone 505,326 km,
and both stand empty. Pluto's sphere reaches 7,962,140 km, and its five
moons circle deep inside it: Hydra, the outermost, sits at 64,738 km,
which is 0.81 percent of the sphere. Earth's Moon, for scale, sits at
25.7 percent of Earth's sphere. The two spheres are drawn at one shared
scale. Venus and the Pluto system at the centres are enlarged to stay
readable, as the film's notes state.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Body values: NASA fact sheets; Showalter and Hamilton 2015.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #Venus #Pluto #Moons #HillSphere #Simulation #Space

Instagram caption: Venus keeps no moon because its Hill sphere is small
and the Sun's tides rule inside it. Pluto's sphere is nearly eight times
wider, and its outermost moon reaches only 0.81 percent of the way out.
New flights on YouTube, link in bio. #PlanetFlyover #Venus #Pluto
#Moons #HillSphere #Simulation #Space

Pinned comment: Earth's Moon sits at 25.7 percent of Earth's Hill
sphere. Pluto's outermost moon reaches only 0.81 percent of Pluto's.
Which sphere surprised you more? Tell us in the comments.
