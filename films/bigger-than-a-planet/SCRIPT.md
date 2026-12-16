# Bigger Than a Planet, Lighter Than One (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: size_weight_wells. One continuous shot. The camera starts low and
  level with three bodies in a line over a flat sheet, then rises and pulls
  back as the three gravity wells grow under them, and ends high over the row.
- Clock: no simulated time passes. The film is one fixed comparison with a
  moving camera, and the bottom readout states that plainly on every frame.
- Hook, held at the top for the whole film: "Two moons are wider than Mercury. /
  Mercury outweighs them both."
- Labels: each body's label shows its radius in kilometres. The label column
  holds at most three labels.
- Panel, left side: the three radii with the two moons first, then each moon's
  mass as a share of Mercury's. In the final five seconds the panel settles to
  the full count: the three masses, the three densities, and the three well
  depths, with the depth rule stated in the notes.

## What the simulation holds true

- The three bodies are Mercury, Jupiter's moon Ganymede and Saturn's moon
  Titan. Every value in the film starts from six published numbers: Mercury's
  radius 2,439.7 km and mass 3.301 x 10^23 kg (NASA Planetary Fact Sheet);
  Ganymede's radius 2,634.1 km and mass 1.4819 x 10^23 kg; Titan's radius
  2,574.7 km and mass 1.3452 x 10^23 kg (NASA/JPL satellite fact sheets; the
  two moon masses are their measured gravitational parameters, GM 9,887.8 and
  8,978.1 km^3/s^2, divided by the gravitational constant).
- The bake computes the rest from those six numbers with the SI gravitational
  constant: each body's mean density, surface gravity and escape speed, its
  width and mass ratios against Mercury, and the depth of its gravity well.
  No derived number is typed in by hand.
- Ganymede is the widest of the three at 1.080 times Mercury's radius, and
  Titan is next at 1.055 times. Mercury is the heaviest by a wide margin:
  Ganymede holds 0.449 of Mercury's mass and Titan holds 0.408, so Mercury
  outweighs Ganymede 2.23 times and Titan 2.45 times.
- The density gap is the reason. Mercury is mostly metal and rock at
  5,427 kg per cubic metre. Ganymede and Titan are near half ice, at 1,936
  and 1,882 kg per cubic metre. The wider balls are made of lighter stuff.
- Well depth rule, stated on the settled panel: depth follows surface
  gravity, one scene unit of depth for each 1 m/s^2 of surface gravity.
  Mercury's surface gravity is 3.70 m/s^2, so its well is 3.70 units deep.
  Ganymede's is 1.43 m/s^2 and 1.43 units, Titan's 1.35 m/s^2 and 1.35 units.
  Mercury's well is 2.60 times deeper than Ganymede's and 2.73 times deeper
  than Titan's.
- Each well is a funnel whose lowest point sits on its body's axis, and each
  body rests with its lower pole at that lowest point, so the funnel curves
  under the body and ends at it. The wells grow from flat between 7 and
  13 seconds while the bodies settle into them.

## Results of the bake

| Body | Radius (km) | Mass (10^23 kg) | Density (kg/m^3) | Surface gravity (m/s^2) | Escape speed (km/s) | Well depth (units) |
|---|---|---|---|---|---|---|
| Mercury | 2,439.7 | 3.301 | 5,427 | 3.70 | 4.25 | 3.70 |
| Ganymede | 2,634.1 | 1.4819 | 1,936 | 1.43 | 2.74 | 1.43 |
| Titan | 2,574.7 | 1.3452 | 1,882 | 1.35 | 2.64 | 1.35 |

- Width against Mercury: Ganymede 1.080 times, Titan 1.055 times.
- Mass against Mercury: Ganymede 0.449, Titan 0.408.
- The film's planning figures matched the bake at every point: the radii
  and masses above are the published values the brief named, and every
  derived figure in the table is the bake's own computation from them.

## Narration-ready facts

- Ganymede and Titan are both wider than the planet Mercury. Ganymede's
  radius is 2,634.1 km and Titan's is 2,574.7 km, against Mercury's 2,439.7 km.
- Mercury outweighs each moon on its own, 2.23 times Ganymede's mass and
  2.45 times Titan's. It outweighs the two of them put together as well:
  their masses add to 2.827 x 10^23 kg against Mercury's 3.301.
- Mercury's mean density is 5,427 kg per cubic metre, close to Earth's.
  Ganymede and Titan are near half ice, at 1,936 and 1,882.
- Surface gravity: Mercury 3.70 m/s^2, Ganymede 1.43, Titan 1.35. A ball
  dropped on Mercury falls more than two and a half times faster than on
  either moon.
- Escape speed: Mercury 4.25 km/s, Ganymede 2.74, Titan 2.64. Mercury's
  deeper well is harder to leave as well as deeper to fall into.

## Scale disclosure

The three bodies are drawn scaled for visibility under one shared factor,
so their sizes on screen keep the true ratios: Ganymede drawn 1.080 times
Mercury's radius and Titan 1.055 times. The sheet and the wells are a
display surface, not a place: each well's depth is its body's surface
gravity drawn at one unit per 1 m/s^2, and each funnel's width follows its
body's drawn size. Mercury wears its NASA texture. Ganymede and Titan have
no texture in the kit, so they are drawn as matte colours, a pale ice grey
for Ganymede and an orange haze colour for Titan. Every number printed on
the labels and in the panel is the true value from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key E minor, 64 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Body values: NASA Planetary Fact Sheet (Mercury) and NASA/JPL satellite
fact sheets (Ganymede, Titan). Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar System Scope,
CC BY 4.0. Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Bigger Than a Planet, Lighter Than One

Description: Two moons are wider than a planet, and the planet outweighs
them both. Ganymede's radius is 2,634.1 km and Titan's is 2,574.7 km, both
wider than Mercury at 2,439.7 km. But Mercury's mass is 3.301 x 10^23 kg,
2.23 times Ganymede's and 2.45 times Titan's, because Mercury is dense
metal and rock (5,427 kg per cubic metre) while the moons are near half
ice. This film computes all three bodies from their published radii and
masses and draws each one's gravity well at its true surface gravity:
Mercury 3.70 m/s^2, Ganymede 1.43, Titan 1.35, at one unit of depth per
1 m/s^2. The wider moons sit in the shallower wells. Body values come
from the NASA planetary and satellite fact sheets. The bodies are drawn
under one shared scale factor, so their size ratios on screen are true.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Body values: NASA and JPL fact sheets.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #Mercury #Ganymede #Titan #Gravity #Simulation #Space

Instagram caption: Two moons are wider than Mercury, and Mercury
outweighs them both. Ganymede and Titan beat Mercury on radius, but
Mercury's surface gravity is 3.70 m/s^2 against their 1.43 and 1.35, so
its well is more than two and a half times deeper. New flights on
YouTube, link in bio. #PlanetFlyover #Mercury #Ganymede #Titan
#Gravity #Simulation #Space

Pinned comment: Ganymede is 1.08 times wider than Mercury but holds
only 0.45 of its mass. Which surprised you more, the widths or the
weights? Tell us in the comments.
