# Every Asteroid Rolled Into One (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: belt_rollup. One continuous shot. The camera starts level with a
  loose field of the belt's four largest members and a crowd of smaller rocks,
  drifts in while everything gathers to the centre and merges into one ball,
  then pulls back as the Moon slides in beside the finished ball.
- Clock: no simulated time passes. The film is one staged comparison with a
  moving camera, and the bottom readout states that plainly on every frame.
- Hook, held at the top for the whole film: "Every asteroid in the belt, rolled
  into one ball. / It would not come close to the Moon."
- Labels: each named member's label shows its radius in kilometres. The rolled
  ball's label shows its width, and the Moon's label shows its width. The label
  column holds at most four labels.
- Panel, left side: the belt's total mass, the Moon's mass, the belt as a share
  of the Moon, and Ceres as a share of the belt. In the final five seconds the
  panel settles to the rolled ball: its width against the Moon's width, and its
  surface gravity, with the density the ball was rolled at stated in the notes.

## What the simulation holds true

- The whole main asteroid belt holds about 3.0 x 10^21 kg of rock. That is the
  total Krasinsky et al. 2002 measured from the belt's pull on the planets,
  (3.0 plus or minus 0.2) x 10^21 kg. The Moon's mass is 7.342 x 10^22 kg
  (NASA Planetary Fact Sheet), so the whole belt is 4.09 percent of the Moon.
- Four members hold about half of all of it. Ceres holds 9.38 x 10^20 kg
  (Dawn), 31.3 percent of the belt on its own. Vesta holds 2.5908 x 10^20 kg
  (Dawn), 8.6 percent. Pallas holds 2.04 x 10^20 kg, 6.8 percent. Hygiea holds
  8.32 x 10^19 kg, 2.8 percent. The four add to 49.5 percent of the belt. Every
  other asteroid in the belt, millions of them, shares the remaining 50.5
  percent.
- The ball is rolled at Ceres's own mean density. Ceres's published radius is
  469.7 km and its mass is 9.38 x 10^20 kg, which give a mean density of
  2,161 kg per cubic metre. The bake uses that density for the ball, so the
  ball's size follows from two measured things: the belt's total mass and
  Ceres's density.
- Rolled into one ball at that density, the belt makes a sphere 692.0 km in
  radius and 1,384.1 km wide. The Moon is 3,474.8 km wide. The ball is 0.398
  times the Moon's width, well under half as wide, and it holds 4.09 percent
  of the Moon's mass.
- The ball's surface gravity, computed from its mass and radius, is
  0.42 m/s^2, about a quarter of the Moon's 1.62 m/s^2. Its escape speed is
  0.76 km/s against the Moon's 2.38 km/s.

## Results of the bake

| Body | Radius (km) | Mass (kg) | Density (kg/m^3) | Surface gravity (m/s^2) | Escape speed (km/s) | Share of belt |
|---|---|---|---|---|---|---|
| Ceres | 469.7 | 9.38e20 | 2,161 | 0.28 | 0.52 | 31.27% |
| Vesta | 262.7 | 2.5908e20 | 3,411 | 0.25 | 0.36 | 8.64% |
| Pallas | 256.0 | 2.04e20 | 2,903 | 0.21 | 0.33 | 6.80% |
| Hygiea | 217.0 | 8.32e19 | 1,943 | 0.12 | 0.23 | 2.77% |
| The whole belt, rolled into one | 692.0 | 3.0e21 | 2,161 | 0.42 | 0.76 | 100% |
| The Moon | 1,737.4 | 7.342e22 | 3,342 | 1.62 | 2.38 | 2,447% of the belt |

- Belt as a share of the Moon's mass: 4.09 percent.
- Ceres as a share of the belt: 31.27 percent. The top four members together:
  49.48 percent. The rest of the belt: 50.52 percent.
- Ball width against the Moon's width: 1,384.1 km against 3,474.8 km, a ratio
  of 0.398.
- The planning figures matched the bake at every point. The belt total of
  3.0 x 10^21 kg gives 4.09 percent of the Moon, inside the "few percent" the
  brief named, and Ceres's 31.27 percent is the large share the brief named.
  The published spread on the belt total (plus or minus 0.2 x 10^21 kg in
  Krasinsky et al. 2002) would move the Moon share between 3.8 and 4.4
  percent and the ball's width between about 1,352 and 1,414 km. The film
  prints the central values.

## Narration-ready facts

- The whole main asteroid belt holds about 3.0 x 10^21 kg. The Moon holds
  7.342 x 10^22 kg. The belt is 4.09 percent of the Moon's mass.
- Ceres alone is 31.3 percent of the belt. The four biggest members, Ceres,
  Vesta, Pallas and Hygiea, hold 49.5 percent between them. Millions of other
  asteroids share the rest.
- Rolled into one ball at Ceres's density of 2,161 kg per cubic metre, the
  whole belt makes a ball 1,384.1 km wide. The Moon is 3,474.8 km wide, so
  the ball is 0.40 times as wide as the Moon.
- The ball's surface gravity would be 0.42 m/s^2 and its escape speed
  0.76 km/s. The Moon's are 1.62 m/s^2 and 2.38 km/s.
- Ceres is 939.4 km wide, so the rolled ball is only about one and a half
  times wider than Ceres alone, even though it holds more than three times
  Ceres's mass. Volume grows faster than width.

## Scale disclosure

The members, the rolled ball and the Moon are drawn scaled for visibility
under one shared factor, so their sizes on screen keep the true ratios:
Ceres drawn at 0.865 units of radius, the ball at 1.275 and the Moon at
3.20. The crowd of small rocks stands for the countless smaller members of
the belt. Their count of 150, their sizes and their places in the field are
drawn from the film's seed, not from a catalogue, and they carry no
individual values; the four named members carry the true values and hold
49.5 percent of the mass, and the crowd stands for the other 50.5 percent.
The gather is a staged drawing, not an orbit integration: each body travels
in a straight line to the centre over its own window and shrinks away as it
arrives, and the ball's radius grows as the cube root of the gathered share,
so its volume grows in step with the mass gathered. All bodies are drawn as
matte colours, because the texture kit holds no surface for Ceres, Vesta,
Pallas, Hygiea or the Moon. Every number printed on the labels and in the
panel is the true value from the bake.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key A minor, 60 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Belt values: Krasinsky et al. 2002 (belt total); NASA Planetary Fact Sheet
(Moon); Dawn mission values (Ceres, Vesta); Carry 2012 and Marsset et al.
2020 (Pallas); Vernazza et al. 2019 (Hygiea). Background stars: the HYG
Database (Astronexus), CC BY-SA 4.0. Score and simulation: Planet Flyover
simulation base.

## Metadata pack (for the narrated posting)

Title: Every Asteroid Rolled Into One

Description: Roll every asteroid in the main belt into a single ball, and it
still would not come close to the Moon. The whole belt holds about
3.0 x 10^21 kg, which is 4.09 percent of the Moon's mass of 7.342 x 10^22
kg. Ceres alone holds 31.3 percent of the belt, and the four biggest members
(Ceres, Vesta, Pallas and Hygiea) hold 49.5 percent between them. This film
computes the roll-up from the published values: at Ceres's mean density of
2,161 kg per cubic metre, the whole belt makes one ball 1,384.1 km wide,
against the Moon's 3,474.8 km, with a surface gravity of 0.42 m/s^2. The
small rocks in the film stand for the countless smaller members, which share
the other half of the belt's mass. Belt total from Krasinsky et al. 2002;
member values from the Dawn mission and the cited surveys; Moon values from
the NASA Planetary Fact Sheet. The bodies are drawn under one shared scale
factor, so their size ratios on screen are true.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Belt values: Krasinsky et al. 2002; NASA and Dawn mission
fact sheets.

New flights on Planet Flyover. Like this video, subscribe, and tell us in
the comments which object you want flown over next.

#PlanetFlyover #AsteroidBelt #Ceres #Moon #Simulation #Space

Instagram caption: Every asteroid in the belt, rolled into one ball, makes
a sphere 1,384 km wide, and the Moon is 3,475 km wide. The whole belt is
4.09 percent of the Moon's mass, and Ceres alone is 31.3 percent of the
belt. New flights on YouTube, link in bio. #PlanetFlyover #AsteroidBelt
#Ceres #Moon #Simulation #Space

Pinned comment: The whole belt is 4.09 percent of the Moon's mass, and
Ceres alone is 31.3 percent of the belt. Did the belt sound bigger to you
than that? Tell us in the comments.
