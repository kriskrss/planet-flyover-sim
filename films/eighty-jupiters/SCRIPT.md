# Eighty Jupiters (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0
  seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added
  after review.
- Template: eighty_jupiters. Jupiter and the star EBLM J0555-57Ab
  stand side by side at their true relative sizes while the camera
  makes one slow push-in.
- Clock: no simulated time passes. The film is one fixed
  comparison, and the bottom readout states that plainly on every
  frame: "ONE FIXED COMPARISON / NO TIME PASSES".
- Hook, held at the top for the whole film: "Eighty-five Jupiters
  of gas. / And the star it makes is smaller than Jupiter."
- Labels: each body with its radius. The star's label carries its
  full name, EBLM J0555-57Ab.
- Panel, left side: the two radii, the radius share and the two
  masses for the first 25 seconds, then a settled form for the
  final five seconds with both masses in kilograms and in Suns,
  both densities and their contrast, and the hydrogen-burning
  limit.

## What the simulation holds true

- Past Jupiter's mass, adding gas barely grows a body. The added
  weight squeezes the gas about as fast as it piles on, so the
  radius stays near Jupiter's from one Jupiter mass all the way
  up to the edge of stardom.
- At about 0.075 solar masses the core grows hot enough to burn
  hydrogen, and the body is a true star. Chabrier et al. 2023 put
  the limit at 0.075 solar masses for solar composition, which
  the declared Sun and Jupiter masses convert to 78.57 Jupiter
  masses.
- EBLM J0555-57Ab sits just past that limit. Von Boetticher et
  al. 2017 measured it at 85.2 Jupiter masses and 0.84 Jupiter
  radii: a true star, burning hydrogen, with a radius smaller
  than Jupiter's.
- The bake converts the star's published values through the
  declared Jupiter and Sun values. Its mass comes out at
  1.6172664 x 10^29 kg, which is 0.08133 Suns, and its radius at
  58,725.24 km.
- The density contrast is the squeeze made plain. Jupiter's mean
  density is 1,326.2 kg/m3. The star packs 85.2 times the mass
  into 0.84 of the radius, so its mean density is 190,642.0
  kg/m3, which is 143.75 times Jupiter's.

## Results of the bake

| Body | Radius (km) | Mass (kg) | Mass (Jupiter masses) | Mass (Suns) | Density (kg/m3) |
|---|---|---|---|---|---|
| Jupiter | 69,911.0 | 1.8982e27 | 1.0 | 0.00095 | 1,326.2 |
| EBLM J0555-57Ab | 58,725.24 | 1.6172664e29 | 85.2 | 0.08133 | 190,642.0 |

- Radius share: the star's radius is 0.84 of Jupiter's. Its
  radius is 11,185.76 km smaller, and its diameter is 22,371.52
  km smaller.
- Density contrast: 143.75 to 1.
- Surface gravity, computed at each body's declared radius:
  Jupiter 25.92 m/s2, the star 3,129.95 m/s2. For the star that
  is log g 5.50 in cgs units, the value von Boetticher et al.
  2017 measured from the binary orbit, so the declared mass and
  radius agree with the paper's own gravity.
- Escape speed: Jupiter 60.20 km/s, the star 606.31 km/s.
- The hydrogen-burning limit: 0.075 Suns, which is 78.57 Jupiter
  masses. The star clears it by 6.63 Jupiter masses.
- Drawn radii: Jupiter at 3.0 units and the star at 2.52 units
  under one shared factor of 4.29117 x 10^-5 units per km, so the
  drawn ratio is the true 0.84.

## Planning figures checked

- Jupiter's mass 1.8982e27 kg and radius 69,911 km (NASA
  Planetary Fact Sheet): declared in the spec and used as given.
  Match.
- The hydrogen-burning limit at about 80 to 85 Jupiter masses:
  the source the film declares, Chabrier et al. 2023, puts the
  limit at 0.075 solar masses, which the bake converts to 78.57
  Jupiter masses. The planning range named the star's own mass
  zone; the limit itself sits a little below it, at 78.57, and
  the film prints the converted value with its source.
- EBLM J0555-57Ab at about 85 Jupiter masses and about 0.84
  Jupiter radii (von Boetticher et al. 2017): the paper gives
  85.2 (+4.0, -3.0) Jupiter masses and 0.84 (+0.14, -0.04)
  Jupiter radii, with 0.081 Suns and 0.084 solar radii as its
  rounded forms. The bake's conversions return 85.2 Jupiter
  masses, 0.08133 Suns and 58,725.24 km. Match.
- One convention to state plainly: the bake computes Jupiter's
  surface gravity and escape speed at the declared mean radius
  of 69,911 km, giving 25.92 m/s2 and 60.20 km/s. The NASA fact
  sheet quotes 24.79 m/s2 and 59.5 km/s, measured at Jupiter's
  equatorial radius of 71,492 km, because the planet's fast spin
  flattens it. The film's panel does not print either gravity;
  the narration-ready facts below carry the bake's values with
  this note.

## Narration-ready facts

- Jupiter: radius 69,911 km, mass 1.8982 x 10^27 kg, mean
  density 1,326.2 kg/m3.
- EBLM J0555-57Ab: radius 58,725.24 km, mass 85.2 Jupiter
  masses (1.6172664 x 10^29 kg, 0.08133 Suns), mean density
  190,642.0 kg/m3.
- The star's radius is 0.84 of Jupiter's: 11,185.76 km less in
  radius, 22,371.52 km less across.
- The star's mean density is 143.75 times Jupiter's.
- Hydrogen burning starts at 0.075 Suns, which is 78.57 Jupiter
  masses (Chabrier et al. 2023). The star, at 85.2 Jupiter
  masses, clears the limit by 6.63 Jupiter masses.
- The star's surface gravity from the bake is 3,129.95 m/s2,
  log g 5.50, the value its discovery paper measured.
- The published uncertainties: mass 85.2 (+4.0, -3.0) Jupiter
  masses, radius 0.84 (+0.14, -0.04) Jupiter radii (von
  Boetticher et al. 2017). The film prints the central values.

## Scale disclosure

Both bodies are drawn at their true relative sizes under one
shared factor, scaled for visibility: one scene unit stands for
23,303.7 km, Jupiter is drawn at 3.0 units of radius and the
star at 2.52 units, and their drawn ratio, 0.84, is the true
ratio. At their true scale against the frame the pair would be
specks, so the shared factor enlarges both together and changes
nothing between them. The star is drawn lit, with an emissive
surface and a warm point light of its own, because it is a star
and it shines; that lighting is a drawing choice, and the
star's plotted colour is a plain red-orange stand-in for a very
cool red dwarf, not a measured spectrum. Jupiter wears its own
texture. No time passes in the film: the two bodies hold their
places while the camera moves, and the readout says so on every
frame. Every number printed on the labels and in the panel is a
true value from the bake.

## Score

Original minimalist piano and organ score from the simulation
base audio kit. Key C minor, 58 beats per minute, with a subtle
clock pulse. Loudness target minus 16 LUFS.

## Credits

Body values: Jupiter radius and mass and the solar mass from the
NASA Planetary and Sun Fact Sheets; EBLM J0555-57Ab mass 85.2
(+4.0, -3.0) Jupiter masses and radius 0.84 (+0.14, -0.04)
Jupiter radii from von Boetticher et al. 2017, A&A 604, L6;
hydrogen-burning limit 0.075 solar masses from Chabrier et al.
2023. Background stars: the HYG Database (Astronexus), CC BY-SA
4.0. Textures: NASA imagery via Solar System Scope, CC BY 4.0.
Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Eighty Jupiters

Description: Pile gas onto Jupiter and it barely grows. The
added weight squeezes the gas about as fast as it piles on, so
the radius holds near Jupiter's all the way to the edge of
stardom. This film sets Jupiter beside EBLM J0555-57Ab, the
smallest known hydrogen-burning star, at their true relative
sizes. Jupiter has a radius of 69,911 km. The star holds 85.2
Jupiter masses, 0.08133 Suns, inside a radius of 58,725 km,
which is 0.84 of Jupiter's radius and 22,372 km less across.
Its mean density is 190,642 kg/m3, about 144 times Jupiter's.
Hydrogen burning starts at 0.075 Suns, 78.57 Jupiter masses
(Chabrier et al. 2023), and this star clears that limit by 6.63
Jupiter masses. Body values are from the NASA fact sheets and
von Boetticher et al. 2017.

Simulation by Planet Flyover. Star data: HYG Database
(Astronexus), CC BY-SA 4.0. Body values: NASA Planetary and Sun
Fact Sheets; von Boetticher et al. 2017; Chabrier et al. 2023.

New flights on Planet Flyover. Like this video, subscribe, and
tell us in the comments which object you want flown over next.

#PlanetFlyover #Jupiter #RedDwarf #SmallestStar #StellarPhysics #Simulation #Space

Instagram caption: Eighty-five Jupiters of gas, and the star it
makes is smaller than Jupiter. EBLM J0555-57Ab holds 85.2
Jupiter masses inside 0.84 of Jupiter's radius, at about 144
times Jupiter's density. New flights on YouTube, link in bio.
#PlanetFlyover #Jupiter #RedDwarf #SmallestStar #StellarPhysics
#Simulation #Space

Pinned comment: The star holds 85.2 Jupiter masses in a ball
22,372 km narrower than Jupiter. Did you expect the smallest
star to be bigger, or smaller, than Jupiter? Tell us in the
comments.
