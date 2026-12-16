# The Star Kicked Out of Our Galaxy (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: hypervelocity. One continuous shot. The camera opens close on the
  galactic centre at the moment of the kick, pulls back as the star runs out
  through the disc, then follows the star as it dives below the plane and
  leaves the disc behind.
- Clock: the film runs from the kick, 4.81 million years ago, to about
  8 million years from now. The rate changes by stretch, and the bottom
  readout states the live rate in years per second: 55,000 years per second
  while the star crosses the inner galaxy, 460,000 years per second out to
  today (today lands near 16.5 seconds), and 615,000 years per second into
  the future. The readout shows the time at each frame as years ago, today,
  or years from now.
- Hook, held at the top for the whole film: "One star is leaving / our
  galaxy for good".
- Labels: the star carries its live distance from the galactic centre. The
  Sun's label gives its own distance from the centre, and the centre is
  labelled with Sgr A*.
- Panel, left side: two live rows (the star's speed now and its distance
  from the centre now), then the settled facts the bake measured: when the
  kick happened, the speed at the kick, the speed today, and the escape
  speed at today's position. The note states the margin over escape speed
  and that the star does not come back.

## What the simulation holds true

- The star is S5-HVS1, found by the Southern Stellar Stream Spectroscopic
  Survey (S5) and published by Koposov et al. (2020, Monthly Notices of the
  Royal Astronomical Society, volume 491, pages 2465 to 2480). It is a main
  sequence A-type star of about 2.35 solar masses in the constellation Grus.
- The bake starts from the paper's published present-day measurements
  (Table 1 of the paper). Position: right ascension 343.715345 degrees,
  declination -51.195607 degrees (Gaia DR2, source 6513109241989477504).
  Proper motions: 35.328 milliarcseconds per year in right ascension,
  0.587 in declination (Gaia DR2). Heliocentric radial velocity: 1017.0
  kilometres per second (S5, Anglo-Australian Telescope). Heliocentric
  distance: 8.884 kiloparsecs, the paper's D_hel,GC figure, its distance
  under the Galactic Centre origin assumption. The distance choice is
  stated again under Results, with what changes if the paper's direct
  distance is used instead.
- The measurements are converted to a galactocentric state with astropy's
  Galactocentric frame, with the Sun's distance from the centre set to
  8.178 kiloparsecs and the frame's other parameters at the astropy
  defaults. The converted present-day state is position (-3.78, -1.84,
  -7.47) kiloparsecs, velocity (-759, -371, -1500) kilometres per second:
  the star sits 8.57 kiloparsecs from the centre, 7.47 kiloparsecs below
  the galactic plane, and moves at 1,721 kilometres per second.
- That state is integrated in a stated Milky Way gravity model, the
  repo's three-component axisymmetric potential: a Hernquist bulge of
  5.0 billion solar masses with a 0.6 kiloparsec scale, a Miyamoto-Nagai
  disk of 68 billion solar masses with scales of 3.0 and 0.28 kiloparsecs,
  and an NFW halo of 540 billion solar masses with a 15.62 kiloparsec
  scale. The component forms are Hernquist (1990), Miyamoto and Nagai
  (1975), and Navarro, Frenk and White (1997). The integration is a
  fourth-order symplectic Yoshida scheme, run backward from today to
  5.11 million years ago and forward to 8.26 million years from now on a
  dense grid of 9,238 samples. Measured drift over the whole grid: energy
  3.3e-11, angular momentum about the galactic axis 1.3e-11, both
  relative.
- The closest approach is the minimum of the distance curve on that grid,
  refined by a parabola through the three samples around the minimum.
  The escape speed is computed from the same potential at the star's
  present position, so the speed and the speed it must beat come from one
  model.

## Results of the integration

- The kick: the star's closest approach to the galactic centre falls
  4,808,175 years ago, stated on screen as 4.8 million years ago. It
  passed 8.5 parsecs from the centre, moving at 1,793 kilometres per
  second. That is the moment the film opens on.
- Today: the star is 8.57 kiloparsecs from the centre and moves at 1,721
  kilometres per second. The escape speed at its position in this
  potential is 542 kilometres per second. The star beats escape speed by
  1,180 kilometres per second, and its specific energy in the potential
  is positive, which is what unbound means in this model. Even after it
  climbs out of the galaxy's pull entirely, it keeps 1,634 kilometres
  per second.
- The future: the path only recedes. The star crosses the disc's drawn
  edge, 15 kiloparsecs from the centre, about 3.67 million years from
  now. At the film's last frame, about 7.96 million years from now, it
  is 22.5 kiloparsecs out and still moving at 1,697 kilometres per
  second. At the end of the bake grid, 8.26 million years from now, it
  is 23.0 kiloparsecs out.
- The published figures and this bake: the brief's planning figures were
  the paper's headline speed of about 1,755 kilometres per second and a
  kick about 4.8 million years ago. The bake gives a kick 4.81 million
  years ago and a speed at the kick of 1,793 kilometres per second, close
  to the paper's own Galactic Centre origin figures (a flight time of
  4.8 million years and an ejection speed of 1,798.6 kilometres per
  second). For the present day, the paper's Galactic Centre origin speed
  is 1,717.4 kilometres per second, and the bake's starting state gives
  1,721, a match within 4 kilometres per second. The headline 1,755
  figure comes from the paper's fit that folds in its full distance
  posterior; the film starts from the paper's Galactic Centre origin
  distance, so the film states 1,721 as today's speed.
- The distance choice, stated plainly: the paper also publishes a direct
  spectro-photometric distance of 8.63 kiloparsecs, measured from the
  star's spectrum and light without assuming where it came from. Run
  through the same frame conversion and the same potential, that
  distance gives a present speed of 1,687 kilometres per second (the
  paper's own spectro-photometric total is also 1,687) and a closest
  pass 329 parsecs from the centre, 4.82 million years ago, at 1,751
  kilometres per second. The film uses the Galactic Centre origin
  distance because the paper's case for the kick rests on it, and this
  paragraph is the size of what the choice changes.
- The likely cause of the kick is the Hills mechanism (Hills 1988): the
  star was one of a binary pair that passed close to the central black
  hole, Sgr A*. The black hole tore the pair apart, captured one star,
  and threw the other out at the speed this film measures. The
  integration in this film starts at the close pass itself; the binary
  and the captured partner are not modelled.

## Narration-ready facts

- S5-HVS1 is the fastest main sequence star known, and the only
  hypervelocity star that traces back to the galactic centre without
  doubt. Koposov et al. (2020) measured it with the S5 survey and Gaia.
- About 4.8 million years ago the star passed within about 8.5 parsecs
  of the galactic centre at 1,793 kilometres per second. The black hole
  there, Sgr A*, is the only object in the galaxy that can throw a star
  that hard, by tearing apart the binary the star belonged to.
- Today the star is 8.57 kiloparsecs from the centre, most of that below
  the galactic plane, and it moves at 1,721 kilometres per second, more
  than seven times the speed of the Sun's own orbit around the galaxy.
- The escape speed where the star sits now is 542 kilometres per
  second. The star beats it by 1,180 kilometres per second, so the
  galaxy cannot pull it back. It keeps about 1,634 kilometres per
  second even after it has climbed out of the galaxy's pull for good.
- In about 3.7 million years it crosses 15 kiloparsecs from the centre,
  past the edge of the disc. By about 8 million years from now it is
  23 kiloparsecs out, in the dark between galaxies, still moving at
  about 1,700 kilometres per second.

## Scale disclosure

Galactocentric distances map to the screen by one linear scale, 2 scene
units per kiloparsec, so every distance in the film is in true proportion.
The drawn disc of the galaxy is 15 kiloparsecs in radius. The star disc
and the Sun disc are enlarged so they stay readable on a phone screen,
and the trail has a fixed drawn thickness; sizes are scaled for visibility,
and distances are not. The disc itself is a stylised rendering
built from a spiral point pattern, not a star-by-star map of the Milky
Way, and it is held fixed in the galactocentric frame: the disc's own
rotation over the film's span is not tracked. The Sun is drawn at its
present-day position as a scale marker; its own motion over the span is
not tracked either. The background stars sit on a far sphere in their
true directions from the HYG catalogue and are a backdrop only. The
star's path leaves the disc plane steeply (today it sits 7.47
kiloparsecs below the plane against a distance of 8.57 kiloparsecs
from the centre), so a straight top-down view would hide the dive and
understate its distance. The camera therefore looks from above at an
angle, between 54 and 57 degrees of elevation, which keeps the disc,
the Sun's circle, and the dive all true at once.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key C minor, 68 beats per minute, with a subtle clock pulse.
Loudness target minus 16 LUFS.

## Credits

Star measurements: Koposov et al. 2020, MNRAS 491, 2465 to 2480
(doi:10.1093/mnras/stz3081), from the Southern Stellar Stream
Spectroscopic Survey (S5) and Gaia DR2. Background stars: the HYG
Database (Astronexus), CC BY-SA 4.0. Score and simulation: Planet
Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: The Star Kicked Out of Our Galaxy

Description: One star is leaving the Milky Way for good. S5-HVS1 passed
within 8.5 parsecs of the galactic centre 4.81 million years ago, moving
at 1,793 kilometres per second, after the central black hole tore its
binary apart. This film integrates its published path in a three
component Milky Way gravity model, from that close pass to 8 million
years from now. Today the star is 8.57 kiloparsecs from the centre and
moves at 1,721 kilometres per second. The escape speed where it sits is
542 kilometres per second, so it beats escape speed by 1,180 kilometres
per second and does not come back. By the film's last frame it is 22.5
kiloparsecs out and still moving at 1,697 kilometres per second. Star
measurements are from Koposov et al. 2020 and Gaia. Distances on screen
are in true proportion; the star and Sun discs are enlarged so they stay
readable.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Measurements: Koposov et al. 2020, MNRAS 491.

New flights on Planet Flyover. Like this video, subscribe, and tell us
in the comments which object you want flown over next.

#PlanetFlyover #MilkyWay #HypervelocityStar #SgrA #BlackHole #Simulation #Space

Instagram caption: One star is leaving the Milky Way for good. S5-HVS1
was kicked out by the central black hole 4.81 million years ago and now
moves at 1,721 kilometres per second, more than three times the escape
speed where it sits. New flights on YouTube, link in bio.
#PlanetFlyover #MilkyWay #HypervelocityStar #SgrA #BlackHole #Simulation #Space

Pinned comment: S5-HVS1 beats the escape speed where it sits by 1,180
kilometres per second, so it never comes back. Which star or world
should we fly over next? Tell us in the comments.
