# Crossing the Horizon Whole (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: horizon_crossing. Two staged encounters stand side by side.
  The camera sits with Sagittarius A* while the star falls and breaks,
  swings across open space, then sits with M87* while the same star
  crosses its horizon whole, and ends over the empty horizon.
- Clock: no simulated time passes. The encounters are staged drawings of
  the computed outcomes, and the bottom readout states that plainly on
  every frame: "TWO STAGED ENCOUNTERS / DRAWN FROM THE COMPUTED RADII".
- Hook, held at the top for the whole film: "One black hole shreds a
  star before it can fall in. / The bigger one swallows it whole."
- Labels: each black hole with its mass, its event horizon with its
  radius, and the star with its live distance in each encounter. At
  Sagittarius A* the star's label gives way to the stream's. The
  disruption radius carries no label: its ring top projects into
  the panel's corner in the encounter views, so the panel prints
  its value in every form and the first form's notes name the gold
  rings. No labels are written during the camera swing.
- Panel, left side: the Sagittarius A* count for the first 15 seconds,
  the M87* count for the second encounter, and in the final five
  seconds a settled form with both ratios side by side.

## What the simulation holds true

- Two radii decide what happens to a star that falls at a black hole.
  The Schwarzschild radius, 2 G M / c^2, is the radius of the event
  horizon. The tidal disruption radius, R_star (M / m)^(1/3) in the
  standard form of Rees 1988, is where the hole's tides across the
  star match the star's own gravity. Where the disruption radius sits
  against the horizon radius decides the outcome, and their ratio is
  the film's verdict number for each hole.
- The star is one stated Sun-like star: mass 1.9885 x 10^30 kg and
  radius 695,700 km, the NASA Sun Fact Sheet values.
- Sagittarius A*: mass 4.15 x 10^6 solar masses (Gillessen et al.
  2017 and the GRAVITY Collaboration 2019, the value film 4 used).
  The bake computes its Schwarzschild radius as 12,256,543.3 km and
  the star's disruption radius there as 111,799,030.0 km. The ratio
  is 9.1216. The disruption radius sits far outside the horizon, so
  the star comes apart in the open, at 0.747 AU from the centre while
  the horizon reaches only 0.082 AU.
- M87*: mass 6.5 x 10^9 solar masses (Event Horizon Telescope
  Collaboration 2019). The bake computes its Schwarzschild radius
  as 19,196,995,603.7 km and the star's disruption radius there as
  1,298,354,005.9 km. The ratio is 0.0676. The disruption radius
  lies inside the horizon, at 8.68 AU from the centre while the
  horizon reaches 128.32 AU, so the star crosses the edge whole.
- The two horizons differ by a factor of 1,566.27 in radius. That
  gap is the whole story: the disruption radius grows with the cube
  root of the mass while the horizon grows in direct proportion, so
  past a large enough mass the horizon overtakes it.
- The drawn stretch of each falling star follows the tide's own
  scaling, the drawn factor 1 + 1.4 (r_t / r)^3 at the star's drawn
  distance. At Sagittarius A* it reaches 2.4 at the disruption
  radius. At M87* the same formula gives 1.000433 at the horizon,
  so the second star shows no visible stretch. Both stars are drawn
  by the one rule.

## Results of the bake

| Black hole | Mass (solar masses) | Schwarzschild radius (km) | Disruption radius (km) | Ratio |
|---|---|---|---|---|
| Sagittarius A* | 4.15e6 | 12,256,543.3 | 111,799,030.0 | 9.1216 |
| M87* | 6.5e9 | 19,196,995,603.7 | 1,298,354,005.9 | 0.0676 |

- Sagittarius A*: disruption radius 0.747 AU out, horizon radius
  0.082 AU. The star breaks at 9.12 horizon radii from the centre.
- M87*: disruption radius 8.68 AU out, horizon radius 128.32 AU.
  The star would break only at 0.068 of the way out to the horizon,
  a point it can reach only after it has crossed.
- Drawn radii: Sagittarius A*'s horizon at 0.55 units and its
  disruption radius at 5.0169 units; M87*'s horizon at 3.2 units
  and its disruption radius at 0.2164 units, inside the drawn
  horizon and not drawn.
- Drawn stretch at the marked moments: 2.4 for the first star at
  its disruption radius, 1.000433 for the second star at its
  horizon.

## Planning figures checked

- Sagittarius A* mass 4.15 million Suns, the value film 4 used:
  declared in the spec and used as given.
- M87* mass about 6.5 billion Suns, the Event Horizon Telescope
  value: declared in the spec and used as given.
- The star at one solar mass and one solar radius: declared in
  the spec from the NASA Sun Fact Sheet.
- Sagittarius A*'s disruption radius several times its
  Schwarzschild radius: the bake gives a ratio of 9.1216. Match.
- M87*'s disruption radius well inside its Schwarzschild radius:
  the bake gives a ratio of 0.0676. Match.

## Narration-ready facts

- Sagittarius A*: horizon radius 12,256,543.3 km, disruption radius
  111,799,030.0 km, ratio 9.12. A Sun-like star breaks apart far
  outside the horizon there.
- M87*: horizon radius 19,196,995,603.7 km, disruption radius
  1,298,354,005.9 km, ratio 0.068. The same star crosses the
  horizon whole and is gone in one piece.
- The two horizon radii differ by a factor of 1,566.27, from
  masses that differ by a factor of about 1,566 as well: the
  horizon grows in step with the mass, and the disruption radius
  grows only with its cube root.
- For scale, the same Schwarzschild formula gives the Sun itself
  a horizon radius of 2.95 km.
- The drawn stretch factor reaches 2.4 at the Sagittarius A*
  disruption radius and only 1.0004 at the M87* horizon, from the
  one tide formula applied at both holes.

## Scale disclosure

The two encounters are drawn at two different scales, each declared
here and stated on the film's panel, because the two horizons differ
by a factor of 1,566 and no shared scale keeps both readable. Each
encounter is drawn scaled for visibility under its own factor. At
the first encounter one scene unit stands for 22,284,624.3 km: the
horizon is drawn at 0.55 units of radius and the disruption radius
at 5.02 units, and their drawn ratio, 9.12, is the true ratio. At
the second encounter one scene unit stands for 5,999,061,126.2 km:
the horizon is drawn at 3.2 units of radius, and the disruption
radius would sit at 0.22 units, inside the drawn horizon, so no
ring marks it there. The star is drawn at 0.30 units of radius in
both encounters, enlarged about 9.6 times over its true size at the
first scale and about 2,587 times at the second, since at either
scale its true size would be a speck (0.031 units and 0.00012
units). The encounters are staged drawings of the computed
outcomes, not integrations: each star falls on a declared staged
path, its drawn stretch follows the tide formula at its drawn
distance, and at Sagittarius A* the star gives way at the
disruption radius to 90 seeded stream pieces whose sizes, places
and lags come from the film's seed and carry no individual values.
Every number printed on the labels and in the panel is a true
value from the bake.

## Score

Original minimalist piano and organ score from the simulation base
audio kit. Key A minor, 56 beats per minute, with a subtle clock
pulse. Loudness target minus 16 LUFS.

## Credits

Body values: Sagittarius A* mass from Gillessen et al. 2017 and the
GRAVITY Collaboration 2019; M87* mass from the Event Horizon
Telescope Collaboration 2019; the star's mass and radius and the
solar mass from the NASA Sun Fact Sheet; the tidal disruption
radius in the standard form of Rees 1988. Background stars: the
HYG Database (Astronexus), CC BY-SA 4.0. Textures: NASA imagery
via Solar System Scope, CC BY 4.0. Score and simulation: Planet
Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Crossing the Horizon Whole

Description: A star that falls at a black hole meets one of two
ends, and the masses decide which. This film computes both radii
that matter from the published masses: the Schwarzschild radius,
the size of the event horizon, and the tidal disruption radius,
where the hole's tides match the star's own gravity. At
Sagittarius A*, 4.15 million Suns, the disruption radius is
111,799,030 km and the horizon radius is 12,256,543 km, so the
star breaks at 9.12 horizon radii, in the open. At M87*, 6.5
billion Suns, the horizon radius is 19,196,995,604 km and the
disruption radius is 1,298,354,006 km, only 0.068 of the horizon
radius, so the same star crosses the edge whole and vanishes in
one piece. The two encounters are staged drawings of those
computed outcomes, each drawn at its own scale, as the film's
notes state.

Simulation by Planet Flyover. Star data: HYG Database
(Astronexus), CC BY-SA 4.0. Body values: Gillessen et al. 2017;
GRAVITY Collaboration 2019; Event Horizon Telescope Collaboration
2019; NASA Sun Fact Sheet.

New flights on Planet Flyover. Like this video, subscribe, and
tell us in the comments which object you want flown over next.

#PlanetFlyover #BlackHole #SagittariusA #M87 #TidalDisruption #Simulation #Space

Instagram caption: One star, two black holes, two endings. At
Sagittarius A* the disruption radius sits at 9.12 horizon radii
and the star tears apart in the open. At M87* it sits at 0.068 of
the horizon radius, inside the horizon, and the star crosses
whole. New flights on YouTube, link in bio. #PlanetFlyover
#BlackHole #SagittariusA #M87 #TidalDisruption #Simulation #Space

Pinned comment: The star breaks where its disruption radius sits
outside the horizon: a ratio of 9.12 at Sagittarius A*, 0.068 at
M87*. Which ending surprised you more? Tell us in the comments.
