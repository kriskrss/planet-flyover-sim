# Sixteen Years Around Nothing

## Description

This star orbits a point where nothing can be seen. The point holds about four million times the mass of the Sun, and that hidden mass is the black hole Sagittarius A*, at the centre of our galaxy.

The star is S2. It runs a long thin orbit that takes 16.05 years. The film covers two full orbits. Twice, S2 falls past the empty point and whips around it at 7,888 kilometres per second, 2.63 percent of the speed of light. The rest of each orbit it spends far out, crawling back in. It passes within twice its closest distance for only 2.5 percent of each orbit.

A small marker ring sits on the focus of the ellipse. Nothing is drawn inside it. Astronomers found the mass there by watching stars like S2 circle the point and timing their orbits.

## Data sources

- Orbital elements for S2: Gillessen et al. 2017, from NTT and VLT astrometry of the galactic centre, and the GRAVITY collaboration's S2 results. Period 16.05 years, semi-major axis 970 AU, eccentricity 0.885, central mass 4.15 million solar masses.
- Propagation: Kepler's equation, solved on a half-day grid across two full orbits in this repo (sim_core/kepler_orbit.py). Speeds come from the vis-viva equation with the published central mass. The period is measured from the two pericenter passages inside the span.
- The published elements are rounded values from the orbit fits. The bake applies the set as published: positions follow the published period and semi-major axis, and speeds follow the published central mass.
- Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Scale disclosure

The orbit geometry is drawn to the declared scale of 0.021 scene units per AU, with S2 starting at apocenter. The star disc, the trail thickness and the focus marker are scaled for visibility. The marker ring and its ticks stop short of the centre, and no body is drawn at the focus itself.

## Narration-ready facts

- S2 completes one orbit in 16.05 years. The film runs two full orbits in 30 seconds, at a constant clock rate of 1.07 years per second (1 sec = 12.8 months).
- Closest approach to the empty point: 112 AU (bake value 111.5 AU, from 970 AU times one minus the eccentricity 0.885).
- Farthest point: 1,829 AU (bake value 1,828.5 AU).
- Peak speed at closest approach: 7,888 km/s, which is 2.63 percent of the speed of light.
- Speed at the far end of the orbit: 481 km/s. The star moves about 16 times faster at the near end than at the far end.
- Share of each orbit spent within twice the closest distance: 2.5 percent. The whip around the point is brief, and the long climb back out takes the rest of the 16 years.
- The mass at the focus, 4.15 million solar masses, emits no light. Its presence is known from the orbits of S2 and its neighbours.
