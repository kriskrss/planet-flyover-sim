# Halley Turns Around

## Description

Halley's Comet reached the far end of its orbit in December 2023, moving at less than one kilometre per second. There it turned around, and it is now falling back toward the Sun, due back at perihelion in 2061.

The film opens on that turn and runs one full orbit. Halley spends most of its 75 years far from the Sun, creeping along the far end of a long thin ellipse. The faint blue ring is Neptune's orbit, drawn for scale: Halley spends 46 percent of each orbit beyond it. Then the fall quickens, and Halley whips around the Sun at 0.59 AU, moving at 54.6 kilometres per second, before climbing back out toward the far end.

## Data sources

- Orbital elements: NASA JPL Small-Body Database solution for 1P/Halley. Semi-major axis 17.834 AU, eccentricity 0.967143, perihelion distance 0.586 AU, orbital period 75.32 years, central mass one solar mass. These are the exact values the bake propagates.
- Propagation: Kepler's equation, solved on a half-day grid across one full orbit in this repo (sim_core/kepler_orbit.py). Speeds come from the vis-viva equation with the Sun's mass.
- Phase anchor: the published aphelion passage of 9 December 2023. The bake starts the comet at aphelion on that date. The neighbouring perihelion passages then fall in 1986 and 2061, matching the published dates: last perihelion 9 February 1986, next perihelion predicted for 2061.
- The published elements are rounded values from the orbit fit. The bake applies the set as published: positions follow the published period and semi-major axis, and speeds follow the published central mass.
- Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Scale disclosure

The orbit geometry is drawn to the declared scale of 1.0 scene unit per AU, with the Sun at the focus of the ellipse and the comet starting at aphelion. Neptune's ring is a true circle at 30.1 AU from the Sun. The Sun disc, the comet disc, the trail thickness and the ring thickness are scaled for visibility.

## Narration-ready facts

- Halley completes one orbit in 75.32 years. The film runs one full orbit in 30 seconds, at a constant clock rate of 2.5 years per second.
- Aphelion, the far end of the orbit: 35.08 AU from the Sun, reached in December 2023. Speed there: 0.91 kilometres per second, the slowest point of the whole orbit.
- Perihelion, the close pass: 0.586 AU from the Sun. Peak speed there: 54.57 kilometres per second, about 60 times faster than at aphelion.
- Share of each orbit spent beyond Neptune's distance of 30.1 AU: 46.5 percent. The comet spends close to half its life out past the farthest planet.
- Last perihelion: 1986. Next perihelion: 2061, when Halley returns to the inner Solar System.
