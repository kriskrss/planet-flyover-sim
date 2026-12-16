# A Hypothetical Pulsar Ejects Uranus

This encounter is hypothetical. No known pulsar is headed for the Solar System, and none is expected to pass anywhere near it. The flyby geometry is invented for this film. What is typical, not invented: a pulsar mass of 1.4 solar masses and an approach speed of 120 km/s sit inside the known ranges. The ATNF Pulsar Catalogue (version 2.9.0, 4,503 pulsars, Manchester et al. 2005) holds the real population; catalogue distances are dispersion-measure model estimates, not direct measurements, and this film's pulsar is not a catalogue object.

The simulation is real gravity, integrated live: Sun, Earth, Jupiter, Saturn, Uranus and Neptune from DE440s states, plus the pulsar as a 1.4 solar mass body, all pulling on each other. The pulsar dives through the ecliptic plane and passes 5.9 AU from Uranus, on the side that kicks Uranus forward along its orbit. Uranus starts at eccentricity 0.05. The counter on Card 1 is its live osculating eccentricity; it crosses 1.0, the escape boundary, about 1.7 years in and settles near 1.16. Past 1.0 the orbit is a hyperbola and Uranus leaves for good, reaching about 26 AU from the Sun by the end of the film and still moving out. Neptune's orbit bends to eccentricity 0.24 and stays bound. Saturn reaches 0.12. Earth's orbit is unchanged. One body escapes, and it is Uranus.

The two cones on the pulsar are its emission beams, the lighthouse geometry of a rotating magnetosphere; cone angle and length are schematic. Body discs are enlarged for visibility. Distances are one linear scale, so the outer system keeps its true proportions. The camera makes one continuous 8.5x zoom out from Uranus to the whole outer system, with no picture in picture and no cut.

Silent sim. Five timed text cards. Licensed music added in Edits at full volume. House score stays in the master. Edit cues in out/edit_cues.json.

Rig v6 Phase 4 proof: declarative perturber in the nbody group, live eccentricity counter with the escape threshold at 1.0, hypothetical stated on Card 1. Time runs up to 11,439,630 times faster than real time: slow through the encounter, faster for the departure, about 15.9 years in 60 seconds.
