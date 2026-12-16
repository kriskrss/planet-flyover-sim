# 2024 PT5: A Mini-Moon for Exactly 56.6 Days (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: kamo_oalewa, capture variant. One continuous shot from near the top of the Sun-Earth plane. The first seconds hold the Sun at the focus while Earth and 2024 PT5 run their nearly overlapping heliocentric orbits. Then the camera locks to Earth, pulls in close and tilts to 40 degrees while the frame blends over three seconds into Earth's co-rotating frame. The tilt matters: most of the separation is out of the ecliptic plane, so a top-down view would hide it. In that frame the rock's path bends around Earth for the bound episode, then straightens as the Sun takes it back.
- Clock: the film covers 110 days, from 1 September 2024 to 20 December 2024, at one constant rate of 3.7 days per second. The bottom readout shows the calendar date and the live rate.
- Hook, held at the top for the whole film: "Earth had a second moon in 2024. / For how many days?"
- Labels: the Earth label shows its live distance from the Sun in AU, the 2024 PT5 label shows its live distance from Earth in millions of kilometres, and the Sun label marks the focus. The gold ring around Earth is Earth's Hill sphere, drawn at its true radius with no exaggeration.
- Counter panel, left side: the date, the live distance from Earth, and the Hill-sphere clearance in times outside. While the rock is bound by the energy count, the panel counts the days bound so far. The closing card lists the full count: days bound, closest and farthest distance while bound, the Hill sphere, and the sweep around Earth in degrees.

## What the simulation holds true

- 2024 PT5 was discovered on 7 August 2024 by the ATLAS telescope at Sutherland, South Africa. It is about 10 metres across and poses no hazard to Earth.
- Its orbit around the Sun almost matches Earth's: semi-major axis 1.0123 AU, eccentricity 0.0215, period 372.0 days (JPL Small-Body Database elements at epoch 17 October 2024). That near match is why it could linger beside us at a low relative speed.
- By the dynamical definition, an object is captured while its energy relative to Earth is negative, even if it never completes a revolution. De la Fuente Marcos and de la Fuente Marcos (Research Notes of the AAS, 2024) calculated that 2024 PT5 met that count for 56.6 days, from 29 September 2024 at 20:02 UTC to 25 November 2024 at 10:33 UTC. They classed it as a temporarily captured flyby.
- NASA states the same motion differently. The rock stayed about nine times farther from Earth than the Moon, outside Earth's Hill sphere, and in NASA's words was never captured by Earth's gravity, so it was not quite a mini-moon. The film prints both counts. The gold ring is the true Hill sphere, and the rock's path stays outside it for the whole film.
- The Sun, Earth and 2024 PT5 are integrated as a three-body system with the IAS15 integrator (order 15, rtol 1e-12) from 1 September 2024. Earth's state comes from the NASA JPL DE421 ephemeris. The asteroid's state comes from JPL Horizons (solution JPL#70), heliocentric ecliptic, at the same instant. Nothing is fitted. The bake measures the negative-energy episode from the integrated states: its start, its end, its length in days, the distance range inside it, and the angle swept around Earth.
- In this integration the energy relative to Earth stays negative for 56.8 days, about a day later than the published window at both ends, because the film integrates three bodies where the published work used the full planetary ephemeris. The length of the episode is the headline number, and it matches the published 56.6 days to 0.2 days. The closing card prints the measured value, and the card notes give the published count and dates beside it.
- While bound, the rock stays between 3.5 and 4.0 million kilometres from Earth and sweeps about 28 degrees around us. A full revolution is 360 degrees. It never comes close to one.
- After release it passes Earth again on 9 January 2025 at about 1.8 million kilometres, still about five times the Moon's distance, and then leaves the neighbourhood. Its next return is in November 2055.
- Its reflected light matches lunar rock, not any known asteroid type. Kareta and colleagues (The Astrophysical Journal Letters, 14 January 2025) found it rich in the silicate minerals seen in lunar samples, with little space weathering. The likely story is a boulder thrown off the Moon by an impact a few thousand years ago. It is the second known asteroid thought to come from the Moon.
- Conservation check: the integrated three-body energy drift and angular momentum drift are far inside the gate tolerance of 1e-4. The exact figures are in the bake summary and GATE.md.

## Results of the September to December 2024 bake

| Measure | Value |
|---|---|
| Start | 01 SEP 2024 |
| End | 20 DEC 2024 |
| Span | 110 days |
| Clock rate | 3.67 days per second |
| Days bound, measured | 56.8 days, 30 Sep to 26 Nov 2024 in this integration |
| Days bound, published | 56.6 days, 29 Sep to 25 Nov 2024 |
| Closest while bound | 3.5 million km |
| Farthest while bound | 4.0 million km |
| Earth's Hill sphere | 1.50 million km |
| Sweep around Earth while bound | 28 degrees of 360 |
| Orbital period, published | 372.0 days |
| Size | About 10 metres across |

## Narration-ready facts

- Earth had a second moon in 2024. By the energy count, it stayed for exactly 56.6 days.
- The rock is 2024 PT5, about 10 metres across. ATLAS found it on 7 August 2024, weeks before the episode began.
- Its orbit around the Sun almost matches ours, with a period of 372 days. That near match let it linger beside Earth at a walking pace, by orbital standards.
- From 29 September to 25 November 2024 its energy relative to Earth stayed negative. That is the dynamical definition of captured, and it held for 56.6 days.
- It never completed one revolution. It swept about 28 degrees around us, staying 3.5 to 4.0 million kilometres away, outside Earth's Hill sphere the whole time. That is why NASA calls it not quite a mini-moon.
- Its reflected light matches lunar rock. It is probably a boulder thrown off the Moon by an impact a few thousand years ago.
- It passed us again in January 2025 and left the neighbourhood. Its next return is in November 2055.
- The film runs 110 days of its real motion, integrated from the JPL Horizons orbit, first from the Sun and then locked to Earth so the bound arc reads.

## Scale disclosure

Planet size is scaled for visibility. Positions sit at one linear factor, 20.0 scene units per AU, in both frames, so the separation between Earth and 2024 PT5 is drawn at its true relative size. The Sun disc, the Earth disc and the asteroid disc are enlarged so they stay readable. A true 10-metre rock would not cover one pixel. The Hill ring is drawn at its true radius, 1.50 million kilometres, with no exaggeration. Distances, dates, clearances and day counts printed on the labels and in the counter panel are the true values from the bake. The measured bound episode in this three-body integration runs about a day later than the published window at both ends, and lasts 56.8 days against the published 56.6. Both values are printed.

## Score

Original minimalist piano and organ score from the simulation base audio kit. Key D minor, 72 beats per minute, with a subtle clock pulse. Loudness target minus 16 LUFS.

## Credits and sources

- Capture count: de la Fuente Marcos and de la Fuente Marcos, "A Two-month Mini-moon: 2024 PT5 Captured by Earth from September to November", Research Notes of the AAS 2024, doi:10.3847/2515-5172/ad781f. Negative geocentric energy for 56.6 days, 29 September 20:02 UTC to 25 November 10:33 UTC, a temporarily captured flyby. Next return in 2055.
- NASA's count: NASA Planetary Defense, 2 October 2024. About nine times farther than the Moon, never captured by Earth's gravity, not quite a mini-moon. January 2025 pass at about five times the Moon's distance.
- Lunar origin: Kareta et al., The Astrophysical Journal Letters, 14 January 2025, reported by NASA JPL on 22 January 2025. Spectrum matches lunar rock, rich in silicate minerals, little space weathering, likely ejected by an impact a few thousand years ago. Size about 10 metres.
- Orbit: NASA JPL Horizons, 2024 PT5 solution JPL#70, heliocentric ecliptic state at 1 September 2024. Elements at epoch 17 October 2024 from the JPL Small-Body Database: semi-major axis 1.012305 AU, eccentricity 0.021477, inclination 1.5205 degrees, node 305.5724 degrees, argument of perihelion 116.2484 degrees, mean anomaly 323.6773 degrees, period 372.0 days.
- Positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database (Astronexus), CC BY-SA 4.0. Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: 2024 PT5: A Mini-Moon for Exactly 56.6 Days

Description: Earth had a second moon in 2024, and by the energy count it stayed for exactly 56.6 days. The rock is 2024 PT5, about 10 metres across, found by ATLAS on 7 August 2024. Its orbit around the Sun almost matches Earth's, with a period of 372 days, so it could linger beside us. From 29 September to 25 November 2024 its energy relative to Earth stayed negative, which is the dynamical definition of captured. It never completed one revolution, sweeping about 28 degrees around us at 3.5 to 4.0 million kilometres, outside Earth's Hill sphere the whole time. That is why NASA calls it not quite a mini-moon. Its reflected light matches lunar rock, so it is probably a boulder thrown off the Moon by an impact a few thousand years ago. It passed again in January 2025, and its next return is in November 2055. This film runs 110 days of its real motion, integrated from the JPL Horizons orbit, first from the Sun and then locked to Earth so the bound arc reads. Positions come from the NASA JPL DE421 ephemeris and JPL Horizons. Planet size is scaled for visibility. The Hill ring is drawn at its true size. Every printed number is the true value.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus), CC BY-SA 4.0. Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in the comments which object you want flown over next.

#PlanetFlyover #2024PT5 #MiniMoon #Earth #Asteroid #Simulation #Space

YouTube AI disclosure: No.

Instagram caption: Earth had a second moon in 2024, for exactly 56.6 days by the energy count. 2024 PT5 never completed one revolution, and NASA calls it not quite a mini-moon. New flights on YouTube, link in bio.
#PlanetFlyover #2024PT5 #MiniMoon #Earth #Asteroid #Simulation #Space

Pinned comment: 2024 PT5 stayed bound by the energy count for 56.6 days, swept 28 degrees around Earth, and is probably a piece of the Moon. Mini-moon or not quite? Tell us in the comments.
