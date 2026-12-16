# DART Moved a Moon by 33 Minutes

Hook: By how many minutes can a 570-kg spacecraft change an asteroid's year?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. Two clockwork orbits of Dimorphos around Didymos, drawn from the published periods: the orbit before impact (11 h 55 min per lap) and the orbit after impact (11 h 22 min 03 s per lap). Both moons leave the same starting point. The film clock runs at 2.4 hours per second, so 72 hours of orbits fit in 30 seconds. The camera holds above the orbital plane and pulls back slowly while the faster post-impact orbit pulls ahead lap by lap. The bodies are drawn as flat glowing markers in the schematic style, since this is a diagram of orbits, not a lit scene. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- DART, the Double Asteroid Redirection Test, was NASA's first full test of moving an asteroid by hitting it. The spacecraft weighed about 570 kg. It hit Dimorphos, the small moon of the near-Earth asteroid Didymos, on 26 September 2022 at about 6.1 km/s.
- Dimorphos is about 170 metres across. Before impact it circled Didymos at a mean distance of 1,189 metres, taking 11 hours 55 minutes per lap (11.92148 hours).
- The impact shortened the orbit. Right after impact the period was 11 hours 22 minutes 37 seconds. As Dimorphos kept losing rocky material to space, the period settled at 11 hours 22 minutes 03 seconds, a change of 33 minutes 15 seconds. Thomas et al. measured the change as 33.0 minutes, plus or minus 1.0 minute.
- DART's own push alone would have changed the period by only about 7 minutes. The rest came from debris thrown off the surface, which added recoil. NASA set the minimum change for success at 73 seconds. The measured change was more than 25 times that.
- The impact also changed Dimorphos's shape, from a squashed ball (an oblate spheroid) to an oblong melon (a triaxial ellipsoid), and its mean distance from Didymos shrank by 37 metres, to 1,152 metres. Its orbit is now slightly elongated rather than circular.
- The film draws both orbits as circles. The post-impact orbit is slightly eccentric in reality, but no eccentricity value precise enough to draw was published with the period result, so the film holds the measured periods exact and keeps the shape circular. The 37-metre shrink in radius is drawn true at the film's scale.
- ESA's Hera spacecraft, launched 7 October 2024, arrives at Didymos in December 2026 to measure the crater and the mass directly.

## Results of the bake

| Quantity | Value |
|---|---|
| Period before impact | 11.92148 h (11 h 55 min), Thomas et al. 2023 |
| Period after impact, settled | 11.36750 h (11 h 22 min 03 s), Naidu et al. 2024 |
| Period change | minus 33.24 min (published minus 33.0 plus or minus 1.0 min) |
| Mean distance before impact | 1,189 m, drawn at 7.948 scene units |
| Mean distance after impact | 1,152 m, drawn at 7.701 scene units |
| Simulated span in the film | 72.0 h at 2.4 h per second |
| Laps completed, before orbit | 6.04 |
| Laps completed, after orbit | 6.33 |
| Lead of the after orbit at film end | 0.294 laps, 106.0 degrees, 200.7 min |
| Gain after 6 completed laps | 199.4 min, about 3 h 20 min |

The baked lap counts match the published periods to within 0.01 laps, and the final lead of 106.0 degrees is the 33-minute per-lap gain accumulated six times over. The published radii and periods satisfy Kepler's third law to 0.03 percent, inside the rounding of the published radii. The post-impact orbit is drawn circular although it is slightly eccentric in reality; no eccentricity value precise enough to draw was published with the period result.

## Narration-ready facts

- A spacecraft weighing about 570 kg hit a moon 170 metres across, and the moon's year got 33 minutes shorter.
- Before impact, Dimorphos took 11 hours 55 minutes to circle Didymos. After impact, it takes 11 hours 22 minutes.
- The spacecraft's own push was worth only about 7 minutes. Debris thrown off the moon did the rest.
- Watch the two orbits. Both moons start together. Lap by lap, the faster one pulls ahead, until it is 3 hours 20 minutes in front.

## Scale disclosure

Positions are drawn true: Didymos at the centre, both orbits in one plane at one linear factor (1 scene unit = 149.6 metres), so the 1,189-metre and 1,152-metre orbit radii draw at 7.95 and 7.70 units. Body discs are scaled up for visibility: Didymos is drawn at 1.3 units against a true radius of about 390 metres, and each Dimorphos dot is drawn at 0.55 units against a true radius of about 85 metres, since the true discs would not cover one pixel. The orbit rings are the published mean distances, drawn as circles. Every printed number is the true value from the bake or the cited published source.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Period change: Thomas et al., Orbital period change of Dimorphos due to the DART kinetic impact, Nature 616, 448-451 (2023). Period before impact 11.92148 hours, change minus 33.0 plus or minus 1.0 minutes.
- Settled period and shape change: Naidu et al., Planetary Science Journal (2024); NASA JPL, NASA Study: Asteroid's Orbit, Shape Changed After DART Impact. Period settled at 11 hours 22 minutes 03 seconds, a change of 33 minutes 15 seconds; mean distance 1,189 metres before impact, 1,152 metres after; shape from oblate spheroid to triaxial ellipsoid. Numbers re-checked against the live JPL page at build time, 9 December 2026.
- Impact: NASA DART, 26 September 2022, spacecraft about 570 kg, impact speed about 6.1 km/s.
- Dimorphos size and DART imaging: Daly et al., Successful kinetic impact into an asteroid for planetary defence, Nature 616, 443-447 (2023).

## Metadata pack

Title: DART Moved a Moon by 33 Minutes

Description: On 26 September 2022, NASA's DART spacecraft, weighing about 570 kg, hit the asteroid moon Dimorphos. Its orbit around Didymos shortened from 11 hours 55 minutes to 11 hours 22 minutes, a change of 33 minutes. The spacecraft's own push was worth only about 7 minutes. Debris thrown off the moon did the rest. This simulation draws both orbits from the published periods, so you can watch the faster orbit pull ahead lap by lap.

YouTube AI disclosure: No.

Instagram caption: On 26 September 2022, NASA's DART spacecraft, weighing about 570 kg, hit the asteroid moon Dimorphos. Its orbit around Didymos shortened from 11 hours 55 minutes to 11 hours 22 minutes, a change of 33 minutes.

Pinned comment: Film 5 of the new week slate. DART hit Dimorphos on 26 September 2022 and shortened its orbit by 33 minutes. Which deflection test should we fly next?
