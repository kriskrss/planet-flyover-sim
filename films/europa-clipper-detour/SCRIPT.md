# Europa Clipper's 2.9-Billion-km Detour

Hook: Why fly 2.9 billion km to reach Jupiter, 670 million km away?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. Three heliocentric legs of the Mars-Earth gravity assist route, drawn as Lambert transfer ellipses through the published waypoints: launch 14 October 2024, Mars assist 1 March 2025, Earth assist 3 December 2026, Jupiter arrival April 2030. The film clock runs at 66.5 days per second, so the Mars assist lands at 2.1 seconds, the Earth assist at 11.7 seconds, and Jupiter arrival at 30 seconds. The planets run their true DE421 positions. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- Europa Clipper launched 14 October 2024 on a Falcon Heavy from Kennedy Space Center, bound for Jupiter's moon Europa.
- The direct line from Earth to Jupiter at launch was 670 million km (4.48 AU, from the bake). The straight-line distance between the two planets ranges from about 590 million km at closest to about 970 million km at farthest. The flown route is 2.9 billion km, about 4.3 times the launch distance.
- A direct flight would have needed far more fuel than the spacecraft carries. Instead the route borrows speed from two planets. Mars assist: 1 March 2025, 884 km above Mars. Earth assist: 3 December 2026, 3,228 km above Earth, closest approach 3:14 p.m. EST west of Africa. Both assists are done. NASA reported the spacecraft healthy and operating normally after the Earth flyby, with all nine science instruments switched on to calibrate during the pass.
- Jupiter arrival is set for April 2030. The spacecraft then enters orbit around Jupiter and makes 49 flybys of Europa, the closest 25 km above its ice.
- The solar arrays span 30.5 metres, the largest ever flown on a NASA planetary spacecraft. The spacecraft weighs about 5,800 kg.
- The drawn path is a patched-conic reconstruction: three Lambert ellipses through the published waypoints, solved from the DE421 planet positions at the waypoint dates. It is not the flown ephemeris. The real trajectory carries a deep-space maneuver between the assists, and the assist altitudes (884 km and 3,228 km) are planet-frame close approaches that a heliocentric patched conic cannot reproduce. Those altitudes are the published values, carried in the cards. The reconstruction totals 2.883 billion km against the published 2.9 billion km, a difference of 0.6 percent, which is the maneuver and flyby bending the flown path adds.
- The Mars assist time of day is not published to the hour, so the bake uses noon UTC on 1 March 2025 as the nominal waypoint time. The date is the published fact. The Jupiter arrival endpoint is 1 April 2030, standing in for the published "April 2030": the exact insertion date is set by mission navigation.

## Results of the bake

| Quantity | Value |
|---|---|
| Launch | 14 Oct 2024 16:06 UTC |
| Mars assist | 1 Mar 2025, 884 km above Mars (published) |
| Earth assist | 3 Dec 2026 20:14 UTC, 3,228 km above Earth (published, re-checked live 10 Dec 2026) |
| Jupiter arrival | 1 Apr 2030 (stands in for published April 2030) |
| Leg 1 Earth to Mars | 137.8 days, a 1.850 AU, e 0.463, arc 0.371 billion km |
| Leg 2 Mars to Earth | 642.3 days, a 1.599 AU, e 0.476, arc 1.178 billion km |
| Leg 3 Earth to Jupiter | 1,214.2 days, a 3.224 AU, e 0.711, arc 1.334 billion km |
| Reconstructed route total | 2.883 billion km (published 2.9 billion km, 0.6 percent under) |
| Earth to Jupiter distance at launch | 4.48 AU, 669.9 million km |
| Leg endpoint errors | 0.0 km at every waypoint (propagator self-check) |
| Mars assist at film time | 2.07 s |
| Earth assist at film time | 11.74 s |

Each leg is the prograde, zero-revolution Lambert root: the single-sweep ellipse through both waypoints in the published flight time. The Mars to Earth leg has three roots in the time equation; the bake picks the one whose period exceeds the flight time and whose eccentricity is lowest. The other roots dive inside Mercury's orbit or loop more than once.

## Narration-ready facts

- Europa Clipper launched on 14 October 2024, bound for Jupiter's moon Europa.
- At launch, Jupiter was 670 million km away. The spacecraft will fly 2.9 billion km to get there.
- The long way is the cheap way. Mars lent a push on 1 March 2025, passing 884 km above the planet. Earth lent the second push on 3 December 2026, passing 3,228 km above home.
- Both pushes are done. The spacecraft is healthy and on its way to Jupiter.
- It arrives in April 2030, then flies past Europa 49 times, the closest 25 km above the ice.

## Scale disclosure

Positions are drawn true: the Sun at the centre, Earth, Mars and Jupiter on their true DE421 paths at one linear factor (4.0 scene units per AU), so Jupiter at 5.4 AU draws at 21.6 units. The Clipper path is three Lambert ellipses through the published waypoints at the same factor. Body discs are scaled up for visibility: the Sun is drawn at 1.5 units, Jupiter at 1.0, Earth at 0.55, Mars at 0.5, and Clipper at 0.35 units, since the true discs would not cover one pixel. The planet orbit rings are the planets' true DE421 paths over one orbital period from the launch date. Every printed number is the true value from the bake or the cited published source.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Launch, route, flybys: NASA Europa Clipper fact sheet and mission pages. Launched 14 Oct 2024; Mars gravity assist 1 Mar 2025 at 884 km; 49 Europa flybys planned from 2031, closest 25 km; Jupiter arrival April 2030; route 2.9 billion km (1.8 billion miles); solar arrays 30.5 m.
- Earth gravity assist, re-checked live at build time, 10 Dec 2026: NASA, "NASA's Europa Clipper Successfully Completes Earth Gravity Assist", 3 Dec 2026 (https://science.nasa.gov/blogs/europa-clipper/2026/12/03/nasas-europa-clipper-successfully-completes-earth-gravity-assist/). Closest approach 3:14 p.m. EST, 2,006 miles (3,228 km) above Earth, west of Africa; spacecraft healthy and operating normally; all nine science instruments calibrated during the flyby. JPL: "NASA's Europa Clipper Zooming by Earth on Way to Jupiter's Icy Moon" (https://jpl.nasa.gov/news/nasas-europa-clipper-zooming-by-earth-on-way-to-jupiters-icy-moon).
- Ephemerides: NASA JPL DE421.
- Waypoint times: launch 16:06 UTC from the launch report; Earth assist 20:14 UTC from the NASA report; Mars assist noon UTC is nominal, the date is the published fact; arrival 1 April 2030 stands in for the published April 2030.

## Metadata pack

Title: Europa Clipper's 2.9-Billion-km Detour

Description: Europa Clipper launched on 14 October 2024, bound for Jupiter's moon Europa. At launch, Jupiter was 670 million km away. The spacecraft will fly 2.9 billion km to get there. The long way is the cheap way: Mars lent a push on 1 March 2025, passing 884 km above the planet, and Earth lent the second push on 3 December 2026, passing 3,228 km above home. Both pushes are done. It arrives at Jupiter in April 2030, then flies past Europa 49 times, the closest 25 km above the ice. This simulation draws the three legs of the route through the published waypoints.

YouTube AI disclosure: No.

Instagram caption: Europa Clipper launched on 14 October 2024, bound for Jupiter's moon Europa. At launch, Jupiter was 670 million km away. The spacecraft will fly 2.9 billion km to get there.

Pinned comment: Film 8 of the new week slate. Clipper borrowed a push from Mars in March 2025 and from Earth on 3 December 2026. Which gravity assist should we fly next?
