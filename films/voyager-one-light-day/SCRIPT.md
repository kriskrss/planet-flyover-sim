# Voyager 1 Crosses One Light-Day (voyager-one-light-day)

Silent schematic simulation, 30.0 s, 30 fps, 1080x1920. Hook question: when did a human-made object get a full day away, at light speed? A signal pulse leaves Earth and races a ladder of distances: the Moon, the Sun's distance, Neptune's distance, and Voyager 1 at one light-day. The film clock counts the signal's own travel time.

## Format and parameters

- Template: light_ladder. Mode: silent_sim.
- Signal clock: the bake maps film time to signal elapsed time in staged legs, so each rung gets screen time. The pulse reaches the Moon rung at its true light time of 1.28 seconds, the Sun rung at 499.0 seconds, the Neptune rung at 14,615.6 seconds, and Voyager 1 at 86,400 seconds, one full day.
- Markers: Earth at the centre, the Moon, the Sun's distance, Neptune and Voyager 1 on rung rings, with each rung's true one-way light time printed beside it.
- Score: an original minimalist piano and organ figure in D minor at 72 bpm, generated in code. No recorded music.

## What the simulation holds true

- The speed of light is 299,792.458 km/s, exact by definition. One astronomical unit is 149,597,870.7 km, exact by the IAU 2012 definition. One light-day is therefore 25,902,068,371.2 km, which is 173.1446 AU.
- NASA Science states that on 18 November 2026, at 10:16:07 UTC (05:16 EST), Voyager 1 was 25.9 billion km from Earth, one light-day. The film takes the spacecraft's Earth distance at that moment as one light-day exactly, because that is the milestone NASA published.
- The Moon rung uses the mean Earth to Moon distance, 384,400 km from the NASA Moon fact sheet. Light covers it in 1.2822 seconds.
- The Sun rung is 1 AU. Light covers it in 499.0048 seconds, or 8.3167 minutes.
- The Neptune rung is Neptune's distance from Earth at the crossing moment, read from the DE421 ephemeris inside the bake: 29.2896 AU. Light covers it in 14,615.6 seconds, or 4.0599 hours.
- Voyager 1 still moves away from the Sun at about 16.92 km/s (JPL Horizons odometer values for December 2026). That is 3.5693 AU per year, printed as about 17 km/s and about 3.6 AU a year.

## Results (from truth_summary.json)

| Quantity | Value |
|---|---|
| Crossing moment (UTC) | 2026-11-18 10:16:07 |
| One light-day | 25,902,068,371.2 km |
| One light-day in AU | 173.1446 |
| One light-day in miles | 16,094,799,105 (16.09 billion) |
| Moon rung | 384,400 km, 1.2822 light-seconds |
| Sun rung | 1 AU, 499.0048 s, 8.3167 light-minutes |
| Neptune rung | 29.2896 AU from Earth, 14,615.6 s, 4.0599 light-hours |
| Voyager 1 rung | 24.00 light-hours, one way |
| Round trip to Voyager 1 | 48 hours |
| Voyager 1 speed from the Sun | 16.92 km/s, 3.5693 AU per year |

## Narration-ready facts

- A signal from Voyager 1 now takes 24 hours to reach Earth. A reply takes another 24 hours, so a round trip takes two full days.
- The pulse in this film passes the Moon's distance in about 1.3 seconds and the Sun's distance in about 8.3 minutes, then needs about 4.06 hours to reach Neptune's distance.
- Voyager 1 crossed the one light-day mark on 18 November 2026. It launched in 1977, so the trip to one light-day took 49 years.
- The gap still grows. Voyager 1 adds about 3.6 AU a year, so it gains roughly one more light-hour every ten weeks.

## Scale disclosure

Distances from Earth are compressed with a log scale so the whole ladder fits in one frame, and body sizes are scaled for visibility. The Moon marker rides a short stalk at a fixed display radius, because its true log-scale radius would sit inside the Earth disc. Marker positions around Earth are display choices. Every printed distance and time is the true value from the bake.

## Score

Original code-generated minimalist piano and organ figure, D minor, 72 bpm, with a soft pulse tick. No recorded music, no samples.

## Credits

Voyager 1 crossing epoch and distance: NASA Science, Voyager mission status. Planetary positions: DE421 ephemeris (JPL, via the Skyfield library). Star data: HYG Database (Astronexus), CC BY-SA 4.0.

## Metadata pack

- Title: Voyager 1 Crosses One Light-Day
- Description: On 18 November 2026, Voyager 1 became the first human-made object a full light-day from Earth: 25.9 billion kilometres away, so far that its signal takes 24 hours to reach us one way. This film races a signal up the distance ladder, past the Moon at 1.3 light-seconds, the Sun's distance at 8.3 light-minutes and Neptune at 4.06 light-hours, to Voyager 1 at 24 light-hours. Voyager 1 still recedes at about 17 kilometres per second, adding about 3.6 AU a year.
- YouTube AI disclosure: No
- Instagram caption: On 18 November 2026, Voyager 1 became the first human-made object a full light-day from Earth: 25.9 billion kilometres away, so far that its signal takes 24 hours to reach us one way. This film races a signal up the distance ladder, past the Moon at 1.3 light-seconds, the Sun's distance at 8.3 light-minutes and Neptune at 4.06 light-hours, to Voyager 1 at 24 light-hours.
- Pinned comment: Voyager 1 launched in 1977. Its signal now takes a full day to reach Earth, and the spacecraft still adds about 3.6 AU to that gap every year.

## Posting record

Not posted yet. Silent master delivered for review.
