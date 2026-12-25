# Two Asteroid Swarms Share Jupiter's Orbit

What travels with Jupiter around the Sun?

Not to scale: the asteroids, Jupiter and the Sun are all drawn far too big, scaled for visibility. Time is sped up.

**Question:** What travels with Jupiter around the Sun?
**Answer:** Two giant swarms. One leads, one follows.

## Shots, 32 seconds, one camera move

| Time | Picture | Text |
|---|---|---|
| 0-5 s | Inside a cloud of drifting asteroids, a bright Jupiter far off | What travels with Jupiter around the Sun? |
| 5-9 s | Rise out of the cloud | Each one is a real asteroid, drawn big |
| 9-14 s | High above: the cloud rides on Jupiter's orbit | Nearly 11,000 known in this swarm |
| 14-19 s | The Sun, Jupiter and the cloud make a triangle | Sun and Jupiter hold them in place |
| 19-24 s | Slow tilt to edge on: the flat-looking swarm turns out to be tall | Seen from the side, it is huge |
| 24-32 s | Tilt back up. The second swarm lights up on the other side | Two giant swarms. One leads, one follows. |

Possible last line for the voice: NASA's Lucy spacecraft is due to reach its first one, Eurybates, in August 2027.

## Numbers and sources

| Claim | Source |
|---|---|
| 17,009 listed Jupiter Trojans | NASA/JPL Small-Body Database, asked Dec 24, 2026. Ask again on build day |
| One swarm leads Jupiter and one trails | NASA, Lucy mission |
| Lucy is the first spacecraft to explore them; Eurybates on Aug 11, 2027 | NASA, Lucy mission |
| About 10,950 lead and 6,060 trail | Counted from the same orbits for Dec 24, 2026 |

## The data (downloaded Dec 24, 2026)

- `data/jupiter_trojans.json`, 1.6 MB, 17,009 asteroids, no gaps. Source and checksum are in `data/SOURCES.md`.
- `real-positions-2026-12-24.png` shows where they all are today, from above and from the side. Redraw it with `plot_positions.py`.
- About 10,950 lead Jupiter and about 6,060 trail it. The middle of each swarm is 62 degrees ahead and 61 degrees behind.
- Most of them (90%) lie within 1.8 Earth-Sun distances above or below the flat plane of the planets, so each swarm is taller than 3 Earth-Sun distances.
- A handful sit far from both swarms. Draw them where they are and don't hide them.

## Rig work

- Can reuse: real orbits and dates, Jupiter, the Sun, name tags, trails, the counter.
- New: a scene that draws 17,009 real orbits as glowing points. A few near the camera at the start become rocks.
- Over a few laps the swarms can follow their listed orbits. A longer film would need a real gravity calculation including Jupiter.
- Say on screen: asteroids drawn far too big, and time sped up.
