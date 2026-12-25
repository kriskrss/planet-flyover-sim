# Rig build list

New here? Read `AGENTS.md` first. All open work, films or not, is in `BACKLOG.md`.

Each quality-bar film is judged against the reference frames in `camera-reference-frames-dec23/`.

| # | Film or feature | Purpose | State |
|---|---|---|---|
| 1 | Zoom from Earth to TON 618 (`zoom-earth-to-ton618`) | One true-scale zoom across eight powers of ten | Built |
| 2 | The Sun and planets around the Milky Way (`sun-around-milky-way`) | **Quality bar 1** | Built, approved Dec 23, 2026 |
| 3 | Weight grid scale ladder: planets, stars, white dwarfs, red giants, black holes | **Quality bar 2** (`weight-grid-ladder`) | Built, approved Dec 23, 2026 |
| 4 | Jupiter flyby re-render: glowing Sun, tapered trails, borderless text | Shared look for the Blender films | To build |
| 5 | Split view: three stars, one escapes, with a gravity sheet | Two linked views | To build |
| 6 | Giant impact that made the Moon | Particle collision, try SWIFT first | To build |

## Quality tools (added Dec 23, 2026)

So that any model can reach the same standard: `AGENTS.md` (start here), `make preflight`, `VISUAL-KIT.md` with `films/starter-kit-scene`, and `make review`. The starter is a template, not a film to publish.

Added Dec 24, 2026: name tags, oval orbits, dashed paths ahead, swarms of small moons, belts, a Milky Way backdrop, moon looks and a planet's lean. All are settings in `VISUAL-KIT.md`.

## 3. Weight grid scale ladder

One gravity sheet with every body resting in its own well, in this order:

1. Planets
2. Stars like the Sun
3. White dwarfs
4. Red giants
5. Black holes

- **Camera:** zoom in close on each body, pull out until the next one dwarfs it, then dive in again.
- **Ending:** one final wide shot with every body on the same grid.
- **Start from:** `the-well-ladder`, which already has 13 wells and a final wide shot. It has no white dwarf or ordinary red giant, and its look predates this rig.
- **New work:** white dwarf and red giant rungs, the zoom-in and zoom-out moves, real star surfaces, the ray-traced black hole, and a glowing particle grid.
- **To settle in the design:** size and weight do not rise together. A white dwarf weighs about as much as the Sun but is about as wide as Earth, and a red giant can weigh the same as the Sun but be over 100 times wider. The film should show both on purpose: body size for width, well depth for gravity.

## Films from the reference reels (added Dec 24, 2026)

| Order | Film or feature | State |
|---|---|---|
| 1 | Name tags and better trails | Built, approved Dec 24, 2026 |
| 2 | Saturn's backward moons (`saturns-backward-moons`): 292 real orbits, at least 210 of 293 go backward | Built, approved Dec 24, 2026 |
| 3 | Rippling galaxy (`rippling-galaxy`): the measured bend and wave of the Milky Way | Built, approved Dec 24, 2026 |
| 3b | Split view (`split:` and `trails_from:` in `VISUAL-KIT.md`) | Built, approved Dec 24, 2026 |
| 4 | Voyager's escape (film G, `voyagers-escape`) from two viewpoints | Built, approved Dec 24, 2026 |

## Plan from reels 14 to 23 (approved Dec 24, 2026)

Rig work first, each piece proved by one film. One film at a time, after Voyager.

| Order | Rig work | Proved by | Learned from |
|---|---|---|---|
| 5 | **Beauty pack.** Saturn close up: fine glowing ring lines, sparkle, the planet's shadow on the rings. Earth at night: city lights, thin blue edge, sunrise flare. A big body cropped by the edge of the frame. Coloured gas clouds behind, off unless asked for | "Saturn's rings are falling" (ring rain): close on the rings, then the rain. Earth at night film `sixteen-sunrises`: approved Dec 24, 2026. Film `saturns-rings-are-falling`: approved Dec 24, 2026 | 14, 20, 21, 22 |
| 6 | **Energy pack.** A repeating cycle (approach, tear, wrap, pull back), a countdown that can jump, a star that survives, and gas that sweeps right past the camera | The black hole that bites the same star about every 114 days (ASASSN-14ko). **Built: `films/the-star-that-keeps-coming-back`, approved** | 23 |
| 7 | **Collision pack.** Ripples on the grid, a flash, a two-colour cloud of debris | Film E, two neutron stars collide. **Built: `films/neutron-stars-collide`, approved Dec 24, 2026** | 18 |
| 8 | **Asteroid clouds.** Thousands of real orbits, and a slow tilt from above to edge on | Jupiter's Trojans: start inside one cloud, end on both. Film `jupiters-two-swarms`: approved Dec 24, 2026 | 19 |

Smaller additions, made with whichever film needs them first: a "width of the picture" counter (17), and tags that appear with a soft ring (17). Reels 15 and 16 add nothing new: `stars-around-our-black-hole` already covers 15, and 16 is a planet pass the kit can do.

**Rules for this set**
- Fast, but readable. Reel 23 changes almost the whole picture every half second. Get energy from the star, the gas and the pull backs, and keep the camera limits as they are (12 degrees a second).
- Beauty may be enhanced, facts may not. No lightning striking the Sun and no crowded wrong-size planets. Say on screen when colours or brightness are enhanced.
- ASASSN-14ko: the first study found 114.2 days and a shrinking gap; a later one averages 115.6 days. A star losing gas on each pass is the favoured explanation, not a certainty: say "about" and "may". Sources: arXiv 2009.03321 and 2309.15849. Its distance still needs a source.
- Every other fact here still needs its source before a film is built.

## Film ideas (added Dec 23, 2026)

**Chosen to build, in this order: A, B, C, D, E.** Read `RIG-SCENE-GUIDE.md` first.

In the spirit of `sun-around-milky-way`: real motion, glowing trails, and an ending that changes how you see the start.

| # | Film | What you see |
|---|---|---|
| A | Milky Way meets Andromeda | Two particle galaxies swing past each other, throw out long tails and merge. Say "may": studies put a merger within 10 billion years anywhere from about 50% (2025) to about 90% (2026). **Built, approved Dec 23, 2026** (`milky-way-meets-andromeda`) |
| B | Stars racing around our galaxy's black hole | Real orbits as glowing loops, then a ride on the star S2 past Sagittarius A* at 2.6% of light speed. **Built, approved Dec 23, 2026** (`stars-around-our-black-hole`) |
| C | A star torn apart by a black hole | It stretches into a glowing stream; half escapes, half forms a bright disc. **Built, approved Dec 24, 2026** (`star-torn-apart`) |
| D | Birth of the solar system | A cloud collapses and spins flat, then planets carve dark rings in the dust. **Built, approved Dec 24, 2026** (`birth-of-the-solar-system`) |
| E | Two neutron stars collide | They spiral in, ripple the grid, then flash and scatter new gold. **Built, approved Dec 24, 2026** (`neutron-stars-collide`) |
| F | The Sun's death | It swells past Mercury and Venus, sheds a glowing nebula and leaves a white dwarf |
| G | Voyager's escape | One thin trail past Jupiter and Saturn and out of the Sun's bubble, then a pull back to show how close to home it still is |
| H | Everything is moving | Earth spins, circles the Sun, the Sun circles the galaxy, the galaxy falls toward others; each pull back adds a faster speed |
| I | The cosmic web | Fly out from the Milky Way until galaxies become glowing threads, ending on "You are here" |

Check the facts and sources for each film before building it.
