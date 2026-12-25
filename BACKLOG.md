# Backlog

All the work we want to do, in one place. Update it in the same commit as the work: move an item when its state changes, and add new wishes as soon as they come up. Film details and history are in `RIG-BUILD-LIST.md`.

Last updated: Dec 25, 2026

## Now

| Work | State | Where |
|---|---|---|
| Beauty pack | The Saturn and Earth at night films are approved. Left: the cropped big planet, and gas clouds if wanted | branch `rig-v13-beauty` |
| "If We're Moving, Why Don't the Stars Shift?" (`stars-ride-with-us`) | Approved Dec 24, 2026. Joined Dec 25 | main |
| What happens to galaxies that reach the Great Attractor (`into-the-great-attractor`) | Approved Dec 24, 2026. Joined Dec 25 | main |
| "Where Will Our Galaxy End Up One Day?" (`will-we-reach-the-great-attractor`) | Approved Dec 24, 2026. Joined Dec 25 | main |
| What happens inside the Great Attractor: a spiral loses its gas in the Norma Cluster | Approved Dec 24, 2026. Joined Dec 25 | main |
| Santa's sled around the snowman galaxy: the Sun's ride, with the Fermi bubbles as a snowman | Approved Dec 24, 2026. Joined Dec 25 | main |

## Next, in order

Goal: our own rig makes the flyovers, so nothing has to be AI-generated.

| Work | State |
|---|---|
| Flights down to real ground: Mars, the Moon, Pluto | Built Dec 25, 2026 (`tools/ground_flight.py`). Waiting for the user to look |
| "How deep is the biggest canyon on Mars?" (`how-deep-is-the-mars-canyon`) | Bright sky rule added Dec 25, 2026. Building, then the user looks |
| Flight through Saturn's rings: "How thick are Saturn's rings?" (`how-thick-are-saturns-rings`) | Approved Dec 25, 2026. Planned for Jan 12 |
| Fall into Jupiter: "What would you hit if you fell into Jupiter?" (`what-is-under-jupiters-clouds`) | Bright sky rule added Dec 25, 2026. Building, then the user looks |
| Lava world: "What if a year lasted only 18 hours?" (`a-year-that-lasts-18-hours`), replaces the stuck 55 Cancri e flyover if approved | Approved Dec 25, 2026. Planned for Jan 31 |
| Glass rain world: "Could you live on this blue planet?" (`could-you-live-on-this-blue-planet`, HD 189733 b), replaces the flyover planned for Jan 24 if approved | Approved Dec 25, 2026. Planned for Jan 24 |
| Two suns: "Why does this planet have two sunsets?" (`why-does-this-planet-have-two-sunsets`, Kepler-16 b), replaces the flyover planned for Jan 17 if approved | Approved Dec 25, 2026. Planned for Jan 17 |
| More worlds: Mercury, Venus, Europa, and planets of other stars with invented ground | Same engine. Invented ground must say so on screen |

## Films we want

| Film | Note |
|---|---|
| The Sun's death (idea F) | Swells, sheds a glowing cloud, leaves a white dwarf. Can reuse the neutron star cloud |
| Everything is moving (idea H) | Each pull back adds a faster speed. Fits the number ladder in reel 25 |
| The cosmic web (idea I) | Out until galaxies become threads, ending on "You are here" |
| Giant impact that made the Moon | Particle collision, try SWIFT first |
| Three stars, one escapes, with a gravity sheet | Split view exists; needs a three-star simulation |

## Fixes and improvements

| Work | Why |
|---|---|
| Quicker first half second for `what-pulls-our-galaxy` and `into-the-great-attractor` | The new check finds they start at about a third of their normal movement. Both are approved, so ask first; trimming the start may be enough |
| Sun film (`sun-around-milky-way`): spiral arms curve the wrong way for the direction of spin | Accuracy. Needs a new render, and the film is already approved, so ask first |
| `zoom-earth-to-ton618`: the "Neptune" label crosses the safe edge | Text could be hidden by app buttons |
| Jupiter flyby re-render: glowing Sun, tapered trails, borderless text | Brings the Blender film up to the shared look |
| A "width of the picture" counter | Reel 17. Make it with the first film that needs it |
| Labels on long leader lines | Reel 28. Tags can already arrive one at a time; only the long line is missing |

## Tools that help the channel grow

In order. Each one is small enough for one work session.

| Work | Why |
|---|---|

New items come from the reference reels, viewers' questions and the weekly numbers.

## Not planned yet

Nothing right now. Reel 24 is used in the beauty pack, and 25 to 28 are planned above.

## Housekeeping

- Bring the rig branches together on the main line. Needs the user's yes.
- Finished videos and Muse notes are only on the user's computer, not on GitHub. Decide on a backup.
- Old reports (`PHASE*`, `RIG-V*`, `HYBRID.md`) could move to a history folder.

## Done

| Work | Date |
|---|---|
| Joined the star, Great Attractor, galaxy's future and Santa films into the shared work | Dec 25, 2026 |
| "Where Will Our Galaxy End Up One Day?" (`will-we-reach-the-great-attractor`), approved. Facts and sources are in its `SCRIPT.md` | Dec 24, 2026 |
| Christmas film, "Reimagining our galactic ride for Christmas" (`santa-sled-milky-way`), approved and posted | Dec 24, 2026 |
| Second opening: draws only a new first few seconds and joins them to the finished film, with the rest copied untouched | Dec 25, 2026 |
| Results report: compares posted reels at the same age and names a winner only when luck is unlikely | Dec 25, 2026 |
| Cover pictures: the post pack redraws the three strongest moments without film text and puts the question where the profile page shows it | Dec 25, 2026 |
| Post pack: `make postpack` finds the credits a film really needs, and gathers music moments, cover pictures and a caption draft | Dec 25, 2026 |
| Reference reel tools: `tools/grab_reel.py` measures cuts, pace and camera while it takes the pictures; `tools/reel_reader.py` turns a reel into a brief with likely rig gaps | Dec 25, 2026 |
| Keep-watching check: `make review` now flags slow starts, still pictures, and plain or black endings | Dec 25, 2026 |
| Rig improvements: name tags no longer blink out mid-shot, and the quick check reports it if one does; a soft ring for arriving tags; full-quality videos for Muse and cleaner review copies; one shared queue for the graphics chip | Dec 24, 2026 |
| Supercluster film, "What Is Our Whole Galaxy Falling Toward?", approved | Dec 24, 2026 |
| Saturn film, "Saturn's Rings Are Raining Onto Saturn", approved | Dec 24, 2026 |
| "If We're Moving, Why Don't the Stars Shift?" (`stars-ride-with-us`), approved. | Dec 24, 2026 |
| Asteroid film, "Two Asteroid Swarms Share Jupiter's Orbit", approved | Dec 24, 2026 |
| Earth at night film, "The Sun Comes Up Every 90 Minutes Up Here", approved | Dec 24, 2026 |
| Neutron star collision film, joined into the shared branch | Dec 24, 2026 |
| Quick check finds half-second freezes; stronger shade behind counters; the test that needed an old video now makes its own | Dec 24, 2026 |
| The Star That Keeps Coming Back; Voyager's escape | Dec 24, 2026 |
| Split view, rippling galaxy, Saturn's backward moons, name tags and trails | Dec 24, 2026 |
| Birth of the solar system; A star torn apart | Dec 24, 2026 |
| Stars around our black hole; Milky Way meets Andromeda; Weight grid ladder; Sun around the Milky Way | Dec 23, 2026 |
| Quality tools: `AGENTS.md`, preflight, visual kit, review sheet | Dec 23, 2026 |
