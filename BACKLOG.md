# Backlog

All the work we want to do, in one place. Update it in the same commit as the work: move an item when its state changes, and add new wishes as soon as they come up. Film details and history are in `RIG-BUILD-LIST.md`.

Last updated: Dec 24, 2026

## Now

| Work | State | Where |
|---|---|---|
| Neutron star collision film (`neutron-stars-collide`) | Finished and approved Dec 24, 2026. Waiting for the user's yes to commit, push and join | branch `rig-v12-collision` |
| Beauty pack and its film, "Saturn's rings are falling" | Film built Dec 24, 2026, waiting for the user's approval. Then Earth at night and the cropped big planet | branch `rig-v13-beauty` |
| Santa's sled around the snowman galaxy: the Sun's ride, with the Fermi bubbles as a snowman | Built Dec 24, 2026 in its own session, waiting for the user's approval | branch `rig-v14-santa` |

## Next, in order

1. Join the neutron star branch into this one, once its film is approved.
2. **Asteroid clouds**, with the film about Jupiter's Trojans. Needs the user's OK to download the real orbits.
3. **Plan from reels 24 to 28** (see "Not planned yet").

## Films we want

| Film | Note |
|---|---|
| The Sun's death (idea F) | Swells, sheds a glowing cloud, leaves a white dwarf. Can reuse the neutron star cloud |
| Everything is moving (idea H) | Each pull back adds a faster speed. Fits the number ladder in reel 25 |
| The cosmic web (idea I) | Out until galaxies become threads, ending on "You are here" |
| Giant impact that made the Moon | Particle collision, try SWIFT first |
| Three stars, one escapes, with a gravity sheet | Split view exists; needs a three-star simulation |
| Earth at night | City lights and sunrise. Part of the beauty pack; needs its own question and fact |

## Fixes and improvements

| Work | Why |
|---|---|
| Sun film (`sun-around-milky-way`): spiral arms curve the wrong way for the direction of spin | Accuracy. Needs a new render, and the film is already approved, so ask first |
| `zoom-earth-to-ton618`: the "Neptune" label crosses the safe edge | Text could be hidden by app buttons |
| Jupiter flyby re-render: glowing Sun, tapered trails, borderless text | Brings the Blender film up to the shared look |
| Counters: keep bright things from passing behind them | Seen in the black hole, Voyager and neutron star films |
| A "width of the picture" counter, and tags that appear with a soft ring | Reel 17. Make them with the first film that needs them |
| Labels with leader lines that arrive one at a time | Reel 28 |
| Test `test_sharded_render_jobs2_and_sync_dry_run` fails when an old film's video is missing | A test should not need a video that is not in the repo |
| Quick check samples too rarely, so a half-second freeze got through to a full build | Seen in the neutron star film: camera pull back and cloud growth cancelled out |
| Smaller Instagram copies | Detailed films need heavy squeezing, which softens fine detail |

## Not planned yet

- **Reels 24 to 28** are filed in `camera-reference-frames-dec24/` but have no plan. 24 is a Saturn close up, used in the beauty pack. 25 to 28 are all about the Great Attractor, the pull our galaxy is falling towards. 28 is the best guide: one camera move, "you are here", labels, a live counter.

## Housekeeping

- Bring the rig branches together on the main line. Needs the user's yes.
- Finished videos and Muse notes are only on the user's computer, not on GitHub. Decide on a backup.
- Old reports (`PHASE*`, `RIG-V*`, `HYBRID.md`) could move to a history folder.

## Done

| Work | Date |
|---|---|
| The Star That Keeps Coming Back; Voyager's escape | Dec 24, 2026 |
| Split view, rippling galaxy, Saturn's backward moons, name tags and trails | Dec 24, 2026 |
| Birth of the solar system; A star torn apart | Dec 24, 2026 |
| Stars around our black hole; Milky Way meets Andromeda; Weight grid ladder; Sun around the Milky Way | Dec 23, 2026 |
| Quality tools: `AGENTS.md`, preflight, visual kit, review sheet | Dec 23, 2026 |
