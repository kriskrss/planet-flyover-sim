# Visual kit

Build a film from ready-made parts by writing settings, not code. Every part comes from an approved film. See them all in `references/kit-parts.jpg`.

## Start

1. Copy `films/starter-kit-scene` to `films/<slug>`. Keep only `spec.yaml` and `SCRIPT.md`.
2. Change `slug`, `packaging`, `hook_opening`, the bodies, the camera and the text.
3. `make preflight SLUG=<slug>`, then look at the stills. Repeat until it is as good as the approved films.

## Bodies

| Setting | Meaning |
|---|---|
| `look` | `sun`, `white_dwarf`, `red_giant`, `black_hole`, or a planet: `mercury` to `neptune` |
| `radius` | Drawn size in scene units. For a black hole, the radius of its edge; the glowing disc reaches about 4.5 times further |
| `at` | Place `[x, y, z]` at the start |
| `drift` | Steady movement per second |
| `orbit` | `around`, `radius`, `period_sec`, `phase_deg`, `tilt_deg`. A body can orbit one that is itself moving |
| `trail_sec` | Length of the glowing trail, in seconds of travel |
| `well_depth` | How deep it sinks into the grid |
| `real_radius_km`, `real_mass_suns`, `source` | Real values. They need a source and feed the claims and the counter |
| `minor: true` | Allowed to stay small on screen |

## Scene

| Setting | Meaning |
|---|---|
| `grid: true` | The curved grid. Bodies rest in their own dents. Orbits must be flat |
| `backdrop: galaxy` | A spiral galaxy behind everything, instead of stars |
| `points` | Named places the camera can aim at, such as `Middle: [0, 0, 0]` |
| `studio_light: true` | Lights planets evenly from the upper left, not from the nearest star |

If every body has `radius` in the same proportion as `real_radius_km`, the film is true to scale and its record says so. Otherwise the text must say "Not to scale".

## Numbers for claims and the counter

| Key | Value |
|---|---|
| `kit_<name>_width_earths` | Width in Earths |
| `kit_<name>_mass_suns` | Weight in Suns |
| `kit_<a>_per_<b>_width` | How many of b fit across a |
| `kit_width_km` | Counter: width of the body the camera is on. Every body needs `real_radius_km` |

Names are lower case with `_` for spaces.

## Camera

Each keyframe aims at a body or a named point, from `dist` units away. `elev_deg` is height above the flat plane and `azim_deg` is the direction around it.

- **Size on screen:** at `fov_x_deg: 40`, a body fills about `1480 x radius / dist` pixels of radius, out of a frame 1080 wide. Aim for 200 to 280 on a close look.
- **Moving to the next body:** widen on the old one first, then move the aim. Otherwise the screen goes empty on the way.
- **Hiding a big body:** choose `azim_deg` so it is behind the camera until its moment.
- **Keep moving:** swing at least 3 degrees per second, and never more than 12. Going straight in or out looks like a photo being zoomed.
- **Ending:** keep the hero in frame for the last 3 seconds. A big body in the middle hardly moves on screen, so pull back at least 3 times further over the last 8 seconds, or the film fails as frozen.
- On the grid, stay at least 20 degrees up.

## Text areas

Captions sit at the top left (y 204 to about 330) and the counter at the left (y 1380 to 1466, x 68 to about 420). Keep bodies clear of both.

## What the kit cannot do

Gas, explosions, collisions, clouds, tearing stars, thousands of moving stars, or stretched (oval) orbits. Those need new scene code: see `RIG-SCENE-GUIDE.md`.
