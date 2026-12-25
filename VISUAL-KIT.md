# Visual kit

Build a film from ready-made parts by writing settings, not code. Every part comes from an approved film. See them all in `references/kit-parts.jpg`.

## Start

1. Copy `films/starter-kit-scene` to `films/<slug>`. Keep only `spec.yaml` and `SCRIPT.md`.
2. Change `slug`, `packaging`, `hook_opening`, the bodies, the camera and the text.
3. `make preflight SLUG=<slug>`, then look at the stills. Repeat until it is as good as the approved films.

## Bodies

| Setting | Meaning |
|---|---|
| `look` | `sun`, `white_dwarf`, `red_giant`, `black_hole`, a planet: `mercury` to `neptune`, or a dot: `point`, or `voyager` (see "Real dates and spacecraft"), or a moon: `moon`, `io`, `europa`, `ganymede`, `callisto`, `enceladus`, `titan` |
| `radius` | Drawn size in scene units. For a black hole, the radius of its edge; the glowing disc reaches about 4.5 times further |
| `at` | Place `[x, y, z]` at the start |
| `drift` | Steady movement per second |
| `orbit` | `around`, `radius`, `period_sec`, `phase_deg`, `tilt_deg`. A body can orbit one that is itself moving. For an oval orbit add `eccentricity` (0 is a circle, 0.9 very stretched) and `near_deg`, the direction of its closest point; `radius` is then half the long axis. `turn_deg` turns the tilted orbit, `backward: true` reverses it |
| `axis_deg` | `[tilt, turn]`: lean of a planet and its rings, in the same angles as an orbit. Give Saturn the tilt of its inner moons so the rings line up |
| `trail_sec` | Length of the glowing trail, in seconds of travel |
| `ahead_sec` | Dashed line along the path still to come, in seconds of travel |
| `tag` | A name that follows the body. See "Name tags" |
| `well_depth` | How deep it sinks into the grid |
| `real_radius_km`, `real_mass_suns`, `source` | Real values. They need a source and feed the claims and the counter |
| `minor: true` | Allowed to stay small on screen |

## Scene

| Setting | Meaning |
|---|---|
| `grid: true` | The curved grid. Bodies rest in their own dents. Orbits must be flat |
| `backdrop: galaxy` | A spiral galaxy behind everything, instead of stars |
| `backdrop: milky_way` | The soft band of the Milky Way. `milky_way_deg: [direction, slant]` places it; `milky_way_level` is its brightness (0.26) |
| `swarms` | Hundreds of small bodies with trails, on made-up orbits. See below |
| `belts` | A sparkling ring of rock: `around`, `radius: [inner, outer]`, `thickness`, `tilt_deg`, `brightness` |
| `points` | Named places the camera can aim at, such as `Middle: [0, 0, 0]` |
| `studio_light: true` | Lights planets evenly from the upper left, not from the nearest star |

A swarm needs `name`, `around`, `count` (up to 600), `radius: [inner, outer]` and `period_sec` (one lap at the inner edge; further out is slower on its own). Optional: `eccentricity` and `tilt_deg` ranges, `backward_share`, `trail_sec`, `colour`, `show_sec` (when it fades in), `seed`. Swarms and belts cannot be used with the grid. Never say that their members are real, known objects.

If every body has `radius` in the same proportion as `real_radius_km`, the film is true to scale and its record says so. Otherwise the text must say "Not to scale".

## Real moons of Saturn

`data/saturn_moons_pinned.json` holds NASA/JPL's orbits for 292 moons. See `films/saturns-backward-moons`.

- Saturn needs `real_radius_km`, and stays still. Give it `axis_deg: [28.081, 169.479]`. All distances are then to scale.
- One moon: `orbit: {around: Saturn, real: Titan}`, with `trail_laps` and `ahead_laps` (shares of one lap) instead of seconds.
- Groups: a swarm with `real: inner`, `forward` or `backward`, plus `trail_laps`, `colour`, `brightness`, `show_sec`.
- `clock: [[film second, days per second], ...]` lets time speed up as you pull back. Moons too quick to follow turn into even rings by themselves.
- `look: point` with `colour` and `min_px` draws a dot that never gets too small. `min_px` also works on planets. `show_sec` fades a point in.
- Counters: `kit_day` (starts at 1), `kit_elapsed_days`, `kit_elapsed_years`. Claims: `kit_moons_confirmed`, `kit_moons_backward`, `kit_moons_forward`, `kit_moons_inner`.
- Say on screen that the dots are enlarged. One moon has no published orbit yet, so say "at least" with counts.

## The Milky Way, bent and rippling

Copy `films/rippling-galaxy`. `galaxy:` makes the whole galaxy an object you can fly around, with its measured bend (warp) and wave. It can't be used with `grid` or `backdrop: galaxy`.

- One unit is 15 parsecs, so the visible disc is about 1,100 units in radius. Aim at a named point such as `Centre: [0, 0, 0]`; good distances are 700 to 2,400.
- `height_gain`: how much taller heights are drawn. Above 1, a caption must say "Height exaggerated"; the check refuses the film without it.
- `stretch_sec: [6, 9.5]`: open at true height, then stretch. The guide lines appear with it.
- `tint_sec: [14.5, 17.5]`: crests turn gold and dips dim here. `tint`: how strongly.
- `myr_per_sec`: million years a second. Counter: `kit_elapsed_myr`.
- `lines`, `brightness`, `star_count`: how the disc looks.
- A body joins in with `rides: [kpc from the centre, degrees ahead of the Sun]`. The Sun is `[8.277, 0]`.
- `hero_object` may be `Milky Way`.

Say it carefully: the wave is measured only on our side of the galaxy, its speed is assumed, and its cause is unknown.

## Split view

`split:` slides a second picture into the frame, with its own camera. The first picture keeps the film's normal camera and moves to the other half. See `references/split-view.jpg`.

```yaml
trails_from: Sun            # first picture: trails as seen riding with the Sun
split:
  start_sec: 8
  end_sec: 20               # leave out to stay split to the end
  then: second              # which picture fills the frame afterwards
  put: bottom               # where the second picture goes
  labels: [Riding with the Sun, Watching from outside]
  keyframes:                # the second camera, for the whole film
  - {t_sec: 0, target: Sun, dist: 46, elev_deg: 22, azim_deg: -60}
  - {t_sec: 30, target: Sun, dist: 46, elev_deg: 22, azim_deg: -85}
  scene: {}                 # settings that differ in the second picture
```

- `scene` can replace any scene setting: `{grid: true}`, or `{bodies: [...], galaxy: {...}}` for another place entirely. `trails_from` is off in the second picture unless `scene` sets it.
- `trails_from: <body>` also works without a split. Not with `grid` or `clock`.
- Each half is as wide as the full frame but half as high, so keep subjects near the middle. The caption sits in the top half: `make preflight` warns when it lands on a body.
- `hero_object` must be in view in whichever picture is showing at the end.

## Real dates and spacecraft

Copy `films/voyagers-escape`. Bodies follow NASA/JPL's real places by date, in one true scale from Earth to the nearest star. `tools/pin_solar_paths.py` made the table (`data/solar_paths_pinned.json`): Voyager 1, Earth, Mars, Jupiter, Saturn, Uranus and Neptune.

- `dates: [[film second, year], ...]` is the clock, with years as decimals (1979.172 is 5 March 1979). It only moves forward. Slow it down around a flyby.
- The Sun is a still body at `[0, 0, 0]`. `units_per_au` is 10, so one AU is 10 units. A light-year is 632,411.
- `path: Voyager 1` puts a body on its real path. `trail_years` is the length of its trail. A planet too quick to follow gets an even ring instead.
- `sky: [light-years, longitude, latitude]` places a real star (ecliptic angles, and a `source`). `link: Sun` draws a dashed line across the gap.
- `look: voyager` is the spacecraft. `show_px: [[second, pixels], ...]` sets the radius of its dish on screen: about 100 for a close look, 25 for a wide view, 0 to turn it into a dot. Its longest boom reaches about 7 times further. Its dish always points at the Sun.
- `shells` are see-through. `look: glow` is a bubble, such as the Sun's; `pierced_by: Voyager 1` lights it up where the path breaks through. Look along the wall at that moment, not through it, or the frame fills with haze. `look: grains` is a cloud of specks, such as the Oort cloud. Both take `radius: [inner, outer]` in AU, `colour`, `brightness`, `show_sec` and `hide_sec`.
- `show_sec` and `hide_sec` fade any body in and out.
- Counter: `kit_year`. Claims: `kit_<name>_sun_au`, `kit_<name>_earth_light_days`, `kit_<name>_kms`, `kit_<star>_light_years`, `kit_<shell>_pierced_year`.
- Not with `grid`, `clock`, `galaxy` or `swarms`. A split's second picture can hold a galaxy: give its `scene` `dates: []` and `shells: []`.

Say on screen that sizes are enlarged and that the bubble's shape is illustrative. Say Voyager left the Sun's bubble, not the solar system.

## Name tags

`tag: {}` shows the body's name. Optional: `text`, `note` (a small second line; a number in it needs the body's `source`), `start_sec`, `end_sec`. Set `hud.max_callouts: 3`.

- At most three show at once. Give a fourth a different `start_sec` and `end_sec`.
- The side is chosen for you, once for the whole film. A tag fades out whenever it would touch text, another body or the edge.
- `hud.tag_ring: true` opens a soft ring round a body as its tag arrives, and its line grows out. Off unless you ask.
- Give tags different `start_sec` values so they arrive one at a time.
- Preflight says so if a tag blinks out and comes back within 3 seconds, or never finds a clear place. Move the camera or change its times.
- Tag only what the story needs. The caption should not repeat the tag.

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

Gas, explosions, collisions, clouds, tearing stars, or thousands of moving stars. Those need new scene code: see `RIG-SCENE-GUIDE.md`.
