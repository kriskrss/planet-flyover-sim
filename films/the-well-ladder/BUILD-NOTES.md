# The Well Ladder: build notes

Stage 1 (Dec 2, 2026): spec, static ladder bake, Gate A and Gate B1,
preview stills. No full build yet; the render waits for review.

## How it rides the gravity_grid archetype

- `subjects.ladder` in the spec declares the eleven rungs. A spec with
  a ladder takes the ladder branch in `bake_gravity_sheet`
  (`bake_gravity_sheet_ladder` in sim_core/gravity_sheet.py): fixed
  wells, each body seated once with the sheet film's own
  `seat_spheres_on_sheet` (z-only lift, true xy kept), the seated row
  tiled across all frames. The npz carries the sheet film's keys
  (planet_names and planet_scene_xyz hold the rung names and fixed
  positions), so the template and HUD steps run as they are.
- The template's `frame_wells` uses the declared wells from the bake's
  `sheet_layout.ladder_wells` when present, instead of recomputing
  weight from mass. Rungs with no texture in the kit take a matte
  sphere in the declared `body_hex` colour; Earth, Jupiter and the Sun
  keep their textured hero spheres.
- Gate B1 gains a ladder branch: rung depths must rise in order, and
  every rung's seating is re-derived from the declared wells and
  compared at three frames with the same 0.02 tolerance the sheet
  film's Sun and Jupiter spot check uses. The formula depth-order
  check (Moon, Earth, Jupiter, Sun) still runs first, unchanged.

## The display ladder

Depth is weight / eps at the funnel centre, in scene units. The sheet
caps depth at -17 (z_cap in evaluate_sheet_height_and_normals).

| Rung | Mass (Msun) | x | Weight | eps | Depth | r_cut | Radius | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Moon | 3.694e-8 | 0 | 0.2296 | 0.90 | 0.255 | 3.0 | 0.06 | Gravity Sheet values, unchanged |
| Earth | 3.0035e-6 | 6.5 | 0.5069 | 1.15 | 0.441 | 3.5 | 0.21 | Gravity Sheet values, unchanged |
| Jupiter | 9.5479e-4 | 14 | 1.4300 | 0.80 | 1.788 | 4.5 | 0.50 | Gravity Sheet values, unchanged |
| Sun | 1 | 24 | 5.0 | 1.25 | 4.0 | 7.0 | 1.05 | Gravity Sheet weight and eps; r_cut cut from 30 to 7 so the funnel stays its own in a row |
| Neutron star | 1.4 | 33 | 5.3121 | 0.62 | 8.57 | 3.0 | 0.11 | Formula weight; eps narrowed by hand so the well is steep and narrow, density rather than size |
| Stellar black hole | 33 | 41 | 9.3816 | 0.85 | 11.04 | 4.5 | 0.17 | Formula weight; eps narrowed so the funnel reads as a throat without the sheet film's single-throat machinery |
| TON 618 | 6.6e10 | 56 | 67.5 | 5.0 | 13.5 | 13 | 0.90 | Display weight: the formula gives about 442, a crater the row cannot carry. Depth set just past the stellar black hole, width wide |
| Milky Way | 1.5e12 | 78 | 130.5 | 9.0 | 14.5 | 18 | 1.50 | Display weight; a wider, heavier hollow, depth still rising slowly |
| Galaxy cluster | 1.0e15 | 103 | 201.5 | 13.0 | 15.5 | 24 | 1.90 | Display weight; wider again |
| Laniakea | 1.0e17 | 132 | 291.6 | 18.0 | 16.2 | 30 | 2.40 | Display weight; wider again |
| Great Wall | not a bound object | 166 | 436.8 | 26.0 | 16.8 | 36 | 3.00 | No mass: the rung is a broad sag, the widest and shallowest slope on the row, because the sheet has stopped being literal |

Depths rise all the way along the row but flatten out at the big end:
past TON 618 each rung gains about a unit of depth while its width
roughly doubles. That keeps all eleven funnels on one sheet under the
-17 cap and lets the camera read each rung as its own funnel. Spacing
grows with the wells (gaps of 6.5 up to 34 units) for the same reason.
Body radii are display markers, not to scale; the structure rungs are
plain matte spheres that stand in for a galaxy, a cluster, a
supercluster and a wall of galaxies.

## Camera

One stop per rung, about 5 to 10 seconds each, arriving wide and
settling closer, azimuth drifting from -108 to -70 degrees across the
film. The last three keyframes pull back to the row centre (x = 83)
and out to 210 units for the whole-row shot. Camera anchors sit on
the seated bodies, not the sheet plane, so a deep rung's body stays
in its stop's framing. The price, learned across the second and
third preview passes: a deep funnel hides its own bottom. The line
from the camera to the body must clear the funnel rim, which sits
one r_cut from the centre at sheet height, so the camera height
must beat depth times (horizontal distance minus r_cut) over
r_cut. A narrow deep well (the neutron star, the stellar black
hole) fails that test at any ordinary tour angle and is shot from
high above instead, elevation 68 to 76 degrees, looking down the
throat. TON 618 is wider, so it clears the rim at 50 to 55 degrees
with distances of 44 to 52. The wide structure rungs clear the rim
at the standard 38 to 43 degrees because their r_cut is large
compared with their depth. The camera rig blends its target between
stops, so the template's fixed preview fractions land mid-travel for
two stops: the stills for TON 618 (34.0 s, fraction 0.4535), the
neutron star (23.8 s, fraction 0.317) and the Great Wall (63.0 s,
fraction 0.8403) come from extra preview passes at those fractions,
while the fixed fractions cover the Moon (1.5 s), the Sun (18.7 s),
the galaxy cluster (52.5 s) and the pull-back (72 s). Final
pull-back framing gets its last check at build stage.

Known look issue from the first preview pass: on the steep wells
(the neutron star, the black holes, the structure rungs) the coarse
wireframe sheet and the fine matte sheet under it separate in
patches, showing as grey mesas at funnel rims and black tears on
the walls. The Gravity Sheet's wells are shallower and show it far
less. It is a template-level trait of the two-sheet setup, left for
the review verdict rather than worked around here.

## Look

Matte sheet with the wireframe grid overlay, the same sheet the
Gravity Sheet v6 onward uses (Sai's reference images): grid_lines
stays false in the sheet block because the overlay object carries the
wireframe lines, over the shadowed matte surface beneath.


## Stage 2 (Dec 3, 2026): neon palette, neutron star body, pull-back

Sai's verdict on the stage-1 stills: build the video, and "use neon
style color for ours too". The film's palette is now `neon`
(`sheet.palette: neon` in the spec; "neon" added to the schema's
palette Literal). Every neon branch in the gravity_grid template is
gated on that spec value plus, for body grading, the presence of
`sheet_layout.ladder_wells`, so the Gravity Sheet film renders
exactly as before.

Neon values, all in blender_kit/templates/gravity_grid.py:

- World background #010103 (was #080A0E): near-black.
- Fine sheet base #060714 (was #33373E): near-black indigo; the
  silicone material still darkens it toward black with depth.
- Grid overlay base (0.003, 0.004, 0.010) linear (was 0.012/0.014/
  0.018): near-black under the lines.
- Grid lines: emissive #00E5FF electric cyan at strength 3.4 (was
  #A9CFE8 at 0.9), wireframe thickness 0.022 (was 0.014). Strength
  above the fog-glow threshold (1.1) is what gives the lines their
  halo; the wells now read by glowing line convergence.
- Ladder matte bodies carry their body_hex as Principled emission at
  strength 1.8 when the colour's linear luminance beats 0.02. The
  two black holes (#02020A) fall under that floor on purpose: no
  emission, dark silhouettes against the glowing funnel.
- Textured rungs in a ladder film (Earth, Jupiter) get their planet
  material's own texture fill emission raised from 0.05 to 0.55, so
  they sit in the neon grade and keep their identity. The Sun's
  material is a pure emission node (strength 6.5) and is untouched.

Body colours (spec body_hex): Moon #D9F7FF ice white-cyan, neutron
star #7DF9FF electric cyan, stellar black hole and TON 618 #02020A
near-black, Milky Way #FFC24D neon amber, galaxy cluster #FF4DD8
neon magenta, Laniakea #9D6BFF neon violet, Great Wall #FF4D6D neon
coral. Earth, Jupiter and the Sun keep their NASA textures.

Neutron star radius 0.11 -> 0.45 (display choice): at 0.11 the body
was sub-visible at the bottom of its throat from its camera stop
(12.5 units, elevation 76 deg). 0.45 is Jupiter-class screen
presence (Jupiter's marker is 0.50) and still fits the throat
(r_cut 3.0, eps 0.62); the seating re-derives from the declared
radius in the bake and in Gate B1, so the checks stay exact. The
script already discloses that body sizes are scaled for visibility.

Final pull-back tightened: the last three keyframes now run azimuth
-84 -> -82 -> -80 deg (was -76 -> -73 -> -70), elevation 48 -> 52 ->
54, distance 130 -> 195 -> 240, still on the row centre (x = 83).
The row crosses the frame on a gentler diagonal, centred, instead of
the loose steep diagonal of the stage-1 still.


## Stage 3 (Dec 3, 2026): pull-back from the gravity plane

Sai's verdict on the stage-2 master: "The pull back should show the
perspective from the gravity plane not from top. Basically should
show how much each object pulls down the plane at its max." The
stage-2 pull-back was a high view (elevation 48 -> 52 -> 54 deg,
distance out to 240): from up there the row reads as a trench across
a flat sheet and the depth comparison, the whole point of the
ladder, is lost.

Only the last three keyframes changed; every tour stop is untouched.
The pull-back now stays near the sheet's own level and side-on to
the row (azimuth -90 deg is square side-on from -Y):

- t = 67.0 s: distance 150, elevation 16 deg, azimuth -86 deg
- t = 71.0 s: distance 250, elevation 11 deg, azimuth -89 deg
- t = 75.0 s: distance 320, elevation 9 deg, azimuth -90 deg

Target stays the row centre (x = 83, z = 0, the plane level).
Distance 320 is set by the row's width: the sheet spans +/-95 units
around the row centre, and at the 30 mm lens's 37.3 deg horizontal
field of view the row ends reach the frame edges at about 280 units,
so 320 keeps the whole row in frame with a small margin. From 9 deg
the plane reads as a near-horizontal line and the funnels hang below
it as a row of dips, shallow at the Moon end and deepening rung by
rung, the structure wells pulling the sheet down furthest. The
small rungs' dips stay slight (the Moon's 0.255 is nearly flat),
which is the ladder's story told in profile.

First preview attempt landed: the fraction-0.96 still (t = 72 s)
shows the plane level band across the frame with the eleven funnels
below it in size order, depths rising left to right. No second
attempt needed.

## Stage 4 (Dec 3, 2026): the 13-rung true-scale rebuild

Sai reshaped the film four times in one morning, then sent the
reference itself: "The Weight of the Universe" by The Space Maze,
"This is exactly what I'm looking for." This stage supersedes the
rung list, depths, sizes, camera and script of Stages 1 to 3.

### The rungs

Thirteen single bodies in category order: Moon, Earth, Jupiter, Sun,
then the stars Sirius, Betelgeuse, R136a1, then the neutron stars
Crab Pulsar and PSR J0740+6620, then the black holes Cygnus X-1,
Sagittarius A*, M87*, TON 618. The galaxy and structure rungs are cut
on Sai's word: galaxies and clusters are not single entities. The
reference film ends one rung past TON 618 with Phoenix A; it is not
added, since Sai's rung list stands. Category order is the film's
order even where true masses overlap between categories.

### True scale (Sai: "capture the true scale both in size and depth")

One global scale for the whole film, set in the spec and derived in
the bake (bake_gravity_sheet_ladder), checked by Gate B1:

- Sizes: body radius = true radius / km_per_unit, with
  km_per_unit = 1.0e10 (scale_map.km_per_unit). For a black hole the
  body is its event horizon (Schwarzschild radius).
- Depths: depth = k x (escape velocity)^2, k = 17 / c^2 =
  1.8915e-10 per (km/s)^2, so a black hole (v_esc = c at the horizon)
  lands exactly on the sheet's depth cap of 17 units. All four black
  holes share that depth and differ only by throat width: the bake
  sets a black hole's eps to its horizon radius in units, so its
  funnel mouth is its horizon size.
- Escape velocities are computed in the bake from each rung's
  declared mass and radius (v = sqrt(2GM/R)); Sai's reference values
  were rounded, so the computed values govern and differ slightly:
  Jupiter 60.2 (ref 59.5), Sirius A 677.8 (ref about 678), Betelgeuse
  82.2 (ref about 85), R136a1 1595 (ref about 1,580), Crab Pulsar
  192,762 = 0.643c (ref about 160,000), PSR J0740+6620 211,007 =
  0.704c (ref about 175,000).
- Resulting depths: Moon 1.07e-9, Earth 2.37e-8, Jupiter 6.85e-7,
  Sun 7.21e-5, Sirius 8.69e-5, Betelgeuse 1.28e-6, R136a1 4.81e-4,
  Crab Pulsar 7.03, PSR J0740+6620 8.42, all four black holes 17.0.
  Depths do not rise in rung order under true scale: Betelgeuse's
  well is shallower than the Sun's because the supergiant spreads
  its mass thin. That is the true-scale story and the narration
  says it. Gate B1's ladder branch now verifies the new truth
  (depth = k x v_esc^2 per rung, black hole depths equal, radii =
  radius_km / km_per_unit, black hole radii within 2 percent of
  the Schwarzschild value for their mass), replacing the old
  rising-order check for true-scale ladders.
- Inputs (mass in solar masses, radius in km, source class):
  Moon 3.694e-8 / 1,737 (NASA Planetary Fact Sheet); Earth
  3.0035e-6 / 6,371 (same); Jupiter 9.5479e-4 / 69,911 (same); Sun
  1 / 696,000 (same); Sirius A 2.06 / 1.19e6 (Bond et al., 2017);
  Betelgeuse about 15 / about 5.9e8 (published estimates, both
  uncertain); R136a1 about 230 / about 2.4e7 (Crowther et al.,
  2010); Crab Pulsar 1.4 / 10 (standard neutron star values);
  PSR J0740+6620 2.08 / 12.4 (Fonseca et al., 2021; NICER);
  Cygnus X-1 21 / 62 horizon (Miller-Jones et al., 2021);
  Sagittarius A* 4.3e6 / 1.27e7 horizon (EHT, 2022); M87* 6.5e9 /
  1.9e10 horizon (EHT, 2019); TON 618 6.6e10 / 1.95e11 horizon
  (SDSS). The black hole horizon inputs are the published rounded
  values; each sits within 1 percent of the Schwarzschild radius
  for its mass.
- eps for the non-black-hole rungs is the one remaining display
  choice: it sets funnel width only, never depth (Moon 0.90, Earth
  1.15, Jupiter 0.80, Sun 1.25, Sirius 1.15, Betelgeuse 3.0,
  R136a1 1.15, Crab Pulsar 0.62, PSR J0740+6620 0.80).
- Row positions (x units): 0, 6.5, 14, 24, 33, 42, 51, 60, 69, 78,
  88, 102, 132. TON 618's horizon (19.5 units) sets the wide end;
  the pull back at distance 300, elevation 9 degrees, azimuth -90
  frames the whole span.

### Reference grammar (The Space Maze frames, ref-sirius.jpg and ref-final-row.jpg in this folder)

- Bodies rest at the BOTTOM of their funnels, glowing. The kit's
  z-only seat lift already seats each body at its funnel bottom
  (centre = sheet height at centre + 0.92 x radius), so no seating
  change was needed; the preview stills confirm the read.
- The sheet renders as lines only in the neon grade: the wireframe
  overlay drops its solid base (use_replace) and the fine matte
  sheet is hidden, so a funnel reads as an open wireframe cone and
  the body at its bottom stays visible through the lines. The grid
  line material now colours by world height: blue (#2563EB) on the
  flat plane, white inside the funnels, easing between -0.15 and
  -1.4 units. Non-neon films are untouched.
- Black holes carry a glowing accretion ring in the sheet plane at
  1.7x the horizon radius, emissive #FF9A3C. The ring is a display
  element, not a to-scale structure.
- One shape difference stands: our funnels are Plummer bowls, the
  reference's are straight cones. The colour, seating and card
  grammar match; the profile follows our sheet physics.

### Name cards

Sai: each entity gets a name card at its stop. This supersedes the
script's earlier no-text-on-screen line. Cards render in comp
(hud_overlay/name_cards.py, gated on hud.name_cards): top centre of
frame, the name in glowing Play Bold capitals and the mass under it
in letterspaced capitals, fading in on arrival and out as the next
stop's travel begins. Card text is declared per rung in the spec
(card_name / card_mass) and listed in SCRIPT.md. The mass rule:
solar masses at readable precision, ABOUT where estimated, MILLION
and BILLION written out for the large black holes, and 1 SOLAR MASS
(singular) for the Sun. The pull back carries no cards: all thirteen
rungs are in frame at once and one top centre card cannot name them
without clutter (Sai's readability fallback).

### Camera

Duration is now 95 s. Each rung gets an arrive and settle keyframe;
per-stop framing gives each body its moment at the same global scale
(camera distance changes, sizes and depths never rescale). The first
preview pass framed Sirius, Betelgeuse, R136a1 and the two surface
stops at sub-unit distances matched to their true radii; the stills
showed why that fails: at under a unit the camera sits inside one
grid cell, the wires bloom into bars or the sheet's horizon band
fills the frame, and the bodies stay invisible anyway. The star and
surface stops now use normal stop distances (2.2 to 7.5 units):
Betelgeuse reads as a small red ball on the sheet, Sirius and
R136a1 as points of light, the surface stops as flat sheet under
their cards. The neutron star stops stay high (62 to 71
degrees) so the deep narrow funnels read as funnels. Cygnus X-1 and
Sagittarius A* target new "surface" anchors the bake writes (the
rung's x at the sheet height the other wells make): their throats
are far below mesh resolution, their bodies seat at z = -17 under a
sheet the mesh draws flat, and a body anchor would take the camera
under the sheet. At their stops the centred sheet still dips one
vertex to -17, a needle dart at the card's rung. The pull back keeps
the Stage 3 plane-level framing, retimed and widened after the
first preview stills clipped TON 618's ring at the frame edge: row
centre at 70 s (150, 16, -86), 80 s (300, 11, -89), 95 s
(345, 9, -90).

### Render limits, stated plainly

At one global scale, the small bodies are below render resolution:
Moon, Earth, Jupiter and Sirius bodies and both pulsars are smaller
than a float32 vertex step at their row positions, and the Cygnus
X-1 and Sagittarius A* throats are narrower than one mesh cell.
The truth data carries their exact sizes and depths and Gate B1
verifies them; on screen their stops read as a glowing point or a
flat sheet under their name card, which is the true-scale point of
the film. Betelgeuse (0.059 units) and R136a1 (0.0024) do render as
bodies at their close stops.

### Score

Original organ led piece in the Interstellar style (the Zimmer
track and its theme are never used), score seed 417, structured as
one continuous build (score.intensity_build in the spec): the
intensity curve steps up at each camera stop boundary, quietest at
the Moon (0.18), fullest across TON 618 and the pull back (1.0),
with no release before the end. Piano bars gain velocity, a low
octave under the bass from level 0.38 and upper colour tones from
0.62; both stems ride the curve at mix time. The seed drives the
per-bar voicing variants deterministically. Other films are
unaffected: the machinery is opt-in per spec.

## Stage 5 (Dec 3, 2026): compressed scale, black hole and pull-back camera fixes

Sai, on the Stage 4 cut: "We can play with scale so that everything
is visible." The Stage 4 true scale (depth = k * v_esc^2 on one
global constant, radius = radius_km / km_per_unit) put the Moon,
Earth, Jupiter and Sirius below render resolution: their stops read
as flat empty sheet under their name cards, and the pull-back row
was half empty plane. Stage 5 keeps the rung list, the category
order, the name cards, the reference grammar and the score of
Stage 4, and replaces the scale mapping and the black hole and
pull-back camera work. The true masses and radii stay declared on
the rungs and in the truth block; Gate B1 now verifies the played
mapping below, derived from those declared inputs through the same
functions in the bake (sim_core/gravity_sheet.py), so the gate and
the bake cannot drift apart.

### The mapping

Depth is a log map on surface potential (v_esc^2), normalised on
the Moon rung:

    depth = FLOOR + (CAP - FLOOR) * log10(1 + (v_esc / v_ref)^2)
            / log10(1 + (c / v_ref)^2)

with FLOOR = 0, CAP = 17.0 (the sheet depth cap), v_ref = the
Moon escape velocity, 2.37585 km/s, and v_esc = c for a black hole
(escape velocity at its horizon), so every black hole lands
exactly on the cap and the four grow by throat width alone. Size
is a power map on the true radius (the horizon radius for a black
hole):

    radius_units = 0.035 * radius_km ^ 0.22

The exponent is set by the row: at 0.4, any coefficient that lifts
the Crab Pulsar (10 km) above mesh resolution also makes
Betelgeuse (5.9e8 km) wider than the rung spacing and runs TON 618
(1.95e11 km) off the sheet; 0.22 keeps the whole range on one row.
Black hole funnel width follows the display horizon radius:
eps = max(1.2, 0.55 * radius_units), floored at the smallest width
the mesh draws as a funnel rather than a one-vertex needle (the
Stage 4 failure on Cygnus X-1 and Sagittarius A*), and
r_cut = clamp(2 * radius_units, 2.6, 20.0). For the other rungs
eps and r_cut stay declared display choices (funnel width only,
never depth). The ordering story survives the compression: depths
still follow escape velocity, so Betelgeuse (5.13) stays shallower
than the Sun (8.05) despite being by far the largest body on the
row.

### Depth and display radius, all 13 rungs

| Rung | v_esc (km/s) | Depth | True radius (km) | Display radius | eps | r_cut |
|---|---|---|---|---|---|---|
| Moon | 2.376 | 0.50 | 1,737 | 0.181 | 0.70 | 2.6 |
| Earth | 11.186 | 2.27 | 6,371 | 0.240 | 1.00 | 3.2 |
| Jupiter | 60.208 | 4.68 | 69,911 | 0.407 | 0.90 | 4.2 |
| Sun | 617.542 | 8.05 | 696,000 | 0.675 | 1.25 | 6.0 |
| Sirius | 677.846 | 8.18 | 1,190,000 | 0.760 | 1.25 | 4.2 |
| Betelgeuse | 82.147 | 5.13 | 590,000,000 | 2.976 | 3.20 | 5.5 |
| R136a1 | 1,594.884 | 9.42 | 24,000,000 | 1.471 | 1.30 | 4.6 |
| Crab Pulsar | 192,767.952 | 16.36 | 10 | 0.058 | 1.10 | 4.5 |
| PSR J0740+6620 | 211,004.462 | 16.49 | 12.4 | 0.061 | 1.15 | 4.8 |
| Cygnus X-1 | 299,792.458 (c) | 17.00 | 62 | 0.087 | 1.20 | 2.6 |
| Sagittarius A* | 299,792.458 (c) | 17.00 | 12,700,000 | 1.279 | 1.20 | 2.6 |
| M87* | 299,792.458 (c) | 17.00 | 19,000,000,000 | 6.388 | 3.51 | 12.78 |
| TON 618 | 299,792.458 (c) | 17.00 | 195,000,000,000 | 10.663 | 5.86 | 20.0 |

### Camera fix 1: the black hole stops

The Stage 5 preview keyframes first carried the Stage 4 stop
distances (7.5 to 10 units at elevation 56 to 60 degrees). A black
hole body seats at the bottom of a 17-deep funnel, so those
cameras sat below the sheet (z about -9.5), looking up the throat:
white funnel lines converged overhead, crossed the name card, and
the black sphere was seen from underneath with its ring under it.
All four black hole stops are now framed from the side at plane
level, like the reference: the camera rides above the sheet
(z between +1.0 and +4.1) at low elevation, the flat blue plane
crosses the frame, the funnel hangs below it, and the sphere sits
at the funnel bottom with the ring at its equator. Because a
17-deep funnel only fits in frame with its mouth clear of the
card from far out, the distances are set per rung by its mouth
width and sphere size:

| Stop | Keyframes (t, dist, elev, azim) |
|---|---|
| Cygnus X-1 | (46.0, 80, 13.5, -87), (48.5, 74, 14, -86) |
| Sagittarius A* | (51.0, 78, 13.5, -86), (53.5, 70, 14.5, -85) |
| M87* | (56.0, 62, 12.5, -85), (59.5, 56, 13.5, -84) |
| TON 618 | (62.0, 66, 9.5, -84), (66.0, 60, 11, -83) |

Framing was verified by projecting the baked sheet surface,
spheres and rings through the actual render camera (Blender
world_to_camera_view on the baked poses): at every black hole
keyframe the highest funnel line inside the card band stays at
v <= 0.39 against the card mass line bottom at v = 0.635, so no
funnel line crosses a name card, and the M87* and TON 618 rings
are fully in frame at their stops (TON 618 ring u within
+/-0.93 at its second keyframe). One caution from this pass: the
portrait camera fits its 36 mm sensor width to the frame height,
so the render horizontal half-angle tangent is 0.3375, not the
0.6 that the camera angle_x readback suggests; projections made
with 0.6 understate every width by a factor of 1.78. Cygnus X-1
and Sagittarius A* keep sub-visible spheres and rings at any
card-clean distance (display radii 0.087 and 1.279 with rings at
0.148 and 2.17): their stops read as the needle funnel itself,
which is the played scale working as declared.

### Camera fix 2: the pull-back

The Stage 5 preview pull-back (dist 170 to 250, azimuth swinging
-84 to -62) rendered as a thin strip in the upper middle of the
frame with TON 618 cut at the right edge: the oblique azimuth
foreshortened the row and pushed the wide TON 618 funnel out of
frame. The pull-back is now side-on and closer in spirit to
ref-final-row.jpg: azimuth locked at -90, elevation 7.5 to 9
degrees, target the row centre, with a bridge keyframe at 68 s
(dist 150, elev 11, azim -89) out of the TON 618 stop, then
(70.0, 270, 9, -90), (80.0, 278, 8, -90), (95.0, 272, 7.5, -90).
The distances are set by the true horizontal field of view above:
at 270 to 278 units the full row fits with margin (all rungs
extremes within u +/-0.95, TON 618 ring within +0.94, Moon rim
at -0.74), every funnel hangs below the plane line, and TON 618
sphere and full ring are in frame. The row band stays shallow
(about 0.13 of frame height in the extremes): the row is 155
units wide against 21 deep, and a portrait frame that fits the
width cannot also fill the height. That is the reference final
shot composition as well: plane line just above centre, funnels
below it, black sky above and below.

## Stage 6 (Dec 3, 2026): Sai's camera rule, Sun/Sirius patch, marker lines

Sai's camera rule (Dec 3, 2026): zoom in enough for the first few
to be visible, then zoom out; in the wide shots the small ones may be
invisible as long as lines show where they are.

Per-stop camera distances (spec.yaml keyframes, two per stop):
- Moon 3.8 to 3.1, Earth 8.2 to 7.5, Jupiter 13.5 to 12.5: close
  enough that each body reads at its stop.
- Sun 21.5 to 20.0 and Sirius A 21.5 to 20.0 after the Dec 3 patch
  (patch_spec3.py): the earlier distances put the plane-horizon band
  across the "1 SOLAR MASS" / "2.1 SOLAR MASSES" card lines, so the
  patch pulls the camera back and the cards read clear. Preview
  spot-check frames 525 (Sun) and 675 (Sirius), re-rendered after the
  patch and composited Dec 3, verify it: horizon band clear of the
  mass lines, cards legible, bodies visible at the funnel bottoms.
- Betelgeuse 15.0 to 14.0, R136a1 27.0 to 25.5, Crab Pulsar 62 to 58,
  PSR J0740+6620 62 to 58.
- Black holes and the pull-back as Stage 5: Cygnus X-1 80 to 74,
  Sagittarius A* 78 to 70, M87* 62 to 56, TON 618 66 to 60; pull-back
  bridge (68.0, 150, 11, -89) then (70.0, 270, 9, -90),
  (80.0, 278, 8, -90), (95.0, 272, 7.5, -90).

Marker lines (Sai's rule, Dec 3, 2026): the spec's
sheet.marker_rungs names Moon, Earth, Jupiter. Each carries a thin
white emissive cylinder (radius 0.055, #FFFFFF, strength 2.4) from the
plane (z=0) down to its funnel bottom (z=-depth). The frame loop
renders them only at camera distance at or beyond MARKER_MIN_DIST =
100.0 (blender_kit/templates/gravity_grid.py), never in the tight
stops: the small wells stay marked in the pull-back, where the bodies
themselves shrink below visibility, and the lines never clutter a
close stop.
