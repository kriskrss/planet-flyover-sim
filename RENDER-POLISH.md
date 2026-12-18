# Render polish (Dec 17, 2026)

Branch render-polish-v6 off main f57f858. Preview only, no
posting. Sai approved merge Dec 17, 2026; Spark BLOCKED
findings fixed in the follow-up commit on this branch (apparent
zoom in raw and named gates, separate group half width/height,
grade occupancy guard, sampled FOV/roll metrics, group schema,
saturation 0 and grade wiring on every composite path,
volumetric glow declaration removed).

## Camera audit

Targets: Reason Room cosmic address reel
instagram.com/reel/Dg2gdXmA4xO and four moon systems reel
instagram.com/reel/Dg8AqGvNFLE. Reels were not watched in this
pass; needs come from the Dec 16 audit and Sai's proof specs.

Already production-ready at f57f858: dolly (log distance),
orbit, tilt/elevation, log zoom curves with card-read dex caps,
raw-keyframe target blend, motion blur (opt-in), loop closure
with holonomy correction, preset lens choice, foreground
declaration rule, two-tier Fog Glow bloom, vignette, TPDF dither
encode at crf15.

Gaps closed in this branch:

- Animated FOV: shot fov_start_deg/fov_end_deg compile to
  per-keyframe fov_x_deg, log-tan interpolation on the cruise
  clock, rig evaluate_fov_x_deg, manifest cam_fov_x_deg,
  scene_runner sets the Blender lens per frame. Every zoom
  floor, dex cap, direction, dwell and loop-closure check binds
  apparent zoom (dist * tan(fov/2) per keyframe), not distance
  alone, in the raw-keyframe gate and the named-shot gate.
  Gate B0 sampled rates run through the rig spline with FOV and
  roll, and report sampled FOV/roll ranges and rates.
- Authored roll: shot roll_start_deg/roll_end_deg, per-keyframe
  roll_deg, rig rotates the camera basis about the view axis.
  Roll rate counts in angular rate in both gates; loop shots
  must close FOV and roll as well as distance.
- Group-span framing: group_span_framing solves distance for a
  set of (x, y, radius) subjects (schema: at least two, positive
  radii); height binds for a vertical stack on portrait frames.
  Separate half width/height carry through compile and Gate B0
  at each keyframe's FOV and roll. No silent screen_uv clamp:
  centroid clamp or open-window span overflow needs an explicit
  shot.group_framing_waiver_reason, counted in metrics.

Soft gaps left: depth of field has f-stop but no focus distance
or focus pull; named shots have no hero-to-secondary target
handoff (raw keyframes do); foreground parallax is scene
geometry only, no placed foreground layer.

## Polish items

- Soft volumetric glow without banding: render_polish
  volumetric_glow_alpha/sprite/apply_volumetric_glow helpers,
  smoothstep shoulder, zero alpha at the rim. Library only:
  look.volumetric_glow_strength has no consumer, so a nonzero
  declaration fails loud in schema and Gate A2 instead of
  silently doing nothing. Shell materials already use Fresnel
  rim glow with DITHERED render method; the Mach banding gate
  remains the check.
- Dense particle spiral depth: dense_spiral_particles (24k
  default, deterministic) plus spiral_particle_depth size/alpha
  falloff by log camera depth.
- Translucent shell/wave transparency sorting:
  sort_transparent_back_to_front and
  composite_transparent_layers for float compositing;
  assign_transparency_sort records draw order on Blender shell
  objects (EEVEE blended sort is by origin distance, so origins
  must sit at centroids).
- Final color grade: apply_final_grade (shadow lift, gamma,
  gain, saturation; saturation 0 honoured), identity by
  default, wired from look.grade_* on the 3D base only before
  HUD on every composite path (five-card, legacy, no-HUD).
  Occupancy guard: shadow lift caps at 0.01 and the combined
  grade may not lift the background over the 10/255 occupancy
  floor (sim_core.grade_guard, mirrored raw in verify_claims);
  visual craft also measures pre-grade occupancy when base
  frames are on disk. Dither stays at the house 4 LSB cap
  (closure round 2 contract test); proof specs declare 4.0.
- Mac Blender render pass: proof previews rendered on the Mac
  (Blender 5.3.0) in a separate clone,
  ~/workspace/planet-flyover-sim-polish, so the rig-v6 tree and
  any build stream there stay untouched.

## Proof films

- films/cosmic-address-polish-proof: home-anchor pullback,
  FOV 30 to 44 deg, roll -6 to 6 deg, grade declared
  (shadow lift 0.01 at the occupancy cap).
  Gate A2 pass, B0 pass. Visual craft: frame0 occupancy 29.5%,
  thumbnail contrast 0.847; mid occupancy 1.5% under a measured
  waiver. Honest gap: mid-film shells read small against the
  Reason Room standard; structure scale-up is the next visual
  round, not a camera gap.
- films/four-moon-systems-polish-proof: group-span framing
  (half width 2.5, half height 6.75; fill 41% of frame width,
  62% of frame height), FOV 34 to 40 deg, roll 4 to -4 deg,
  exact counts 16/29/115/293 (453 total) via the new
  moon_systems_stack actor, loop-closed moon phases. Frame 0
  clears Card 1 with the real half height; mid-film open-window
  span overflow rides the declared group_framing_waiver_reason.
  Gate A2 pass, B0 pass, visual craft pass (frame0 occupancy
  10.0%, mid 15.3%, thumbnail contrast 0.659; measured before
  the frame-0 centre moved down to clear Card 1 honestly, so
  occupancy wants a re-measure on the next preview).
