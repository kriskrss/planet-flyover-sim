# Render polish (Dec 17, 2026)

Branch render-polish-v6 off main f57f858. Preview only, no
posting, no merge without Sai or parent word. Gate-code changes
(apparent-zoom dex in shot_design, group-span hero radius and
animated-FOV frame-0 fill in verify_visibility) need a narrow
Spark re-check before any merge.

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
  scene_runner sets the Blender lens per frame. Dex caps bind
  apparent zoom (dist * tan(fov/2)), not distance alone.
- Authored roll: shot roll_start_deg/roll_end_deg, per-keyframe
  roll_deg, rig rotates the camera basis about the view axis,
  roll-rate cap in the shot gate.
- Group-span framing: group_span_framing solves distance for a
  set of (x, y, radius) subjects; height binds for a vertical
  stack on portrait frames. Shot group_subjects makes the span
  the hero and shifts screen_uv by the centroid.

Soft gaps left: depth of field has f-stop but no focus distance
or focus pull; named shots have no hero-to-secondary target
handoff (raw keyframes do); foreground parallax is scene
geometry only, no placed foreground layer.

## Polish items

- Soft volumetric glow without banding: render_polish
  volumetric_glow_alpha/sprite/apply_volumetric_glow,
  smoothstep shoulder, zero alpha at the rim, float composite
  before TPDF dither. look.volumetric_glow_strength declares it.
  Shell materials already use Fresnel rim glow with DITHERED
  render method; the Mach banding gate remains the check.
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
  gain, saturation), identity by default, wired into
  composite_layers_float from look.grade_* on the 3D base only,
  before HUD. Dither amplitude cap raised to 8 LSB; the old
  schema capped at 4 while its own comment told films to declare
  5 to 6.
- Mac Blender render pass: proof previews rendered on the Mac
  (Blender 5.3.0) in a separate clone,
  ~/workspace/planet-flyover-sim-polish, so the rig-v6 tree and
  any build stream there stay untouched.

## Proof films

- films/cosmic-address-polish-proof: home-anchor pullback,
  FOV 30 to 44 deg, roll -6 to 6 deg, grade and glow declared.
  Gate A2 pass, B0 pass. Visual craft: frame0 occupancy 29.5%,
  thumbnail contrast 0.847; mid occupancy 1.5% under a measured
  waiver. Honest gap: mid-film shells read small against the
  Reason Room standard; structure scale-up is the next visual
  round, not a camera gap.
- films/four-moon-systems-polish-proof: group-span framing,
  FOV 34 to 40 deg, roll 4 to -4 deg, exact counts 16/29/115/293
  (453 total) via the new moon_systems_stack actor, loop-closed
  moon phases. Gate A2 pass, B0 pass, visual craft pass
  (frame0 occupancy 10.0%, mid 15.3%, thumbnail contrast 0.659).
