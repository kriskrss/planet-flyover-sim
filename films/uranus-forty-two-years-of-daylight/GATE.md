# GATE: Forty-Two Years of Daylight on Uranus

Build date: Dec 7, 2026. Mode: silent_sim. Template: uranus_daylight (new
template family built for this film: sim_core/uranus_daylight.py,
blender_kit/templates/uranus_daylight.py, and a uranus_daylight branch
in the HUD legacy card builder). Duration 30.0 s, 1080x1920, 30 fps, 900
frames. Not posted. Not narrated: narration comes only after
approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, safe zones, tabular
digits and the wording lint all pass on spec.yaml and SCRIPT.md.
Data sources are stated in SCRIPT.md: the JPL DE421 planetary
ephemeris (via the repo's JPLEphemeris kernel reader) for Uranus's
position and velocity, the IAU 2018 rotation elements (Archinal et
al.) for the 97.77-degree tilt and the 17.24-hour retrograde spin,
the NASA Uranus fact sheet for the published mean period, and the HYG
star data under CC BY-SA 4.0 (900 background stars in the bake). The
scale disclosure is in SCRIPT.md: one linear factor, 2.0 scene units
per AU; the drawn radius follows an ellipse with the measured
semi-major axis and the measured eccentricity multiplied by 5
(declared in SCRIPT.md), the Sun at the focus of the drawn ellipse;
the Sun disc and the Uranus disc are enlarged so they stay readable,
the axis arrow is a drawn marker 8.0 scene units long, and the rings
are drawn in the equatorial plane; all printed distances, speeds,
dates, latitudes and daylight spans are true values from the bake.
The 17-hour spin is not drawn, for the reason stated in SCRIPT.md:
the globe is nearly featureless, and a spin that fast against an
84-year clock would be a blur; the spin period is stated in the HUD
and in SCRIPT.md instead.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake samples DE421
directly on a 1-day grid: 30,690 samples across one equinox-to-
equinox orbit, 27 January 1966 to 1 February 2050. DE421 covers only
1899 to 2053, so a full 84-year orbit ending after 2053 cannot be
sampled from it at all; this span holds all three of the brief's
markers inside it.

- Equinox crossings (subsolar latitude through zero, refined by
  bisection on DE421): 27 JAN 1966, 07 DEC 2007, 01 FEB 2050.
- Orbit period: 30,686.5094 days, 84.015084 years. The measured
  period agrees with the published mean orbital period (30,685.4
  days) to 3.6e-5.
- Southern solstice: 28 SEP 1985, subsolar latitude -82.2304
  degrees. The brief's "1986" is the Voyager 2 flyby year, not the
  solstice: Voyager 2 flew by on 24 Jan 1986, four months later, with
  the Sun 82.11 degrees south.
- Middle equinox: 07 DEC 2007.
- Northern solstice: 11 APR 2030, subsolar latitude +82.23 degrees.
  The brief's "2028" is wrong; Carbon's "2030" is right.
- South pole daylight 1966 to 2007: 15,288.98 days, 41.86 years.
- North pole daylight 2007 to 2050: 15,397.53 days, 42.16 years.
- Perihelion inside the orbit: 10 AUG 2050, 2,735.11 million km
  (18.283072 AU), 7.14 km/s.
- Aphelion inside the orbit: 27 FEB 2009, 3,006.74 million km
  (20.098836 AU), 6.50 km/s.
- Semi-major axis 19.190954 AU, eccentricity 0.047308; drawn
  eccentricity 0.236539 (the declared factor of 5).
- Axial tilt against the orbit normal: 97.77 degrees, matching the
  published 97.77 to 0.001 degrees. Against the ecliptic north the
  tilt is 97.7218 degrees; the 0.05-degree difference is the orbit's
  0.77-degree inclination to the ecliptic.
- Sidereal spin: 0.718333 days, 17.24 hours, retrograde.
- Clock: 84.015084 years in 30 seconds, 1,022.88 days per second,
  rate label "1 SEC = 2.8 YEARS".

Conservation: the two-body energy and angular momentum of Uranus's
heliocentric DE421 state are NOT conserved at the 1e-4 level across
an 84-year orbit, and that is the physics, not an error: Jupiter and
Saturn pull on Uranus, so its osculating two-body energy wanders by
5.4e-3 across the span (the osculating semi-major axis ranges 19.13
to 19.32 AU). The same drift appears whether the energy is formed
from the heliocentric state or from the Sun-Uranus relative state in
the barycentric frame, and the secular (half-span mean) energy still
moves by 1.6e-4, so no choice of two-body system brings the
osculating drift under the gate. The bake therefore reports the
osculating drift transparently (energy 5.401e-03, angular momentum
2.658e-03, under osculating_* keys) and does NOT present it as the
gate's energy_drift_max. What the bake enforces instead, as hard
checks that fail the build, is the fidelity of the ephemeris read
itself: the measured period agrees with the published mean to
3.6e-5, the tilt against the orbit normal agrees with the published
97.77 degrees, and the two solstice latitudes are equal and opposite
at 180 degrees minus the tilt. The bake reads DE421 directly;
nothing is integrated, so there is no numerical drift to accumulate
in the first place.

## Gate B0: framing

PASS. Camera distance runs 178 to 184, over 100 on every frame, so
the Makefile's B0 applies the wide-shot exemption and checks 0
frames. Re-run with the exemption lifted (wide_exempt_dist set above
any frame distance): 900 frames checked, min hero diameter 43.22 px,
0 clipped frames, 0 occluded frames. One framing fix during the
pass: at the spec's original body radius of 1.5 units the Uranus
disc read as a 26 px dot and its real rings were sub-pixel and
invisible, though the ring object was in the scene (confirmed by a
Blender object dump). The shipped radius is 2.5 units; the disc now
reads at 43 px and the rings show as a thin tilted ellipse around
it.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone
violations, 0 behind-camera labels, max label slew 10.0 px (limit
15), min box gap 10.0 px.

## Preview gate: the five look frames, read by eye

PASS, on fresh renders (the preview folders were cleared first: the
preview renderer reuses existing frames, and the first re-check
after the radius change silently showed the old framing; the stale
frames were deleted and the pass re-run). Frame 0 (27 JAN 1966):
equinox, the pole counter at 0.00 years, the whole orbit inside the
frame, the axis arrow pointing across the Sun line. Frame 211
(08 OCT 1985): southern solstice stamp, Uranus at the bottom of the
orbit, the arrow pointing down away from the Sun. Frame 450
(30 JAN 2008): equinox stamp, the rings edge-on to the Sun. Frame
688 (19 APR 2030): northern solstice, the axis arrow pointing at the
Sun, the rings visible as a thin tilted ellipse around the disc.
Frame 809 (04 AUG 2041): the closing card lists the full count
(30,686.51 days, 97.77 degrees, 82.23 / -82.23 degrees, 41.86 and
42.16 years). Two fixes during the pass: the body radius bump
above, and the pole counter reading "-0.00 years" on the opening
frame (the measured equinox crossing sits 2.3 seconds after the
frame instant); the card now clamps the counter at zero.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264,
yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s
AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3
dBTP. Motion scan: 0 frozen frame pairs, 0 black frames. Score:
original, D minor pad (classic texture), generated by the repo
audio_kit.

Master: out/master.mp4, 4,169,405 bytes.
Master SHA-256: 487ca1ec1f63230c8a6c33664d31d1c227a5fc2ab70b188d8d6f48cabb5599f4
IG cut: out/ig.mp4, 2,852,357 bytes.
IG SHA-256: da5ffeb3a50a44184fc9f51c08e2af0aa8f9a86b92ac3ee5ecce2aafdc4c8a3d

## Tests

254 passed, 0 failed (245 baseline plus 9 new tests in
tests/test_uranus_daylight.py covering the equinox crossings, the
solstice dates and latitudes, the pole daylight spans, the tilt
against the orbit normal, the period cross-check, the perihelion and
aphelion, the stamp times, and the pole direction being fixed in
space).

## Honest defects and notes

- The Uranus disc shows no visible day/night terminator. The
  top-down camera looks at the globe's top, where sunlight grazes;
  the daylight story is carried by the HUD pole counter, not by
  shading on the disc. The Sun lamp is in the scene and aimed
  correctly; the geometry of the shot hides the terminator. The
  same holds for the earlier top-down films.
- The rings read as a thin dotted ellipse (dithered alpha at 16
  render samples) rather than solid lines. They are the real Uranus
  ring texture, in the equatorial plane, and they stay edge-on to
  the Sun at the equinox as the narration says.
- The 17-hour-14-minute retrograde spin is not drawn (see Gate A).
- The drawn eccentricity is 5 times the true 0.047308, declared in
  SCRIPT.md.
- The brief's solstice years were corrected by the bake: southern
  solstice 28 September 1985 (not 1986), northern solstice 11 April
  2030 (not 2028). SCRIPT.md states the corrections and their
  reasons.
- The osculating two-body energy drift is 5.4e-3 across the orbit.
  That is Jupiter and Saturn pulling on Uranus, reported openly in
  the bake and in SCRIPT.md, not hidden and not presented as a gate
  pass on the generic check.
