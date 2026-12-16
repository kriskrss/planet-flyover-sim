# GATE: Venus's Two Different Days

Build date: Dec 7, 2026. Mode: silent_sim. Template: venus_days (new
template family built for this film: sim_core/venus_days.py,
blender_kit/templates/venus_days.py, and a venus_days branch in the HUD
legacy card builder). Duration 30.0 s, 1080x1920, 30 fps, 900
frames. Not posted. Not narrated: narration comes only after
approval.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, safe zones, tabular
digits and the wording lint all pass on spec.yaml and SCRIPT.md.
Data sources are stated in SCRIPT.md: the JPL DE421 planetary
ephemeris (via the repo's JPLEphemeris kernel reader) for Venus's
position and velocity and the orbit period, the IAU 2018 rotation
elements (Archinal et al.) for the retrograde spin and the solar day,
and the HYG star data under CC BY-SA 4.0 (900 background stars in the
bake). The scale disclosure is in SCRIPT.md: every sample keeps the
true direction of Venus's DE421 position; the drawn radius follows an
ellipse with the measured semi-major axis and the measured
eccentricity multiplied by 5 (declared on screen in SCRIPT.md), the
Sun at the focus of the drawn ellipse; the two arrows are drawn
markers 4.0 scene units long; all printed distances, speeds, dates
and day lengths are true values from the bake. The spin is shown at
its true rate against the clock; it is not slowed or damped.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The bake samples DE421
directly on a 6-hour grid: 980 samples across one spin from the solar
noon of 3 September 2026. The three periods are measured from the
ephemeris and the IAU rotation model:

- Solar day (noon to noon in this run): 116.73 days, noon returning
  29 December 2026. The next noon is the next crossing of the
  subsolar longitude through zero, refined by bisection on DE421 plus
  the IAU prime-meridian rate.
- Orbital period: 224.70 days, ending 16 April 2027. The next return
  of Venus's heliocentric ecliptic longitude to its starting value,
  refined the same way.
- Sidereal spin: 243.02 days, ending 4 May 2027. 360 degrees of
  prime-meridian turn from the IAU elements (W_dot -1.4813688
  deg/day, retrograde). The bake checks that the meridian direction
  returns to its starting direction after one spin: 0.00 degrees off.
- Mean solar day from the retrograde relation 1/T_solar =
  1/T_sidereal + 1/T_orbit: 116.75 days, residual 0.00 days.
- The measured solar day sits 0.02 days under the mean. The interval
  varies through the year because Venus speeds up near perihelion and
  slows near aphelion; across 2026 the intervals run from 116.71 to
  116.85 days. This run starts one day before aphelion and ends four
  days after perihelion.
- Perihelion inside the spin: 25 Dec 2026, 107.48 million km
  (0.718459 AU), 35.26 km/s.
- Aphelion inside the spin: 4 Sep 2026, 108.94 million km
  (0.728232 AU), 34.78 km/s.
- Semi-major axis 0.723346 AU, eccentricity 0.006755; drawn
  eccentricity 0.0338 (the declared factor of 5).
- The film opens at a solar noon: subsolar longitude at the start is
  0.00 degrees (measured -1.08e-07). The two arrows coincide in the
  top view at the start and again at the noon return: their in-plane
  separation is 0.05 degrees at both instants (measured at the exact
  noon JD; the frame nearest the stamp reads 0.30 degrees, which is
  the 0.27-day frame spacing). In three dimensions they sit 2.5
  degrees apart, because the noon line tilts out of Venus's
  equatorial plane with the orbit's inclination.

Conservation is measured on Venus's heliocentric DE421 state: energy
drift 1.41e-05, angular momentum drift 6.84e-06 (limit 1e-4).

## Gate B0: framing

PASS. One framing fix during the pass. At camera distance 83 to 87
the hero sat half behind the HUD card at the top of its orbit (frame
355: the top of the Venus disc was cut by the card's bottom edge).
The shipped camera (91 to 95, with the Sun 40 px below frame centre
via screen_uv v 0.521) keeps Venus, both arrows and the whole orbit
clear of every HUD band, confirmed by eye on fresh preview renders.
Camera distance stays under 100 on every keyframe, so the wide-shot
exemption never applies: 900 frames checked, min hero diameter 36.51
px, 0 clipped frames, 0 occluded frames.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone
violations, 0 behind-camera labels, max label slew 10.0 px (limit
15), min box gap 35.4 px.

## Preview gate: the five look frames, read by eye

PASS, on fresh renders (the preview folders were cleared first: the
preview renderer reuses existing frames, and the first re-check after
the camera change silently showed the old framing; the stale frames
were deleted and the pass re-run). Frame 0: Venus at the start point,
the two arrows together at solar noon, the day counter at 0.00 days,
the whole orbit inside the frame. Frame 225: arrows separated, Venus
upper right, label clear. Frame 355: Venus at the top of its orbit,
fully clear of the card, cyan arrow pointing right and amber arrow
pointing down at the Sun. Frame 539: the card notes the noon return
at 116.73 days, arrows about 89 degrees apart, Venus at the left.
Frame 809: the closing card lists all three measured lengths and
Venus sits near the bottom right with the trail swept around the
orbit. Three frames extracted from the finished master were also read
by eye: frame 355 (top passage, hero clear), frame 432 (the noon
stamp instant, 29 Dec 2026, arrows realigned toward the Sun) and
frame 832 (the orbit stamp, 16 Apr 2027, closing card in place).

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264,
yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and 30.0 s
AAC audio, moov before mdat. Loudness -16.0 LUFS, true peak -1.3
dBTP. Motion scan: 0 frozen frame pairs, 0 black frames. Score:
original, D minor pad (classic texture), generated by the repo
audio_kit.

Master: out/master.mp4, 3,327,428 bytes.
Master SHA-256: 37176c0a1b4b320ca121d0ad67938d5b529722ab26df8d5f190b9e4190c71235
IG cut: out/ig.mp4, 2,208,106 bytes.
IG SHA-256: 162916daedc20de28b4488ac689f4615fa3c26296c3e05f417f664accb67283b

## Tests

245 passed, 0 failed (238 baseline plus 7 new tests in
tests/test_venus_days.py covering the retrograde sidereal period, the
spin vector opposing the pole, the solar-day relation, the meridian
direction returning after one spin, the start JD being a solar noon,
the in-plane separation helper, and the stamp times).

## Honest defects and notes

- At t=0 the two arrows coincide exactly (solar noon), so the cyan
  meridian arrow hides behind the amber noon line for the first few
  frames until they separate. That is the honest geometry of the
  opening noon, stated in SCRIPT.md.
- The spin stamp lands at t=30.0 s, the film's end, so no rendered
  frame shows it live; the closing card (from t=25 s) lists all three
  measured lengths, following the seasons film's closing-card
  pattern. The orbit stamp at t=27.74 s likewise lands inside the
  closing-card window.
- The HUD anchor dot (a house element) draws a small dark ring at
  Venus's centre on composited frames; the raw 3D frames show a
  clean disc.
- The orbit ring passes just at the left edge of the Venus label at
  the top passage (frame 355). No overlap is flagged by Gate B2; it
  is a thin line touching the label's edge.
- The measured solar day in this run, 116.73 days, is 0.02 days under
  the 116.75-day mean solar day. The difference is the equation of
  time, documented in SCRIPT.md.
