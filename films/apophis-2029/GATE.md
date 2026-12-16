# GATE: Apophis 2029: Inside the Satellite Ring, Seen From the Rock

Build date: Dec 9, 2026. Mode: silent_sim. Template: apophis_flyby (new).
Duration 30.0 s, 1080x1920, 30 fps, 900 frames.

## Gate A: spec and wording

PASS. verify-spec passed with 0 errors. Hook, clock labels and
SCRIPT.md all pass the wording lint. Data sources are stated in
SCRIPT.md: the asteroid's orbit from the JPL Small-Body
Database (99942 Apophis, solution 220), planet and Moon
positions from the NASA JPL DE421 ephemeris, and the HYG star
data under CC BY-SA 4.0 (900 background stars in the bake).
The scale disclosure is in SCRIPT.md: geocentric ecliptic
positions at one linear factor (1 scene unit = 1,000 km),
body discs scaled up for visibility.

## Gate B1: truth bake

PASS. verify_truth passed with 0 errors. The Sun, Venus,
Earth, the Moon, Mars, Jupiter, Saturn and Apophis are
integrated as an eight-body system with the IAS15 integrator
(rtol 1e-12) from the SBDB epoch JD 2461200.5 to the window
end, on a 2.0-day coarse grid with a 0.002-day dense grid
across the 12-hour window, 13 April 2029 15:45 UT to 14 April
2029 03:45 UT. Measured from the integrated states:

- Closest to Earth: 38,311 km from Earth's centre (31,940 km
  above the surface) on 13 April 2029, 21:47 UT, at 15.09 s of
  the film. Published: 38,015 km from the centre (31,644 km
  above the surface) at 21:45 UT. The gap is 296 km and
  2 minutes, inside the bake tolerances of 600 km and
  30 minutes.
- Speed at closest approach: 7.41 km/s. The JPL Horizons
  vector at 21:34 UT gives 7.41 km/s.
- Geostationary ring crossings: 21:03 UT in, 22:31 UT out,
  88.1 minutes inside the ring.
- Distance at window start: 144,597 km. Distance at window
  end: 142,734 km.
- Eccentricity measured at the SBDB epoch: 0.19115 (elements:
  0.19114923). Semi-major axis measured at the epoch: 0.92236 AU
  (elements: 0.92235922 AU).
- Energy drift 1.28e-14, angular momentum drift 5.77e-15.

Two findings from the build are recorded here because they
decide whether this film is true. First, the Moon's pull is
part of the truth, not a refinement: the same integration
without the Moon puts the closest approach at 690,595 km from
Earth's centre, and the published encounter never happens.
Second, the SBDB API prints elements to only three decimals,
and propagating from those rounded values misses the encounter
by about 2.9 million km; the bake uses the full-precision
elements (eccentricity 0.19114923, semi-major axis 0.92235922
AU). The remaining few-hundred-km gap against the published
38,015 km is the model's stated limits: Earth as a point mass
(no J2), Mercury, Uranus and Neptune not integrated, and no
Yarkovsky drift.

The bake raises if any measured encounter leaves its published
tolerance; none did. One build failure happened and was fixed:
the first bake failed because the eccentricity check read the
osculating elements six hours out from closest approach, where
Earth's pull has already bent the ellipse about the Sun (e
reads 0.205 there). The check now reads the elements at the
SBDB epoch, where the integration starts, and the tolerance
tightened from 0.005 to 0.0005.

## Gate B0: visibility

PASS. verify_visibility passed with 0 errors. The camera holds
one wide shot on Earth (dist 550 units, elevation 64 degrees),
so no body is a featured hero under the gate's wide-shot rule
(frames_checked 0, the hd20782b pattern). A separate
projection scan with the repo's own camera rig confirmed every
drawn element stays inside the frame: the worst clearance is
136.6 px (the trail, frame 0), Apophis ranges from x 150.7 to
942.6 px and y 819.9 to 1018.7 px, and nothing leaves the
frame. The framing was widened once (camera dist 420 to 550)
after the scan showed the trail within 5.8 px of the edge.

A second build failure happened and was fixed: the first bake
mapped geocentric positions in AU straight through the
kilometre scale factor, so Apophis sat at 1e-7 scene units,
on top of Earth, and the projection scan showed it dead centre
in every frame. The bake now converts AU to km before the
scale factor.

## Gate B2: HUD bounds

PASS. All 900 frames checked: 0 label overlaps, 0 safe-zone
violations, 0 behind-camera labels, min box gap 19.27 px, max
label slew 0.0 px.

## Preview gate: the four look frames, read by eye

PASS WITH NOTES. Frame 0 (13 Apr 2029 15:45 UT): Apophis at
the far left at 144,597 km, Earth at centre with the gold
geostationary ring, the inbound panel up. Frame 225
(18:45 UT): Apophis closing at 81,166 km, the ring ellipse
visible around Earth. Frame 539 (21:44 UT, near closest):
Apophis a bright dot on its trail just above the ring, Earth
a blue-white disc inside the gold ellipse. Frame 809
(14 Apr 2029 02:32 UT): the full-count panel up, Apophis
leaving at the top right at 117,007 km. Notes: the window
times in the spec and SCRIPT.md were corrected by one minute
(15:45 and 03:45 UT, not 15:46 and 03:46) after the film's
own clock showed 15:45 at frame 0; the action sits in a
horizontal band around the middle of the frame because that
is where the true path runs; the end card shows the measured
closest-pass time (21:47 UT) while the narration uses NASA's
rounded figure (21:46 UT), a one-minute difference the
SCRIPT.md records.

## Gate C and D: finished film

PASS. verify_film passed with 0 errors and 0 warnings. H.264
High, yuv420p, 1080x1920, 30 fps, 900 frames, 30.0 s video and
30.0 s AAC audio, moov before mdat. Loudness -16.0 LUFS, true
peak -1.3 dBTP. Motion scan: 0 frozen frame pairs, 0 black
frames, minimum frame difference 0.00889. Score: original,
minimalist piano and organ, D minor, 72 bpm, generated by the
repo audio_kit.

Master: out/master.mp4, 2,035,473 bytes.
Master SHA-256: c6b9b9207c738badfcf158a356ddd1196f451ae6865becaa9b9d72759e93aebc
IG cut: out/ig.mp4, 1,574,618 bytes.
IG SHA-256: 5e2963e1649096e327f5e907745143f84745f39185d7219b9bfd64b8a2c8782a

## Tests

324 passed, 0 failed, 1 warning (313 pre-existing plus 11 new
tests in tests/test_apophis_flyby.py covering the declared
full-precision SBDB elements, the one constant clock rate
spanning the 12-hour window, the asteroid state at the epoch,
and the bake end to end: minimum centre within 600 km of
38,015 km, minimum JD within 0.5 hours, speed at minimum
between 6.0 and 8.5 km/s, eccentricity and semi-major axis
within 0.005 of the SBDB values, and the geostationary ring
inside time between 60 and 120 minutes).
