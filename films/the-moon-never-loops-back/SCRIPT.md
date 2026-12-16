# The Moon Never Loops Back (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: moon_path. One continuous shot in two phases. The camera opens close on
  the Earth and Moon, then pulls back in one unbroken move to the full view of the
  Earth and Moon travelling around the Sun.
- Clock: the film covers 3.4 years of simulated time, starting 1 January 2026. The
  first 12 seconds run at 5.0 days per second while the Moon circles the Earth twice.
  The rate then rises to 2.4 months per second for the pull back. The bottom readout
  shows the elapsed years and the live rate.
- Hook, held at the top for the whole film: "How many loops in the Moon's / path
  around the Sun?"
- Labels: the Earth label shows its live distance from the Sun in AU, two decimals.
  The Moon label shows its live distance from the Earth in kilometres.
- Counter panel, left side: the loop count from the test below, the running count
  of completed Moon orbits of the Earth, and the line that the Sun pulls the Moon
  2.2 times as hard as the Earth does.

## What the simulation holds true

- Positions of the Sun, Earth, and Moon start from the NASA JPL DE421 ephemeris on
  1 January 2026 and run forward with the simulation base N-body integrator,
  sampled every six hours for 3.4 years, 4,966 samples. The Moon circles the Earth
  about 13 times a year, so daily sampling would miss the shape of its path.
- The coral line is the Moon's heliocentric path, drawn from the same samples up to
  each frame's time. The faint blue ring is the Earth's orbit.
- Loop test, stated in full. A loop is a local curl of the path within one wave,
  where one wave is one Moon orbit of the Earth. The bake counts a loop two ways
  and adds the counts. First, a proper crossing between two path segments sampled
  within 30 days of each other. Second, a sample step in which the Moon's
  heliocentric longitude runs backwards. Both counts are zero for the true path.
- Curvature test. At every interior sample the bake checks the sign of the path's
  curvature against the direction to the Sun. The path counts as bending outward
  at any sample where its sampled acceleration has no positive component toward
  the Sun. The outward count is zero across all 4,964 interior samples.
- Pull ratio. At each sample the bake divides the Sun's gravitational pull on the
  Moon by the Earth's pull on the Moon, from the baked distances and the standard
  masses. The mean over the span is 2.21. The range across the span is 1.85 to 2.56.
- Integrator check on this bake: energy drift 8.7e-14, angular momentum drift
  1.3e-14.

## Results of the 3.4 year bake

| Measure | Value |
|---|---|
| Loops found (same-wave crossings plus longitude reversals) | 0 |
| Same-wave self-crossings | 0 |
| Longitude reversals | 0 |
| Samples bending away from the Sun | 0 of 4,964 |
| Completed Moon orbits of the Earth (waves) | 45 |
| Sun pull on the Moon divided by Earth pull, mean | 2.21 |
| Sun pull divided by Earth pull, range | 1.85 to 2.56 |

One further count, stated plainly. Traced over 3.4 years, the path crosses its own
earlier rings 104 times. Each year the path re-traces almost the same ring with the
wave phase shifted, so later years cross earlier years. A crossing with a ring from
an earlier year is a later pass over the same ground. The loop test above covers
crossings within one wave, and there it finds none.

## Narration-ready facts

- The Moon's path around the Sun has zero loops. The path is a wavy ring. It waves
  once for each orbit of the Moon around the Earth, 45 waves across the film's
  3.4 years.
- The path never bends away from the Sun. At every one of the 4,964 checked samples
  the path curves toward the Sun.
- The Sun pulls the Moon harder than the Earth does. The Sun's pull averages 2.21
  times the Earth's pull across the span, and it stays above the Earth's pull at
  every sample, with a low of 1.85.
- The loops in the common drawing come from joining the Moon's positions around the
  Earth alone. Plotted against the Sun, with the Earth's own travel included, the
  curls are not there.
- The Moon's distance from the Earth runs between 356,677 and 406,537 kilometres
  across the film's frames, and the label shows the live value at each frame.

## Scale disclosure

Planet sizes and the Earth-Moon spacing are scaled for visibility. Heliocentric
positions sit at one linear factor, 16 scene units per AU. The Moon's offset from
the Earth is drawn 14 times wider than the true value so the Earth and Moon read as
a pair on a phone screen in the close phase. The factor stays well below the value
at which the drawn path could begin to loop, about 29 for this geometry, so the
drawn path keeps the true shape: waves, no loops, always curving toward the Sun.
The Sun, Earth, and Moon discs are enlarged so they stay readable. Distances
printed on the labels and in the counter panel are the true values from the bake.
Planet and Moon positions come from the NASA JPL DE421 ephemeris.

## Score

Original minimalist piano and organ score from the simulation base audio kit. Key
A minor, 76 beats per minute, with a subtle clock pulse. Loudness target minus
16 LUFS.

## Credits

Positions: NASA JPL DE421 ephemeris. Background stars: the HYG Database
(Astronexus), CC BY-SA 4.0. Textures: NASA imagery via Solar System Scope, CC BY 4.0.
Score and simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: The Moon Never Loops Back

Description: The Moon's path around the Sun has zero loops. Checked every six hours
across 3.4 years, the path never bends away from the Sun, and it never crosses its
own track within a single Moon orbit. The film opens close on the Earth and Moon,
where the Moon circles the Earth twice and its path line draws behind it. The
camera then pulls back to the full view, and the drawn path resolves into a wavy
ring around the Sun, one wave for each of the Moon's 45 orbits of the Earth in the
span. The Sun's pull on the Moon averages 2.21 times the Earth's pull, which is why
the path always curves toward the Sun. Positions come from the NASA JPL DE421
ephemeris. Planet sizes and the Earth-Moon spacing are scaled for visibility.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus), CC BY-SA 4.0.
Ephemerides: NASA JPL.

New flights on Planet Flyover. Like this video, subscribe, and tell us in the comments
which object you want flown over next.

#PlanetFlyover #Moon #Earth #Sun #Orbits #Simulation #Space

Instagram caption: The Moon's path around the Sun has zero loops. Checked every six
hours across 3.4 years, the path never bends away from the Sun. New flights on
YouTube, link in bio. #PlanetFlyover #Moon #Earth #Sun #Orbits #Simulation #Space

Pinned comment: Zero loops in 3.4 years of the Moon's path around the Sun. Did you
picture loops? Tell us in the comments.
