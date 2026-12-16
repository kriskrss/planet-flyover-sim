# Polaris Was Not Always the North Star (simulation)

## Format and parameters

- Vertical simulation short, 1080x1920, 30 frames per second, 30.0 seconds, 900 frames.
- Mode: silent_sim. Score only in this build. Narration is added after review.
- Template: precession. One continuous shot. The camera opens close on the pole
  marker where it sits beside Thuban, then pulls back until the pole's full
  circle stands in the frame among the fixed stars, and holds there while the
  pole travels the circle.
- Clock: the film covers about 17,000 years, from 3000 BCE to 14,000 CE. The
  rate changes by stretch, and the bottom readout states the live rate in years
  per second: 90 years per second past Thuban, 750 across the long gap that
  follows, 110 past Polaris, 2,650 across the second gap, and 150 on the final
  approach to Vega. The readout shows the calendar year at each frame.
- Hook, held at the top for the whole film: "Polaris was not always / the
  North Star".
- Labels: each of the three stars shows its live distance from the pole in
  degrees. While the pole sits within 1.5 degrees of a star's closest distance,
  that star's label names it the North Star of its age and a mint ring opens
  around the star; the year of closest approach sits in the panel. The pole
  marker's label names the nearest star and its live distance.
- Panel, left side: the star nearest the pole at that frame with its live
  distance, the three measured eras (star, closest year, closest distance),
  and the period of one full circle of the pole.

## What the simulation holds true

- The pole's path comes from a stated uniform precession model. The north
  celestial pole holds an ecliptic latitude of 90 degrees minus the obliquity
  and moves along it at one constant rate, the general precession in longitude
  of 50.288 arcseconds per year. One full circle takes 25,771.6 years, stated
  on screen as 25,772 years. The obliquity is held at its J2000 value of
  23.4392911 degrees across the whole span. Real precession is close to this
  model but not exact: the rate and the obliquity both change slowly over
  17,000 years, and this model leaves those changes out on purpose, so its
  years and distances carry that simplification.
- The bake evaluates the pole's direction in closed form on a grid of 68,015
  points, one every quarter year from 3000 BCE to 14,000 CE, and again at each
  of the 900 frames. Each star's closest approach is the minimum of its
  distance curve on that grid, refined by a parabola through the three
  samples around the minimum. The model is closed form, so there is no
  integrator and no integration drift to report.
- The three stars are fixed at their published J2000 equatorial coordinates.
  Thuban (Alpha Draconis): right ascension 211.09722 degrees, declination
  +64.37583 degrees. Polaris (Alpha Ursae Minoris): right ascension 37.95454
  degrees, declination +89.26411 degrees. Vega (Alpha Lyrae): right ascension
  279.23473 degrees, declination +38.78369 degrees. The coordinates are the
  Hipparcos catalogue positions as listed by SIMBAD.
- Proper motion is not applied. Measured from J2000 to each star's closest
  year, the published Hipparcos proper motions would shift Thuban's figure
  by about 0.08 degrees, Polaris's by less than a hundredth of a degree, and
  Vega's by about 1.1 degrees. Vega is the large case because it is near,
  it moves fast across the sky, and its era is almost 12,000 years in the
  future. The film's numbers are the fixed-star model's numbers, and this
  paragraph is the size of what the model leaves out.

## Results of the 17,000 year count

| Star | Closest year | Closest distance | Marked window |
|---|---|---|---|
| Thuban | 2,830 BCE | 0.20 degrees | Open before 3000 BCE, closes 2527 BCE |
| Polaris | 2,103 CE | 0.46 degrees | 1763 CE to 2442 CE |
| Vega | 13,789 CE | 4.83 degrees | Opens 13,115 CE, still open at 14,000 CE |

- The brief's planning figures were Thuban closest around 2800 BCE, Polaris
  closest around 2100 CE at roughly half a degree, and Vega around 13,700 CE
  at roughly 5 degrees. The bake gives 2830 BCE, 2102.5 CE at 0.459 degrees
  (the year is stated as 2,103 CE under the film's rounding rule), and
  13,789 CE at 4.828 degrees. Every on-screen number comes from the bake.
- At the film's open, in 3000 BCE, the pole already stands 0.97 degrees from
  Thuban, inside its marked window. The window opened before the film starts.
- In 2026 the pole stands 0.62 degrees from Polaris in this model and is
  still closing. A fuller model with the slowly changing obliquity puts
  today's figure near 0.74 degrees; the gap between the two is the size of
  the uniform model's simplification at the present day.
- At the last frame, in 14,000 CE, the pole stands 4.99 degrees from Vega,
  past its closest point and still inside Vega's marked window. The film
  ends inside the window rather than at its close.

## Narration-ready facts

- The North Star changes because Earth's axis precesses. The pole draws one
  full circle around the north ecliptic pole in 25,772 years, and the star
  that stands near the pole changes with the age.
- Thuban, a star in Draco, was the pole star of the pyramid age. It was
  closest in 2830 BCE, at 0.20 degrees from the pole, the tightest of the
  three eras in this film.
- Polaris holds the place now, by the same measure: closest in 2103 CE at
  0.46 degrees. Its marked window runs from 1763 CE to 2442 CE. Outside that
  window the pole points at sky with no bright star near it, and for most of
  the 17,000 years in this film that is the normal state.
- Vega is the brightest of the three and the loosest fit. It is closest in
  13,789 CE at 4.83 degrees, about ten times farther from the pole than
  Polaris at its best. It takes the title because the pole passes nearer to
  it than to any other bright star of that age.
- The three eras together cover a small share of the circle. Between
  Thuban's window closing in 2527 BCE and Polaris's opening in 1763 CE, more
  than 4,000 years pass with no star of this film marked at the pole.

## Scale disclosure

The geometry in this film is angular, so there is no distance scale to
compress. Every star and the pole marker sit on one sphere of 60 scene units,
in their true directions, so the angles between them are exact. The star
discs and the pole marker are scaled for visibility, enlarged so they stay
readable on a phone screen. The mint halos are display marks that flag the
star of the age; they are not light from the star. The background stars sit
on a far sphere in their true directions from the HYG catalogue.

## Score

Original minimalist piano and organ score from the simulation base audio
kit. Key A minor, 72 beats per minute, with a subtle clock pulse. Loudness
target minus 16 LUFS.

## Credits

Star coordinates: Hipparcos catalogue positions via SIMBAD (CDS, Strasbourg).
Background stars: the HYG Database (Astronexus), CC BY-SA 4.0. Score and
simulation: Planet Flyover simulation base.

## Metadata pack (for the narrated posting)

Title: Polaris Was Not Always the North Star

Description: The star at the top of the sky changes with the age. Earth's
axis turns slowly, and the north celestial pole draws one full circle in
25,772 years. This film runs the pole from 3000 BCE to 14,000 CE and measures
its distance from three stars along the way. Thuban, in Draco, was the pole
star of the pyramid age, closest in 2,830 BCE at 0.20 degrees. Polaris holds
the place now and is closest in 2,103 CE at 0.46 degrees. Vega takes the
title in the far future, closest in 13,789 CE at 4.83 degrees. The pole
positions come from a uniform precession model with the obliquity held at its
J2000 value; the model, its rate, and what it leaves out are stated in full
in the film's notes on the channel. Star coordinates are the Hipparcos
positions. Angles on screen are true; the star discs are enlarged so they
stay readable.

Simulation by Planet Flyover. Star data: HYG Database (Astronexus),
CC BY-SA 4.0. Coordinates: Hipparcos via SIMBAD.

New flights on Planet Flyover. Like this video, subscribe, and tell us in the
comments which object you want flown over next.

#PlanetFlyover #Polaris #NorthStar #Precession #Stars #Simulation #Space

Instagram caption: The North Star changes with the age. Thuban held the pole
in 2,830 BCE, Polaris holds it now, and Vega takes it in 13,789 CE, as the
pole circles once every 25,772 years. New flights on YouTube, link in bio.
#PlanetFlyover #Polaris #NorthStar #Precession #Stars #Simulation #Space

Pinned comment: Thuban was closest to the pole in 2,830 BCE, Polaris is
closest in 2,103 CE, and Vega in 13,789 CE. Which of the three did you learn
as the North Star? Tell us in the comments.
