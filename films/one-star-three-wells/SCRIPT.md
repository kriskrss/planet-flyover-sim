# One Star, Three Wells: Our Sun's Real Ending

Hook: If the dying Sun loses nearly half its mass, how does its final gravity well end up deeper than today's?

Format and parameters: silent_sim, 30.0 s, 30 fps, 1080x1920. No simulated time passes: the film stages the Sun's evolution on one wireframe gravity sheet, it does not integrate it. One funnel steps through three stages while Jupiter's cyan orbital ring rides the outer funnel and widens 1.85-fold: today's Sun in a well 8.05 units deep, the swollen red-giant peak in a well 3.75 units deep, and the Earth-sized white dwarf remnant in a well 10.75 units deep, all depths on the well ladder scale (a log map on surface potential, set by escape speed). The camera holds wide over the sheet, holds wide as the Sun swells, then closes in as it collapses and plunges down the white dwarf's narrow shaft while a bright tangent line marks the slope of the funnel wall at each stage's surface. The score is an original composition in D minor at 72 bpm, minimalist piano and organ, written for this film.

## What the simulation holds true

- The Sun holds 1.00 solar masses today, 695,700 km wide, and its surface escape speed is 617.68 km/s, digging a well 8.05 units deep. When it swells to the red-giant peak it holds 0.67 solar masses spread over 256 solar radii, 178,099,200 km wide, and its surface escape speed falls to 31.60 km/s, flattening its well to 3.75 units. The winds have blown away 46 percent of its original mass by then.
- The remnant keeps 0.54 solar masses packed into a ball 9,000 km wide, barely wider than Earth, and its surface escape speed runs to 3,990.74 km/s, 6.46 times today's Sun, deepening its well to 10.75 units, 2.70 units deeper than today's. The well follows escape speed, and escape speed follows mass packed into a small ball, not how much mass there is.
- The funnel walls show it in slope: today's Sun pitches 59.8 degrees at its surface, the red giant's wall runs nearly flat at 12.0 degrees, and the white dwarf's wall runs nearly vertical at 71.9 degrees. The tangent lines on screen are the tangents to each funnel profile at the body's drawn radius.
- Jupiter's orbit widens as the Sun loses mass: 5.20 AU today, 7.77 AU at the red-giant peak, 9.63 AU around the white dwarf, 1.85 times wider at the end. The cyan ring on screen marks it at each stage.
- Each stage rests with its lower pole at its funnel's lowest point, so the funnel curves under the body and ends at it. The funnel is drawn first at its fixed depth and the body fitted where the cone is wide, so each body sits once at the lowest point of its well.

## Results of the bake

| Quantity | Value |
|---|---|
| Sun today, radius | 695,700 km |
| Sun today, mass | 1.98847e30 kg (1.00 solar masses) |
| Sun today, surface pull | 274.2 m/s2 |
| Sun today, escape speed | 617.68 km/s |
| Sun today, well depth | 8.05 units |
| Sun today, slope at surface | 59.8 degrees |
| Sun today, density | 1.41 g/cm3 |
| Red giant peak, radius | 178,099,200 km (256 solar radii) |
| Red giant peak, mass | 1.3322749e30 kg (0.67 solar masses) |
| Red giant peak, surface pull | 0.0028 m/s2 |
| Red giant peak, escape speed | 31.60 km/s |
| Red giant peak, well depth | 3.75 units |
| Red giant peak, slope at surface | 12.0 degrees |
| Red giant peak, density | 0.0000000563 g/cm3 |
| White dwarf, radius | 9,000 km (0.0129 solar radii) |
| White dwarf, mass | 1.0737738e30 kg (0.54 solar masses) |
| White dwarf, surface pull | 884,800 m/s2 |
| White dwarf, escape speed | 3,990.74 km/s |
| White dwarf, well depth | 10.75 units |
| White dwarf, slope at surface | 71.9 degrees |
| White dwarf, density | 352,000 g/cm3 |
| Mass lost to winds | 46 percent |
| White dwarf escape ratio over today | 6.46 times |
| White dwarf depth gap over today | 2.70 units |
| Red giant width over Sun today | 256.00 times |
| White dwarf width over Earth | 1.41 times |
| Jupiter orbit today | 5.20 AU |
| Jupiter orbit at red-giant peak | 7.77 AU |
| Jupiter orbit around white dwarf | 9.63 AU |
| Jupiter orbit widening | 1.85 times |

## Narration-ready facts

- The dying Sun loses nearly half its mass to winds, yet its final well ends up deeper than today's: the remnant packs 0.54 solar masses into a ball barely wider than Earth, so leaving it takes 3,991 km/s against today's 618.
- On the red-giant branch the Sun swells to 256 times its present width while holding 0.67 solar masses, and its escape speed falls to 32 km/s: the well shallows from 8.05 units to 3.75.
- The white dwarf's well drops to 10.75 units, 2.70 deeper than today's Sun, and its wall runs nearly vertical at 71.9 degrees, while the red giant's wall runs nearly flat at 12.0 degrees.
- Jupiter's orbit rides the weakening field outward, from 5.20 AU today to 9.63 AU around the white dwarf, 1.85 times wider.

## Scale disclosure

Space itself is not a physical membrane. The sheet is a height diagram of gravitational potential: its depth at each point is the well ladder scale, a log map on surface potential set by escape speed, with the Moon's escape speed as the reference. Body sizes and spacings are scaled for visibility. The Sun's discs are drawn at 1.20 units today, 4.50 units as a red giant and 0.90 units as a white dwarf: at true relative size the red giant would be 256 Sun widths wide and no single sheet could hold all three stages. The white dwarf's disc is drawn Earth-sized on screen (0.90 units); its true radius is 9,000 km against Earth's 6,371 km. Jupiter's ring is drawn at 5.00, 7.47 and 9.26 units for orbits of 5.20, 7.77 and 9.63 AU. The wells keep their true relative depths (8.05, 3.75 and 10.75 units). The tangent lines are drawn at the true funnel slope at each surface. The stages are the Sun's real evolutionary stages, staged in sequence, not integrated over time. Every printed number is the true value from the bake.

## Score

Original composition, minimalist piano and organ, D minor, 72 bpm, generated for this film. No commercial recording is used.

## Credits and sources

- Stage values: Schroder and Connon Smith, Monthly Notices of the Royal Astronomical Society 386, 155 to 163 (2008), for the Sun's red-giant mass loss; Kalirai et al., The Astrophysical Journal 676, 594 to 609 (2008), for the white dwarf remnant mass; NASA Planetary Fact Sheet for the Sun.
- Well depth scale: Planet Flyover sim_core/rogue_well_math.py (ladder_depth escape-speed potential scale), the same map as sim_core/gravity_sheet.py ladder_display_depth.
- Background stars: HYG Database (Astronexus), CC BY-SA 4.0.

## Metadata pack

Title: One Star, Three Wells: Our Sun's Real Ending

Description: If the dying Sun loses nearly half its mass, how does its final gravity well end up deeper than today's? This film steps our Sun through its three real stages on one gravity sheet: today's Sun, 1.00 solar masses, escapes at 618 km/s from a well 8.05 units deep; the red-giant peak, 0.67 solar masses spread over 256 solar radii, escapes at 32 km/s and its well shallows to 3.75; the white dwarf remnant, 0.54 solar masses in a ball barely wider than Earth, escapes at 3,991 km/s and its well plunges to 10.75 units. Jupiter's cyan orbit rides the outer funnel and widens 1.85-fold, from 5.20 to 9.63 AU. Stage values: Schroder and Connon Smith 2008; Kalirai et al. 2008; NASA Planetary Fact Sheet.

YouTube AI disclosure: No.

Instagram caption: Our Sun loses nearly half its mass, yet its final well ends up deeper than today's. The white dwarf remnant escapes at 3,991 km/s against 618 today. New flights on YouTube, link in bio.

Pinned comment: Film 20 of the new flyover slate. The red giant's well shallows to 3.75 units, then the white dwarf plunges to 10.75. Which stage surprises you more, the shallow giant or the deep remnant?
