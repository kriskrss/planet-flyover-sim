# A Well With No Sun

## Format and parameters

- 30.0 s vertical short, 1080 x 1920, 30 fps, silent.
- Two views of one gravity sheet. The first view sets the example planet inside the Sun's well: the star's wide funnel at centre left, the planet's own small well riding the slope at a drawn distance of 18 units. The second view sets the same planet and the same well on a sheet with no star at all: flat and level to every edge, the well the only dent.
- The camera holds wide on the bound sheet, pushes in on the planet's well, swings across the dark between the sheets, and settles over the rogue well.
- No simulated time passes. The clock band reads ONE FIXED COMPARISON and NO TIME PASSES.
- Score: original piano and organ score from the repo audio kit, C minor, 56 bpm, mastered to -16 LUFS. No narration in this pass.

## What the simulation holds true

- The example planet is PSO J318.5-22, a free-floating planet found in 2013: it drifts between the stars with no host star (Liu et al. 2013, ApJ 777, L20). The film uses the paper's values at the Beta Pictoris moving group age of 12 Myr that the paper adopts: mass 6.5 Jupiter masses, radius 1.53 Jupiter radii.
- The bake computes the planet's density, surface gravity and escape speed from those two values, and its well depth on the well ladder scale, the gravity sheet line's declared depth measure. Depth follows surface escape speed on a log map: the Moon rung of the-well-ladder is the reference at 0.50 units, and a black hole, escape speed equal to light speed, lands on the cap of 17.00.
- The contrast is computed the same way. The same planet is set at 1 AU from the Sun: the Sun's own well depth on the same scale, the local escape speed at 1 AU, the depth of the sheet at that distance on the same scale, and the Sun's pull there.
- The funnels are the sheet line's Plummer profile, each with its centre depth set to its body's ladder depth. Each body seats on the full sheet with the sheet line's seat lift, so its lower pole rests at its funnel's lowest point.
- Space itself is not a physical membrane. The sheet is a reading device: height stands for the depth of a gravity well.

## Results of the bake

- PSO J318.5-22: radius 106,963.8 km, mass 1.23383 x 10^28 kg (6.5 Jupiter masses, 0.0062 Suns), density 2,406.9 kg/m3 (2.41 g/cm3), surface gravity 71.98 m/s2, escape speed 124.09 km/s, well depth 5.73 units on the well ladder scale, drawn radius 0.447 units.
- Sun: radius 695,700 km, mass 1.9885 x 10^30 kg, density 1,409.8 kg/m3, surface gravity 274.21 m/s2, escape speed 617.69 km/s, well depth 8.05 units on the same scale, drawn radius 0.675 units.
- The Sun's well runs 1.41 times as deep as the planet's well. Both sit far below the 17.00 cap.
- At 1 AU from the Sun: local escape speed 42.12 km/s, sheet depth 4.16 units on the ladder scale, the Sun's pull 5.93 mm/s2 (0.00593 m/s2). A planet there rides inside the star's well, sunk 4.16 deep before its own well is counted.
- The rogue planet's sheet carries none of that. Its sink is 0.00 and its slope is level: the one well, 5.73 deep, is the whole landscape.

## Planning figures checked

- The discovery paper gives the planet's surface gravity from its evolutionary models as log g 3.86, with an uncertainty band of -0.08 to +0.10. The bake's surface gravity from the declared mass and radius gives log g 3.86. The two agree, so the declared mass and radius are consistent with the paper's gravity.
- The paper also lists a second set of values for an age range of 10 to 100 Myr: mass 12 Jupiter masses, radius 1.40 Jupiter radii. The film declares the 12 Myr set, the age the paper adopts for the Beta Pictoris moving group, and states that choice here.
- The ladder film's own Sun rung, from its declared inputs of 1.0 solar mass and 696,000 km, reads 8.05 deep on the same scale. The two films share one depth scale.
- Every figure in the planning pass matched the bake. No planning figure needed a correction.

## Narration-ready facts

- A planet with no sun. PSO J318.5-22 holds 6.5 Jupiter masses and drifts between the stars alone.
- Its surface gravity is 71.98 metres per second squared, about 7.3 times Earth's, and its escape speed is 124.09 kilometres per second.
- Its gravity well runs 5.73 deep on the well ladder scale, where the Moon's well is 0.50 and a black hole's runs to 17.00.
- The Sun's well on the same scale runs 8.05 deep. At 1 AU the sheet sits sunk 4.16 deep, sloping under a pull of 5.93 millimetres per second squared.
- With no sun, the rogue planet's sheet stays flat and level. Its well is the only dent in the dark.

## Scale disclosure

- Well depths are set by the well ladder scale, the declared depth measure of the gravity sheet line: depth follows escape speed on a log map, with the Moon as the reference rung and a cap of 17.00 units at light speed. Funnel widths are display choices; they set how wide a funnel's mouth reads, never how deep it runs.
- Body sizes follow the ladder's power map on true radius, scaled for visibility, so a body reads clearly at this frame size. The Sun's true radius is 6.5 times the planet's; on screen the ratio is 1.5.
- The drawn seat of the bound planet sits 18 units from the Sun's centre, a layout distance chosen so both funnels read in one frame. The sheet sink and slope printed on the panel are the computed values at a true 1 AU. The drawn profile at the seat reads a sink of 1.83 units and a slope of 0.10 units per unit; those are readings of the drawing, not physical values.
- The planet is drawn as a plain matte sphere in a deep red stand-in colour. The texture kit holds no surface for it, and the colour makes no claim about its true appearance.
- The starfield is a slice of the HYG catalogue drawn at a fixed shell radius. It sets the scene only.

## Score

- Original composition from the repo audio kit: minimalist piano and organ, C minor, 56 bpm.
- Mastered to -16 LUFS. No borrowed music.

## Credits

- Planet values: Liu et al. 2013, ApJ 777, L20 (PSO J318.5-22 discovery paper).
- Jupiter and Sun values: NASA Planetary Fact Sheet and NASA Sun Fact Sheet.
- Depth scale reference rung: the Moon as declared in the-well-ladder.
- Starfield: HYG database slice.
- Simulation, render and score: this repo.

## Metadata pack

## Title

A Well With No Sun

## Description

A planet with no sun. PSO J318.5-22 is a free-floating planet: 6.5 Jupiter masses drifting between the stars with no host star at all (Liu et al. 2013). This film draws its gravity well twice on the well ladder scale, where depth follows escape speed, the Moon's well runs 0.50 deep and a black hole's runs to the 17.00 cap. The planet's own well is 5.73 deep. Set at 1 AU from the Sun, that well would ride inside the Sun's own 8.05-deep well: the sheet there sits sunk 4.16 deep on the same scale, sloping under the Sun's pull of 5.93 mm/s2. As it is, with no sun, its sheet stays flat and level, and its well is the only dent in the dark. Body values are from Liu et al. 2013 and the NASA fact sheets.

#PlanetFlyover #RoguePlanet #FreeFloatingPlanet #Gravity #WellLadder #Simulation #Space

## Instagram caption

A planet with no sun. PSO J318.5-22 holds 6.5 Jupiter masses and drifts between the stars alone. Its gravity well runs 5.73 deep on the well ladder scale, and with no star to tilt its sheet, the well is the only dent in the dark. New flights on YouTube, link in bio. #PlanetFlyover #RoguePlanet #FreeFloatingPlanet #Gravity #WellLadder #Simulation #Space

## Pinned comment

Its well runs 5.73 deep on the well ladder scale, where the Moon's well is 0.50 and the Sun's is 8.05. Which rogue world should we fly over next? Tell us in the comments.
