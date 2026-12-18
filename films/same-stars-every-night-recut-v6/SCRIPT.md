# Same Stars Every Night, Then Drift (Rig v6 re-cut)

Re-cut of the classic `same-stars-every-night` spec. Subjects,
epoch, scale map and score are unchanged. The re-cut adds a named
shot (home anchor horizon widening, 6.0x pullback from the Sun),
five timed text cards and the v6 script contract. Card 1 states
the end result with one hero number: 6.8 million years.

The clock rate ramps through the film, from 25 years per second to
1,250,000 years per second. Peak time runs 39,447,000,000,000 times
faster than real time. The declared factor is that peak rate, not
an average.

Nomination basis (D10, analytics only): tools/recut_nominations.py
on the Dec 10, 2026 Instagram classified pull
(planet-flyover/analytics-2026-12-10/data/ig-classified.json, held
outside this repo) ranks this film second of the mature 7d cohort:
3,370 views in 8 days, 421.2 views/day, 1.48x the same-age cohort
median, cohort n=24, and the most-viewed reel in the pull.
YouTube agrees: 1,188 views in 8 days, 148.5/day, third among
sims aged 3 days or more in the same pull. No experiment ledger
exists in this repo (data/experiment_ledger.jsonl is gitignored
and absent), so a ledger-joined verdict on repo-local data alone
is INSUFFICIENT; candidates came from the legacy film specs and
numbers from the pull above. Two proof re-cuts only, no bulk
migration.

Silent sim. Five timed text cards. Licensed music added in Edits
at full volume. Mac preview and master are still owed; no render
is claimed from this spec change.

---

# Same Stars Every Night

## Format and parameters
- **Slug:** `same-stars-every-night`
- **Template:** `solar_orbit`
- **Mode:** `silent_sim` (26.0 seconds, 30 fps, 780 frames, 1080x1920, no spoken narration; JARVIS adds narration after visual sign-off)
- **Hook on screen:** `This is why you see / the same stars every night.`
- **Opening epoch:** `NOW (+0 YR)` at `25 YR/s` human-lifetime pace for the first 4.5 seconds (`+0` to `+112.5 YR`), then ramping smoothly to `+6.82 million YR` at 26.0 seconds.

## Physical facts on screen
- The Sun orbits the Milky Way center at roughly 230 km/s at a galactocentric radius near 8,200 parsecs (26,700 light years), completing one orbit every 225 to 250 million years.
- Nearby stars in the solar neighborhood travel around the galaxy along similar paths, so over a human lifetime (`+0` to `+112.5 YR`) their distances from Earth stay nearly fixed:
  - Sirius: `8.6 ly` at `NOW (+0 YR)`
  - Alpha Centauri: `4.3 ly` at `NOW (+0 YR)` (HYG v4.4 parallax distance `4.32 ly`)
  - Vega: `25.0 ly` at `NOW (+0 YR)`
  - Arcturus: `36.7 ly` at `NOW (+0 YR)`
  - Deneb: `1,412 ly` at `NOW (+0 YR)`
- Over millions of years, small velocity differences accumulate and pull those stars apart. At `+6,819,303 YR`, Arcturus moves from `36.7 ly` to `2,753 ly` away because of its steep inclined orbit through the galactic disk.

## Tracked star distances from physics bake

| Star | HYG ID | Start (`+0 YR`) | Mid (`+202,204 YR`) | End (`+6,819,303 YR`) |
|---|---|---|---|---|
| Sirius | 32263 | 8.60 ly | 11.52 ly | 428.23 ly |
| Alpha Centauri | 71456 | 4.32 ly | 20.62 ly | 795.75 ly |
| Vega | 90979 | 25.04 ly | 18.95 ly | 382.76 ly |
| Arcturus | 69451 | 36.72 ly | 88.54 ly | 2752.73 ly |
| Deneb | 101767 | 1411.93 ly | 1408.54 ly | 1276.13 ly |

## Metadata pack

### YouTube title
Why You See the Same Stars Every Night (Milky Way Orbit Simulation)

### YouTube description
The Sun moves around the Milky Way center at about 230 km/s, completing one galactic orbit every 225 to 250 million years. Nearby bright stars travel with us through the disk, so over a human lifetime their distances barely budge: Sirius holds at 8.6 light years, Alpha Centauri at 4.3 light years, Vega at 25.0 light years, Arcturus at 36.7 light years, and Deneb at 1,412 light years. When the simulation clock speeds up across 6.8 million years, small differences in 3D galactic velocity pull those constellations apart.

3D physics simulation in Python and Blender from HYG v4.4 and NASA JPL ephemeris data.
Body sizes, trail widths, and local star offsets are scaled for visibility on screen.

Star data: HYG Database (Astronexus), CC BY-SA 4.0.

### Instagram caption
The Sun races around the Milky Way at roughly 230 km/s, yet nearby stars travel alongside us so constellations hold their shape across a human lifetime. Speed up the clock across 6.8 million years in this HYG v4.4 physics simulation and those stars pull thousands of light years apart.

### Pinned comment
Frame 0 starts at NOW (+0 YR) with live catalogue distances from HYG Database v4.4 (CC BY-SA 4.0), integrated forward in a 3-component Milky Way gravitational potential. Body sizes and local neighborhood spacing are scaled for visibility while all on-screen numbers report the true unscaled distances.
