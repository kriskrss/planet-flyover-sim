# Phase 0 and Phase 1 status report

**Date:** December 1, 2026  
**Branches:** `phase0-setup` (commit `0a30f38`), `phase1` (branched from `phase0-setup`)  
**Status:** Phase 0 exit gate **PASS**. Phase 1 exit gate **PASS**.

## Phase 0 exit gate results

| Check | Outcome | Measured output |
|---|---|---|
| `blender -b --version` prints 5.x arm64 | **PASS** | `Blender 5.3.0` (`hash 02f0899d78e3`); `/Applications/Blender.app/Contents/MacOS/Blender` confirmed `Mach-O 64-bit executable arm64`. |
| `uv run pytest` collects cleanly | **PASS** | Added `[tool.pytest.ini_options]` (`pythonpath = ["."]`, `testpaths = ["tests"]`) to `pyproject.toml`; `uv run pytest --collect-only` ran cleanly on Python `3.12.16` (`pytest 9.2.0`), collecting 0 items before Phase 1 and 13 tests after Phase 1. |
| 10-frame `1080x1920` EEVEE + Compositor `Fog Glow` benchmark (`BENCHMARK.md`, `< 20 s` with visible bloom) | **PASS** | Rendered 10 frames via `scripts/benchmark_eevee_metal.py` (`BLENDER_EEVEE`, `taa_render_samples = 16`, `AgX - High Contrast`, `compositor_device = 'GPU'`, `CompositorNodeGlare` `Fog Glow`) in **`4.0530 s` total** (`0.4052 s` mean, `0.3737 s` min, `0.5032 s` max). Comparing `frame_0000.png` against muted-glare `control_no_glare.png` measured `661,614` halo pixels on the dark background with `+63.16` mean luminance boost. |

Per-frame timings (`BENCHMARK.md`):
- Frame 0: `0.5032 s`, Frame 1: `0.4358 s`, Frame 2: `0.3937 s`, Frame 3: `0.3976 s`, Frame 4: `0.3950 s`
- Frame 5: `0.3737 s`, Frame 6: `0.3811 s`, Frame 7: `0.3939 s`, Frame 8: `0.3922 s`, Frame 9: `0.3858 s`

## Phase 1 exit gate results

All tests pass cleanly (`uv run pytest tests/test_sim_core.py -v`: **7 passed in 8.93 s**; full `uv run pytest -v`: **13 passed in 17.04 s**):

| Exit gate check | Outcome | Measured output |
|---|---|---|
| Frame-0 distances for the 20 brightest named HYG stars within `0.05 ly` of standard values | **PASS** | Maximum deviation across all 20 stars: `0.0491 ly` (`Rigil Kentaurus` / `Alpha Centauri` = `4.321 ly` vs `4.37 ly`; remaining 19 stars within `0.0051 ly`, including `Sirius = 8.601 ly`, `Vega = 25.045 ly`, `Arcturus = 36.717 ly`, `Canopus = 309.153 ly`, `Deneb = 1411.932 ly`). |
| Earth-Sun 100-orbit Velocity-Verlet (`|dE / E0| < 1e-6`, period `365.256 +- 0.02 days`) | **PASS** | Step `0.25 days` (`0.25 / 365.25 yr`): `max |dE / E0| = 3.097e-07`, `max |dL / L0| = 6.446e-14`, mean orbital period across 100 crossings = `365.258697 days` (`+0.0027 d` from `365.256 d`). |
| Arcturus propagated to `+6.81 Myr` lands near `2,750 +- 100 ly` | **PASS** | Integrated Sun and Arcturus from Astropy 6D Galactocentric vectors in `MilkyWayPotential`: separation at `+6.81 Myr` = **`2,748.93 ly`**, `max |dE / E0| = 1.562e-10`, `max |dLz / Lz0| = 4.197e-15`. |
| Extended Phase 1 suite (`test_catalogues.py` + `test_integrators.py`) | **PASS** | 25 benchmark stars and all 8 DE421 planets verified; 1,000-orbit Kepler Verlet (`< 1e-5`) and Yoshida4 (`< 1e-8`) pass; 8-planet Solar System Yoshida4 matches DE421 swept angles and period ratios within `0.1%`; 100-Myr Milky Way orbit holds `|dE / E0| < 1e-4` and `|dLz / Lz0| < 1e-6`. |

## What was built

1. **Phase 0 benchmark (`phase0-setup`):**
   - `pyproject.toml`: added pytest `pythonpath` and `testpaths`.
   - `scripts/benchmark_eevee_metal.py`: headless Blender 5.3 Metal EEVEE + GPU Compositor `Fog Glow` 10-frame benchmark (`1080x1920`).
   - `BENCHMARK.md`: recorded per-frame render times and pixel-level bloom verification.
2. **Physics core (`sim_core/` on `phase1`):**
   - `sim_core/constants.py`: Astropy-derived unit conversions (`PC_TO_LY`, `G_AU_YR_MSUN`, `G_KPC_MYR_MSUN`, `KMS_TO_KPC_PER_MYR`), planetary mass ratios, galactic defaults, and Observatory Dark `PALETTE`.
   - `sim_core/catalogues.py`: `HYGCatalogue` (HYG v4.4 loader with alias/Gliese/Bayer/HIP resolution and Astropy `SkyCoord` 6D `Galactocentric` transforms) and `JPLEphemeris` (offline `de421.bsp` state vectors).
   - `sim_core/integrators.py`: N-body `velocity_verlet_nbody`, 4th-order `yoshida4_nbody`, `integrate_nbody_at_times`, and 3-component `MilkyWayPotential` (Hernquist bulge, Miyamoto-Nagai disk, NFW halo) with `integrate_galactic_orbits`.
   - `sim_core/scale_maps.py`: registered `galactic_neighborhood_v1`, `solar_system_log_v1`, and `linear_v1` mappings.
   - `sim_core/time_curves.py`: smooth C1 Star Clock rate interpolation and 8-point Gauss-Legendre per-frame integration.
   - `sim_core/spec_schema.py`: Pydantic v2 `FilmSpec` validator and `load_spec`.
   - `sim_core/bake.py`: Pass 1 CLI and `bake_film` writer producing checksummed `truth_frames.npz` and `truth_summary.json`.
3. **Gate A and Gate B1 verifiers (`verify/` on `phase1`):**
   - `verify/verify_spec.py`: Gate A `spec.yaml` + `SCRIPT.md` validator enforcing catalogue resolution, dataset attributions, scale disclosures, and channel hard fails 12 and 13 (`lint_text` banning em/en dashes, AI vocabulary, negative parallelisms, announcement openers, and figurative filler).
   - `verify/verify_truth.py`: Gate B1 `truth_frames.npz` + `truth_summary.json` verifier checking SHA-256 integrity, zero NaNs, monotonic time, conservation laws, and frame-0 star distance accuracy.
4. **Automated tests (`tests/` on `phase1`):**
   - `tests/test_sim_core.py` (7 tests), `tests/test_catalogues.py` (3 tests), and `tests/test_integrators.py` (3 tests).

## Blocked items

None. Phase 2 has not been started, as instructed.
