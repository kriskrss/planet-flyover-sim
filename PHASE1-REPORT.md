# Phase 0 and Phase 1 status report

**Date:** December 1, 2026
**Branch:** `phase0-setup` (branched from `main` at `df581b9`)
**Status:** Phase 0 exit gate **FAILED (blocked by Blender 5.3.0 hang)**. Phase 1 was **NOT STARTED** because Step 2 requires the Phase 0 exit gate to pass first.

## What was built

All non-Blender Phase 0 groundwork is complete and committed on branch `phase0-setup`:

1. **Git baseline and branch setup (`.gitignore`, `main`, `phase0-setup`):**
   - Created `.gitignore` excluding `.venv/`, caches, `films/*/out/`, and large binary data directories (`data/de421.bsp`, `data/hyg-repo/`, `data/hyg_v44.csv.gz`, `data/legacy/`, `data/textures/`, `data/soundfonts/`, `data/fonts/`).
   - Committed `pyproject.toml`, `uv.lock`, and `.gitignore` on `main`, then created feature branch `phase0-setup`.
2. **Approved rubrics in repo root:**
   - Copied `simulation-rubric.md` to `SIMULATION-RUBRIC.md`.
   - Copied `simulation-verification-rubric.md` to `SIMULATION-VERIFICATION.md`.
3. **HYG v4.4 star database (`data/hyg_v44.csv.gz`):**
   - `data/hyg-repo/data/hyg/CURRENT/hyg_v44.csv.gz` is a 133-byte Git LFS pointer because `git-lfs` is not installed on this Mac.
   - Downloaded the full `hyg_v44.csv.gz` archive directly from Codeberg (`https://codeberg.org/astronexus/hyg/media/branch/main/data/hyg/CURRENT/hyg_v44.csv.gz`).
   - Verified size (`13,636,362` bytes), SHA-256 (`00b349893b9a53106dd488d8371e8d2fa586043e500bb3cdb8bff3931682197d`, matching the Git LFS pointer), and line count (`119,615` lines: 1 header row plus 119,614 star rows starting with `Sol`).
4. **Textures (`data/textures/`):**
   - Copied all 14 texture files from `data/legacy/blender-prototype/textures/` into `data/textures/` (`2k_mercury.jpg`, `2k_venus_surface.jpg`, `2k_earth_daymap.jpg`, `2k_mars.jpg`, `2k_jupiter.jpg`, `2k_saturn.jpg`, `2k_saturn_ring_alpha.png`, `2k_uranus.jpg`, `2k_neptune.jpg`, `2k_sun.jpg`, `2k_sun_bright.jpg`, `2k_stars.jpg`, `galaxy_disk.png`, `galaxy_glow.png`).
5. **UprightPianoKW CC0 SoundFont (`data/soundfonts/`):**
   - Fetched `UprightPianoKW-SF2-20220221.7z` from FreePats (`https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SF2-20220221.7z`) and extracted it with `bsdtar`.
   - Saved `UprightPianoKW-20220221.sf2` (`57,377,848` bytes), `UprightPianoKW-cc0.txt` (`7,048` bytes), and `UprightPianoKW-readme.txt` (`896` bytes) in `data/soundfonts/`, then removed the `.7z` archive.
6. **Data credits and SHA-256 checksums:**
   - Wrote `data/SOURCES.md` with HYG v4.4 (`CC BY-SA 4.0`), JPL `de421.bsp` (public domain), fonts (`OFL 1.1`), textures, and SoundFont (`CC0 1.0`) credits.
   - Generated `data/checksums.sha256` covering all 20 pinned files (`de421.bsp`, `hyg_v44.csv.gz`, 3 fonts, 14 textures, and `UprightPianoKW-20220221.sf2`) and verified all 20 entries report `OK` via `shasum -a 256 -c checksums.sha256`.

## Phase 0 exit gate results

| Check | Outcome | Measured output |
|---|---|---|
| `blender --version` prints 5.x arm64 | **FAIL (HUNG)** | `/opt/homebrew/bin/blender` resolves to `/Applications/Blender.app/Contents/MacOS/Blender` (`Mach-O 64-bit executable arm64`, `210,043,328` bytes). Process `PID 22912` (`--version`) sat in `Ss+` state with `0:00.01` CPU and `32 KB` RSS and produced zero output before cancellation after ~84 seconds. |
| `uv run pytest` collects cleanly | **PASS (0 tests)** | `uv run pytest --collect-only` ran on Python `3.12.16` (`pytest 9.2.0`) and reported `collected 0 items in 0.01s` (exit code 5 because no test files exist before Phase 1). Core packages verified: `numpy 2.5.5`, `scipy 1.18.1`, `astropy 8.0.3`, `skyfield 1.55`, `pydantic 2.14.4`. `fluidsynth --version` prints `FluidSynth runtime version 2.6.3`. |
| 10-frame 1080x1920 EEVEE + Fog Glow benchmark (`BENCHMARK.md`, `< 20 s` with visible bloom) | **NOT RUN (BLOCKED)** | Blocked by the `blender --version` hang above. Per instructions, stopped without looping on Blender. |

## Phase 1 exit gate results

- **NOT RUN (BLOCKED):** Phase 1 (`sim_core/`, `verify/verify_spec.py`, `verify/verify_truth.py`, and `tests/`) was not started because Step 2 is gated on the Phase 0 exit gate passing.

## Blocked items and next step to unblock

1. **Primary blocker: Blender 5.3.0 hangs on launch in this non-interactive session.**
   - Observed state on macOS `27.2.1` (Build `26B131`, Apple M4 Max):
     - `codesign -dvv /Applications/Blender.app`: valid (`org.blenderfoundation.blender`, `Developer ID Application: Stichting Blender Foundation (68UA947AUU)`).
     - `spctl -a -vv /Applications/Blender.app`: `accepted`, `source=Notarized Developer ID`.
     - `xattr -r /Applications/Blender.app`: `com.apple.quarantine` is already absent (only `com.apple.macl` is present on `/Applications/Blender.app`).
     - Despite cleared quarantine and valid notarization, invoking `/Applications/Blender.app/Contents/MacOS/Blender --version` from this headless agent shell stalled immediately at `32 KB` RSS with no stdout or stderr.
   - **Action needed to unblock:** Open `/Applications/Blender.app` once interactively in the logged-in macOS GUI session (via Finder or GUI Terminal `open -a Blender`), let macOS complete its first-launch verification, quit Blender, and verify `blender --version` returns `Blender 5.3.0` cleanly in Terminal before resuming Phase 0 benchmark and Phase 1.
2. **Minor environment note (`git-lfs`):** `git-lfs` is not installed, so `data/hyg-repo/` contains 133-byte LFS pointers. `data/hyg_v44.csv.gz` has already been fetched directly and SHA-256 verified, so Phase 1 catalogue loading does not depend on `git-lfs`.
