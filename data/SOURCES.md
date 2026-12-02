# Simulation base data sources and credits

All read-only catalogues, ephemerides, fonts, textures, and sound banks under `data/` are pinned and checksummed in `data/checksums.sha256`.

## 1. HYG Star Database v4.4
- **Local file:** `data/hyg_v44.csv.gz` (13,636,362 bytes; 119,614 star records plus header row)
- **Version:** v4.4 (July 12, 2026), pinned from `data/hyg-repo/data/hyg/CURRENT/hyg_v44.csv.gz`
- **Source:** https://codeberg.org/astronexus/hyg
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- **Required description credit:** `Star data: HYG Database (Astronexus), CC BY-SA 4.0.`
- **Fetch note:** Because `git-lfs` is not installed on this machine, `data/hyg-repo/data/hyg/CURRENT/hyg_v44.csv.gz` is a 133-byte Git LFS pointer. The full gzip CSV archive was fetched directly from Codeberg's media endpoint and verified against the LFS SHA-256 OID (`00b349893b9a53106dd488d8371e8d2fa586043e500bb3cdb8bff3931682197d`).

## 2. JPL Development Ephemeris DE421
- **Local file:** `data/de421.bsp` (16,788,480 bytes)
- **Source:** NASA Jet Propulsion Laboratory (NAIF / JPL Solar System Dynamics)
- **License:** Public domain (US Government work, NASA/JPL)
- **Required description credit:** `Ephemerides: NASA JPL.`

## 3. Fonts (`data/fonts/`)
- **`Play-Regular.ttf`** (199,020 bytes) and **`Play-Bold.ttf`** (210,704 bytes): Play typeface by Jonas Hecksher, SIL Open Font License 1.1.
- **`JetBrainsMono-Medium.ttf`** (187,208 bytes): JetBrains Mono variable font saved under this filename, by JetBrains, SIL Open Font License 1.1.

## 4. Textures (`data/textures/`)
14 texture files copied from `data/legacy/blender-prototype/textures/`:
- Planetary and Sun 2K maps (`2k_mercury.jpg`, `2k_venus_surface.jpg`, `2k_earth_daymap.jpg`, `2k_mars.jpg`, `2k_jupiter.jpg`, `2k_saturn.jpg`, `2k_saturn_ring_alpha.png`, `2k_uranus.jpg`, `2k_neptune.jpg`, `2k_sun.jpg`, `2k_sun_bright.jpg`, `2k_stars.jpg`): NASA public media and Solar System Scope (CC BY 4.0 / public domain).
- Procedural galaxy maps (`galaxy_disk.png`, `galaxy_glow.png`): Planet Flyover prototype assets from `make_galaxy_texture.py`.

## 5. SoundFont (`data/soundfonts/`)
- **Local file:** `data/soundfonts/UprightPianoKW-20220221.sf2` (57,377,848 bytes)
- **Version:** 2022-02-21
- **Source:** FreePats project (`https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html#UprightKW`)
- **License:** Creative Commons CC0 1.0 Universal (Public Domain dedication, `data/soundfonts/UprightPianoKW-cc0.txt`)
