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
14 original texture files copied from `data/legacy/blender-prototype/textures/`:
- Planetary and Sun 2K maps (`2k_mercury.jpg`, `2k_venus_surface.jpg`, `2k_earth_daymap.jpg`, `2k_mars.jpg`, `2k_jupiter.jpg`, `2k_saturn.jpg`, `2k_saturn_ring_alpha.png`, `2k_uranus.jpg`, `2k_neptune.jpg`, `2k_sun.jpg`, `2k_sun_bright.jpg`, `2k_stars.jpg`): NASA public media and Solar System Scope (CC BY 4.0 / public domain).
- Procedural galaxy maps (`galaxy_disk.png`, `galaxy_glow.png`): Planet Flyover prototype assets from `make_galaxy_texture.py`.

### Phase 1 B2 Hero Moon, Cloud-Deck, Normal-Relief, and Ring Texture Pack (Dec 2026)
Generated and verified by `tools/fetch_b2_textures.py` (all 2K maps normalized to `2048x1024`, ring strips `2048x64` RGBA):
- `2k_moon.jpg`: Solar System Scope / NASA LRO global lunar color map (CC BY 4.0 / public domain).
- `2k_moon_normal.png`: Tangent-space normal map derived from NASA Goddard SVS LRO LOLA global elevation DEM (`ldem_4.tif`, public domain).
- `2k_venus_atmosphere.jpg`: Solar System Scope / NASA Pioneer/Mariner Venus cloud-deck map (CC BY 4.0 / public domain).
- `2k_earth_clouds.jpg`, `2k_earth_nightmap.jpg`, `2k_earth_specular_map.png`, `2k_earth_normal_map.png`: Solar System Scope / NASA Blue Marble & Black Marble maps (CC BY 4.0 / public domain).
- `2k_io.jpg`, `2k_europa.jpg`, `2k_callisto.jpg`: NASA JPL / USGS Galileo & Voyager global mosaics (`Io_from_Galileo_and_Voyager_missions.jpg`, `Europa_Voyager_GalileoSSI_global_mosaic.jpg`, `Callisto_USGS_global_small.jpg`, public domain via Wikimedia Commons).
- `2k_ganymede.jpg`: Global cylindrical mosaic of Ganymede derived from Galileo/Voyager imagery (`Map_of_Ganymede_by_Bjorn_Jonsson.jpg`, public domain via Wikimedia Commons).
- `2k_titan.jpg`: Cassini ISS/VIMS global surface map (`PIA22770-SaturnMoon-Titan-Surface-20181206.jpg`, NASA/JPL-Caltech, public domain) tinted with Cassini natural-color orange atmospheric haze.
- `2k_enceladus.jpg`: Cassini ISS global mosaic (`PIA08417` / `Enceladus_June_2008_PIA08417_moon_only.jpg`, NASA/JPL/SSI, public domain).
- `2k_phobos.jpg`: USGS Astrogeology Phobos global mosaic (`USGS-Phobos-MarsMoon-Map.png`, NASA/Viking/Mars Express/USGS, public domain).
- `2k_pluto.jpg`, `2k_charon.jpg`: New Horizons LORRI/MVIC global mosaics (`Pluto_color_mapmosaic.jpg`, `Charon_map_iau1803c.jpg`, NASA/JHUAPL/SwRI, public domain).
- `2k_ceres.jpg`: Dawn Framing Camera global mosaic (`PIA19606-Ceres-Dawn-GlobalMap-Unannotated-20150728.jpg`, NASA/JPL-Caltech/UCLA/MPS/DLR/IDA, public domain).
- `2k_mars_normal.png`, `2k_mercury_normal.png`: **Disclosure (Brief 49, Fix #1):** these are NOT altimetry-derived normal maps. Both are luminance-gradient bump maps computed by `tools/fetch_b2_textures.py` (`_build_normal_from_albedo`) from the 2K RGB albedo JPEGs (`2k_mars.jpg`, `2k_mercury.jpg`): Sobel-style gradients of albedo brightness, so dark albedo plains (e.g. Syrtis Major) read as depressions. They are not built from NASA MOLA (Mars) or MESSENGER (Mercury) DEM rasters, unlike `2k_moon_normal.png`, which is genuinely DEM-derived. Treat Mars/Mercury relief from these maps as artistic shading only, never as measured topography.
- `2k_saturn_ring_radial.png`, `2k_uranus_ring_radial.png`: High-resolution radial optical-depth and color strips (`2048x64` RGBA) synthesized from published Cassini/Voyager radial ring boundaries (`C/B/Cassini/A/Encke/Keeler/F` for Saturn across `1.20-2.35 R_S`; `6/5/4/alpha/beta/eta/gamma/delta/lambda/epsilon` for Uranus across `1.60-2.15 R_U`).

## 5. SoundFont (`data/soundfonts/`)
- **Local file:** `data/soundfonts/UprightPianoKW-20220221.sf2` (57,377,848 bytes)
- **Version:** 2022-02-21
- **Source:** FreePats project (`https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html#UprightKW`)
- **License:** Creative Commons CC0 1.0 Universal (Public Domain dedication, `data/soundfonts/UprightPianoKW-cc0.txt`)

## 6. Phase 2 B1 Extended Ephemerides, Catalogues, and Binary Cache (Dec 2026)
Retrieved and pinned on `2026-12-06` via `tools/pin_catalogue_record.py`:
- **JPL DE440s (`data/de440s.bsp`):** Short-span Solar System ephemeris kernel covering `1849 to 2150` from `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp` (public domain, NASA/JPL).
- **JPL Planetary Satellite Mean Elements (`data/jpl_satellites_v1.npz`):** Mean orbital elements & physical parameters for Earth, Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto satellites from `https://ssd.jpl.nasa.gov/sats/elem/sep.html` and `https://ssd.jpl.nasa.gov/sats/phys_par/` (NASA/JPL Solar System Dynamics).
- **JPL Small-Body Database (`data/jpl_sbdb_pinned.json`):** Osculating orbital elements for `469219 Kamo'oalewa`, `99942 Apophis`, `16 Psyche`, `1 Ceres`, `4 Vesta`, and `1P/Halley` from `https://ssd-api.jpl.nasa.gov/sbdb.api` (NASA/JPL).
- **NASA Exoplanet Archive (`data/exoplanets_pinned.npz`):** Confirmed composite parameters (`pscomppars`) for `HD 20782 b`, `WD 1856+534 b`, `PSR B1257+12 b/c/d`, `Proxima Cen b`, `TRAPPIST-1 e`, `51 Peg b`, and `HD 80606 b` from `https://exoplanetarchive.ipac.caltech.edu/TAP/sync` (NASA Exoplanet Archive / Caltech IPAC).
- **Visual Binary Star Orbits (`data/binaries_pinned.json`):** Peer-reviewed orbital and mass elements for `Alpha Centauri AB` (Kervella et al. 2016; Akeson et al. 2021), `Sirius AB` (Bond et al. 2017), `Procyon AB` (Bond et al. 2015), and `61 Cygni AB` (Kervella et al. 2008; Izmailov 2019).
- **AT-HYG v3.2 + Gaia DR3 6D Star Cache (`data/stars_6d_cache.npz` & `data/hyg-repo/data/athyg_v3/hyglike_from_athyg_v32.csv.gz`):** Pre-compiled binary cache of all 119,614 `HYG v4.4` records plus `< 50 pc` `AT-HYG v3.2` / `Gaia DR3` astrometry & radial-velocity cross-match (SHA-256 verified against Codeberg LFS OID `7f8b81fcbd1208756bb2b5ae4cb91e62b102f73b3887d15e05614e94099ba883`).

- **Cosmic structures (`data/cosmic_structures_pinned.json`, Rig v3 Phase 3):** Heliopause and termination shock (Voyager 1 and 2 crossings), Radcliffe Wave (Alves et al. 2020), Fermi Bubbles (Su, Slatyer and Finkbeiner 2010), eROSITA bubbles (Predehl et al. 2020), Local Group galaxies (NED, McConnachie 2012), Laniakea (Tully et al. 2014). Per-record citations inside the file.
- **Scale ladders (`data/scale_ladders_pinned.json`, Rig v3 Phase 4):** Galaxy, black hole, and star sizes and masses with per-record citations inside the file. Range values stay ranges. IC 1101 core and halo recorded separately. TON 618 mass recorded as 40 to 66 billion Suns.
- **Galaxy disk texture checksum repair (Rig v3 Phase 1, Dec 15, 2026):** pinned hash updated to the file the rig actually ships, generated deterministically by `tools/paint_galaxy.py` (rng seed 710). The old pinned hash matched no file on disk.
- `horizons_pinned/voyager1_escape.json` and `horizons_pinned/voyager2_escape.json` (Rig v7 Phase 3): NASA JPL Horizons Sun-centred ecliptic J2000 state vectors at 2026-01-01 TDB for Voyager 1 (-31, Voyager_1_ST+refit2022_m) and Voyager 2 (-32, Voyager_2_ST+refit2022_m), fetched 2026-12-18 with `tools/pin_object.py --horizons-escape -31 --name "Voyager 1" --solution Voyager_1_ST+refit2022_m` (and -32 for Voyager 2). The two escape records are tracked in git as the exception to the `data/horizons_pinned/` ignore rule: the proof spec and its tests read them on a fresh clone. Hyperbolic excess velocity derived from the pinned state in `sim_core/galactic_probes.py`. Per-record citation and source URL inside each file.
- **Orbits of Saturn's moons (`data/saturn_moons_pinned.json`, Dec 24, 2026):** mean orbits of 292 moons from `https://ssd.jpl.nasa.gov/sats/elem/` (NASA/JPL Solar System Dynamics), turned into one frame by `tools/pin_saturn_moons.py`. The confirmed total of 293 is from `https://ssd.jpl.nasa.gov/sats/discovery.html` and `https://science.nasa.gov/saturn/moons/`; one moon has no published orbit in the table yet.
- **The Milky Way's warp and wave (`sim_core/rippling_galaxy.py`, Dec 24, 2026):** warp from Zhou et al. 2025 (`https://arxiv.org/abs/2507.06494`); wave from Poggio et al. 2025, A&A 699 (`https://arxiv.org/abs/2407.18659`). The wave's length is that paper's lower limit and its speed comes from its toy model.
- **Real paths of Voyager 1 and the planets (`data/solar_paths_pinned.json`, Dec 24, 2026):** Sun-centred places and speeds from NASA/JPL Horizons (`https://ssd.jpl.nasa.gov/api/horizons.api`, target -31, solution Voyager_1_ST+refit2022_m, and planets 399, 4, 5, 6, 7, 8), fetched by `tools/pin_solar_paths.py`. JPL calls the part before 1981 a rough, mission-design path. Checks: closest to Jupiter on 5 March 1979 and Saturn on 12 November 1980, 121.6 AU on 25 August 2012, and one light-day from Earth at the minute NASA gives, 18 November 2026 10:16 UTC (`https://science.nasa.gov/mission/voyager/where-are-voyager-1-and-voyager-2-now/`).
- **Proxima Centauri (in `films/voyagers-escape/spec.yaml`):** 4.2465 light-years, from the Gaia DR4 parallax of 768.064 milliarcseconds, as given at `https://en.wikipedia.org/wiki/Proxima_Centauri`. Its direction agrees with the pinned HYG catalogue.
- **The Sun's bubble and the Oort cloud:** crossing on 25 August 2012 (`https://www.jpl.nasa.gov/news/nasa-spacecraft-embarks-on-historic-journey-into-interstellar-space`); 121.6 AU from the Horizons path on that date, matching Stone et al. 2013. Shape still an open question (`https://www.nasa.gov/solar-system/uncovering-our-solar-systems-shape/`). Oort cloud inner edge 2,000 to 5,000 AU, outer edge 10,000 to 100,000 AU (`https://science.nasa.gov/solar-system/oort-cloud/facts/`).
- **Earth at night and by day (`data/textures/`, not in git, Dec 24, 2026):** for `earth_laps` films. Both are NASA Earth Observatory pictures, public domain, credit "NASA Earth Observatory". Download each and save it under the name given:
  - `nasa_black_marble_2016_3km.jpg` (13500 x 6750, 8 MB, sha256 `230aac448ae68c358be433dd518888cccb3a85ccf66f7b44326441c324ad6725`): `https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg`
  - `nasa_blue_marble_2004_08_21600.jpg` (21600 x 10800, 27 MB, sha256 `05d984f723776f3d44fc473cc3d9eb67a48c425e82a56d7133e3761b2e231e86`): `https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/august/world.topo.bathy.200408.3x21600x10800.jpg`
- **Jupiter's Trojan asteroids (`data/jupiter_trojans.json`, Dec 24, 2026):** name, epoch, orbit and brightness of 17,009 objects of class TJN, from the NASA/JPL Small-Body Database query API, sha256 `bb400f3372091bcc02d316c29f121f430effea139f3c62a2a05708e094659649`: `https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=full_name,epoch,a,e,i,om,w,ma,H&sb-class=TJN`. The list grows, so a later download will differ.
- **Real galaxies around us (`data/local-only/2mrs/`, never in git, Dec 24, 2026):** the 2MASS Redshift Survey, catalogue version 2.4 (Huchra et al. 2012, ApJS 199, 26), 43,533 galaxies, for `cosmic_web` films. **Its owners ask that the files are not passed on, so never commit them, or tables made from them.** Download `http://tdc-www.harvard.edu/2mrs/2mrs_v240.tgz` (39,501,956 bytes, sha256 `bdcde897dc888e3ecc4123064de47dd15e8d7a7f3fc714d1f379bdde8b70042d`) and unpack it into `data/local-only/2mrs/raw/`. Credit the survey in the post.
