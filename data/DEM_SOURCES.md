# DEM and outer-moon texture sources (Rig v4 F3.1, manifest Rig v5)

The product manifest and per-run status reporting live in
tools/bootstrap_data.py (DEM_PRODUCTS, dem_status). Fetch is not
landed: the product URLs are landing pages, not files. Direct
product file URLs, downloads, and SHA-256 lines in
data/checksums.sha256 at first verified fetch are deferred
(RIG-V5.md). Binaries stay gitignored under data/dem/ and
data/moons/. No binary enters git. A spec must not
claim a real surface map for a body whose binary bootstrap has not
verified.

## True altimetry normal maps

- Mars: NASA MGS MOLA global elevation model (PDS Geosciences Node,
  MGS MOLA MEGDR). Replaces the albedo-Sobel fake normal map.
- Mercury: NASA MESSENGER MLA/MDIS global DEM (PDS). Replaces the
  albedo-Sobel fake normal map.
- Venus: NASA Magellan global radar altimetry (PDS). New normal map.

Normal maps derive deterministically from the DEM grids: gradient to
tangent-space RGB, fixed vertical exaggeration recorded in the fetch
tool, 2048x1024 output to match the 2K planet pack.

## Outer-system moon pack, 2048x1024 global mosaics

NASA/JPL/USGS public-domain mosaics for Triton, Miranda, Ariel,
Umbriel, Titania, Oberon, Mimas, Dione, Rhea, Iapetus, and Vesta.
Each entry needs its exact PDS product id and retrieval date recorded
here before the binary is pinned. Until then, specs must not claim a
real surface map for these bodies.

## Pinned product manifest (Rig v5 Phase 3)

| Product | PDS / source identifier | Local path |
|---|---|---|
| Mars global DEM | MGS MOLA MEGDR, PDS Geosciences Node | data/dem/mars_mola.img |
| Mercury global DEM | MESSENGER MLA/MDIS global DEM, PDS Geosciences Node | data/dem/mercury_mdis.img |
| Venus global topography | Magellan global radar altimetry, PDS Geosciences Node | data/dem/venus_magellan.img |
| Moon global mosaic | LROC WAC global mosaic, USGS Astrogeology | data/moons/moon_wac.jpg |
| Europa global mosaic | Voyager/Galileo Europa mosaic, USGS Astrogeology | data/moons/europa_mosaic.jpg |
| Titan global mosaic | Cassini ISS Titan mosaic, USGS Astrogeology | data/moons/titan_mosaic.jpg |

Normal-map derivation stays deterministic: gradient to tangent-space
RGB at 2048x1024 with the vertical exaggeration recorded in the fetch
report. First fetch records the SHA-256 for pinning; later fetches
verify against data/checksums.sha256 and discard mismatches.
