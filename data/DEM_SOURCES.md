# DEM and outer-moon texture sources (Rig v4 F3.1, plan only)

No downloads yet. This note pins the intended sources so the fetch
tool lands against named products, not search results. Binaries stay
gitignored and reproducible through tools/bootstrap_data.py, with
SHA-256 lines in data/checksums.sha256 added at fetch time.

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
