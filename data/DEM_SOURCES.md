# DEM and USGS moon mosaic sources (Rig v6 Phase 3)

The pin record is `data/dem_manifest.json`; the fetch, verify, pin and
normal-derivation tool is `tools/fetch_dem.py`. Derived products are
2048x1024 only, about 25 MiB total (decision D7: no multi-GB raw DEM
downloads on the VM). Binaries are gitignored under `data/dem/` and
`data/moons/`; the manifest and this file are what git carries.

## Honest pin state

Every product starts UNPINNED (`pin.sha256: null`): no binary has been
fetched and verified yet, and no spec may claim a real surface map for
that body. Hashes are never written from memory or from a landing
page. The first fetch pins the real digest:

```
.venv/bin/python tools/fetch_dem.py status
.venv/bin/python tools/fetch_dem.py fetch --id mars_mola_normal_2k --pin --url <direct https product file URL>
.venv/bin/python tools/fetch_dem.py verify
```

`--url` must be the direct product file URL taken from the source
landing page in the manifest; landing pages are not product files and
are never fetched as if they were. Pinning records `pin.sha256`,
`pin.size_bytes`, `pin.download_url` and `pin.retrieved_on` in the
manifest. Later fetches stream to a `.part` file, abort past the
product `max_bytes` cap, verify SHA-256, and install only on a match;
a mismatch discards the download and leaves any existing file
untouched. Fetching an UNPINNED product without `--pin` is refused.

## Products

| Product | Kind | Source identifier | Local path | Slope gain |
|---|---|---|---|---|
| `mars_mola_normal_2k` | DEM normal | MGS MOLA MEGDR, PDS Geosciences Node | `data/dem/mars_mola_normal_2k.png` | 1.5 |
| `mercury_mdis_normal_2k` | DEM normal | MESSENGER MLA/MDIS global DEM, PDS Geosciences Node | `data/dem/mercury_mdis_normal_2k.png` | 1.5 |
| `venus_magellan_normal_2k` | DEM normal | Magellan global radar altimetry, PDS Geosciences Node | `data/dem/venus_magellan_normal_2k.png` | 2.0 |
| `moon_wac_2k` | Mosaic | LROC WAC global mosaic, USGS Astrogeology | `data/moons/moon_wac_2k.jpg` | none |
| `europa_mosaic_2k` | Mosaic | Voyager/Galileo Europa mosaic, USGS Astrogeology | `data/moons/europa_mosaic_2k.jpg` | none |
| `titan_mosaic_2k` | Mosaic | Cassini ISS Titan mosaic, USGS Astrogeology | `data/moons/titan_mosaic_2k.jpg` | none |

All sources are NASA/USGS public domain; per-product agency, product
identifier, landing URL and licence live in the manifest. The DEM
normals replace the albedo-gradient bump maps for Mars and Mercury
(disclosed as artistic shading in `data/SOURCES.md`) once pinned.

Outer-system moons beyond Europa and Titan (Triton, Miranda, Ariel,
Umbriel, Titania, Oberon, Mimas, Dione, Rhea, Iapetus, Vesta) are not
in the Phase 3 manifest. Each needs its exact PDS product id and a
pinned fetch before any spec may claim a real surface map for it.

## Slope gain disclosure

Slope gain is display exaggeration, not measured topography. The gain
multiplies the DEM height gradient before tangent-space encoding, so
rendered relief slopes read that many times steeper than the DEM
gradient per pixel: Mars 1.5x, Mercury 1.5x, Venus 2.0x. Each DEM
product carries the full disclosure sentence in the manifest
(`slope_gain_disclosure`), `tools/fetch_dem.py` returns it in every
fetch/derive report, and any film using a DEM normal cites the gain
from that record. There is no std-dev renormalisation hiding the
gain: gain 1.0 with heights in metres and true ground spacing per
pixel is the physical slope.

## Normal-map derivation

`height_to_normal_rgb` in `tools/fetch_dem.py` is pure NumPy and
deterministic: bilinear resample of the height grid to 2048x1024
(longitude wraps, latitude clamps), central-difference gradients,
tangent-space RGB in the OpenGL convention (+X right, +Y up, +Z out).
Flat terrain encodes as (128, 128, 255). DEM voids (non-finite
heights) are rejected; fill them before deriving.

```
.venv/bin/python tools/fetch_dem.py derive --id mars_mola_normal_2k --input mars_height.npy --meters-per-pixel <ground spacing>
```

## Manifest schema (version 1)

Top level: `schema_version`, `description`, `budget.max_total_bytes`
(26214400, about 25 MiB; the sum of product caps must fit), `products`.

Per product: `id` (unique), `body`, `kind` (`dem_normal` or
`mosaic`), `source` (`agency`, `product_id`, `landing_url`,
`license`), `local_path` (under gitignored `data/dem/` or
`data/moons/`), `width`/`height` (2048x1024), `max_bytes` (fetch
abort cap), `slope_gain` plus `slope_gain_disclosure` stating the
gain value (DEM normals only; mosaics carry null), and `pin`
(`sha256`, `size_bytes`, `download_url`, `retrieved_on`; all null
while UNPINNED, all set once pinned). `validate_manifest` in
`tools/fetch_dem.py` enforces the schema; `tests/test_phase3_dem_v6.py`
covers it with mocked fetches, no downloads.
