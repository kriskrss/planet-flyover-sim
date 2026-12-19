# DEM and USGS moon mosaic sources (Rig v6 Phase 3)

The pin record is `data/dem_manifest.json`; the fetch, verify, pin and
normal-derivation tool is `tools/fetch_dem.py`. Derived products are
2048x1024 only, about 25 MiB total (decision D7: no multi-GB raw DEM
downloads on the VM). Binaries are gitignored under `data/dem/` and
`data/moons/`; the manifest and this file are what git carries.

## Honest pin state

Every product was pinned Dec 18, 2026 by Mac derive-mac
(see RIG-V7.md Phase 5); before that every product was
UNPINNED (`pin.sha256: null`, and `pin.download_url`,
`pin.size_bytes`, `pin.retrieved_on` all null): no binary has been
fetched and verified yet, and no spec may claim a real surface map
for that body. Hashes are never written from memory or from a
landing page.

Real direct product files were located Dec 16, 2026 from the USGS
Astropedia catalogue pages (each product's `source.landing_url` in
the manifest is now that exact product page, and
`source.direct_product_url` is the catalogue's direct GeoTIFF).
None of them can be pinned as-is: every direct file is larger than
the product's 4 MiB derived-product cap (catalogue sizes below, as
listed by Astropedia, not measured here) and none is a 2048x1024
PNG normal map or JPG mosaic. Passing a direct GeoTIFF URL to
`fetch --pin` would abort at the cap and, if the cap were raised,
would install a GeoTIFF under a `.png`/`.jpg` name. Do not do that.
Each product records this in its `unpinned_reason` field.

Pinning waits on an offline derive step: download the direct file
(on the Mac; the VM's egress to planetarymaps.usgs.gov returned
403 on HEAD and ranged GET on Dec 16, 2026), derive or downsample
the 2048x1024 product, then record that derived file's real
SHA-256, size, source URL and date in the manifest. Rig v7 Phase 1
(Dec 18, 2026) built that tool as `tools/fetch_dem.py derive-mac`;
until it has actually run on the Mac, the honest state stays
UNPINNED and `make verify-data` prints it on every run via
`tools/fetch_dem.py status` (schema validation plus pin state;
UNPINNED is reported, not hidden, and does not fail the build).

## derive-mac (Rig v7 Phase 1)

Run on the Mac, where the USGS egress works and multi-GB sources
are acceptable. `derive-mac` never downloads implicitly: either
pass `--source-file` for a GeoTIFF already on disk, or opt in with
`--download-source` (sources over 512 MiB also need
`--allow-large-source`). It decimates the source to 2048x1024
(windowed average via rasterio when present, else tifffile memmap
block-mean, else Pillow), derives the normal map for DEM products
with the body's true ground spacing and the disclosed slope gain,
or percentile-stretches mosaics to a capped JPEG, verifies the
written bytes decode at 2048x1024 under the product cap, installs
atomically, and pins the derived file in the manifest with full
provenance under `pin.derived` (source URL, source SHA-256, tool,
dimensions). `validate_manifest` accepts a derived pin only with
that provenance and rejects an UNPINNED product that lacks an
`unpinned_reason` and a direct source URL.

```
.venv/bin/python tools/fetch_dem.py derive-mac --dry-run
.venv/bin/python tools/fetch_dem.py derive-mac --id titan_mosaic_2k --download-source
.venv/bin/python tools/fetch_dem.py derive-mac --id mars_mola_normal_2k --source-file /tmp/Mars_MGS_MOLA_DEM_mosaic_global_463m.tif
.venv/bin/python tools/fetch_dem.py status
.venv/bin/python tools/fetch_dem.py verify
```

As of Dec 18, 2026 derive-mac has only run `--dry-run` on the VM
(all six products listed UNPINNED with their direct URLs) plus a
synthetic-TIFF unit test. No product is pinned yet.

Source fetch commands (Mac, one per product; these download the
catalogue GeoTIFF for derivation, they do not pin anything):

```
curl -L -o /tmp/Mars_MGS_MOLA_DEM_mosaic_global_463m.tif https://planetarymaps.usgs.gov/mosaic/Mars_MGS_MOLA_DEM_mosaic_global_463m.tif
curl -L -o /tmp/Mercury_Messenger_USGS_DEM_Global_665m_v2.tif https://planetarymaps.usgs.gov/mosaic/Mercury_Messenger_USGS_DEM_Global_665m_v2.tif
curl -L -o /tmp/Venus_Magellan_Topography_Global_4641m_v02.tif https://planetarymaps.usgs.gov/mosaic/Venus_Magellan_Topography_Global_4641m_v02.tif
curl -L -o /tmp/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif https://planetarymaps.usgs.gov/mosaic/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif
curl -L -o /tmp/Europa_Voyager_GalileoSSI_global_mosaic_500m.tif https://planetarymaps.usgs.gov/mosaic/Europa_Voyager_GalileoSSI_global_mosaic_500m.tif
curl -L -o /tmp/Titan_ISS_P19658_Mosaic_Global_4km.tif https://planetarymaps.usgs.gov/mosaic/Titan_ISS_P19658_Mosaic_Global_4km.tif
.venv/bin/python tools/fetch_dem.py status
.venv/bin/python tools/fetch_dem.py verify   # fails until every product is PINNED_OK
```

Once a derived 2048x1024 file is hosted at a direct https URL at
or under the cap, the first fetch pins it:

```
.venv/bin/python tools/fetch_dem.py fetch --id mars_mola_normal_2k --pin --url <direct https derived-product URL>
```

Pinning records `pin.sha256`, `pin.size_bytes`, `pin.download_url`
and `pin.retrieved_on` in the manifest. Later fetches stream to a
`.part` file, abort past the product `max_bytes` cap, verify
SHA-256, and install only on a match; a mismatch discards the
download and leaves any existing file untouched. Fetching an
UNPINNED product without `--pin` is refused.

## Products

| Product | Kind | Source product (USGS Astropedia) | Direct file | Catalogue size | Local path | Slope gain |
|---|---|---|---|---|---|---|
| `mars_mola_normal_2k` | DEM normal | Mars MGS MOLA DEM 463m | `Mars_MGS_MOLA_DEM_mosaic_global_463m.tif` | 2 GB | `data/dem/mars_mola_normal_2k.png` | 1.5 |
| `mercury_mdis_normal_2k` | DEM normal | Mercury MESSENGER Global DEM 665m v2 | `Mercury_Messenger_USGS_DEM_Global_665m_v2.tif` | 506 MB | `data/dem/mercury_mdis_normal_2k.png` | 1.5 |
| `venus_magellan_normal_2k` | DEM normal | Venus Magellan Global Topography 4641m v02 | `Venus_Magellan_Topography_Global_4641m_v02.tif` | 65 MB | `data/dem/venus_magellan_normal_2k.png` | 2.0 |
| `moon_wac_2k` | Mosaic | Moon LRO LROC WAC Global Morphology Mosaic 100m | `Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif` | 5.5 GB | `data/moons/moon_wac_2k.jpg` | none |
| `europa_mosaic_2k` | Mosaic | Europa Voyager-Galileo SSI Global Mosaic 500m | `Europa_Voyager_GalileoSSI_global_mosaic_500m.tif` | 184 MB | `data/moons/europa_mosaic_2k.jpg` | none |
| `titan_mosaic_2k` | Mosaic | Titan Cassini ISS Global Mosaic 4005m | `Titan_ISS_P19658_Mosaic_Global_4km.tif` | 7.8 MB | `data/moons/titan_mosaic_2k.jpg` | none |

Direct file URLs are `https://planetarymaps.usgs.gov/mosaic/<file>`
and are recorded per product as `source.direct_product_url`;
catalogue sizes are recorded as `source.catalogue_file_size`.
All sources are NASA/USGS public domain; per-product agency,
product identifier, landing URL and licence live in the manifest.
The DEM normals replace the albedo-gradient bump maps for Mars and
Mercury (disclosed as artistic shading in `data/SOURCES.md`) once
pinned. Titan's 7.8 MB direct file is the closest to the cap and
still nearly twice it, at about 4037x2018 px, so it also needs the
derive/downsample step.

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
`license`, plus `direct_product_url`, `direct_product_format` and
`catalogue_file_size` for the catalogue direct file, which is a
derivation source, never the pinned product), `unpinned_reason`
(why the pin is still null; removed or updated when pinned),
`local_path` (under gitignored `data/dem/` or
`data/moons/`), `width`/`height` (2048x1024), `max_bytes` (fetch
abort cap), `slope_gain` plus `slope_gain_disclosure` stating the
gain value (DEM normals only; mosaics carry null), and `pin`
(`sha256`, `size_bytes`, `download_url`, `retrieved_on`; all null
while UNPINNED, all set once pinned). `validate_manifest` in
`tools/fetch_dem.py` enforces the schema; `tests/test_phase3_dem_v6.py`
covers it with mocked fetches, no downloads.
