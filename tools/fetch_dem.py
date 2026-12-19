"""Pinned DEM / USGS mosaic fetch tooling (Rig v6 Phase 3, part A).

Source of truth is ``data/dem_manifest.json``: 2048x1024 derived
products only (DEM tangent-space normal maps for Mars, Mercury, Venus;
USGS global mosaics for Moon, Europa, Titan), about 25 MiB total,
binaries gitignored under ``data/dem/`` and ``data/moons/``.

Pin discipline (no invented hashes, no multi-GB raw downloads):

- A product whose ``pin.sha256`` is null is UNPINNED. Nothing has been
  fetched or verified for it, and no spec may claim a real surface map
  for that body.
- ``fetch`` on a pinned product streams to a ``.part`` file, aborts
  past the product ``max_bytes`` cap, verifies SHA-256, and only then
  installs. A mismatch deletes the download and leaves any existing
  file untouched.
- ``fetch --pin`` is the explicit first-fetch path for an UNPINNED
  product: it records the verified digest, size, direct download URL
  and retrieval date back into the manifest. A direct product file URL
  must be supplied (``--url``) or already recorded; landing pages are
  never fetched as if they were product files.

Normal-map derivation is pure NumPy: height grid -> tangent-space RGB
(OpenGL convention, +X right, +Y up, +Z out), longitude seam wrapped,
poles edge-clamped. The slope gain multiplies height gradients before
encoding and is disclosed per product in the manifest; it is display
exaggeration, not measured topography.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data" / "dem_manifest.json"
SCHEMA_VERSION = 1
EXPECTED_WIDTH = 2048
EXPECTED_HEIGHT = 1024
MAX_TOTAL_BYTES = 25 * 1024 * 1024  # D7: about 25 MiB of derived 2K products
_KINDS = ("dem_normal", "mosaic")
_LOCAL_PREFIXES = ("data/dem/", "data/moons/")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UA = {"User-Agent": "PlanetFlyoverSim/6.0 (DEM pin fetcher; contact@planetflyover.local)"}


class ManifestError(ValueError):
    """Manifest does not satisfy the Phase 3 schema."""


class FetchError(RuntimeError):
    """Fetch refused or failed; nothing was installed."""


class ChecksumMismatch(FetchError):
    """Downloaded bytes do not match the pinned SHA-256."""


# ---------------------------------------------------------------- manifest

def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict:
    """Load and validate the manifest; raise ManifestError if invalid."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_manifest(manifest)
    if errors:
        raise ManifestError("; ".join(errors))
    return manifest


def validate_manifest(manifest: dict) -> list[str]:
    """Return schema errors (empty list = valid). Pure, no I/O."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    budget = manifest.get("budget") or {}
    if budget.get("max_total_bytes") != MAX_TOTAL_BYTES:
        errors.append(f"budget.max_total_bytes must be {MAX_TOTAL_BYTES} (about 25 MiB)")
    products = manifest.get("products")
    if not isinstance(products, list) or not products:
        return errors + ["products must be a non-empty list"]

    seen_ids: set[str] = set()
    total_cap = 0
    for i, prod in enumerate(products):
        where = f"products[{i}]"
        if not isinstance(prod, dict):
            errors.append(f"{where} must be an object")
            continue
        pid = prod.get("id")
        if not pid or not isinstance(pid, str):
            errors.append(f"{where}.id is required")
            pid = where
        elif pid in seen_ids:
            errors.append(f"duplicate product id {pid!r}")
        seen_ids.add(str(pid))
        where = f"product {pid!r}"

        kind = prod.get("kind")
        if kind not in _KINDS:
            errors.append(f"{where}: kind must be one of {_KINDS}")
        if not prod.get("body"):
            errors.append(f"{where}: body is required")
        if (prod.get("width"), prod.get("height")) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
            errors.append(
                f"{where}: derived products are {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
                f"got {prod.get('width')}x{prod.get('height')}")
        local = prod.get("local_path") or ""
        if not local.startswith(_LOCAL_PREFIXES) or ".." in Path(local).parts:
            errors.append(f"{where}: local_path must live under {_LOCAL_PREFIXES} (gitignored)")
        max_bytes = prod.get("max_bytes")
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            errors.append(f"{where}: max_bytes must be a positive int cap")
        else:
            total_cap += max_bytes

        source = prod.get("source") or {}
        for field in ("agency", "product_id", "landing_url", "license"):
            if not source.get(field):
                errors.append(f"{where}: source.{field} is required")
        if source.get("landing_url") and not str(source["landing_url"]).startswith("https://"):
            errors.append(f"{where}: source.landing_url must be https")

        gain = prod.get("slope_gain")
        disclosure = prod.get("slope_gain_disclosure")
        if kind == "dem_normal":
            if not isinstance(gain, (int, float)) or isinstance(gain, bool) or gain <= 0:
                errors.append(f"{where}: dem_normal needs a positive slope_gain")
            elif not disclosure or f"{gain:g}" not in str(disclosure):
                errors.append(
                    f"{where}: slope_gain_disclosure must state the gain value {gain:g}")
        elif kind == "mosaic" and gain is not None:
            errors.append(f"{where}: mosaics carry no slope_gain (got {gain!r})")

        pin = prod.get("pin")
        if not isinstance(pin, dict):
            errors.append(f"{where}: pin object is required")
            continue
        sha = pin.get("sha256")
        if sha is not None and not _SHA256_RE.match(str(sha)):
            errors.append(f"{where}: pin.sha256 must be null (UNPINNED) or 64 lowercase hex")
        if sha is None:
            if any(pin.get(k) is not None
                   for k in ("size_bytes", "retrieved_on", "derived")):
                errors.append(f"{where}: UNPINNED product must not record size/date as if fetched")
            # Honest UNPINNED: the manifest must say why, and name
            # the real catalogue source a derive-mac run would use.
            if not prod.get("unpinned_reason"):
                errors.append(
                    f"{where}: UNPINNED product needs unpinned_reason "
                    "(no silent unpinned state)")
            direct = source.get("direct_product_url")
            if not direct or not str(direct).startswith("https://"):
                errors.append(
                    f"{where}: UNPINNED product needs https "
                    "source.direct_product_url for derive-mac")
        if sha is not None:
            if not isinstance(pin.get("size_bytes"), int) or pin["size_bytes"] <= 0:
                errors.append(f"{where}: pinned product needs positive pin.size_bytes")
            elif isinstance(max_bytes, int) and pin["size_bytes"] > max_bytes:
                errors.append(f"{where}: pinned size exceeds max_bytes cap")
            if not pin.get("retrieved_on"):
                errors.append(f"{where}: pinned product needs pin.retrieved_on")
            derived = pin.get("derived")
            if derived is not None:
                # Derived pin (derive-mac): the pinned bytes were
                # produced locally from the catalogue source, so
                # provenance is the source record, not a download
                # URL for bytes nobody hosts.
                if not isinstance(derived, dict):
                    errors.append(f"{where}: pin.derived must be an object")
                else:
                    src_url = derived.get("source_url")
                    if not src_url or not str(src_url).startswith("https://"):
                        errors.append(
                            f"{where}: derived pin needs https "
                            "pin.derived.source_url")
                    src_sha = derived.get("source_sha256")
                    if src_sha is not None and not _SHA256_RE.match(str(src_sha)):
                        errors.append(
                            f"{where}: pin.derived.source_sha256 must "
                            "be 64 lowercase hex or null")
                    if not derived.get("tool"):
                        errors.append(
                            f"{where}: derived pin needs pin.derived.tool")
                    if (derived.get("width"), derived.get("height")) != (
                            EXPECTED_WIDTH, EXPECTED_HEIGHT):
                        errors.append(
                            f"{where}: derived pin must record "
                            f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT} output")
            else:
                url = pin.get("download_url")
                if not url or not str(url).startswith("https://"):
                    errors.append(f"{where}: pinned product needs an https pin.download_url")

    if total_cap > MAX_TOTAL_BYTES:
        errors.append(
            f"sum of max_bytes caps {total_cap} exceeds the about-25-MiB budget "
            f"{MAX_TOTAL_BYTES}")
    return errors


def get_product(manifest: dict, product_id: str) -> dict:
    for prod in manifest["products"]:
        if prod["id"] == product_id:
            return prod
    raise ManifestError(
        f"unknown product {product_id!r}; known: "
        + ", ".join(p["id"] for p in manifest["products"]))


def slope_gain_disclosure(product: dict) -> dict | None:
    """Disclosure record for a DEM normal product (None for mosaics).

    This is the record a fetch report / film SCRIPT cites so the relief
    exaggeration is never presented as measured slope.
    """
    if product.get("kind") != "dem_normal":
        return None
    gain = float(product["slope_gain"])
    return {
        "product_id": product["id"],
        "body": product["body"],
        "slope_gain": gain,
        "convention": "tangent-space RGB, OpenGL (+X right, +Y up, +Z out), "
                      "longitude seam wrapped, poles edge-clamped",
        "text": product["slope_gain_disclosure"],
    }


# ------------------------------------------------------------------ hashing

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def product_status(product: dict, root: str | Path = REPO_ROOT) -> dict:
    """UNPINNED / PINNED_MISSING / PINNED_OK / PINNED_MISMATCH for one product."""
    target = Path(root) / product["local_path"]
    expected = (product.get("pin") or {}).get("sha256")
    if expected is None:
        status = "UNPINNED"
    elif not target.exists():
        status = "PINNED_MISSING"
    elif sha256_file(target) == expected:
        status = "PINNED_OK"
    else:
        status = "PINNED_MISMATCH"
    return {"id": product["id"], "body": product["body"], "kind": product["kind"],
            "local_path": product["local_path"], "status": status,
            "sha256": sha256_file(target) if target.exists() else None,
            "pinned_sha256": expected,
            "slope_gain": product.get("slope_gain")}


def manifest_status(manifest: dict, root: str | Path = REPO_ROOT) -> list[dict]:
    return [product_status(p, root) for p in manifest["products"]]


# ------------------------------------------------------------- normal maps

def resize_height_bilinear(height: np.ndarray, out_height: int,
                           out_width: int) -> np.ndarray:
    """Bilinear-resample a height grid to (out_height, out_width), pure NumPy.

    Longitude (columns) wraps so the seam stays continuous; latitude
    (rows) clamps at the poles.
    """
    h = _as_height_grid(height)
    if out_height <= 0 or out_width <= 0:
        raise ValueError("output dimensions must be positive")
    in_h, in_w = h.shape
    ys = (np.arange(out_height) + 0.5) * (in_h / out_height) - 0.5
    xs = (np.arange(out_width) + 0.5) * (in_w / out_width) - 0.5
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    y0c, y1c = np.clip(y0, 0, in_h - 1), np.clip(y0 + 1, 0, in_h - 1)
    x0w, x1w = x0 % in_w, (x0 + 1) % in_w
    top = h[np.ix_(y0c, x0w)] * (1 - fx) + h[np.ix_(y0c, x1w)] * fx
    bottom = h[np.ix_(y1c, x0w)] * (1 - fx) + h[np.ix_(y1c, x1w)] * fx
    return top * (1 - fy) + bottom * fy


def _as_height_grid(height: np.ndarray) -> np.ndarray:
    h = np.asarray(height, dtype=np.float64)
    if h.ndim != 2 or min(h.shape) < 2:
        raise ValueError(f"height must be a 2D grid at least 2x2, got shape {h.shape}")
    if not np.all(np.isfinite(h)):
        raise ValueError("height grid contains non-finite values; fill DEM voids first")
    return h


def height_to_normal_rgb(height: np.ndarray, slope_gain: float,
                         meters_per_pixel: float = 1.0) -> np.ndarray:
    """Height grid -> tangent-space normal RGB uint8 array (H, W, 3).

    Pure NumPy, deterministic. ``slope_gain`` is the disclosed display
    exaggeration: it multiplies the height gradient (height units per
    ``meters_per_pixel`` of ground) before encoding, so gain 1.0 with
    heights in metres and true ground spacing is the physical slope,
    and any other gain reads that many times steeper. No std-dev
    renormalisation: the gain means what the disclosure says.

    Central differences; longitude wraps, latitude edge-clamps.
    Flat terrain encodes as (128, 128, 255).
    """
    h = _as_height_grid(height)
    if slope_gain <= 0 or not np.isfinite(slope_gain):
        raise ValueError(f"slope_gain must be positive, got {slope_gain!r}")
    if meters_per_pixel <= 0 or not np.isfinite(meters_per_pixel):
        raise ValueError(f"meters_per_pixel must be positive, got {meters_per_pixel!r}")
    scale = float(slope_gain) / float(meters_per_pixel)
    dx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * scale
    dy = np.empty_like(h)
    dy[1:-1, :] = 0.5 * (h[2:, :] - h[:-2, :])
    dy[0, :] = h[1, :] - h[0, :]
    dy[-1, :] = h[-1, :] - h[-2, :]
    dy *= scale
    # Image rows run north->south; +Y up in tangent space flips the row gradient.
    nx, ny, nz = -dx, dy, np.ones_like(h)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([0.5 + 0.5 * nx / norm,
                    0.5 + 0.5 * ny / norm,
                    0.5 + 0.5 * nz / norm], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def derive_normal_map(height: np.ndarray, product: dict,
                      meters_per_pixel: float = 1.0) -> tuple[np.ndarray, dict]:
    """Derive a product's 2048x1024 normal map plus its disclosure record."""
    disclosure = slope_gain_disclosure(product)
    if disclosure is None:
        raise ManifestError(f"product {product['id']!r} is a mosaic; no normal derivation")
    grid = resize_height_bilinear(height, product["height"], product["width"])
    rgb = height_to_normal_rgb(grid, disclosure["slope_gain"], meters_per_pixel)
    return rgb, disclosure


def save_normal_png(rgb: np.ndarray, out_path: str | Path) -> Path:
    """Write an (H, W, 3) uint8 normal array as PNG (Pillow, already a dep)."""
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"normal array must be uint8 (H, W, 3), got {arr.shape} {arr.dtype}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(out, format="PNG", optimize=True)
    return out


# -------------------------------------------------------------------- fetch

def _default_opener(url: str) -> Iterable[bytes]:
    request = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(request, timeout=60) as response:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            yield chunk


def fetch_product(product: dict, root: str | Path = REPO_ROOT, *,
                  url: str | None = None, pin: bool = False,
                  opener: Callable[[str], Iterable[bytes]] | None = None) -> dict:
    """Fetch one product with cap + checksum discipline. Returns a report row.

    Pinned product: the download must match ``pin.sha256`` or it is
    discarded (ChecksumMismatch) and any existing file stays untouched.
    UNPINNED product: refused unless ``pin=True`` (explicit first
    fetch); the caller then records the returned digest via
    ``pin_product``. ``opener`` is injectable so tests mock the network.
    """
    pin_rec = product.get("pin") or {}
    expected = pin_rec.get("sha256")
    download_url = url or pin_rec.get("download_url")
    if expected is None and not pin:
        raise FetchError(
            f"{product['id']} is UNPINNED; refusing to fetch without --pin "
            "(first fetch must be explicit so the digest gets recorded)")
    if not download_url:
        raise FetchError(
            f"{product['id']} has no direct download URL recorded; supply --url "
            f"with the product file URL from {product['source']['landing_url']} "
            "(landing pages are not product files)")
    if not str(download_url).startswith("https://"):
        raise FetchError(f"download URL must be https, got {download_url!r}")

    dest = Path(root) / product["local_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(product["max_bytes"])
    digest = hashlib.sha256()
    size = 0
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in (opener or _default_opener)(download_url):
                size += len(chunk)
                if size > max_bytes:
                    raise FetchError(
                        f"{product['id']} download exceeded its {max_bytes}-byte cap "
                        f"(about-25-MiB budget, D7); aborted, nothing installed")
                digest.update(chunk)
                handle.write(chunk)
        got = digest.hexdigest()
        if expected is not None and got != expected:
            raise ChecksumMismatch(
                f"{product['id']} SHA-256 mismatch: pinned {expected}, "
                f"downloaded {got}; download discarded, existing file untouched")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"id": product["id"], "local_path": product["local_path"],
            "status": "PINNED_OK" if expected else "FETCHED_UNPINNED",
            "sha256": got, "size_bytes": size, "download_url": download_url,
            "slope_gain_disclosure": slope_gain_disclosure(product)}


def pin_product(manifest_path: str | Path, product_id: str, *,
                sha256: str, size_bytes: int, download_url: str,
                retrieved_on: str | None = None) -> dict:
    """Record a verified first fetch into the manifest, atomically.

    Re-validates the whole manifest before writing, so a bad pin can
    never land on disk.
    """
    path = Path(manifest_path)
    manifest = load_manifest(path)
    product = get_product(manifest, product_id)
    product["pin"] = {
        "sha256": sha256,
        "size_bytes": int(size_bytes),
        "download_url": download_url,
        "retrieved_on": retrieved_on or date.today().isoformat(),
    }
    errors = validate_manifest(manifest)
    if errors:
        raise ManifestError("; ".join(errors))
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return product


# ------------------------------------------------------------- derive-mac
#
# Rig v7 Phase 1. The catalogue direct files are GeoTIFFs from
# 7.8 MB to 5.5 GB: none is the 2048x1024 derived product, so none
# can be pinned as-is. derive-mac runs on the Mac (VM egress to
# planetarymaps.usgs.gov returned 403, Dec 16 2026): it reads a
# locally downloaded source GeoTIFF (or downloads it only when
# explicitly told, with a large-source guard), decimates to
# 2048x1024, derives the normal map or mosaic JPEG under the
# 4 MiB cap, and pins the derived bytes with full provenance.
# Until that runs, every product stays honestly UNPINNED.

#: Body radii (km) for ground-spacing at 2048 px across 360 deg.
_BODY_RADIUS_KM = {"Mars": 3389.5, "Mercury": 2439.7, "Venus": 6051.8,
                   "Moon": 1737.4, "Europa": 1560.8, "Titan": 2574.7}
#: Refuse source downloads above this without --allow-large-source.
LARGE_SOURCE_BYTES = 512 * 1024 * 1024


def meters_per_pixel(product: dict) -> float:
    """Ground spacing of the 2048-wide derived product, metres."""
    radius_km = _BODY_RADIUS_KM.get(str(product.get("body")))
    if not radius_km:
        raise ManifestError(
            f"no body radius on record for {product.get('body')!r}; "
            "pass meters-per-pixel explicitly")
    import math as _math

    return 2.0 * _math.pi * radius_km * 1000.0 / EXPECTED_WIDTH


def _read_geotiff_decimated(path: Path, out_h: int, out_w: int) -> np.ndarray:
    """Read a GeoTIFF decimated to (out_h, out_w[, bands]).

    Prefers rasterio windowed decimation (never loads a 5.5 GB
    source whole), then tifffile memmap block-mean, then Pillow.
    Raises FetchError naming the missing reader instead of
    guessing at bytes.
    """
    try:
        import rasterio  # type: ignore
        from rasterio.enums import Resampling  # type: ignore

        with rasterio.open(path) as src:
            bands = min(src.count, 3)
            data = src.read(
                list(range(1, bands + 1)),
                out_shape=(bands, out_h, out_w),
                resampling=Resampling.average)
        arr = np.moveaxis(data, 0, -1).astype(np.float64)
        return arr[:, :, 0] if bands == 1 else arr
    except ImportError:
        pass
    try:
        import tifffile  # type: ignore

        arr = tifffile.memmap(str(path))
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        return _block_decimate(arr, out_h, out_w)
    except ImportError:
        pass
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as img:
            img = img.resize((out_w, out_h), Image.Resampling.BILINEAR)
            return np.asarray(img, dtype=np.float64)
    except Exception as exc:
        raise FetchError(
            f"cannot read GeoTIFF {path}: no rasterio/tifffile and "
            f"Pillow failed ({exc}); install rasterio on the Mac "
            "for derive-mac") from exc


def _block_decimate(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Block-mean decimate a 2D/3D array to (out_h, out_w[, c])."""
    h, w = arr.shape[:2]
    if h < out_h or w < out_w:
        # Upsampling path: bilinear via the height resampler per band.
        if arr.ndim == 2:
            return resize_height_bilinear(arr, out_h, out_w)
        return np.stack([
            resize_height_bilinear(arr[:, :, c], out_h, out_w)
            for c in range(arr.shape[2])], axis=-1)
    ys = np.linspace(0, h, out_h + 1).astype(int)
    xs = np.linspace(0, w, out_w + 1).astype(int)
    out_shape = (out_h, out_w) + arr.shape[2:]
    out = np.zeros(out_shape, dtype=np.float64)
    for i in range(out_h):
        rows = arr[ys[i]:ys[i + 1]]
        for j in range(out_w):
            block = rows[:, xs[j]:xs[j + 1]]
            finite = np.isfinite(block)
            out[i, j] = (np.where(finite, block, 0).sum(axis=(0, 1))
                         / np.maximum(finite.sum(axis=(0, 1)), 1))
    return out


def derive_product_from_source(product: dict, source_path: Path,
                               root: str | Path = REPO_ROOT) -> dict:
    """Derive the 2048x1024 product from a local source GeoTIFF.

    Writes under the product cap or raises and leaves no partial
    product. Returns the pin record fields (sha, size, provenance)
    without touching the manifest; the caller pins atomically.
    """
    source_path = Path(source_path)
    if not source_path.is_file():
        raise FetchError(f"source GeoTIFF not found: {source_path}")
    raw = _read_geotiff_decimated(
        source_path, EXPECTED_HEIGHT, EXPECTED_WIDTH)
    dest = Path(root) / product["local_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if product["kind"] == "dem_normal":
            height = raw[:, :, 0] if raw.ndim == 3 else raw
            finite = np.isfinite(height)
            if finite.mean() < 0.5:
                raise FetchError(
                    f"{product['id']}: source DEM is "
                    f"{100 * (1 - finite.mean()):.0f}% voids; "
                    "refusing to derive from mostly-empty heights")
            if not finite.all():
                height = np.where(
                    finite, height, np.median(height[finite]))
            rgb, disclosure = derive_normal_map(
                height, product, meters_per_pixel(product))
            save_normal_png(rgb, tmp)
        else:
            disclosure = None
            from PIL import Image

            arr = raw
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            lo, hi = np.nanpercentile(arr, [0.5, 99.5])
            scaled = np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1)
            img = Image.fromarray(
                np.round(scaled * 255).astype(np.uint8), mode="RGB")
            if img.size != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                img = img.resize((EXPECTED_WIDTH, EXPECTED_HEIGHT),
                                 Image.Resampling.BILINEAR)
            for quality in (90, 84, 78, 70, 60):
                img.save(tmp, format="JPEG", quality=quality)
                if tmp.stat().st_size <= int(product["max_bytes"]):
                    break
        size = tmp.stat().st_size
        if size > int(product["max_bytes"]):
            raise FetchError(
                f"{product['id']}: derived product {size} bytes "
                f"exceeds cap {product['max_bytes']}; not installed")
        # Verify dimensions of what will be pinned, from the bytes.
        from PIL import Image

        with Image.open(tmp) as check:
            if check.size != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                raise FetchError(
                    f"{product['id']}: derived size {check.size} "
                    f"!= {(EXPECTED_WIDTH, EXPECTED_HEIGHT)}")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {
        "id": product["id"],
        "local_path": product["local_path"],
        "sha256": sha256_file(dest),
        "size_bytes": dest.stat().st_size,
        "source_sha256": sha256_file(source_path),
        "source_path": str(source_path),
        "slope_gain_disclosure": disclosure,
    }


def pin_derived_product(manifest_path: str | Path, product_id: str, *,
                        sha256: str, size_bytes: int, source_url: str,
                        source_sha256: str | None,
                        derived_on: str | None = None) -> dict:
    """Record a derive-mac pin atomically, with provenance."""
    path = Path(manifest_path)
    manifest = load_manifest(path)
    product = get_product(manifest, product_id)
    today = derived_on or date.today().isoformat()
    product["pin"] = {
        "sha256": sha256,
        "size_bytes": int(size_bytes),
        "download_url": None,
        "retrieved_on": today,
        "derived": {
            "source_url": source_url,
            "source_sha256": source_sha256,
            "tool": "tools/fetch_dem.py derive-mac",
            "derived_on": today,
            "width": EXPECTED_WIDTH,
            "height": EXPECTED_HEIGHT,
        },
    }
    product.pop("unpinned_reason", None)
    errors = validate_manifest(manifest)
    if errors:
        raise ManifestError("; ".join(errors))
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return product


def derive_mac_plan(manifest: dict, product_ids=None) -> list[dict]:
    """What derive-mac would do per product. No network, no writes."""
    rows = []
    for product in manifest["products"]:
        if product_ids and product["id"] not in product_ids:
            continue
        pinned = (product.get("pin") or {}).get("sha256") is not None
        rows.append({
            "id": product["id"], "body": product["body"],
            "kind": product["kind"],
            "state": "PINNED" if pinned else "UNPINNED",
            "source_url": (product.get("source") or {}).get(
                "direct_product_url"),
            "catalogue_file_size": (product.get("source") or {}).get(
                "catalogue_file_size"),
            "local_path": product["local_path"],
            "max_bytes": product["max_bytes"],
            "action": ("already pinned; skip" if pinned else
                       "download source on Mac, derive 2048x1024, "
                       "pin derived bytes with provenance"),
        })
    return rows


# ---------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None, *,
         opener: Callable[[str], Iterable[bytes]] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--root", default=str(REPO_ROOT),
                        help="repo root the manifest local_paths resolve under")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="per-product pin status (no network)")
    sub.add_parser("verify", help="fail unless every product is PINNED_OK")
    fetch = sub.add_parser("fetch", help="fetch one product with checksum verify")
    fetch.add_argument("--id", required=True)
    fetch.add_argument("--url", help="direct https product file URL")
    fetch.add_argument("--pin", action="store_true",
                       help="explicit first fetch of an UNPINNED product; "
                            "records SHA-256/size/URL/date in the manifest")
    derive = sub.add_parser(
        "derive", help="height grid .npy -> 2048x1024 normal PNG for a dem_normal product")
    derive.add_argument("--id", required=True)
    derive.add_argument("--input", required=True, help=".npy float height grid")
    derive.add_argument("--meters-per-pixel", type=float, default=1.0)
    dmac = sub.add_parser(
        "derive-mac",
        help="Mac: derive 2048x1024 product from catalogue GeoTIFF and pin it")
    dmac.add_argument("--id", help="one product id (default: all UNPINNED)")
    dmac.add_argument("--source-file",
                      help="local source GeoTIFF already downloaded on the Mac")
    dmac.add_argument("--download-source", action="store_true",
                      help="download the catalogue source first (explicit)")
    dmac.add_argument("--allow-large-source", action="store_true",
                      help="allow source downloads over 512 MiB")
    dmac.add_argument("--source-dir", default="/tmp/dem-sources",
                      help="where downloaded sources land (outside git)")
    dmac.add_argument("--dry-run", action="store_true",
                      help="print the plan; no network, no writes")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        if args.command in ("status", "verify"):
            rows = manifest_status(manifest, args.root)
            for row in rows:
                print(f"DEM {row['status']} {row['id']} {row['local_path']}"
                      + (f" slope_gain={row['slope_gain']:g}"
                         if row["slope_gain"] is not None else ""))
            if args.command == "verify" and any(r["status"] != "PINNED_OK" for r in rows):
                print("verify: not all products PINNED_OK", file=sys.stderr)
                return 1
            return 0
        if args.command == "derive-mac":
            ids = [args.id] if args.id else None
            plan = derive_mac_plan(manifest, ids)
            if args.dry_run:
                print(json.dumps({"derive_mac_plan": plan}, indent=2))
                return 0
            if args.source_file and not args.id:
                raise FetchError("--source-file needs --id (one product)")
            reports = []
            for row in plan:
                if row["state"] == "PINNED":
                    reports.append({**row, "status": "SKIPPED_PINNED"})
                    continue
                product = get_product(manifest, row["id"])
                source_path = Path(args.source_file) if args.source_file else None
                if source_path is None:
                    if not args.download_source:
                        raise FetchError(
                            f"{row['id']}: pass --source-file <GeoTIFF> "
                            "or --download-source; derive-mac never "
                            "downloads a catalogue source implicitly")
                    source_dir = Path(args.source_dir)
                    source_dir.mkdir(parents=True, exist_ok=True)
                    source_path = source_dir / Path(row["source_url"]).name
                    if not source_path.exists():
                        size = 0
                        with urllib.request.urlopen(
                                urllib.request.Request(
                                    row["source_url"], headers=_UA),
                                timeout=120) as response, \
                                open(source_path, "wb") as handle:
                            while True:
                                chunk = response.read(1024 * 1024)
                                if not chunk:
                                    break
                                size += len(chunk)
                                if size > LARGE_SOURCE_BYTES and \
                                        not args.allow_large_source:
                                    handle.close()
                                    source_path.unlink(missing_ok=True)
                                    raise FetchError(
                                        f"{row['id']}: source over "
                                        f"{LARGE_SOURCE_BYTES} bytes; "
                                        "re-run with "
                                        "--allow-large-source on the Mac")
                                handle.write(chunk)
                report = derive_product_from_source(
                    product, source_path, args.root)
                pin_derived_product(
                    args.manifest, row["id"], sha256=report["sha256"],
                    size_bytes=report["size_bytes"],
                    source_url=row["source_url"],
                    source_sha256=report["source_sha256"])
                reports.append({**report, "status": "PINNED_OK"})
            print(json.dumps({"derive_mac": reports}, indent=2))
            return 0
        product = get_product(manifest, args.id)
        if args.command == "fetch":
            report = fetch_product(product, args.root, url=args.url,
                                   pin=args.pin, opener=opener)
            if args.pin and (product.get("pin") or {}).get("sha256") is None:
                pin_product(args.manifest, args.id, sha256=report["sha256"],
                            size_bytes=report["size_bytes"],
                            download_url=report["download_url"])
                report["status"] = "PINNED_OK"
            print(json.dumps(report, indent=2))
            return 0
        # derive
        height = np.load(args.input)
        rgb, disclosure = derive_normal_map(height, product, args.meters_per_pixel)
        out = save_normal_png(rgb, Path(args.root) / product["local_path"])
        print(json.dumps({"id": product["id"], "wrote": str(out),
                          "sha256": sha256_file(out),
                          "slope_gain_disclosure": disclosure}, indent=2))
        return 0
    except (ManifestError, FetchError, ValueError, OSError) as exc:
        print(f"fetch_dem: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
