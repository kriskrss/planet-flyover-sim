"""Deterministic 8K equirectangular HYG v4.4 EXR starfield sky builder and resolver.

Pure-NumPy core (unit-testable at any resolution without Blender) plus a
Blender 5.3 half-float ZIP EXR writer. Built once into ``data/starfield_hyg_8k.exr``
(gitignored derived data product) and sampled by the Observatory Dark world shader.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.materials import bv_to_linear_rgb

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]


STARFIELD_EXR_VERSION = 1
STARFIELD_EXR_WIDTH = 8192
STARFIELD_EXR_HEIGHT = 4096
STARFIELD_MAG_LIMIT = 7.5
DEFAULT_STARFIELD_EXR_NAME = "starfield_hyg_8k.exr"
BUILD_STARFIELD_CMD = (
    'PATH="/opt/homebrew/bin:$PATH" .venv/bin/python tools/build_starfield_exr.py'
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_starfield_exr_path(data_dir: Path | str | None = None) -> Path:
    root = Path(data_dir) if data_dir is not None else (repo_root() / "data")
    return root / DEFAULT_STARFIELD_EXR_NAME


def default_hyg_csv_path(data_dir: Path | str | None = None) -> Path:
    root = Path(data_dir) if data_dir is not None else (repo_root() / "data")
    return root / "hyg_v44.csv.gz"


def starfield_meta_path(exr_path: Path | str) -> Path:
    p = Path(exr_path)
    return p.with_suffix(".json")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hyg_sky_stars(
    hyg_csv_gz: Path | str | None = None,
    mag_limit: float = STARFIELD_MAG_LIMIT,
) -> dict[str, np.ndarray]:
    """Load non-Sol stars with finite position and visual mag <= mag_limit from HYG v4.4.

    Returns deterministically sorted arrays:
      - hyg_id: int64 (N,)
      - unit_xyz: float64 (N, 3) unit ICRS/equatorial directions
      - mag: float64 (N,) visual apparent magnitude
      - ci: float64 (N,) B-V color index (missing/non-finite defaults to 0.65)
    """
    path = Path(hyg_csv_gz) if hyg_csv_gz is not None else default_hyg_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"HYG v4.4 catalogue missing at {path}")

    limit = float(mag_limit)
    ids: list[int] = []
    xyz: list[tuple[float, float, float]] = []
    mags: list[float] = []
    cis: list[float] = []

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            proper = (row.get("proper") or "").strip().lower()
            raw_id = (row.get("id") or "").strip()
            if proper == "sol" or raw_id == "0":
                continue
            try:
                mag_val = float(row["mag"])
                x_val = float(row["x"])
                y_val = float(row["y"])
                z_val = float(row["z"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (
                math.isfinite(mag_val)
                and math.isfinite(x_val)
                and math.isfinite(y_val)
                and math.isfinite(z_val)
            ):
                continue
            if mag_val > limit or mag_val < -5.0:
                continue
            norm = math.sqrt(x_val * x_val + y_val * y_val + z_val * z_val)
            if not math.isfinite(norm) or norm <= 1e-12:
                continue
            try:
                ci_val = float(row.get("ci") or "")
                if not math.isfinite(ci_val):
                    ci_val = 0.65
            except (TypeError, ValueError):
                ci_val = 0.65
            try:
                star_id = int(float(raw_id)) if raw_id else len(ids) + 1
            except ValueError:
                star_id = len(ids) + 1
            ids.append(star_id)
            xyz.append((x_val / norm, y_val / norm, z_val / norm))
            mags.append(mag_val)
            cis.append(ci_val)

    if not ids:
        return {
            "hyg_id": np.zeros((0,), dtype=np.int64),
            "unit_xyz": np.zeros((0, 3), dtype=np.float64),
            "mag": np.zeros((0,), dtype=np.float64),
            "ci": np.zeros((0,), dtype=np.float64),
        }

    order = np.argsort(np.asarray(ids, dtype=np.int64), kind="mergesort")
    return {
        "hyg_id": np.asarray(ids, dtype=np.int64)[order],
        "unit_xyz": np.asarray(xyz, dtype=np.float64)[order],
        "mag": np.asarray(mags, dtype=np.float64)[order],
        "ci": np.asarray(cis, dtype=np.float64)[order],
    }


def equirect_uv_from_xyz(
    unit_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map 3D unit directions to Blender ShaderNodeTexEnvironment equirectangular (u, v).

    Verified against Blender 5.3 EEVEE ShaderNodeTexEnvironment (EQUIRECTANGULAR):
      +X -> u=0.50, v=0.50
      +Y -> u=0.25, v=0.50
      -Y -> u=0.75, v=0.50
      -X -> u=0.00, v=0.50 (seamless 0/1 wrap)
      +Z -> v=1.00 (top row H-1)
      -Z -> v=0.00 (bottom row 0)

    Returns (u, v, lat_rad).
    """
    pts = np.asarray(unit_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    safe = pts / np.maximum(norms, 1e-12)
    lon = np.arctan2(safe[:, 1], safe[:, 0])
    lat = np.arcsin(np.clip(safe[:, 2], -1.0, 1.0))
    u = np.mod(0.5 - lon / (2.0 * math.pi), 1.0)
    v = 0.5 + lat / math.pi
    return u, v, lat


def mag_to_linear_intensity(
    mag: np.ndarray,
    mag_limit: float = STARFIELD_MAG_LIMIT,
    height: int = STARFIELD_EXR_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Map visual apparent magnitude to linear RGB peak intensity and vertical PSF sigma (texels).

    Both peak intensity and PSF sigma are strictly monotonic non-increasing with magnitude
    (brighter stars have higher peak intensity and slightly wider PSF).
    At 8192x4096 and 1080x1920 fov_x=34 deg (1.396 screen px / equirect texel at equator),
    sigma_y in [0.46, 0.84] texels yields crisp rendered star FWHMs in ~1.5-2.8 px.
    """
    m = np.asarray(mag, dtype=np.float64)
    lim = float(mag_limit)
    # Smooth Pogson-compressed HDR intensity:
    # mag = 7.5 -> ~0.065 linear (renders crisp above 25/255 under AgX High Contrast)
    # mag = 4.0 -> ~0.45 linear
    # mag = 1.0 -> ~2.36 linear
    # mag = -1.44 (Sirius) -> ~9.1 linear (triggers natural subtle Fog Glow bloom)
    peak = 0.065 * np.power(10.0, -0.24 * (m - lim))
    peak = np.clip(peak, 1e-4, 16.0)

    span = max(lim - (-1.5), 1.0)
    b = np.clip((lim - m) / span, 0.0, 1.0)
    scale = max(float(height) / float(STARFIELD_EXR_HEIGHT), 0.125)
    # Keep minimum sigma_y >= 0.46 texels at 4K height (and >= 0.45 at small test sizes)
    # so stars never undersample or shimmer during camera orbits.
    sigma_y_4k = 0.46 + 0.38 * np.power(b, 1.5)
    sigma_y = np.maximum(sigma_y_4k * scale, 0.45)
    return peak.astype(np.float64), sigma_y.astype(np.float64)


def splat_stars_equirect(
    unit_xyz: np.ndarray,
    mag: np.ndarray,
    ci: np.ndarray,
    *,
    width: int = STARFIELD_EXR_WIDTH,
    height: int = STARFIELD_EXR_HEIGHT,
    mag_limit: float = STARFIELD_MAG_LIMIT,
) -> np.ndarray:
    """Splat catalogue stars onto a linear float32 (height, width, 3) equirectangular image.

    Row 0 corresponds to v=0 (south pole, -Z) and row height-1 to v=1 (north pole, +Z),
    matching Blender's Image.pixels bottom-to-top buffer convention.
    """
    w = int(width)
    h = int(height)
    if w < 2 or h < 2:
        raise ValueError(f"Equirectangular dimensions must be >= 2, got {w}x{h}")

    img = np.zeros((h, w, 3), dtype=np.float32)
    pts = np.asarray(unit_xyz, dtype=np.float64)
    mags = np.asarray(mag, dtype=np.float64)
    cis = np.asarray(ci, dtype=np.float64)
    if len(pts) == 0:
        return img

    u, v, lat = equirect_uv_from_xyz(pts)
    peaks, sigmas_y = mag_to_linear_intensity(mags, mag_limit=mag_limit, height=h)

    # Compute linear RGB colors per star using the canonical Observatory B-V curve.
    colors = np.empty((len(pts), 3), dtype=np.float64)
    for i in range(len(pts)):
        colors[i] = bv_to_linear_rgb(float(cis[i]))

    # Pixel coordinates of star centers (texel centers at ix + 0.5, iy + 0.5).
    px = u * float(w) - 0.5
    py = v * float(h) - 0.5
    cos_lat = np.cos(lat)
    max_sigma_x = float(w) * 0.25
    min_cos = 1.0 / max(max_sigma_x, 1.0)

    # Aspect ratio of horizontal-to-vertical texel angular density: (w / 2pi) / (h / pi) = w / (2h)
    horiz_aspect = float(w) / (2.0 * float(h))

    for i in range(len(pts)):
        sy = float(sigmas_y[i])
        sx = min((sy * horiz_aspect) / max(float(cos_lat[i]), min_cos), max_sigma_x)
        rx = max(1, min(int(math.ceil(3.5 * sx)), w // 2))
        ry = max(1, min(int(math.ceil(3.5 * sy)), h - 1))

        cx = float(px[i])
        cy = float(py[i])
        ix0 = int(math.floor(cx + 0.5))
        iy0 = int(math.floor(cy + 0.5))

        y_lo = max(0, iy0 - ry)
        y_hi = min(h - 1, iy0 + ry)
        ys = np.arange(y_lo, y_hi + 1, dtype=np.int64)
        dy = ys.astype(np.float64) - cy
        gy = np.exp(-0.5 * (dy / sy) ** 2)

        dx_offsets = np.arange(-rx, rx + 1, dtype=np.int64)
        xs_raw = ix0 + dx_offsets
        # Shortest signed wrapped distance in longitude texels.
        dx = ((xs_raw.astype(np.float64) - cx + 0.5 * w) % w) - 0.5 * w
        xs = np.mod(xs_raw, w)
        gx = np.exp(-0.5 * (dx / sx) ** 2)

        weight = (gy[:, None] * gx[None, :]).astype(np.float32) * float(peaks[i])
        rgb = colors[i].astype(np.float32)
        patch = weight[:, :, None] * rgb[None, None, :]

        # If rx == w // 2 on tiny test images, xs can contain duplicate wrapped indices;
        # np.add.at handles duplicates cleanly when needed, else direct slice is fast.
        if len(xs) >= w:
            np.add.at(img, (ys[:, None], xs[None, :]), patch)
        else:
            img[np.ix_(ys, xs)] += patch

    return img


def build_hyg_starfield_array(
    hyg_csv_gz: Path | str | None = None,
    *,
    width: int = STARFIELD_EXR_WIDTH,
    height: int = STARFIELD_EXR_HEIGHT,
    mag_limit: float = STARFIELD_MAG_LIMIT,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build deterministic linear float32 (H, W, 3) starfield array and metadata from HYG v4.4."""
    hyg_path = Path(hyg_csv_gz) if hyg_csv_gz is not None else default_hyg_csv_path()
    stars = load_hyg_sky_stars(hyg_path, mag_limit=mag_limit)
    img = splat_stars_equirect(
        stars["unit_xyz"],
        stars["mag"],
        stars["ci"],
        width=width,
        height=height,
        mag_limit=mag_limit,
    )
    meta = {
        "version": STARFIELD_EXR_VERSION,
        "width": int(width),
        "height": int(height),
        "mag_limit": float(mag_limit),
        "star_count": int(len(stars["hyg_id"])),
        "hyg_source": str(hyg_path.name),
        "hyg_sha256": _file_sha256(hyg_path),
    }
    return img, meta


def write_starfield_exr_bpy(
    img_rgb: np.ndarray,
    out_exr: Path | str,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a float32 (H, W, 3) linear RGB image as 16-bit half-float ZIP OpenEXR via Blender."""
    if bpy is None:
        raise RuntimeError("write_starfield_exr_bpy must run inside Blender (bpy unavailable).")

    arr = np.asarray(img_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) float32 array, got {arr.shape}")
    h, w, _ = arr.shape

    out_path = Path(out_exr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.exr")

    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = arr

    b_img = bpy.data.images.new(
        name="HYG_Starfield_Build",
        width=w,
        height=h,
        alpha=False,
        float_buffer=True,
    )
    b_img.colorspace_settings.name = "Linear Rec.709"
    b_img.pixels.foreach_set(rgba.ravel())

    scene = bpy.context.scene
    img_settings = scene.render.image_settings
    prev_fmt = img_settings.file_format
    prev_mode = img_settings.color_mode
    prev_depth = img_settings.color_depth
    prev_codec = getattr(img_settings, "exr_codec", "ZIP")
    try:
        img_settings.file_format = "OPEN_EXR"
        img_settings.color_mode = "RGB"
        img_settings.color_depth = "16"
        img_settings.exr_codec = "ZIP"
        b_img.save_render(str(tmp_path), scene=scene)
    finally:
        img_settings.file_format = prev_fmt
        img_settings.color_mode = prev_mode
        img_settings.color_depth = prev_depth
        if hasattr(img_settings, "exr_codec"):
            img_settings.exr_codec = prev_codec
        bpy.data.images.remove(b_img)

    tmp_path.replace(out_path)

    if meta is not None:
        full_meta = dict(meta)
        full_meta["exr_bytes"] = out_path.stat().st_size
        full_meta["exr_sha256"] = _file_sha256(out_path)
        starfield_meta_path(out_path).write_text(
            json.dumps(full_meta, indent=2) + "\n", encoding="utf-8"
        )
    return out_path


def resolve_starfield_exr(
    exr_path: Path | str | None = None,
    *,
    hyg_path: Path | str | None = None,
    check_freshness: bool = True,
) -> Path:
    """Resolve and validate the cached 8K HYG starfield EXR.

    Fail-loud policy:
      - Missing or empty EXR raises FileNotFoundError with the exact build command.
      - Stale EXR (sidecar version/dimensions/mag_limit/HYG sha256 mismatch, or EXR
        older than hyg_v44.csv.gz when no sidecar is present) raises RuntimeError
        with the exact rebuild command.
      - Never silently renders pitch black; never rebuilds per frame.
    """
    target = Path(exr_path) if exr_path is not None else default_starfield_exr_path()
    if not target.exists() or target.stat().st_size <= 0:
        raise FileNotFoundError(
            f"Missing HYG starfield EXR at {target}. "
            f"Build it once before rendering with: {BUILD_STARFIELD_CMD}"
        )

    if not check_freshness:
        return target

    hyg = Path(hyg_path) if hyg_path is not None else default_hyg_csv_path(target.parent)
    meta_p = starfield_meta_path(target)
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Corrupt HYG starfield metadata at {meta_p}: {exc}. "
                f"Rebuild with: {BUILD_STARFIELD_CMD}"
            ) from exc
        if int(meta.get("version", -1)) != STARFIELD_EXR_VERSION:
            raise RuntimeError(
                f"Stale HYG starfield EXR at {target} "
                f"(version={meta.get('version')}, expected={STARFIELD_EXR_VERSION}). "
                f"Rebuild with: {BUILD_STARFIELD_CMD}"
            )
        if (
            int(meta.get("width", -1)) != STARFIELD_EXR_WIDTH
            or int(meta.get("height", -1)) != STARFIELD_EXR_HEIGHT
        ):
            raise RuntimeError(
                f"Stale HYG starfield EXR dimensions at {target} "
                f"({meta.get('width')}x{meta.get('height')}, "
                f"expected={STARFIELD_EXR_WIDTH}x{STARFIELD_EXR_HEIGHT}). "
                f"Rebuild with: {BUILD_STARFIELD_CMD}"
            )
        if abs(float(meta.get("mag_limit", -999.0)) - STARFIELD_MAG_LIMIT) > 1e-6:
            raise RuntimeError(
                f"Stale HYG starfield EXR mag_limit at {target} "
                f"({meta.get('mag_limit')}, expected={STARFIELD_MAG_LIMIT}). "
                f"Rebuild with: {BUILD_STARFIELD_CMD}"
            )
        if hyg.exists() and meta.get("hyg_sha256"):
            cur_sha = _file_sha256(hyg)
            if str(meta["hyg_sha256"]) != cur_sha:
                raise RuntimeError(
                    f"Stale HYG starfield EXR at {target}: HYG catalogue SHA-256 changed. "
                    f"Rebuild with: {BUILD_STARFIELD_CMD}"
                )
    elif hyg.exists() and target.stat().st_mtime < hyg.stat().st_mtime:
        raise RuntimeError(
            f"Stale HYG starfield EXR at {target} (older than {hyg}). "
            f"Rebuild with: {BUILD_STARFIELD_CMD}"
        )

    return target
