"""Limb foreground terrain patch (Rig v6 Phase 6, P6.1).

A camera-facing spherical-cap terrain patch for surface and low
orbit points of view: the displaced lunar limb that fills the lower
third of an Earthset frame. The patch is a dense lat/lon grid over
the visible limb sector with true radial vertex displacement

    delta_r(lat, lon) = h(lat, lon) * vertical_exaggeration

blended to the analytical sphere at the patch skirt, so it sits on
the global Moon sphere without a seam step. Heights come from a
caller-supplied grid. The LOLA LDEM product that should feed it is
declared below but UNPINNED: no binary has been fetched and verified
yet, so no film may claim real LOLA topography until the fetch pins
a SHA-256 in data/dem_manifest.json (the Phase 3 pin discipline).
Until then a caller passes an explicit height grid and the film
states what it is.

Also carries the truth-gated foreground parallax guard (T6.8):
near-camera particles are allowed only inside a declared ring,
belt or stream, never as decoration in bare deep space.

Pure NumPy. No Blender.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MOON_RADIUS_KM = 1_737.4
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Declared DEM height product for the lunar limb patch.
# Honest UNPINNED state: no derived LOLA height raster exists on disk or
# in data/dem_manifest.json (so local_path is None, never a nonexistent
# path). The pinned Moon product in data/dem_manifest.json is
# data/moons/moon_wac_2k.jpg (kind="mosaic"), which is an LRO LROC WAC
# albedo mosaic and MUST NOT be relabeled as elevation topography.
LOLA_LDEM_PRODUCT: dict[str, Any] = {
    "id": "lunar_lola_ldem_2k",
    "body": "Moon",
    "kind": "dem_height",
    "local_path": None,
    "manifest_status": "UNPINNED",
    "unpinned_reason": (
        "No derived LRO LOLA dem_height raster is pinned in "
        "data/dem_manifest.json or present on disk; "
        "data/moons/moon_wac_2k.jpg is an LRO LROC WAC albedo mosaic "
        "(kind='mosaic'), not elevation topography."
    ),
    "width": 2048,
    "height": 1024,
    "source": {
        "agency": "NASA PDS Geosciences Node",
        "product_id": "LRO LOLA global LDEM (PDS Geosciences Node)",
        "landing_url": "https://pds-geosciences.wustl.edu/missions/lro/lola.htm",
        "license": "Public domain (NASA)",
    },
    "pin": {"sha256": None, "size_bytes": None, "retrieved_on": None,
            "download_url": None},
    "albedo_pair": "moon_wac_2k",
    "albedo_pair_kind": "mosaic",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dem_claim_failure_reason(
    product: Mapping[str, Any] = LOLA_LDEM_PRODUCT,
    *,
    repo_root: str | Path | None = None,
) -> str | None:
    """Return an error reason if real topography cannot be claimed, else None."""
    pid = product.get("id") or "<unknown>"
    kind = product.get("kind")
    if kind != "dem_height":
        return (
            f"{pid} has kind={kind!r}, not 'dem_height'; an albedo mosaic "
            "or normal map cannot be claimed as real elevation topography"
        )
    pin = product.get("pin") or {}
    sha = pin.get("sha256")
    if not isinstance(sha, str) or not _SHA256_HEX_RE.match(sha):
        return (
            f"{pid} is UNPINNED (no SHA-256 recorded); "
            "no spec may claim real LOLA topography until a derived "
            "dem_height binary is pinned"
        )
    local_rel = product.get("local_path")
    if not isinstance(local_rel, str) or not local_rel.strip():
        return (
            f"{pid} has no local_path on disk; cannot claim real topography"
        )
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    target = (root / local_rel).resolve()
    if not target.is_file():
        return (
            f"{pid} local_path {local_rel!r} does not exist at {target}; "
            "cannot claim real topography"
        )
    actual = _sha256_file(target)
    if actual != sha:
        return (
            f"{pid} SHA-256 mismatch at {target}: expected {sha}, got {actual}"
        )
    return None


def dem_claim_allowed(
    product: Mapping[str, Any] = LOLA_LDEM_PRODUCT,
    *,
    repo_root: str | Path | None = None,
) -> bool:
    """True only when a verified dem_height binary is pinned and present on disk."""
    return _dem_claim_failure_reason(product, repo_root=repo_root) is None


def check_dem_claim(
    product: Mapping[str, Any] = LOLA_LDEM_PRODUCT,
    claim_real_topography: bool = True,
    *,
    repo_root: str | Path | None = None,
) -> None:
    """Fail loud on a real-topography claim without a pinned dem_height file."""
    if not claim_real_topography:
        return
    reason = _dem_claim_failure_reason(product, repo_root=repo_root)
    if reason is not None:
        raise ValueError(reason)


def vertical_exaggeration_disclosure(vertical_exaggeration: float) -> str:
    """Disclosure line for relief amplification (truth rule T6.8)."""
    gain = float(vertical_exaggeration)
    if gain <= 0.0:
        raise ValueError("vertical_exaggeration must be positive")
    if gain == 1.0:
        return ("Terrain relief is drawn at true scale "
                "(vertical exaggeration 1.0).")
    return (f"Terrain relief is amplified {gain:g} times vertically "
            "for visibility. Display exaggeration only, not measured "
            "topography.")


def height_from_uint16(values: np.ndarray, metres_per_count: float,
                       offset_m: float) -> np.ndarray:
    """Decode a 16-bit elevation grid to metres.

    Scale and offset are caller-declared from the product label.
    They are never guessed here: an undeclared scale would turn a
    real DEM into invented relief.
    """
    if float(metres_per_count) == 0.0:
        raise ValueError("metres_per_count must be non-zero and declared "
                         "from the product label")
    return np.asarray(values, dtype=np.float64) * float(metres_per_count) \
        + float(offset_m)


def sample_height_grid(height_m: np.ndarray, lat_deg: np.ndarray,
                       lon_deg: np.ndarray) -> np.ndarray:
    """Bilinear sample of a global equirectangular height grid.

    Grid rows run north to south (lat +90 to -90), columns west to
    east (lon -180 to 180), the DEM product convention. Longitude
    wraps; latitude clamps at the poles.
    """
    grid = np.asarray(height_m, dtype=np.float64)
    if grid.ndim != 2 or min(grid.shape) < 2:
        raise ValueError("height_m must be a 2D grid at least 2x2")
    rows, cols = grid.shape
    lat = np.clip(np.asarray(lat_deg, dtype=np.float64), -90.0, 90.0)
    lon = (np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    fy = (90.0 - lat) / 180.0 * (rows - 1)
    fx = (lon + 180.0) / 360.0 * cols - 0.5
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    ty = fy - y0
    tx = fx - x0
    y0c = np.clip(y0, 0, rows - 1)
    y1c = np.clip(y0 + 1, 0, rows - 1)
    x0c = x0 % cols
    x1c = (x0 + 1) % cols
    top = grid[y0c, x0c] * (1.0 - tx) + grid[y0c, x1c] * tx
    bottom = grid[y1c, x0c] * (1.0 - tx) + grid[y1c, x1c] * tx
    return top * (1.0 - ty) + bottom * ty


def _skirt_blend(n: int, skirt_frac: float) -> np.ndarray:
    """Raised-cosine edge blend: 0 at the rim, 1 in the interior."""
    if n < 3:
        raise ValueError("patch grid needs at least 3 points per side")
    edge = max(1, int(round(skirt_frac * (n - 1))))
    idx = np.arange(n, dtype=np.float64)
    dist = np.minimum(idx, (n - 1) - idx)
    w = np.clip(dist / edge, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(math.pi * w)


def limb_patch_mesh(height_m: np.ndarray | None = None,
                    centre_lat_deg: float = 0.0,
                    centre_lon_deg: float = 0.0,
                    sector_deg: float = 35.0,
                    grid_n: int = 160,
                    body_radius_km: float = MOON_RADIUS_KM,
                    scene_radius_units: float = 6.0,
                    vertical_exaggeration: float = 1.0,
                    skirt_frac: float = 0.12) -> dict[str, Any]:
    """Displaced spherical-cap patch mesh in scene units.

    Returns verts (N,3), faces (M,3) index triples, uvs (N,2) in
    global equirectangular space for the paired albedo mosaic, and
    the sampled heights actually drawn. height_m None draws the
    analytical sphere patch (zero relief) so geometry tests and
    pre-pin previews never invent topography.
    """
    n = int(grid_n)
    if n < 3:
        raise ValueError("grid_n must be at least 3")
    if not 0.0 < float(sector_deg) <= 120.0:
        raise ValueError("sector_deg must be in (0, 120]")
    if float(vertical_exaggeration) <= 0.0:
        raise ValueError("vertical_exaggeration must be positive")
    half = float(sector_deg) / 2.0
    lat_1d = float(centre_lat_deg) + np.linspace(-half, half, n)
    # Longitude degrees shrink toward the poles; widen the lon span
    # so the patch stays roughly square on the surface.
    cos_lat = max(math.cos(math.radians(float(centre_lat_deg))), 0.2)
    lon_1d = float(centre_lon_deg) + np.linspace(-half, half, n) / cos_lat
    lon_grid, lat_grid = np.meshgrid(lon_1d, lat_1d)
    if height_m is None:
        heights = np.zeros((n, n), dtype=np.float64)
    else:
        heights = sample_height_grid(height_m, lat_grid, lon_grid)
    blend = np.outer(_skirt_blend(n, skirt_frac),
                     _skirt_blend(n, skirt_frac))
    drawn_h_km = heights / 1000.0 * float(vertical_exaggeration) * blend
    radius_km = float(body_radius_km) + drawn_h_km
    scale = float(scene_radius_units) / float(body_radius_km)
    lat_r = np.radians(lat_grid)
    lon_r = np.radians(lon_grid)
    verts = np.stack((
        radius_km * scale * np.cos(lat_r) * np.cos(lon_r),
        radius_km * scale * np.cos(lat_r) * np.sin(lon_r),
        radius_km * scale * np.sin(lat_r),
    ), axis=-1).reshape(-1, 3)
    uvs = np.stack(((lon_grid + 180.0) / 360.0,
                    (lat_grid + 90.0) / 180.0), axis=-1).reshape(-1, 2)
    faces = []
    for row in range(n - 1):
        base = row * n
        for col in range(n - 1):
            a, b = base + col, base + col + 1
            c, d = a + n, b + n
            # Outward winding: (east x north) = +radial. The old
            # (a, c, b) order pointed every normal into the Moon;
            # the builder flipped it, but the baked mesh itself
            # must be outward for any other consumer.
            faces.append((a, b, c))
            faces.append((b, d, c))
    return {
        "verts": verts,
        "faces": np.asarray(faces, dtype=np.int64),
        "uvs": uvs,
        "heights_m": heights,
        "drawn_height_km": drawn_h_km,
        "grid_n": n,
        "sector_deg": float(sector_deg),
        "centre_lat_deg": float(centre_lat_deg),
        "centre_lon_deg": float(centre_lon_deg),
        "vertical_exaggeration": float(vertical_exaggeration),
        "disclosure": vertical_exaggeration_disclosure(vertical_exaggeration),
    }


def limb_pov_waypoints(camera_altitude_km: float = 18.0,
                       elev_start_deg: float = 3.5,
                       lift_u: float = 0.42,
                       zoom_ratio: float = 4.6) -> list[dict[str, float]]:
    """Opening waypoints for opening_mode limb_pov (P6.1).

    Frame 0 sits low over the crater ridge. The lift at lift_u
    hands the shot to the observer_sky_to_space_handoff pullback.
    Altitudes are physical km above the mean surface; the shot
    compiler wiring maps them onto scene units.
    """
    if float(camera_altitude_km) <= 0.0:
        raise ValueError("camera_altitude_km must be positive")
    if not 0.0 < float(lift_u) < 1.0:
        raise ValueError("lift_u must be in (0, 1)")
    if float(zoom_ratio) <= 1.0:
        raise ValueError("zoom_ratio must exceed 1")
    return [
        {"u": 0.0, "altitude_km": float(camera_altitude_km),
         "elev_deg": float(elev_start_deg), "zoom": 1.0},
        {"u": float(lift_u), "altitude_km": float(camera_altitude_km),
         "elev_deg": float(elev_start_deg), "zoom": 1.0},
        {"u": 1.0, "altitude_km": float(camera_altitude_km) * float(zoom_ratio),
         "elev_deg": 20.0, "zoom": float(zoom_ratio)},
    ]


# ------------------------------------------------- foreground parallax

PARALLAX_CONTEXTS = frozenset({
    "planetary_ring", "asteroid_belt", "kuiper_belt",
    "meteor_stream", "tidal_stream", "debris_stream",
})


def validate_foreground_parallax(decl: Mapping[str, Any]) -> list[str]:
    """Truth-gate a foreground_parallax declaration (T6.8).

    Allowed only inside a declared ring, belt or stream. Bare
    deep-space and galactic scenes fail: decorative near-camera
    boulders in intergalactic space are the misuse this stops.
    """
    errors: list[str] = []
    if not decl.get("foreground_parallax"):
        return errors
    context = str(decl.get("context") or "")
    if context not in PARALLAX_CONTEXTS:
        errors.append(
            "foreground_parallax: true needs a physical context in "
            f"{sorted(PARALLAX_CONTEXTS)}, got {context!r}; near-camera "
            "particles in bare deep space are banned (truth rule T6.8)")
    near_clip = decl.get("near_clip_units")
    if near_clip is not None and float(near_clip) <= 0.0:
        errors.append("foreground_parallax near_clip_units must be positive")
    fstop = decl.get("dof_fstop")
    if fstop is not None and not 1.0 <= float(fstop) <= 16.0:
        errors.append("foreground_parallax dof_fstop must be in [1, 16]")
    return errors


def parallax_defaults(context: str) -> dict[str, Any]:
    """Default declaration for an allowed parallax context."""
    if context not in PARALLAX_CONTEXTS:
        raise ValueError(f"foreground parallax context {context!r} is not "
                         f"allowed; known: {sorted(PARALLAX_CONTEXTS)}")
    return {"foreground_parallax": True, "context": context,
            "near_clip_units": 0.05, "dof_fstop": 2.8}


def validate_limb_declaration(decl: Mapping[str, Any]) -> list[str]:
    """Validate a limb_foreground declaration dict. Returns errors."""
    errors: list[str] = []
    gain = float(decl.get("vertical_exaggeration") or 1.0)
    if gain <= 0.0:
        errors.append("limb_foreground.vertical_exaggeration must be positive")
    grid_n = int(decl.get("grid_n") or 160)
    if not 16 <= grid_n <= 256:
        errors.append("limb_foreground.grid_n must be in [16, 256]")
    sector = float(decl.get("sector_deg") or 35.0)
    if not 0.0 < sector <= 120.0:
        errors.append("limb_foreground.sector_deg must be in (0, 120]")
    opening = str(decl.get("opening_mode") or "limb_pov")
    if opening not in ("limb_pov", "horizon_plate", "terminator_track"):
        errors.append(f"limb_foreground.opening_mode {opening!r} is not "
                      "limb_pov, horizon_plate or terminator_track")
    if decl.get("claim_real_topography"):
        try:
            check_dem_claim(claim_real_topography=True)
        except ValueError as exc:
            errors.append(str(exc))
    errors.extend(validate_foreground_parallax(decl))
    return errors
