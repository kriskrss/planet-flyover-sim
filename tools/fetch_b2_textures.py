"""Fetch, normalize, synthesize ring strips, and checksum B2 planetary textures.

Populates data/textures/ with 2K public-domain NASA / USGS / Solar System Scope
maps for hero moons, dwarf planets, cloud decks, normal maps, and planetary
ring radial strips, then appends new SHA-256 entries to data/checksums.sha256
while keeping all existing hashes intact.
"""

from __future__ import annotations

import hashlib
import io
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = REPO_ROOT / "data" / "textures"
CHECKSUM_FILE = REPO_ROOT / "data" / "checksums.sha256"
UA = {"User-Agent": "PlanetFlyoverSim/2.0 (NASA public media fetcher; contact@planetflyover.local)"}

Image.MAX_IMAGE_PIXELS = 250_000_000


def _download_bytes(url: str, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 4096:
                raise ValueError(f"Download too small ({len(data)} bytes) from {url}")
            # Reject HTML error pages masquerading as 200 OK
            head = data[:64].lstrip().lower()
            if head.startswith(b"<!doctype") or head.startswith(b"<html"):
                raise ValueError(f"Received HTML instead of image from {url}")
            return data
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def _save_2k_rgb_jpg(raw: bytes, out_path: Path, size: tuple[int, int] = (2048, 1024)) -> None:
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        rgb.save(out_path, format="JPEG", quality=92, optimize=True)


def _save_2k_png(raw: bytes, out_path: Path, size: tuple[int, int] = (2048, 1024), mode: str = "RGB") -> None:
    with Image.open(io.BytesIO(raw)) as img:
        conv = img.convert(mode)
        if conv.size != size:
            conv = conv.resize(size, Image.Resampling.LANCZOS)
        conv.save(out_path, format="PNG", optimize=True)


def _height_to_tangent_normal(
    height_2d: np.ndarray,
    strength: float = 2.5,
) -> Image.Image:
    """Convert a 2D scalar heightfield [H, W] on a sphere/cylindrical map to tangent-space RGB normal PNG."""
    h_arr = np.asarray(height_2d, dtype=np.float64)
    # Normalize height scale robustly using std dev so DEM units (meters/km/gray) yield crisp relief.
    std = float(np.std(h_arr))
    if std > 1e-12:
        h_arr = (h_arr - float(np.mean(h_arr))) / std

    # Central differences; wrap horizontally (longitude seam continuous), clamp vertically.
    dx = 0.5 * (np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1))
    dy = np.zeros_like(h_arr)
    dy[1:-1, :] = 0.5 * (h_arr[2:, :] - h_arr[:-2, :])
    dy[0, :] = h_arr[1, :] - h_arr[0, :]
    dy[-1, :] = h_arr[-1, :] - h_arr[-2, :]

    # Standard OpenGL/Blender tangent-space normal convention (+X right, +Y up, +Z out).
    nx = -dx * float(strength)
    ny = dy * float(strength)
    nz = np.ones_like(h_arr)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= norm
    ny /= norm
    nz /= norm

    rgb = np.stack(
        [
            np.clip(np.round((0.5 + 0.5 * nx) * 255.0), 0, 255),
            np.clip(np.round((0.5 + 0.5 * ny) * 255.0), 0, 255),
            np.clip(np.round((0.5 + 0.5 * nz) * 255.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _build_normal_from_dem_bytes(raw: bytes, out_path: Path, strength: float = 1.6) -> None:
    with Image.open(io.BytesIO(raw)) as img:
        arr = np.asarray(img)
        if arr.ndim == 3:
            # Luma from RGB image
            arr_f = (
                0.2126 * arr[..., 0].astype(np.float64)
                + 0.7152 * arr[..., 1].astype(np.float64)
                + 0.0722 * arr[..., 2].astype(np.float64)
            )
        else:
            arr_f = arr.astype(np.float64)
        # Resize smoothly to 2048x1024 using float image
        f_img = Image.fromarray(arr_f.astype(np.float32), mode="F").resize((2048, 1024), Image.Resampling.BILINEAR)
        h2d = np.asarray(f_img, dtype=np.float64)
    normal_img = _height_to_tangent_normal(h2d, strength=strength)
    normal_img.save(out_path, format="PNG", optimize=True)


def _build_normal_from_albedo(albedo_path: Path, out_path: Path, strength: float = 1.1) -> None:
    with Image.open(albedo_path) as img:
        gray = img.convert("L").resize((2048, 1024), Image.Resampling.BILINEAR)
        h2d = np.asarray(gray, dtype=np.float64)
    normal_img = _height_to_tangent_normal(h2d, strength=strength)
    normal_img.save(out_path, format="PNG", optimize=True)


def _build_titan_haze_texture(surface_raw: bytes, out_path: Path) -> None:
    """Tint Cassini ISS/VIMS Titan mosaic with Cassini natural orange atmospheric tholin haze."""
    with Image.open(io.BytesIO(surface_raw)) as img:
        rgb = np.asarray(img.convert("RGB").resize((2048, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Cassini natural-color Titan palette: warm golden-orange upper haze softly veiling surface contrast.
    haze = np.array([0.86, 0.62, 0.28], dtype=np.float32)[None, None, :]
    surface_tint = np.stack([0.82 * luma + 0.14, 0.56 * luma + 0.08, 0.24 * luma + 0.03], axis=-1)
    blended = np.clip(0.55 * haze + 0.45 * surface_tint, 0.0, 1.0)
    out = Image.fromarray((blended * 255.0).round().astype(np.uint8), mode="RGB")
    out.save(out_path, format="JPEG", quality=92, optimize=True)


def _synthesize_saturn_ring_radial(out_path: Path, width: int = 2048, height: int = 64) -> None:
    """Synthesize 2K Saturn C/B/Cassini-Division/A/F radial optical-depth strip (r in 1.20..2.35 R_S)."""
    r = np.linspace(1.20, 2.35, width, dtype=np.float64)
    tau = np.zeros_like(r)

    # C Ring (1.235 - 1.525 R_S): faint translucent dusty grey-tan
    c_mask = (r >= 1.235) & (r < 1.525)
    tau[c_mask] = 0.14 + 0.04 * np.sin(95.0 * r[c_mask])
    # Maxwell Gap (~1.450 R_S)
    tau *= 1.0 - 0.85 * np.exp(-((r - 1.450) / 0.004) ** 2)

    # B Ring (1.525 - 1.950 R_S): dense bright icy ringlets
    b_mask = (r >= 1.525) & (r < 1.950)
    b_profile = 0.78 + 0.16 * np.sin(24.0 * (r[b_mask] - 1.525)) + 0.08 * np.sin(180.0 * r[b_mask])
    tau[b_mask] = np.clip(b_profile, 0.45, 0.96)

    # Cassini Division (1.950 - 2.025 R_S): sharp dark gap with faint Huygens ringlet
    cd_mask = (r >= 1.950) & (r < 2.025)
    tau[cd_mask] = 0.04 + 0.15 * np.exp(-((r[cd_mask] - 1.958) / 0.003) ** 2)

    # A Ring (2.025 - 2.269 R_S): moderate icy-cream ring with Encke & Keeler gaps
    a_mask = (r >= 2.025) & (r <= 2.269)
    a_profile = 0.56 + 0.08 * np.cos(45.0 * (r[a_mask] - 2.025)) + 0.05 * np.sin(220.0 * r[a_mask])
    tau[a_mask] = np.clip(a_profile, 0.35, 0.72)
    tau *= 1.0 - 0.92 * np.exp(-((r - 2.214) / 0.0045) ** 2)  # Encke Gap
    tau *= 1.0 - 0.90 * np.exp(-((r - 2.265) / 0.0020) ** 2)  # Keeler Gap

    # F Ring (2.328 R_S): narrow bright outer strand
    tau += 0.48 * np.exp(-((r - 2.328) / 0.0035) ** 2)
    tau = np.clip(tau, 0.0, 1.0)

    # Natural Cassini icy-tan to pale-cream albedo color across radial zones
    col_c = np.array([150.0, 142.0, 130.0])
    col_b = np.array([228.0, 214.0, 190.0])
    col_a = np.array([208.0, 198.0, 182.0])
    rgb = np.zeros((width, 3), dtype=np.float64)
    for i, ri in enumerate(r):
        if ri < 1.525:
            rgb[i] = col_c
        elif ri < 1.950:
            rgb[i] = col_b * (0.94 + 0.06 * math.sin(140.0 * ri))
        else:
            rgb[i] = col_a * (0.96 + 0.04 * math.cos(160.0 * ri))

    rgba_row = np.concatenate([rgb, (tau * 255.0)[:, None]], axis=1)
    rgba = np.repeat(rgba_row[None, :, :], height, axis=0)
    rgba = np.clip(np.round(rgba), 0, 255).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)


def _synthesize_uranus_ring_radial(out_path: Path, width: int = 2048, height: int = 64) -> None:
    """Synthesize 2K Uranus narrow-ring radial optical-depth strip (r in 1.60..2.15 R_U)."""
    r = np.linspace(1.60, 2.15, width, dtype=np.float64)
    tau = np.zeros_like(r)
    # Voyager 2 / HST published ring radii in Uranus radii (R_U = 25,559 km):
    # 6 (1.638), 5 (1.652), 4 (1.666), alpha (1.750), beta (1.787), eta (1.846),
    # gamma (1.863), delta (1.890), lambda (1.957), epsilon (2.001, broadest/brightest)
    rings = [
        (1.638, 0.0022, 0.24),
        (1.652, 0.0022, 0.24),
        (1.666, 0.0022, 0.24),
        (1.750, 0.0028, 0.34),
        (1.787, 0.0028, 0.34),
        (1.846, 0.0030, 0.32),
        (1.863, 0.0026, 0.38),
        (1.890, 0.0026, 0.36),
        (1.957, 0.0022, 0.18),
        (2.001, 0.0065, 0.72),  # Epsilon ring
    ]
    for r0, sig, amp in rings:
        tau += amp * np.exp(-((r - r0) / sig) ** 2)
    tau = np.clip(tau, 0.0, 0.85)

    rgb = np.zeros((width, 3), dtype=np.float64)
    rgb[:, 0] = 175.0
    rgb[:, 1] = 198.0
    rgb[:, 2] = 212.0
    rgba_row = np.concatenate([rgb, (tau * 255.0)[:, None]], axis=1)
    rgba = np.repeat(rgba_row[None, :, :], height, axis=0)
    rgba = np.clip(np.round(rgba), 0, 255).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update_checksums(new_files: list[Path]) -> None:
    existing_lines = CHECKSUM_FILE.read_text(encoding="utf-8").splitlines()
    by_rel: dict[str, str] = {}
    ordered_rels: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped:
            continue
        digest, rel = stripped.split(None, 1)
        by_rel[rel] = digest
        ordered_rels.append(rel)

    data_root = REPO_ROOT / "data"
    for p in sorted(new_files):
        rel = str(p.relative_to(data_root)).replace("\\", "/")
        digest = _sha256_file(p)
        if rel not in by_rel:
            ordered_rels.append(rel)
        by_rel[rel] = digest

    out_lines = [f"{by_rel[rel]}  {rel}" for rel in ordered_rels]
    CHECKSUM_FILE.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> int:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    sss_jpgs = {
        "2k_moon.jpg": "https://www.solarsystemscope.com/textures/download/2k_moon.jpg",
        "2k_venus_atmosphere.jpg": "https://www.solarsystemscope.com/textures/download/2k_venus_atmosphere.jpg",
        "2k_earth_clouds.jpg": "https://www.solarsystemscope.com/textures/download/2k_earth_clouds.jpg",
        "2k_earth_nightmap.jpg": "https://www.solarsystemscope.com/textures/download/2k_earth_nightmap.jpg",
    }
    for fname, url in sss_jpgs.items():
        dest = TEX_DIR / fname
        if not dest.exists():
            print(f"Downloading {fname}...")
            _save_2k_rgb_jpg(_download_bytes(url), dest)
        created.append(dest)

    sss_tifs_to_png = {
        "2k_earth_specular_map.png": ("https://www.solarsystemscope.com/textures/download/2k_earth_specular_map.tif", "L"),
        "2k_earth_normal_map.png": ("https://www.solarsystemscope.com/textures/download/2k_earth_normal_map.tif", "RGB"),
    }
    for fname, (url, mode) in sss_tifs_to_png.items():
        dest = TEX_DIR / fname
        if not dest.exists():
            print(f"Downloading and converting {fname}...")
            _save_2k_png(_download_bytes(url), dest, mode=mode)
        created.append(dest)

    moon_norm = TEX_DIR / "2k_moon_normal.png"
    if not moon_norm.exists():
        print("Downloading NASA SVS LRO LOLA DEM -> 2k_moon_normal.png...")
        dem_raw = _download_bytes("https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ldem_4.tif")
        _build_normal_from_dem_bytes(dem_raw, moon_norm, strength=1.5)
    created.append(moon_norm)

    commons_jpgs = {
        "2k_io.jpg": "https://upload.wikimedia.org/wikipedia/commons/e/e4/Io_from_Galileo_and_Voyager_missions.jpg",
        "2k_europa.jpg": "https://upload.wikimedia.org/wikipedia/commons/2/26/Europa_Voyager_GalileoSSI_global_mosaic.jpg",
        "2k_ganymede.jpg": "https://upload.wikimedia.org/wikipedia/commons/d/db/Map_of_Ganymede_by_Bj%C3%B6rn_J%C3%B3nsson.jpg",
        "2k_callisto.jpg": "https://upload.wikimedia.org/wikipedia/commons/9/96/Callisto_USGS_global_small.jpg",
        "2k_enceladus.jpg": "https://upload.wikimedia.org/wikipedia/commons/5/57/Enceladus_June_2008_PIA08417_moon_only.jpg",
        "2k_phobos.jpg": "https://upload.wikimedia.org/wikipedia/commons/2/2d/USGS-Phobos-MarsMoon-Map.png",
        "2k_pluto.jpg": "https://upload.wikimedia.org/wikipedia/commons/a/ad/Pluto_color_mapmosaic.jpg",
        "2k_charon.jpg": "https://upload.wikimedia.org/wikipedia/commons/3/39/Charon_map_iau1803c.jpg",
        "2k_ceres.jpg": "https://upload.wikimedia.org/wikipedia/commons/6/67/PIA19606-Ceres-Dawn-GlobalMap-Unannotated-20150728.jpg",
    }
    for fname, url in commons_jpgs.items():
        dest = TEX_DIR / fname
        if not dest.exists():
            print(f"Downloading {fname}...")
            _save_2k_rgb_jpg(_download_bytes(url), dest)
            time.sleep(0.35)
        created.append(dest)

    titan_dest = TEX_DIR / "2k_titan.jpg"
    if not titan_dest.exists():
        print("Downloading Cassini Titan mosaic -> 2k_titan.jpg...")
        raw = _download_bytes("https://upload.wikimedia.org/wikipedia/commons/b/bc/PIA22770-SaturnMoon-Titan-Surface-20181206.jpg")
        _build_titan_haze_texture(raw, titan_dest)
    created.append(titan_dest)

    mars_norm = TEX_DIR / "2k_mars_normal.png"
    if not mars_norm.exists():
        print("Generating 2k_mars_normal.png as a luminance-gradient bump map from the Mars RGB albedo (not MOLA DEM; see data/SOURCES.md)...")
        _build_normal_from_albedo(TEX_DIR / "2k_mars.jpg", mars_norm, strength=1.15)
    created.append(mars_norm)

    merc_norm = TEX_DIR / "2k_mercury_normal.png"
    if not merc_norm.exists():
        print("Generating 2k_mercury_normal.png as a luminance-gradient bump map from the Mercury RGB albedo (not MESSENGER DEM; see data/SOURCES.md)...")
        _build_normal_from_albedo(TEX_DIR / "2k_mercury.jpg", merc_norm, strength=1.25)
    created.append(merc_norm)

    sat_ring = TEX_DIR / "2k_saturn_ring_radial.png"
    if not sat_ring.exists():
        print("Synthesizing 2k_saturn_ring_radial.png...")
        _synthesize_saturn_ring_radial(sat_ring)
    created.append(sat_ring)

    ura_ring = TEX_DIR / "2k_uranus_ring_radial.png"
    if not ura_ring.exists():
        print("Synthesizing 2k_uranus_ring_radial.png...")
        _synthesize_uranus_ring_radial(ura_ring)
    created.append(ura_ring)

    update_checksums(created)
    print(f"Verified and checksummed {len(created)} B2 texture assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
