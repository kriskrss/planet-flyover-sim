"""Cycles Metal + OpenVDB Volume Builders for Nebulae, Galaxies & Star Coronas (Rig v8 M1.3).

Replaces flat translucent UV-sphere shells, POLY curve sticks, hard-edged
star halo bubbles, and realized-icosphere confetti with true 3D sparse
OpenVDB (.vdb) volumes rendered on Cycles Metal with GPU OpenImageDenoise,
plus native zero-RealizeInstances PointCloud accents (GeometryNodeMeshToPoints).

Backend selection:
  1. Primary: OpenVDB `.vdb` grids serialized via Blender 5.3's bundled
     ``openvdb`` Python module (file format version 225, binary-compatible
     with Homebrew OpenVDB 14.0.0 ``/opt/homebrew/bin/vdb_print``) and
     loaded into native Blender ``Volume`` datablocks with disk caching.
  2. Fallback: Blender 5.3 native Geometry Nodes Volume Grids
     (``GeometryNodeCubeGridTopology`` / ``GeometryNodePointsToVolume``)
     when ``openvdb`` Python bindings are unavailable.

Every 3D volumetric field synthesizer is pure NumPy, deterministic by seed,
and headless-testable outside Blender (``bpy`` and ``openvdb`` are imported
lazily). Calling Blender scene builders without ``bpy`` raises RuntimeError.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blender_kit.compat_53 import PALETTE_HEX, ensure_node_tree, hex_to_linear_rgba
from blender_kit.materials import blackbody_rgb

try:
    import bpy
except ImportError:  # Pure field synthesizers & helpers run headless outside Blender.
    bpy = None  # type: ignore[assignment]


#: Default OpenVDB cache directory under the repo build cache (never tracked in git).
DEFAULT_VDB_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "openvdb_v8"

#: Homebrew OpenVDB 14.0.0 CLI inspector path when installed.
VDB_PRINT_BIN = Path("/opt/homebrew/bin/vdb_print")

#: Supported volumetric nebula morphologies (matching morphology.NEBULA_KINDS).
VOLUME_NEBULA_KINDS = (
    "planetary_nebula_shell",
    "supernova_remnant_filaments",
    "hii_emission_complex",
)

#: Supported volumetric galaxy morphologies (matching morphology._GALAXY_BUILDERS).
VOLUME_GALAXY_KINDS = (
    "barred_spiral",
    "spiral",
    "giant_elliptical_cd",
    "irregular_magellanic",
    "dwarf_spheroidal",
)

#: Corona outer extent in stellar radii. Smooth radial falloff reaches exact
#: zero well inside this bound so there is never a hard outer bubble edge.
VOLUMETRIC_CORONA_OUTER_FACTOR = 3.2


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError(
            "volume_builders scene functions must run inside Blender (bpy is unavailable)."
        )
    return bpy


def detect_openvdb_backend() -> dict[str, Any]:
    """Report which OpenVDB / Volume Grid backend is active on this host."""
    has_py_openvdb = False
    openvdb_mod_info = None
    try:
        import openvdb  # type: ignore[import-not-found]

        has_py_openvdb = hasattr(openvdb, "FloatGrid") and hasattr(openvdb, "write")
        openvdb_mod_info = getattr(openvdb, "__file__", "builtin")
    except ImportError:
        pass

    vdb_print_path = shutil.which("vdb_print") or (
        str(VDB_PRINT_BIN) if VDB_PRINT_BIN.exists() else None
    )
    vdb_print_version = None
    if vdb_print_path:
        try:
            proc = subprocess.run(
                [vdb_print_path, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            txt = (proc.stdout or proc.stderr or "").strip()
            if txt:
                vdb_print_version = txt.splitlines()[0]
        except Exception:
            pass

    if has_py_openvdb:
        backend = "openvdb_vdb"
        reason = (
            "Blender 5.3 bundled openvdb Python bindings write Blosc-compressed "
            "OpenVDB format-225 .vdb files directly, validated by Homebrew "
            "OpenVDB 14.0.0 vdb_print."
        )
    else:
        backend = "blender_native_volume_grid_fallback"
        reason = (
            "Python openvdb module unavailable in current interpreter; "
            "falling back to Blender 5.3 native Volume Grids."
        )

    return {
        "backend": backend,
        "has_py_openvdb": has_py_openvdb,
        "openvdb_module": openvdb_mod_info,
        "vdb_print_path": vdb_print_path,
        "vdb_print_version": vdb_print_version,
        "reason": reason,
    }


def verify_vdb_file(vdb_path: str | Path) -> dict[str, Any]:
    """Inspect a serialized ``.vdb`` file via Homebrew OpenVDB ``vdb_print`` if installed."""
    p = Path(vdb_path)
    if not p.exists() or p.stat().st_size <= 0:
        raise FileNotFoundError(f"VDB file missing or empty: {p}")

    result: dict[str, Any] = {
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "vdb_print_ok": False,
        "grids": [],
        "raw_summary": "",
    }
    vdb_print = shutil.which("vdb_print") or (
        str(VDB_PRINT_BIN) if VDB_PRINT_BIN.exists() else None
    )
    if not vdb_print:
        return result

    proc = subprocess.run(
        [vdb_print, str(p)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    out = (proc.stdout or "").strip()
    result["raw_summary"] = out
    result["vdb_print_ok"] = proc.returncode == 0
    if proc.returncode == 0:
        grids = []
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0] in ("density", "emission", "color", "dust", "temperature"):
                grids.append(parts[0])
        result["grids"] = grids
    return result


# ---------------------------------------------------------------------------
# Cycles Metal + OIDN GPU Render Configuration
# ---------------------------------------------------------------------------


def configure_cycles_metal_render(
    scene: Any,
    width: int = 1080,
    height: int = 1920,
    samples: int = 12,
    fps: int = 30,
    color_mode: str = "RGB",
    color_depth: str = "16",
    dither_intensity: float = 1.0,
    use_denoising: bool = True,
    denoising_input_passes: str = "RGB",
    denoising_prefilter: str = "NONE",
    use_adaptive_sampling: bool = True,
    adaptive_threshold: float = 0.04,
    volume_step_rate: float = 1.8,
    volume_max_steps: int = 128,
    volume_bounces: int = 0,
    max_bounces: int = 2,
    use_persistent_data: bool = True,
    png_compression: int = 15,
) -> dict[str, Any]:
    """Configure Blender 5.3 Cycles on Apple Silicon Metal GPU with OIDN denoising.

    Tuned for astrophysical emissive + absorptive OpenVDB volumes to hit
    ``<= 1.0 s/frame`` at 1080x1920 on Apple M4 Max while preserving AgX
    High Contrast color management and 16-bit PNG output.
    """
    b = _require_bpy()
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = str(color_mode)
    scene.render.image_settings.color_depth = str(color_depth)
    if hasattr(scene.render.image_settings, "compression"):
        scene.render.image_settings.compression = int(png_compression)
    scene.render.dither_intensity = float(dither_intensity)
    scene.render.use_persistent_data = bool(use_persistent_data)

    # Activate Metal GPU device(s) exclusively so Cycles never stalls on CPU tiles.
    metal_devices: list[str] = []
    cycles_addon = b.context.preferences.addons.get("cycles")
    if cycles_addon is not None:
        prefs = cycles_addon.preferences
        try:
            prefs.compute_device_type = "METAL"
        except Exception:
            pass
        prefs.refresh_devices()
        for dev in prefs.devices:
            is_metal = getattr(dev, "type", "") == "METAL"
            dev.use = is_metal
            if is_metal:
                metal_devices.append(str(dev.name))

    c = scene.cycles
    c.device = "GPU" if metal_devices else "CPU"
    c.samples = int(samples)
    c.use_adaptive_sampling = bool(use_adaptive_sampling)
    c.adaptive_threshold = float(adaptive_threshold)
    c.max_bounces = int(max_bounces)
    c.diffuse_bounces = min(1, int(max_bounces))
    c.glossy_bounces = min(1, int(max_bounces))
    c.transmission_bounces = 0
    c.volume_bounces = int(volume_bounces)
    c.transparent_max_bounces = 4
    c.volume_step_rate = float(volume_step_rate)
    c.volume_preview_step_rate = float(volume_step_rate)
    c.volume_max_steps = int(volume_max_steps)

    c.use_denoising = bool(use_denoising)
    if use_denoising:
        try:
            c.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
        try:
            c.denoising_input_passes = str(denoising_input_passes)
        except Exception:
            pass
        try:
            c.denoising_prefilter = str(denoising_prefilter)
        except Exception:
            pass
        if hasattr(c, "denoising_use_gpu"):
            c.denoising_use_gpu = bool(metal_devices)

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"
    scene.view_settings.exposure = 0.0

    return {
        "engine": scene.render.engine,
        "device": c.device,
        "metal_devices": metal_devices,
        "samples": int(c.samples),
        "use_denoising": bool(c.use_denoising),
        "denoiser": str(getattr(c, "denoiser", "")),
        "denoising_use_gpu": bool(getattr(c, "denoising_use_gpu", False)),
        "use_persistent_data": bool(scene.render.use_persistent_data),
        "volume_step_rate": float(c.volume_step_rate),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy 3D Spectral Turbulence & Domain-Warp Primitives (Headless-Safe)
# ---------------------------------------------------------------------------


def _smoothstep(
    edge0: float | np.ndarray,
    edge1: float | np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    denom = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    safe_denom = np.where(np.abs(denom) < 1e-9, np.where(denom >= 0.0, 1e-9, -1e-9), denom)
    t = np.clip((x - edge0) / safe_denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _fft_turbulence_3d(
    shape: tuple[int, int, int],
    seed: int,
    beta: float = 3.6,
    k_min: float = 1.5,
    k_max: float | None = None,
) -> np.ndarray:
    """Fast deterministic 3D Kolmogorov/fBM turbulence via spectral synthesis.

    Returns a zero-mean, unit-std float32 field of exact ``shape`` in O(N log N).
    Power spectrum P(k) ~ k^(-beta) produces physically authentic multiscale
    interstellar medium (ISM) clouds, ridges, and wisps.
    """
    nx, ny, nz = (int(shape[0]), int(shape[1]), int(shape[2]))
    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal((nx, ny, nz), dtype=np.float32)
    spec = np.fft.rfftn(white)

    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kz = np.fft.rfftfreq(nz) * nz
    kk = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)

    amp = np.zeros_like(kk, dtype=np.float32)
    mask = kk >= float(k_min)
    if k_max is not None:
        mask &= kk <= float(k_max)
    amp[mask] = (kk[mask] ** (-0.5 * float(beta))).astype(np.float32)

    field = np.fft.irfftn(spec * amp, s=(nx, ny, nz), axes=(0, 1, 2)).astype(np.float32)
    std = float(field.std())
    if std > 1e-8:
        field = (field - float(field.mean())) / std
    return field


def _sample_trilinear_periodic(field: np.ndarray, ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Periodic trilinear lookup for 3D domain-warped turbulence."""
    nx, ny, nz = field.shape
    x0 = np.floor(ix).astype(np.int32)
    y0 = np.floor(iy).astype(np.int32)
    z0 = np.floor(iz).astype(np.int32)
    fx = (ix - x0).astype(np.float32)
    fy = (iy - y0).astype(np.float32)
    fz = (iz - z0).astype(np.float32)

    x0m = x0 % nx
    x1m = (x0 + 1) % nx
    y0m = y0 % ny
    y1m = (y0 + 1) % ny
    z0m = z0 % nz
    z1m = (z0 + 1) % nz

    c000 = field[x0m, y0m, z0m]
    c100 = field[x1m, y0m, z0m]
    c010 = field[x0m, y1m, z0m]
    c110 = field[x1m, y1m, z0m]
    c001 = field[x0m, y0m, z1m]
    c101 = field[x1m, y0m, z1m]
    c011 = field[x0m, y1m, z1m]
    c111 = field[x1m, y1m, z1m]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return (c0 * (1.0 - fz) + c1 * fz).astype(np.float32)


def _domain_warped_fbm(
    shape: tuple[int, int, int],
    seed: int,
    warp_voxels: float = 8.0,
    beta: float = 3.5,
) -> np.ndarray:
    """Domain-warped 3D fBM producing swirling astrophysical gas filaments."""
    nx, ny, nz = shape
    base = _fft_turbulence_3d(shape, seed=seed, beta=beta, k_min=1.5)
    wx = _fft_turbulence_3d(shape, seed=seed + 101, beta=4.4, k_min=1.0, k_max=6.0)
    wy = _fft_turbulence_3d(shape, seed=seed + 202, beta=4.4, k_min=1.0, k_max=6.0)
    wz = _fft_turbulence_3d(shape, seed=seed + 303, beta=4.4, k_min=1.0, k_max=6.0)

    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nz, dtype=np.float32),
        indexing="ij",
    )
    w = float(warp_voxels)
    return _sample_trilinear_periodic(base, gx + w * wx, gy + w * wy, gz + w * wz)


def _radial_boundary_taper(r_norm: np.ndarray, start: float = 0.72, end: float = 0.96) -> np.ndarray:
    """C^1 smooth taper to exact zero well before the VDB bounding box."""
    return (1.0 - _smoothstep(start, end, r_norm)).astype(np.float32)


def _prune_below(arr: np.ndarray, threshold: float) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    out[out < float(threshold)] = 0.0
    return out


# ---------------------------------------------------------------------------
# 1. Volumetric Nebula Synthesizer (H II / Supernova Remnant / Planetary)
# ---------------------------------------------------------------------------


def synthesize_nebula_volume(
    kind: str = "hii_emission_complex",
    radius: float = 1.0,
    resolution: int = 112,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize 3D volumetric fields for one nebula class (pure NumPy).

    Produces sparse, zero-hard-edge 3D grids:
      - ``density``: overall gas optical density
      - ``emission``: HDR volumetric emission strength
      - ``color``: per-voxel linear RGB (multi-band H-alpha / [O III] / [S II] / synchrotron)
      - ``dust``: cold absorbing molecular dust pillars / knots / lanes

    Zero flat UV spheres, zero POLY curve sticks, zero cone pillars.
    """
    if kind not in VOLUME_NEBULA_KINDS:
        raise ValueError(f"Unknown nebula kind {kind!r}; expected one of {VOLUME_NEBULA_KINDS}")
    r_scene = float(radius)
    if r_scene <= 0.0:
        raise ValueError("nebula radius must be positive")
    n = int(resolution)
    if n < 24:
        raise ValueError("resolution must be >= 24")

    # Box spans [-1.25 R, +1.25 R] so all wisps decay cleanly to 0 before the box edge.
    half_extent = 1.25 * r_scene
    voxel_size = (2.0 * half_extent) / float(n)
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    box_taper = _radial_boundary_taper(rr, 0.70, 0.96)

    warp = _domain_warped_fbm((n, n, n), seed=seed, warp_voxels=0.075 * n, beta=3.5)
    fine = _fft_turbulence_3d((n, n, n), seed=seed + 17, beta=3.1, k_min=3.0)
    ridge = np.clip(1.0 - np.abs(warp), 0.0, 1.0) ** 2.6
    fine_ridge = np.clip(1.0 - np.abs(fine), 0.0, 1.0) ** 2.2

    color = np.zeros((n, n, n, 3), dtype=np.float32)
    dust = np.zeros((n, n, n), dtype=np.float32)
    stars_xyz = np.zeros((0, 3), dtype=np.float32)
    stars_rgb = np.zeros((0, 4), dtype=np.float32)
    stars_rad = np.zeros((0,), dtype=np.float32)
    stars_str = np.zeros((0,), dtype=np.float32)

    rng = np.random.default_rng(int(seed) + 555)

    if kind == "hii_emission_complex":
        # Sculpted H II cavity (Carina / Eagle / Orion aesthetic):
        # Deep [O III] turquoise-sapphire inner cavity, razor-bright gold-amber
        # photo-evaporating pillar rims, rich H-alpha crimson-magenta outer clouds,
        # and 3 dense dark absorbing molecular dust pillars carved in 3D.
        cavity_r = np.sqrt(
            (xx + 0.04) ** 2 + (yy - 0.02) ** 2 + (zz - 0.16) ** 2
        ) + 0.16 * warp
        cavity_shell = np.exp(-((cavity_r - 0.42) / 0.15) ** 2) * (0.20 + 1.35 * ridge)
        outer_cloud = (
            np.exp(-((rr - 0.54) / 0.25) ** 2)
            * np.clip(0.25 + 0.65 * warp + 0.35 * fine, 0.0, 1.6) ** 1.4
        )
        inner_glow = (
            np.exp(-(cavity_r / 0.38) ** 2)
            * np.clip(0.35 + 0.45 * fine + 0.30 * ridge, 0.0, 1.3)
        )

        # Photo-evaporating pillar trunks carved in 3D from cold molecular dust.
        pillar_specs = [
            # (base_x, base_y, base_z, tip_x, tip_y, tip_z, base_rad, tip_rad)
            (-0.34, -0.08, -0.76, -0.10, 0.02, 0.24, 0.22, 0.062),
            (0.08, -0.14, -0.80, 0.12, -0.02, 0.02, 0.18, 0.052),
            (0.42, -0.04, -0.72, 0.26, 0.02, 0.12, 0.15, 0.048),
        ]
        pillar_mask = np.zeros((n, n, n), dtype=np.float32)
        pillar_rim = np.zeros((n, n, n), dtype=np.float32)
        for bx, by, bz, tx, ty, tz, brad, trad in pillar_specs:
            vx, vy, vz = tx - bx, ty - by, tz - bz
            seg_len2 = vx * vx + vy * vy + vz * vz + 1e-9
            t = np.clip(((xx - bx) * vx + (yy - by) * vy + (zz - bz) * vz) / seg_len2, 0.0, 1.0)
            px = bx + t * vx
            py = by + t * vy
            pz = bz + t * vz
            # Turbulent organic column trunk with billowing knuckles.
            dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2 + (zz - pz) ** 2)
            col_rad = (brad * (1.0 - t) + trad * t) * (1.0 + 0.30 * warp + 0.14 * fine)
            col_rad = np.maximum(col_rad, 0.02)
            end_cap = _smoothstep(0.0, 0.06, t) * (1.0 - _smoothstep(0.93, 1.0, t))
            core = _smoothstep(col_rad * 1.04, col_rad * 0.52, dist) * end_cap
            rim = np.exp(-((dist - col_rad * 0.96) / (0.032 + 0.014 * (1.0 - t))) ** 2) * end_cap
            # Brightest ionization rim facing the upper OB cavity (+Z).
            rim *= (0.30 + 1.15 * _smoothstep(-0.15, 0.92, t))
            pillar_mask = np.maximum(pillar_mask, core.astype(np.float32))
            pillar_rim = np.maximum(pillar_rim, rim.astype(np.float32))

        # Sculpted filamentary emission veils + crisp ionization fronts (kept below AgX whiteout).
        filaments = 0.55 * cavity_shell + 0.42 * outer_cloud * (0.25 + 1.05 * fine_ridge)
        emission = (
            0.52 * inner_glow
            + 0.95 * filaments
            + 2.40 * pillar_rim
        ) * box_taper
        # Zero emission deep inside dense cold molecular dust trunks so silhouettes read razor-sharp.
        emission *= np.clip(1.0 - 1.15 * pillar_mask, 0.0, 1.0)

        dust = (
            4.20 * pillar_mask
            + 0.85 * outer_cloud * np.clip(-warp, 0.0, 1.6)
        ) * box_taper
        density = (0.30 * emission + 0.95 * dust) * box_taper

        # Rich deep Hubble/SHO palette (saturated linear Rec.709):
        #   [O III] deep cyan-teal in hot upper cavity
        #   Warm molten gold-amber on photo-evaporating ionization rims
        #   H-alpha deep crimson-rose & royal violet in outer billowing clouds
        c_oiii = np.array([0.04, 0.62, 0.96], dtype=np.float32)
        c_gold = np.array([1.00, 0.46, 0.06], dtype=np.float32)
        c_halpha = np.array([0.92, 0.08, 0.24], dtype=np.float32)
        c_violet = np.array([0.34, 0.05, 0.46], dtype=np.float32)

        w_oiii = (1.65 * inner_glow + 0.55 * cavity_shell * _smoothstep(-0.15, 0.55, zz))[..., None]
        w_gold = (2.80 * pillar_rim + 0.50 * cavity_shell * ridge)[..., None]
        w_ha = (1.15 * outer_cloud * (0.40 + 0.70 * ridge) + 0.35 * cavity_shell * _smoothstep(0.35, -0.35, zz))[..., None]
        w_vio = (0.65 * outer_cloud * _smoothstep(0.42, 0.84, rr))[..., None]
        w_sum = w_oiii + w_gold + w_ha + w_vio + 1e-6
        color = (w_oiii * c_oiii + w_gold * c_gold + w_ha * c_halpha + w_vio * c_violet) / w_sum

        # Sparse young OB stars embedded inside the upper ionized cavity (natural pinpoints).
        n_ob = 22
        ob_pos = rng.normal(0.0, 0.22 * r_scene, (n_ob, 3)).astype(np.float32)
        ob_pos[:, 2] += 0.24 * r_scene
        stars_xyz = ob_pos
        stars_rad = rng.uniform(0.0035, 0.0085, n_ob).astype(np.float32) * r_scene
        stars_str = rng.uniform(1.4, 3.8, n_ob).astype(np.float32)
        stars_rgb = np.ones((n_ob, 4), dtype=np.float32)
        for i in range(n_ob):
            teff = float(rng.uniform(9500.0, 26000.0))
            stars_rgb[i, :3] = blackbody_rgb(teff)

    elif kind == "supernova_remnant_filaments":
        # Crab / Veil supernova remnant class:
        #   - Central saturated sapphire-cyan synchrotron pulsar wind nebula (PWN) torus + polar wisps
        #   - Sharp lacy 3D Rayleigh-Taylor ridged cellular filamentary web with dark voids between strands
        #   - Shocked H-alpha vermilion-crimson, [S II] molten gold, and [O III] emerald-teal outer cage
        r_ell = np.sqrt((xx / 0.90) ** 2 + (yy / 0.80) ** 2 + (zz / 0.70) ** 2)
        r_warped = r_ell + 0.14 * warp

        # High-contrast intersecting 3D lacy filament network (deep voids between filaments!)
        warp2 = _domain_warped_fbm((n, n, n), seed=seed + 333, warp_voxels=0.065 * n, beta=3.1)
        fil_net1 = np.clip(1.0 - np.abs(warp), 0.0, 1.0) ** 5.5
        fil_net2 = np.clip(1.0 - np.abs(warp2), 0.0, 1.0) ** 5.5
        fil_strands = np.clip(
            3.40 * fil_net1 * fil_net2 + 0.55 * (fil_net1 + fil_net2) * (fine_ridge ** 1.4),
            0.0,
            2.6,
        )
        # Hard-carve low floor so inter-filament space stays crisp dark space.
        fil_strands = np.where(fil_strands > 0.06, fil_strands, 0.0).astype(np.float32)

        shell_env = np.exp(-((r_warped - 0.64) / 0.19) ** 2)
        outer_wisps = np.exp(-((r_warped - 0.76) / 0.20) ** 2) * (fine_ridge ** 2.2)

        # Synchrotron PWN interior: crisp glowing cyan-sapphire torus + sculpted inner haze (no whiteout!).
        r_cyl = np.sqrt(xx * xx + yy * yy)
        pwn_torus = np.exp(-((r_cyl - 0.18) / 0.072) ** 2 - (zz / 0.055) ** 2)
        pwn_haze = np.exp(-(r_ell / 0.42) ** 2) * (0.45 + 0.45 * np.clip(0.4 + 0.5 * warp, 0.0, 1.4))
        pwn_jet = np.exp(-(r_cyl / 0.042) ** 2) * np.exp(-((np.abs(zz) - 0.17) / 0.16) ** 2)

        fil_em = (2.15 * shell_env * fil_strands + 0.35 * outer_wisps) * box_taper
        pwn_em = (1.05 * pwn_torus + 0.38 * pwn_haze + 0.45 * pwn_jet) * box_taper
        emission = fil_em + pwn_em
        # Shocked internal dust knots absorbing background filaments for 3D depth.
        dust = (0.95 * shell_env * np.clip(-warp, 0.0, 1.4) * np.clip(-warp2, 0.0, 1.4)) * box_taper
        density = (0.28 * emission + 0.75 * dust) * box_taper

        # Saturated Crab multi-band colors (linear Rec.709):
        c_pwn = np.array([0.10, 0.48, 1.00], dtype=np.float32)
        c_pwn_hot = np.array([0.48, 0.82, 1.00], dtype=np.float32)
        c_shock_red = np.array([1.00, 0.14, 0.05], dtype=np.float32)
        c_shock_gold = np.array([1.00, 0.48, 0.06], dtype=np.float32)
        c_oiii = np.array([0.06, 0.82, 0.64], dtype=np.float32)

        outer_mix = _smoothstep(0.48, 0.76, r_warped)
        w_pwn = (pwn_haze + 0.6 * pwn_jet)[..., None]
        w_hot = (1.8 * pwn_torus)[..., None]
        w_red = (fil_em * outer_mix * (0.55 + 0.45 * np.clip(fine, 0.0, 1.0)))[..., None]
        w_gold = (fil_em * (0.35 + 0.65 * outer_mix) * np.clip(0.55 - fine, 0.0, 1.0))[..., None]
        w_oiii = (fil_em * (1.0 - 0.78 * outer_mix))[..., None]
        w_sum = w_pwn + w_hot + w_red + w_gold + w_oiii + 1e-6
        color = (
            w_pwn * c_pwn
            + w_hot * c_pwn_hot
            + w_red * c_shock_red
            + w_gold * c_shock_gold
            + w_oiii * c_oiii
        ) / w_sum

        # Single crisp central pulsar point (zero confetti!).
        stars_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        stars_rad = np.array([0.012 * r_scene], dtype=np.float32)
        stars_str = np.array([5.5], dtype=np.float32)
        stars_rgb = np.array([[0.65, 0.86, 1.0, 1.0]], dtype=np.float32)

    else:
        # planetary_nebula_shell: Bipolar / Ring-Helix volumetric nebula
        # Ionized [O III] turquoise-emerald inner torus, H-alpha coral-crimson
        # outer shock ring & bipolar lobes, turbulent cometary wisps, central white dwarf.
        r_cyl = np.sqrt(xx * xx + yy * yy)
        r_torus = np.sqrt((r_cyl - 0.44) ** 2 + (zz * 1.15) ** 2) + 0.09 * warp
        inner_torus = np.exp(-(r_torus / 0.16) ** 2) * (0.55 + 0.65 * ridge)
        # Bipolar hourglass lobes along Z
        lobe_r = np.sqrt((r_cyl / (0.32 + 0.45 * np.abs(zz))) ** 2 + ((np.abs(zz) - 0.42) / 0.38) ** 2)
        lobes = np.exp(-((lobe_r - 0.78) / 0.18) ** 2) * (0.40 + 0.75 * fine_ridge)
        inner_cavity = np.exp(-(rr / 0.42) ** 2) * (0.45 + 0.35 * np.clip(0.5 + 0.35 * warp, 0.0, 1.4))

        emission = (2.40 * inner_torus + 1.35 * lobes + 0.85 * inner_cavity) * box_taper
        dust = (0.55 * inner_torus * np.clip(-fine, 0.0, 1.4)) * box_taper
        density = (0.30 * emission + 0.65 * dust) * box_taper

        c_oiii = np.array([0.10, 0.86, 0.76], dtype=np.float32)
        c_core = np.array([0.30, 0.78, 1.00], dtype=np.float32)
        c_halpha = np.array([1.00, 0.24, 0.22], dtype=np.float32)
        c_gold = np.array([1.00, 0.62, 0.18], dtype=np.float32)

        w_core = (1.2 * inner_cavity)[..., None]
        w_oiii = (1.8 * inner_torus * (1.0 - _smoothstep(0.40, 0.66, rr)))[..., None]
        w_ha = (1.4 * lobes + 1.5 * inner_torus * _smoothstep(0.44, 0.70, rr))[..., None]
        w_gold = (0.7 * inner_torus * ridge)[..., None]
        w_sum = w_core + w_oiii + w_ha + w_gold + 1e-6
        color = (w_core * c_core + w_oiii * c_oiii + w_ha * c_halpha + w_gold * c_gold) / w_sum

        stars_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        stars_rad = np.array([0.018 * r_scene], dtype=np.float32)
        stars_str = np.array([6.0], dtype=np.float32)
        stars_rgb = np.array([[0.82, 0.92, 1.0, 1.0]], dtype=np.float32)

    density = _prune_below(density, 0.004)
    emission = _prune_below(emission, 0.004)
    dust = _prune_below(dust, 0.004)
    active = (density > 0.0) | (emission > 0.0) | (dust > 0.0)
    color = np.where(active[..., None], np.clip(color, 0.0, 1.0), 0.0).astype(np.float32)

    return {
        "kind": kind,
        "radius": r_scene,
        "resolution": (n, n, n),
        "voxel_size": float(voxel_size),
        "origin_ijk": (-n // 2, -n // 2, -n // 2),
        "density": density,
        "emission": emission,
        "dust": dust,
        "color": color,
        "stars": {
            "positions": stars_xyz,
            "radii": stars_rad,
            "colors": stars_rgb,
            "strengths": stars_str,
        },
        "active_voxel_fraction": float(active.mean()),
    }


# ---------------------------------------------------------------------------
# 2. Volumetric Galaxy Synthesizer (Dust-Laned Logarithmic Spiral & Classes)
# ---------------------------------------------------------------------------


def synthesize_galaxy_volume(
    morphology: str = "barred_spiral",
    radius: float = 1.0,
    resolution_xy: int = 144,
    resolution_z: int = 44,
    arms: int = 2,
    pitch_deg: float = 17.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize 3D volumetric fields for a continuous dusty galaxy (pure NumPy).

    Produces a flattened 3D OpenVDB grid (``resolution_xy x resolution_xy x resolution_z``)
    with continuous Population II golden bulge, logarithmic flocculent spiral arms,
    concave inner dark volumetric dust lanes (``dust`` grid for VolumeAbsorption),
    blue-white OB arm ridges, and magenta H II star-forming knots.

    Zero sparkle-confetti icosphere ellipses, zero flat translucent UV sphere shells.
    """
    if morphology not in VOLUME_GALAXY_KINDS:
        raise ValueError(
            f"Unknown galaxy morphology {morphology!r}; expected one of {VOLUME_GALAXY_KINDS}"
        )
    r_scene = float(radius)
    if r_scene <= 0.0:
        raise ValueError("galaxy radius must be positive")
    nxy = int(resolution_xy)
    nz = int(resolution_z)
    if nxy < 32 or nz < 16:
        raise ValueError("resolution_xy >= 32 and resolution_z >= 16 required")

    # Isotropic voxel spacing so the thin disk sits tightly in Z without wasted voxels.
    half_xy = 1.18 * r_scene
    voxel_size = (2.0 * half_xy) / float(nxy)
    half_z = 0.5 * float(nz) * voxel_size

    xs = np.linspace(-half_xy, half_xy, nxy, dtype=np.float32) / r_scene
    ys = np.linspace(-half_xy, half_xy, nxy, dtype=np.float32) / r_scene
    zs = np.linspace(-half_z, half_z, nz, dtype=np.float32) / r_scene
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    r_xy = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)
    z_norm = zz / max(half_z / r_scene, 1e-6)
    r_box = np.sqrt((r_xy / 1.15) ** 2 + (z_norm * 1.04) ** 2)
    box_taper = _radial_boundary_taper(r_box, 0.72, 0.96)

    turb = _domain_warped_fbm((nxy, nxy, nz), seed=seed, warp_voxels=0.045 * nxy, beta=3.3)
    fine = _fft_turbulence_3d((nxy, nxy, nz), seed=seed + 77, beta=2.9, k_min=4.0)
    clump = np.clip(0.5 + 0.5 * fine, 0.0, 1.5)

    dust = np.zeros((nxy, nxy, nz), dtype=np.float32)

    if morphology in ("barred_spiral", "spiral"):
        n_arms = max(2, int(arms))
        winding = float(n_arms) / math.tan(math.radians(float(pitch_deg)))

        # 1. 3D Hernquist/Sersic golden bulge + optional central bar
        r_bulge = np.sqrt(xx * xx + yy * yy + (zz / 0.44) ** 2)
        bulge = 2.80 * np.exp(-((r_bulge / 0.125) ** 0.82))
        if morphology == "barred_spiral":
            bar_r = np.sqrt((xx / 0.27) ** 2 + (yy / 0.072) ** 2 + (zz / 0.055) ** 2)
            bar = 1.25 * np.exp(-(bar_r ** 1.7)) * (0.85 + 0.15 * np.clip(0.5 + 0.3 * turb, 0.0, 1.4))
            bulge = bulge + bar

        # 2. High-contrast logarithmic spiral density wave + flocculent feathers
        r_safe = np.maximum(r_xy, 0.045)
        log_r = np.log(r_safe)
        phase = float(n_arms) * theta - winding * log_r + 0.42 * turb
        arm_primary = (0.5 + 0.5 * np.cos(phase)) ** 3.8
        # Secondary inter-arm spurs / flocculent feathers at 2x harmonic
        spur_phase = 2.0 * float(n_arms) * theta - 1.18 * winding * log_r + 0.62 * turb
        arm_spur = (0.5 + 0.5 * np.cos(spur_phase + 0.9)) ** 4.4

        # Razor-thin young stellar disk + slightly thicker diffuse old disk
        h_z = 0.024 + 0.030 * np.clip(r_xy, 0.0, 1.0)
        z_prof = np.exp(-0.5 * (zz / h_z) ** 2)
        radial_disk = _smoothstep(0.07, 0.21, r_xy) * np.exp(-r_xy / 0.48)
        # Keep inter-arm diffuse disk very low so dark space separates the spiral arms!
        diffuse_disk = 0.14 * np.exp(-r_xy / 0.42) * np.exp(-0.5 * (zz / (1.4 * h_z)) ** 2)

        clump_sharp = np.clip(0.30 + 0.85 * clump, 0.05, 1.8) ** 1.35
        arm_signal = radial_disk * z_prof * (
            2.10 * arm_primary * clump_sharp
            + 0.72 * arm_spur * clump_sharp
        )

        # 3. Sharp concave inner shock-edge dark volumetric dust veins!
        # Thin absorbing molecular lanes trailing along the inner edge of every arm + radial feathers.
        dust_phase = phase + 0.52 + 0.28 * fine
        dust_ridge = (0.5 + 0.5 * np.cos(dust_phase)) ** 5.8
        dust_filaments = np.clip(1.0 - np.abs(turb + 0.45 * fine), 0.0, 1.0) ** 3.2
        z_dust = np.exp(-0.5 * (zz / (0.48 * h_z)) ** 2)
        dust_radial = _smoothstep(0.06, 0.18, r_xy) * np.exp(-r_xy / 0.55)
        dust = (
            5.40 * dust_radial * z_dust * (0.85 * dust_ridge + 0.55 * dust_filaments)
            * np.clip(0.45 + 0.75 * clump, 0.1, 2.0)
        ) * box_taper

        # 4. Crisp magenta-pink H II star-forming knots beading along the outer spiral ridges
        hii_knots = (
            radial_disk
            * z_dust
            * (arm_primary ** 1.3)
            * np.clip(fine - 0.68, 0.0, 2.2) ** 1.5
            * 3.6
        )

        # Combine volumetric emission (strongly carved by dark dust lanes in 3D)
        emission = (bulge + diffuse_disk + arm_signal + 1.80 * hii_knots) * box_taper
        emission *= np.clip(1.0 - 0.62 * np.clip(dust * 0.45, 0.0, 1.4), 0.08, 1.0)
        density = (0.30 * emission + 0.95 * dust) * box_taper

        # Physically motivated galactic colors (rich linear Rec.709):
        #   Warm ivory-gold core/bulge -> vibrant sapphire-blue OB arms -> hot rose H II knots
        c_core_hot = np.array([1.00, 0.88, 0.66], dtype=np.float32)
        c_bulge_gold = np.array([1.00, 0.58, 0.20], dtype=np.float32)
        c_arm_blue = np.array([0.24, 0.56, 1.00], dtype=np.float32)
        c_hii_pink = np.array([1.00, 0.14, 0.42], dtype=np.float32)

        w_core = (bulge * np.exp(-(r_bulge / 0.11) ** 2))[..., None]
        w_gold = (bulge * 0.75 + diffuse_disk * (1.0 - 0.45 * np.clip(r_xy, 0.0, 1.0)))[..., None]
        w_blue = (1.65 * arm_signal + 0.25 * diffuse_disk * np.clip(r_xy, 0.0, 1.0))[..., None]
        w_pink = (2.40 * hii_knots)[..., None]
        w_sum = w_core + w_gold + w_blue + w_pink + 1e-6
        color = (w_core * c_core_hot + w_gold * c_bulge_gold + w_blue * c_arm_blue + w_pink * c_hii_pink) / w_sum

    elif morphology == "giant_elliptical_cd":
        # Smooth Sersic n=4 golden-amber giant elliptical (IC 1101 class) + faint dust wisps
        r_ell = np.sqrt(xx * xx + (yy / 0.85) ** 2 + (zz / 0.28) ** 2)
        sersic = 2.40 * np.exp(-3.2 * (np.maximum(r_ell, 1e-4) ** 0.32 - 0.32))
        sersic = np.minimum(sersic, 4.5) * (0.90 + 0.12 * clump)
        emission = sersic * box_taper
        dust = (0.20 * np.exp(-(r_ell / 0.45) ** 2) * np.clip(-turb, 0.0, 1.0)) * box_taper
        density = (0.30 * emission + 0.60 * dust) * box_taper

        c_core = np.array([1.00, 0.90, 0.70], dtype=np.float32)
        c_halo = np.array([0.96, 0.56, 0.22], dtype=np.float32)
        t_mix = np.clip(r_ell / 0.65, 0.0, 1.0)[..., None]
        color = (1.0 - t_mix) * c_core + t_mix * c_halo

    elif morphology == "irregular_magellanic":
        # Asymmetric bar + turbulent star-forming OB/H II complexes (LMC/SMC class)
        bar = np.exp(-((xx / 0.48) ** 2 + (yy / 0.18) ** 2 + (zz / 0.12) ** 2))
        knot_a = np.exp(-(((xx - 0.28) / 0.20) ** 2 + ((yy - 0.18) / 0.18) ** 2 + (zz / 0.10) ** 2))
        knot_b = np.exp(-(((xx + 0.24) / 0.22) ** 2 + ((yy + 0.20) / 0.18) ** 2 + (zz / 0.10) ** 2))
        clouds = (1.3 * bar + 1.7 * knot_a + 1.4 * knot_b) * np.clip(0.55 + 0.65 * turb + 0.25 * fine, 0.0, 2.2)
        emission = clouds * box_taper
        dust = (0.95 * (bar + knot_a) * np.clip(-turb, 0.0, 1.4)) * box_taper
        density = (0.35 * emission + 0.75 * dust) * box_taper

        c_bar = np.array([0.92, 0.82, 0.66], dtype=np.float32)
        c_ob = np.array([0.42, 0.70, 1.00], dtype=np.float32)
        c_hii = np.array([1.00, 0.25, 0.48], dtype=np.float32)
        w_bar = (bar)[..., None]
        w_ob = (knot_a + knot_b)[..., None]
        w_hii = (0.65 * knot_a * np.clip(fine, 0.0, 1.5))[..., None]
        w_sum = w_bar + w_ob + w_hii + 1e-6
        color = (w_bar * c_bar + w_ob * c_ob + w_hii * c_hii) / w_sum

    else:
        # dwarf_spheroidal: soft ancient golden diffuse spheroid
        r_ell = np.sqrt(xx * xx + yy * yy + (zz / 0.28) ** 2)
        emission = (1.25 * np.exp(-(r_ell / 0.36) ** 1.4) * (0.85 + 0.20 * clump)) * box_taper
        density = (0.30 * emission) * box_taper
        c_core = np.array([1.00, 0.82, 0.54], dtype=np.float32)
        c_rim = np.array([0.72, 0.64, 0.50], dtype=np.float32)
        t_mix = np.clip(r_ell / 0.75, 0.0, 1.0)[..., None]
        color = (1.0 - t_mix) * c_core + t_mix * c_rim

    density = _prune_below(density, 0.003)
    emission = _prune_below(emission, 0.003)
    dust = _prune_below(dust, 0.004)
    active = (density > 0.0) | (emission > 0.0) | (dust > 0.0)
    color = np.where(active[..., None], np.clip(color, 0.0, 1.0), 0.0).astype(np.float32)

    return {
        "morphology": morphology,
        "radius": r_scene,
        "resolution": (nxy, nxy, nz),
        "voxel_size": float(voxel_size),
        "origin_ijk": (-nxy // 2, -nxy // 2, -nz // 2),
        "density": density,
        "emission": emission,
        "dust": dust,
        "color": color,
        "active_voxel_fraction": float(active.mean()),
    }


# ---------------------------------------------------------------------------
# 3. Volumetric Star Corona Synthesizer (Dipole Helmet Streamers + Plumes)
# ---------------------------------------------------------------------------


def synthesize_corona_volume(
    radius: float = 1.0,
    teff_k: float = 5778.0,
    resolution: int = 112,
    outer_factor: float = VOLUMETRIC_CORONA_OUTER_FACTOR,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize a 3D magnetically structured stellar corona (pure NumPy).

    Replaces hard-edged 1.45x UV-sphere halo bubbles with a true 3D volumetric
    corona featuring:
      - Smooth monotonic radial K-corona falloff (~r^-3.4) decaying cleanly
        to exact zero well before the VDB box boundary (zero outer shell rim!)
      - Magnetic dipole helmet streamers stretching along the magnetic equator
      - Fine radial polar coronal plumes at high latitudes
      - Bright inner chromospheric / active-region coronal loops near 1.02..1.45 R*
    """
    r_star = float(radius)
    if r_star <= 0.0:
        raise ValueError("star radius must be positive")
    outer = float(outer_factor)
    if outer <= 1.5:
        raise ValueError("outer_factor must exceed 1.5 star radii")
    n = int(resolution)
    if n < 24:
        raise ValueError("resolution must be >= 24")

    half_extent = outer * r_star
    voxel_size = (2.0 * half_extent) / float(n)
    coords = np.linspace(-outer, outer, n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    r_safe = np.maximum(rr, 1e-4)

    # Slight magnetic dipole tilt (12 deg) so streamers look organically asymmetric.
    tilt = math.radians(12.0)
    z_mag = zz * math.cos(tilt) + xx * math.sin(tilt)
    x_mag = xx * math.cos(tilt) - zz * math.sin(tilt)
    y_mag = yy

    cos_theta = np.clip(z_mag / r_safe, -1.0, 1.0)  # 0 at equator, +-1 at poles
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta * cos_theta, 0.0))
    phi = np.arctan2(y_mag, x_mag)

    # Outer smooth taper to exact zero before box boundary (zero bubble edge!)
    box_taper = _radial_boundary_taper(rr / outer, 0.56, 0.95)
    # Start corona cleanly outside the photosphere so the granulated star disc stays crisp!
    inner_mask = _smoothstep(0.99, 1.08, rr)

    # Unit-sphere radial direction sampling for pole-singularity-free radial plumes & streamers!
    ux = x_mag / r_safe
    uy = y_mag / r_safe
    uz = z_mag / r_safe

    # Sample 3D turbulence on the unit sphere (stretched radially outward along rays!)
    turb = _fft_turbulence_3d((n, n, n), seed=seed, beta=3.2, k_min=2.0)
    fine = _fft_turbulence_3d((n, n, n), seed=seed + 29, beta=2.7, k_min=4.0)
    # Map unit vector (ux, uy, uz) to periodic indices on a sphere of radius 0.36*n
    rad_scale = 0.36 * n
    ray_turb = _sample_trilinear_periodic(
        fine,
        0.5 * n + rad_scale * ux,
        0.5 * n + rad_scale * uy,
        0.5 * n + rad_scale * uz,
    )
    ray_stripes = np.clip(0.55 + 0.55 * ray_turb, 0.12, 1.75) ** 1.4

    # 1. Steep hydrostatic inner K-corona falloff (monotonically decaying, subtle foreground veil)
    dr = np.maximum(rr - 1.0, 0.015)
    k_base = (1.0 / (1.0 + (dr / 0.16) ** 2.8)) * 0.72

    # 2. Equatorial dipole helmet streamers (broad tapered wings sweeping gracefully outward)
    lat_width = 0.44 * np.exp(-dr / 1.10) + 0.065
    streamer_lat = np.exp(-0.5 * (cos_theta / lat_width) ** 2)
    az_wave = (
        0.52
        + 0.32 * np.cos(2.0 * phi + 0.35)
        + 0.24 * np.cos(3.0 * phi - 1.15)
        + 0.16 * np.cos(4.0 * phi + 0.80)
    )
    streamers = (
        1.55
        * streamer_lat
        * np.clip(az_wave, 0.15, 1.40)
        * (1.0 / (1.0 + (dr / 0.48) ** 2.1))
        * (0.55 + 0.65 * ray_stripes)
        * np.clip(0.80 + 0.25 * turb, 0.35, 1.4)
    )

    # 3. Delicate pole-singularity-free polar coronal plumes (fine radial rays at high latitudes)
    polar_mask = _smoothstep(0.52, 0.88, np.abs(cos_theta))
    plumes = (
        0.52
        * polar_mask
        * (0.25 + 1.05 * ray_stripes)
        * (1.0 / (1.0 + (dr / 0.45) ** 2.3))
    )

    # 4. Warm chromospheric / active-region coronal loops hugging the limb (1.02..1.38 R*)
    loop_band = np.exp(-((np.abs(cos_theta) - 0.32) / 0.16) ** 2)
    loop_arch = np.exp(-((rr - 1.14) / 0.12) ** 2)
    loop_clump = np.clip(0.35 + 0.85 * np.cos(4.0 * phi - 0.6) + 0.55 * turb, 0.0, 2.0) ** 1.3
    loops = 1.45 * loop_band * loop_arch * loop_clump

    emission = (k_base + streamers + plumes + loops) * inner_mask * box_taper
    density = (0.15 * emission) * box_taper

    # Planck-derived corona color:
    #   Warm golden-amber inner chromosphere/loops -> pearlescent ivory-blue outer helmet streamers
    base_rgb = np.array(blackbody_rgb(float(teff_k)), dtype=np.float32)
    inner_rgb = np.clip(0.75 * base_rgb + 0.25 * np.array([1.0, 0.72, 0.35], dtype=np.float32), 0.0, 1.0)
    outer_rgb = np.clip(0.45 * base_rgb + 0.55 * np.array([0.52, 0.72, 1.00], dtype=np.float32), 0.0, 1.0)
    prom_rgb = np.clip(0.40 * base_rgb + 0.60 * np.array([1.00, 0.32, 0.08], dtype=np.float32), 0.0, 1.0)

    t_out = _smoothstep(1.06, 2.10, rr)[..., None]
    w_prom = np.clip(loops / (emission + 0.25), 0.0, 0.68)[..., None]
    corona_rgb = (1.0 - t_out) * inner_rgb + t_out * outer_rgb
    color = (1.0 - w_prom) * corona_rgb + w_prom * prom_rgb

    density = _prune_below(density, 0.002)
    emission = _prune_below(emission, 0.003)
    active = (density > 0.0) | (emission > 0.0)
    color = np.where(active[..., None], np.clip(color, 0.0, 1.0), 0.0).astype(np.float32)

    return {
        "teff_k": float(teff_k),
        "radius": r_star,
        "outer_factor": outer,
        "resolution": (n, n, n),
        "voxel_size": float(voxel_size),
        "origin_ijk": (-n // 2, -n // 2, -n // 2),
        "density": density,
        "emission": emission,
        "dust": np.zeros_like(density),
        "color": color,
        "active_voxel_fraction": float(active.mean()),
    }


# ---------------------------------------------------------------------------
# OpenVDB .vdb Serializer + Deterministic Cache
# ---------------------------------------------------------------------------


def _cache_key(prefix: str, params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:14]
    return f"{prefix}_{digest}.vdb"


def write_vdb_volume(fields: dict[str, Any], vdb_path: str | Path) -> Path:
    """Serialize synthesized 3D NumPy arrays into a Blosc-compressed OpenVDB `.vdb` file."""
    import openvdb  # type: ignore[import-not-found]

    out_path = Path(vdb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    voxel_size = float(fields["voxel_size"])
    origin_ijk = tuple(int(v) for v in fields["origin_ijk"])

    grids = []
    for grid_name in ("density", "emission", "dust"):
        arr = fields.get(grid_name)
        if arr is None or not np.any(arr > 0.0):
            continue
        g = openvdb.FloatGrid()
        g.name = grid_name
        g.gridClass = openvdb.GridClass.FOG_VOLUME
        g.transform = openvdb.createLinearTransform(voxelSize=voxel_size)
        g.copyFromArray(np.ascontiguousarray(arr, dtype=np.float32), ijk=origin_ijk)
        grids.append(g)

    col = fields.get("color")
    if col is not None and np.any(col > 0.0):
        cg = openvdb.Vec3SGrid()
        cg.name = "color"
        cg.transform = openvdb.createLinearTransform(voxelSize=voxel_size)
        cg.copyFromArray(np.ascontiguousarray(col, dtype=np.float32), ijk=origin_ijk)
        grids.append(cg)

    if not grids:
        raise ValueError("Cannot write OpenVDB file: all input grids are empty.")

    tmp_path = out_path.with_suffix(".vdb.tmp")
    openvdb.write(str(tmp_path), grids=grids)
    tmp_path.replace(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Zero-RealizeInstances Point Cloud Builder (GeometryNodeMeshToPoints)
# ---------------------------------------------------------------------------


def build_point_cloud_no_realize(
    name: str,
    positions: np.ndarray,
    radii: np.ndarray | float,
    colors_linear: np.ndarray | None = None,
    strengths: np.ndarray | float | None = None,
    material: Any = None,
) -> Any:
    """Build a native PointCloud star/particle object with ZERO ``RealizeInstances``.

    Uses Blender 5.3 ``GeometryNodeMeshToPoints`` directly on the vertex mesh,
    preserving ``star_color`` and ``star_strength`` on the ``GEOMETRY`` domain
    and rendering analytical spheres in Cycles Metal and smooth round discs in
    EEVEE with O(N) memory instead of realizing icosphere triangle meshes.
    """
    b = _require_bpy()
    pos = np.asarray(positions, dtype=np.float32)
    n_pts = int(len(pos))
    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(pos.tolist(), [], [])
    mesh.update()

    if np.ndim(radii) == 0:
        rad_arr = np.full(n_pts, float(radii), dtype=np.float32)
    else:
        rad_arr = np.asarray(radii, dtype=np.float32).reshape(-1)
    attr_rad = mesh.attributes.new("star_radius", "FLOAT", "POINT")
    attr_rad.data.foreach_set("value", rad_arr)

    if colors_linear is not None:
        col = np.asarray(colors_linear, dtype=np.float32)
        if col.ndim == 2 and col.shape[1] == 3:
            col = np.column_stack([col, np.ones(n_pts, dtype=np.float32)])
        attr_col = mesh.attributes.new("star_color", "FLOAT_COLOR", "POINT")
        attr_col.data.foreach_set("color", col.reshape(-1))

    if strengths is not None:
        if np.ndim(strengths) == 0:
            str_arr = np.full(n_pts, float(strengths), dtype=np.float32)
        else:
            str_arr = np.asarray(strengths, dtype=np.float32).reshape(-1)
        attr_str = mesh.attributes.new("star_strength", "FLOAT", "POINT")
        attr_str.data.foreach_set("value", str_arr)

    if material is None and colors_linear is not None and strengths is not None:
        from blender_kit.materials import make_star_attribute_material

        material = make_star_attribute_material(name=f"{name}_Mat")

    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)

    mod = obj.modifiers.new("NativePoints", "NODES")
    ng = b.data.node_groups.new(f"{name}_PointNodes", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints")
    rad_in = ng.nodes.new("GeometryNodeInputNamedAttribute")
    rad_in.data_type = "FLOAT"
    rad_in.inputs["Name"].default_value = "star_radius"

    ng.links.new(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    ng.links.new(rad_in.outputs["Attribute"], m2p.inputs["Radius"])

    if material is not None:
        set_mat = ng.nodes.new("GeometryNodeSetMaterial")
        set_mat.inputs["Material"].default_value = material
        ng.links.new(m2p.outputs["Points"], set_mat.inputs["Geometry"])
        ng.links.new(set_mat.outputs["Geometry"], go.inputs["Geometry"])
    else:
        ng.links.new(m2p.outputs["Points"], go.inputs["Geometry"])
    return obj


# ---------------------------------------------------------------------------
# Cycles Volumetric Shaders (Macro OpenVDB + Procedural 3D Micro-Filigree)
# ---------------------------------------------------------------------------


def _make_astrophysical_volume_material(
    name: str,
    emission_gain: float = 1.6,
    absorption_gain: float = 2.2,
    dust_color: tuple[float, float, float] = (0.14, 0.08, 0.06),
    micro_noise_scale: float = 6.5,
    micro_noise_strength: float = 0.45,
    micro_distortion: float = 0.65,
    has_dust: bool = True,
) -> Any:
    """Hybrid OpenVDB + procedural 3D micro-turbulence Cycles Volume shader.

    Reads the macro 3D astrophysical structure from OpenVDB grids
    (``emission``, ``color``, ``dust``) and multiplies with a domain-distorted
    3D multi-octave ``ShaderNodeTexNoise`` evaluated at exact ray-march points,
    yielding sub-voxel wispy filigree without high-res VDB memory bloat.
    Uses physical emission + volumetric dust absorption (zero scatter fireflies).
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")

    # Read VDB attributes
    a_em = nt.nodes.new("ShaderNodeAttribute")
    a_em.attribute_name = "emission"
    a_col = nt.nodes.new("ShaderNodeAttribute")
    a_col.attribute_name = "color"

    # Sub-voxel 3D turbulent micro-detail evaluated in object space
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(micro_noise_scale)
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.68
    noise.inputs["Distortion"].default_value = float(micro_distortion)
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # High-contrast filigree modulator via MapRange + Power: carves crisp
    # bright wisps and deep transparent cavities inside the macro VDB envelope!
    s = max(0.0, min(0.95, float(micro_noise_strength)))
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.28
    mr.inputs["From Max"].default_value = 0.76
    mr.inputs["To Min"].default_value = max(0.05, 1.0 - s)
    mr.inputs["To Max"].default_value = 1.0 + 1.35 * s
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])

    # Emission strength = emission_grid * emission_gain * micro_mod
    em_gain = nt.nodes.new("ShaderNodeMath")
    em_gain.operation = "MULTIPLY"
    em_gain.inputs[1].default_value = float(emission_gain)
    nt.links.new(a_em.outputs["Fac"], em_gain.inputs[0])

    em_final = nt.nodes.new("ShaderNodeMath")
    em_final.operation = "MULTIPLY"
    nt.links.new(em_gain.outputs["Value"], em_final.inputs[0])
    nt.links.new(mr.outputs["Result"], em_final.inputs[1])

    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(a_col.outputs["Color"], emit.inputs["Color"])
    nt.links.new(em_final.outputs["Value"], emit.inputs["Strength"])

    if has_dust and float(absorption_gain) > 0.0:
        a_dust = nt.nodes.new("ShaderNodeAttribute")
        a_dust.attribute_name = "dust"

        dust_gain = nt.nodes.new("ShaderNodeMath")
        dust_gain.operation = "MULTIPLY"
        dust_gain.inputs[1].default_value = float(absorption_gain)
        nt.links.new(a_dust.outputs["Fac"], dust_gain.inputs[0])

        dust_final = nt.nodes.new("ShaderNodeMath")
        dust_final.operation = "MULTIPLY"
        nt.links.new(dust_gain.outputs["Value"], dust_final.inputs[0])
        nt.links.new(mr.outputs["Result"], dust_final.inputs[1])

        absorb = nt.nodes.new("ShaderNodeVolumeAbsorption")
        # Cycles VolumeAbsorption Color is transmittance (near-zero = strong dark silhouette,
        # warm reddish bias = authentic interstellar dust reddening).
        absorb.inputs["Color"].default_value = (
            float(dust_color[0]),
            float(dust_color[1]),
            float(dust_color[2]),
            1.0,
        )
        nt.links.new(dust_final.outputs["Value"], absorb.inputs["Density"])

        add_sh = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(absorb.outputs["Volume"], add_sh.inputs[0])
        nt.links.new(emit.outputs["Emission"], add_sh.inputs[1])
        nt.links.new(add_sh.outputs["Shader"], out.inputs["Volume"])
    else:
        nt.links.new(emit.outputs["Emission"], out.inputs["Volume"])

    return mat


def _link_vdb_volume_object(
    name: str,
    vdb_path: Path,
    material: Any,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
) -> Any:
    """Create a Blender Volume object bound to an OpenVDB `.vdb` file."""
    b = _require_bpy()
    vol_data = b.data.volumes.new(f"{name}_VDB")
    vol_data.filepath = str(Path(vdb_path).resolve())
    if hasattr(vol_data, "render") and hasattr(vol_data.render, "space"):
        vol_data.render.space = "OBJECT"
    vol_obj = b.data.objects.new(name, vol_data)
    vol_obj.location = tuple(float(v) for v in location)
    vol_obj.rotation_euler = tuple(float(v) for v in rotation_euler)
    b.context.scene.collection.objects.link(vol_obj)
    vol_data.materials.append(material)
    vol_obj["pf_volume_backend"] = "openvdb_vdb"
    vol_obj["pf_vdb_path"] = str(Path(vdb_path).resolve())
    return vol_obj


def _build_native_volume_grid_fallback(
    name: str,
    radius: float,
    material: Any,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
) -> Any:
    """Fallback using Blender 5.3 native Geometry Nodes Volume Grids if ``openvdb`` is absent."""
    b = _require_bpy()
    mesh = b.data.meshes.new(f"{name}_FallbackGridMesh")
    obj = b.data.objects.new(name, mesh)
    obj.location = tuple(float(v) for v in location)
    obj.rotation_euler = tuple(float(v) for v in rotation_euler)
    b.context.scene.collection.objects.link(obj)
    mesh.materials.append(material)

    mod = obj.modifiers.new("NativeVolumeGrid", "NODES")
    ng = b.data.node_groups.new(f"{name}_VolGridGN", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    go = ng.nodes.new("NodeGroupOutput")
    ico = ng.nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Subdivisions"].default_value = 3
    ico.inputs["Radius"].default_value = float(radius)
    m2v = ng.nodes.new("GeometryNodeMeshToVolume")
    if "Density" in m2v.inputs:
        m2v.inputs["Density"].default_value = 1.0
    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material
    ng.links.new(ico.outputs["Mesh"], m2v.inputs["Mesh"])
    ng.links.new(m2v.outputs["Volume"], set_mat.inputs["Geometry"])
    ng.links.new(set_mat.outputs["Geometry"], go.inputs["Geometry"])
    obj["pf_volume_backend"] = "blender_native_volume_grid_fallback"
    return obj


def _materialize_volume_object(
    name: str,
    cache_prefix: str,
    cache_params: dict[str, Any],
    synth_fn: Any,
    material: Any,
    radius: float,
    cache_dir: str | Path | None = None,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    force_rebuild: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Serialize or reuse cached OpenVDB `.vdb`, falling back to native Volume Grids if needed."""
    backend_info = detect_openvdb_backend()
    if not backend_info["has_py_openvdb"]:
        vol_obj = _build_native_volume_grid_fallback(
            name=name,
            radius=radius,
            material=material,
            location=location,
            rotation_euler=rotation_euler,
        )
        return vol_obj, {"backend": "blender_native_volume_grid_fallback", "vdb_path": None}

    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_VDB_CACHE_DIR
    vdb_path = cdir / _cache_key(cache_prefix, cache_params)
    fields: dict[str, Any] | None = None
    if force_rebuild or not vdb_path.exists() or vdb_path.stat().st_size == 0:
        fields = synth_fn()
        write_vdb_volume(fields, vdb_path)

    vol_obj = _link_vdb_volume_object(
        name=name,
        vdb_path=vdb_path,
        material=material,
        location=location,
        rotation_euler=rotation_euler,
    )
    return vol_obj, {
        "backend": "openvdb_vdb",
        "vdb_path": str(vdb_path),
        "fields": fields,
    }


# ---------------------------------------------------------------------------
# Public Scene Builders: Nebula, Galaxy, Star Corona (Zero Legacy Hacks)
# ---------------------------------------------------------------------------


def build_nebula_volume(
    kind: str = "hii_emission_complex",
    name: str = "Nebula",
    radius: float = 1.0,
    seed: int = 42,
    resolution: int = 112,
    emission_gain: float | None = None,
    absorption_gain: float | None = None,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    cache_dir: str | Path | None = None,
    include_embedded_stars: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build a Cycles Metal OpenVDB volumetric nebula (zero spheres/sticks/RealizeInstances).

    Supports all three nebula classes:
      - ``hii_emission_complex`` (ionizing cavity + dark 3D dust pillars + OB stars)
      - ``supernova_remnant_filaments`` (lacy 3D Rayleigh-Taylor filaments + PWN core)
      - ``planetary_nebula_shell`` (bipolar ionized torus + outer H-alpha lobes + white dwarf)
    """
    b = _require_bpy()
    if kind not in VOLUME_NEBULA_KINDS:
        raise ValueError(f"Unknown nebula kind {kind!r}; expected {VOLUME_NEBULA_KINDS}")
    r = float(radius)

    defaults = {
        "hii_emission_complex": (0.88, 7.50, (0.04, 0.015, 0.01), 6.5 / max(r, 1e-4), 0.72, 0.95),
        "supernova_remnant_filaments": (0.92, 2.80, (0.08, 0.03, 0.02), 8.5 / max(r, 1e-4), 0.78, 1.05),
        "planetary_nebula_shell": (0.95, 2.60, (0.06, 0.03, 0.03), 6.5 / max(r, 1e-4), 0.60, 0.65),
    }
    def_em, def_abs, dust_col, n_scale, n_str, n_dist = defaults[kind]
    mat = _make_astrophysical_volume_material(
        name=f"{name}_VolMat",
        emission_gain=def_em if emission_gain is None else float(emission_gain),
        absorption_gain=def_abs if absorption_gain is None else float(absorption_gain),
        dust_color=dust_col,
        micro_noise_scale=n_scale,
        micro_noise_strength=n_str,
        micro_distortion=n_dist,
        has_dust=True,
    )

    cache_params = {
        "v": 3,
        "kind": kind,
        "radius": round(r, 6),
        "resolution": int(resolution),
        "seed": int(seed),
    }
    synth_cache: dict[str, Any] = {}

    def _synth() -> dict[str, Any]:
        f = synthesize_nebula_volume(kind=kind, radius=r, resolution=int(resolution), seed=int(seed))
        synth_cache["fields"] = f
        return f

    root = b.data.objects.new(name, None)
    root.location = tuple(float(v) for v in location)
    root.rotation_euler = tuple(float(v) for v in rotation_euler)
    b.context.scene.collection.objects.link(root)

    vol_obj, meta = _materialize_volume_object(
        name=f"{name}_Volume",
        cache_prefix=f"nebula_{kind}",
        cache_params=cache_params,
        synth_fn=_synth,
        material=mat,
        radius=r,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )
    vol_obj.parent = root

    out: dict[str, Any] = {
        "root": root,
        "volume": vol_obj,
        "material": mat,
        "backend": meta["backend"],
        "vdb_path": meta["vdb_path"],
    }

    if include_embedded_stars:
        fields = synth_cache.get("fields")
        if fields is None:
            # Lightweight deterministic star metadata only (reuses same seed as synth)
            rng = np.random.default_rng(int(seed) + 555)
            if kind == "hii_emission_complex":
                n_ob = 28
                pos = rng.normal(0.0, 0.24 * r, (n_ob, 3)).astype(np.float32)
                pos[:, 2] += 0.20 * r
                rad = rng.uniform(0.005, 0.014, n_ob).astype(np.float32) * r
                st = rng.uniform(1.8, 5.5, n_ob).astype(np.float32)
                cols = np.ones((n_ob, 4), dtype=np.float32)
                for i in range(n_ob):
                    cols[i, :3] = blackbody_rgb(float(rng.uniform(9500.0, 26000.0)))
            else:
                pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
                rad = np.array([0.016 * r], dtype=np.float32)
                st = np.array([6.0], dtype=np.float32)
                cols = np.array([[0.76, 0.90, 1.0, 1.0]], dtype=np.float32)
        else:
            sd = fields["stars"]
            pos, rad, cols, st = sd["positions"], sd["radii"], sd["colors"], sd["strengths"]

        if len(pos) > 0:
            stars_obj = build_point_cloud_no_realize(
                name=f"{name}_EmbeddedStars",
                positions=pos,
                radii=rad,
                colors_linear=cols,
                strengths=st,
            )
            stars_obj.parent = root
            out["embedded_stars"] = stars_obj

    return out


def build_galaxy_volume(
    morphology: str = "barred_spiral",
    name: str = "Galaxy",
    radius: float = 1.0,
    arms: int = 2,
    pitch_deg: float = 17.5,
    seed: int = 42,
    resolution_xy: int = 144,
    resolution_z: int = 44,
    emission_gain: float = 1.25,
    absorption_gain: float = 11.0,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    cache_dir: str | Path | None = None,
    include_star_accents: bool = False,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build a Cycles Metal OpenVDB volumetric galaxy (zero sparkle-confetti ellipses).

    Continuous 3D bulge, spiral arms, H II star-forming knots, and absorbing dark
    dust lanes serialized in a sparse anisotropic OpenVDB `.vdb` volume.
    """
    b = _require_bpy()
    if morphology not in VOLUME_GALAXY_KINDS:
        raise ValueError(
            f"Unknown galaxy morphology {morphology!r}; expected {VOLUME_GALAXY_KINDS}"
        )
    r = float(radius)

    mat = _make_astrophysical_volume_material(
        name=f"{name}_VolMat",
        emission_gain=float(emission_gain),
        absorption_gain=float(absorption_gain),
        dust_color=(0.05, 0.02, 0.01),
        micro_noise_scale=12.0 / max(r, 1e-4),
        micro_noise_strength=0.68,
        micro_distortion=0.65,
        has_dust=(morphology != "dwarf_spheroidal"),
    )

    cache_params = {
        "v": 3,
        "morphology": morphology,
        "radius": round(r, 6),
        "arms": int(arms),
        "pitch_deg": round(float(pitch_deg), 3),
        "resolution_xy": int(resolution_xy),
        "resolution_z": int(resolution_z),
        "seed": int(seed),
    }

    root = b.data.objects.new(name, None)
    root.location = tuple(float(v) for v in location)
    root.rotation_euler = tuple(float(v) for v in rotation_euler)
    b.context.scene.collection.objects.link(root)

    vol_obj, meta = _materialize_volume_object(
        name=f"{name}_Volume",
        cache_prefix=f"galaxy_{morphology}",
        cache_params=cache_params,
        synth_fn=lambda: synthesize_galaxy_volume(
            morphology=morphology,
            radius=r,
            resolution_xy=int(resolution_xy),
            resolution_z=int(resolution_z),
            arms=int(arms),
            pitch_deg=float(pitch_deg),
            seed=int(seed),
        ),
        material=mat,
        radius=r,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )
    vol_obj.parent = root

    out: dict[str, Any] = {
        "root": root,
        "volume": vol_obj,
        "material": mat,
        "backend": meta["backend"],
        "vdb_path": meta["vdb_path"],
    }

    if include_star_accents:
        # Optional subtle pinpoint star clusters along arms — never confetti soup!
        rng = np.random.default_rng(int(seed) + 901)
        n_acc = 48
        r_acc = rng.uniform(0.18 * r, 0.88 * r, n_acc)
        arm_idx = rng.integers(0, max(2, int(arms)), n_acc)
        winding = float(max(2, int(arms))) / math.tan(math.radians(float(pitch_deg)))
        th = (2.0 * math.pi * arm_idx / max(2, int(arms))) + (winding / max(2, int(arms))) * np.log(
            np.maximum(r_acc / r, 0.05)
        ) + rng.normal(0.0, 0.12, n_acc)
        z_acc = rng.normal(0.0, 0.015 * r, n_acc)
        pos = np.column_stack([r_acc * np.cos(th), r_acc * np.sin(th), z_acc]).astype(np.float32)
        rad = rng.uniform(0.0025, 0.0055, n_acc).astype(np.float32) * r
        st = rng.uniform(1.2, 3.2, n_acc).astype(np.float32)
        cols = np.tile(np.array([0.65, 0.80, 1.0, 1.0], dtype=np.float32), (n_acc, 1))
        acc_obj = build_point_cloud_no_realize(
            name=f"{name}_StarAccents",
            positions=pos,
            radii=rad,
            colors_linear=cols,
            strengths=st,
        )
        acc_obj.parent = root
        out["star_accents"] = acc_obj

    return out


def build_star_corona_volume(
    teff_k: float = 5778.0,
    name: str = "Star",
    radius: float = 1.0,
    seed: int = 42,
    resolution: int = 112,
    outer_factor: float = VOLUMETRIC_CORONA_OUTER_FACTOR,
    corona_emission_gain: float = 0.62,
    include_photosphere: bool = True,
    photosphere_strength: float | None = None,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build a granulated star with a true 3D OpenVDB volumetric corona (zero halo bubbles).

    Replaces the legacy 1.45x hard-edged UV-sphere corona shell with a continuous
    3D OpenVDB magnetic corona (helmet streamers, polar plumes, active loops,
    monotonic power-law decay to zero well inside the volume bounds).
    """
    b = _require_bpy()
    r = float(radius)

    root = b.data.objects.new(name, None)
    root.location = tuple(float(v) for v in location)
    root.rotation_euler = tuple(float(v) for v in rotation_euler)
    b.context.scene.collection.objects.link(root)

    out: dict[str, Any] = {"root": root}

    if include_photosphere:
        from blender_kit import materials as mat_mod
        from blender_kit import morphology as morph_mod

        b.ops.mesh.primitive_uv_sphere_add(radius=r, segments=96, ring_count=48)
        photo = b.context.active_object
        photo.name = f"{name}_Photosphere"
        for poly in photo.data.polygons:
            poly.use_smooth = True
        gran_scale = mat_mod.STAR_GRANULATION_SCALE_PER_RADIUS / max(r, 1e-6)
        photo.data.materials.append(
            morph_mod.build_star_material(
                float(teff_k),
                name=f"{name}_Photosphere",
                strength=photosphere_strength,
                granulation_scale=gran_scale,
            )
        )
        photo.parent = root
        out["photosphere"] = photo

    corona_mat = _make_astrophysical_volume_material(
        name=f"{name}_CoronaVolMat",
        emission_gain=float(corona_emission_gain),
        absorption_gain=0.0,
        micro_noise_scale=4.5 / max(r, 1e-4),
        micro_noise_strength=0.45,
        micro_distortion=0.35,
        has_dust=False,
    )

    cache_params = {
        "v": 3,
        "teff_k": round(float(teff_k), 1),
        "radius": round(r, 6),
        "outer_factor": round(float(outer_factor), 3),
        "resolution": int(resolution),
        "seed": int(seed),
    }

    vol_obj, meta = _materialize_volume_object(
        name=f"{name}_CoronaVolume",
        cache_prefix="corona",
        cache_params=cache_params,
        synth_fn=lambda: synthesize_corona_volume(
            radius=r,
            teff_k=float(teff_k),
            resolution=int(resolution),
            outer_factor=float(outer_factor),
            seed=int(seed),
        ),
        material=corona_mat,
        radius=r * float(outer_factor),
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )
    vol_obj.parent = root

    out["corona_volume"] = vol_obj
    out["corona_material"] = corona_mat
    out["backend"] = meta["backend"]
    out["vdb_path"] = meta["vdb_path"]
    return out


def build_electron_orbital(actor: dict[str, Any], state_index: np.ndarray,
                           state_mix: np.ndarray, morph_steps: int = 48) -> Any:
    """Hydrogen orbital volume. Returns set_frame(frame_index).

    Each distinct (state, mix) grid is one cached .vdb; holds reuse a
    single file and a morph uses at most ``morph_steps`` files.
    """
    from blender_kit.compat_53 import hex_to_linear_rgba
    from sim_core.orbitals import GRID_MARGIN, orbital_grid

    states = [tuple(s) for s in actor["states"]]
    radius = float(actor["radius_units"])
    res = int(actor["resolution"]) | 1  # odd, so a voxel sits on the nucleus
    pos = np.array(hex_to_linear_rgba(actor["color_positive"])[:3])
    neg = np.array(hex_to_linear_rgba(actor["color_negative"])[:3])
    voxel = 2.0 * GRID_MARGIN * radius / (res - 1)

    def vdb_for(frame: int) -> Path:
        idx = int(state_index[frame])
        step = int(round(float(state_mix[frame]) * morph_steps))
        if step == morph_steps:
            idx, step = idx + 1, 0
        pair = [states[idx]] + ([states[idx + 1]] if step else [])
        path = DEFAULT_VDB_CACHE_DIR / _cache_key("orbital", {
            "v": 2, "pair": pair, "step": step, "of": morph_steps,
            "radius": radius, "res": res,
            "colors": [actor["color_positive"], actor["color_negative"]]})
        if not path.exists():
            dens, sign = orbital_grid(states, idx, step / morph_steps, res)
            # Compress range so outer lobes stay visible, fading to an
            # exact zero before the grid edge.
            glow = np.maximum(dens ** 0.6 - 0.01, 0.0).astype(np.float32)
            lobe = np.where(sign[..., None] >= 0, pos, neg)
            write_vdb_volume({
                "voxel_size": voxel, "origin_ijk": (-(res // 2),) * 3,
                "density": glow, "emission": glow,
                "color": (lobe * (glow > 0)[..., None]).astype(np.float32),
            }, path)
        return path

    material = _make_astrophysical_volume_material(
        name=f"{actor['id']}_OrbitalMat",
        emission_gain=float(actor["emission_gain"]) / radius,
        absorption_gain=0.0, micro_noise_strength=0.0, has_dust=False)
    obj = _link_vdb_volume_object(str(actor["id"]), vdb_for(0), material)

    def set_frame(frame: int) -> None:
        obj.data.filepath = str(vdb_for(frame).resolve())

    return set_frame
