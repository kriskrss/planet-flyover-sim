"""Content-hash stamp for frames_3d/ cache invalidation (ARCH-01).

frames_3d PNGs are reused only when render_stamp.json matches the
current truth, scene package, frame manifest, spec (when known)
and every blender_kit/*.py source file. Any mismatch purges the
cached frames before rendering, so a spec/camera/material edit can
never composite new HUD anchors over stale 3D frames. Pure stdlib:
importable from tools/render_sharded.py and inside Blender.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

STAMP_NAME = "render_stamp.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_render_stamp(
    *,
    truth_path: Path | None = None,
    package_path: Path | None = None,
    manifest_path: Path | None = None,
    spec_path: Path | None = None,
    kit_dir: Path | None = None,
    extra_files: Iterable[Path] = (),
) -> dict:
    """Digest dict over every input that can change a 3D frame."""
    files: dict[str, str] = {}
    for label, path in (
        ("truth", truth_path),
        ("package", package_path),
        ("manifest", manifest_path),
        ("spec", spec_path),
    ):
        if path is not None and Path(path).exists():
            files[label] = _sha256_file(Path(path))
    kit = Path(kit_dir) if kit_dir is not None else Path(__file__).resolve().parent
    kit_hash = hashlib.sha256()
    for src in sorted(kit.rglob("*.py")):
        kit_hash.update(str(src.relative_to(kit)).encode())
        kit_hash.update(bytes.fromhex(_sha256_file(src)))
    # The Kerr raytracer draws whole films outside blender_kit.
    for name in ("kerr_raytracer_mlx.py", "zoom_ladder.py", "zoom_ladder_render.py",
                 "sun_voyage.py", "sun_voyage_render.py",
                 "santa_sled.py", "santa_sled_render.py", "santa_figures.py",
                 "well_grid.py", "well_grid_render.py",
                 "galaxy_merger.py", "galaxy_merger_render.py",
                 "star_orbits.py", "star_orbits_render.py",
                 "kit_scene.py", "kit_scene_render.py", "kit_tags.py", "rippling_galaxy.py",
                 "torn_star.py", "torn_star_kepler.py", "torn_star_render.py",
                 "kit_probe.py", "solar_paths.py",
                 "repeat_bites.py", "repeat_bites_render.py",
                 "saturn_rain.py", "saturn_rain_render.py",
                 "earth_laps.py", "earth_laps_render.py",
                 "star_river.py", "star_river_render.py",
                 "carve.py", "ground_flight_render.py", "ground_film.py", "ring_flight_render.py", "ring_film.py",
                 "swirls.py", "jupiter_flight_render.py", "jupiter_film.py",
                 "lava_flight_render.py", "lava_film.py", "storm_flight_render.py", "storm_film.py",
                 "trojans.py", "trojans_render.py", "cosmic_web.py", "cosmic_web_render.py",
                 "norma.py", "norma_render.py",
                 "far_future.py", "far_future_render.py",
                 "neutron_stars.py", "neutron_stars_render.py",
                 "planet_birth.py", "planet_birth_render.py", "milky_way_band.py"):
        src = kit.parent / "sim_core" / name
        if src.is_file():
            kit_hash.update(src.read_bytes())
    files["blender_kit"] = kit_hash.hexdigest()
    # Texture-only and pinned DEM/moon changes must also invalidate cached frames.
    data_dir = kit.parent / "data"
    tex_hash = hashlib.sha256()
    hashed_any = False
    for sub in ("textures", "dem", "moons"):
        sub_dir = data_dir / sub
        if sub_dir.is_dir():
            for src in sorted(p for p in sub_dir.rglob("*") if p.is_file()):
                tex_hash.update(str(src.relative_to(data_dir)).encode())
                tex_hash.update(str(src.stat().st_size).encode())
                tex_hash.update(bytes.fromhex(_sha256_file(src)))
                hashed_any = True
    dem_manifest = data_dir / "dem_manifest.json"
    if dem_manifest.is_file():
        tex_hash.update(b"dem_manifest.json")
        tex_hash.update(bytes.fromhex(_sha256_file(dem_manifest)))
        hashed_any = True
    if hashed_any:
        files["textures"] = tex_hash.hexdigest()
    for path in extra_files:
        path = Path(path)
        if path.exists():
            files[f"extra:{path.name}"] = _sha256_file(path)
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"version": 1, "digest": digest, "files": files}


def assert_frames_fresh(frames_dir: Path, stamp: dict) -> None:
    """Raise when cached frames do not match current inputs.

    Composite calls this before encoding so stale 3D frames can
    never ship under fresh HUD anchors (ARCH-01).
    """
    stamp_path = Path(frames_dir) / STAMP_NAME
    if not stamp_path.exists():
        raise ValueError(
            f"{frames_dir} has no {STAMP_NAME}; re-render before "
            "compositing")
    try:
        old = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"render stamp unreadable: {exc}") from exc
    if old.get("digest") != stamp.get("digest"):
        raise ValueError(
            "frames_3d render stamp mismatch: truth, package, "
            "manifest, spec, blender_kit or textures changed "
            "since render; re-render before compositing")


def ensure_frames_fresh(frames_dir: Path, stamp: dict) -> bool:
    """Purge cached frames when the stamp mismatches.

    Returns True when the cache was invalidated (frames deleted).
    Always (re)writes render_stamp.json for the current inputs.
    """
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = frames_dir / STAMP_NAME
    cached = sorted(frames_dir.glob("frame_*.png"))
    fresh = False
    if stamp_path.exists():
        try:
            old = json.loads(stamp_path.read_text(encoding="utf-8"))
            fresh = old.get("digest") == stamp.get("digest")
        except (ValueError, OSError):
            fresh = False
    invalidated = bool(cached) and not fresh
    if invalidated:
        for png in cached:
            png.unlink()
    stamp_path.write_text(json.dumps(stamp, indent=2) + "\n",
                          encoding="utf-8")
    return invalidated
