"""Self-contained scene_package.json builder for zero-dependency Blender 5.3 execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from sim_core.constants import PALETTE, default_data_dir
from sim_core.spec_schema import FilmSpec

# Keep filename mapping independent of bpy so Pass 1 bakes serialize exact texture paths.
_KNOWN_TEXTURE_FILES: dict[str, str] = {
    "mercury": "2k_mercury.jpg",
    "venus": "2k_venus_atmosphere.jpg",
    "earth": "2k_earth_daymap.jpg",
    "mars": "2k_mars.jpg",
    "jupiter": "2k_jupiter.jpg",
    "saturn": "2k_saturn.jpg",
    "uranus": "2k_uranus.jpg",
    "neptune": "2k_neptune.jpg",
    "sun": "2k_sun_bright.jpg",
    "moon": "2k_moon.jpg",
    "io": "2k_io.jpg",
    "europa": "2k_europa.jpg",
    "ganymede": "2k_ganymede.jpg",
    "callisto": "2k_callisto.jpg",
    "titan": "2k_titan.jpg",
    "enceladus": "2k_enceladus.jpg",
    "phobos": "2k_phobos.jpg",
    "pluto": "2k_pluto.jpg",
    "charon": "2k_charon.jpg",
    "ceres": "2k_ceres.jpg",
}


def _resolve_texture_map(tex_dir: Path, body_names: list[str]) -> dict[str, str]:
    pinned_mosaics: dict[str, Path] = {}
    manifest_path = tex_dir.parent / "dem_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = {}
        repo_root = tex_dir.parent.parent
        for prod in manifest.get("products", []):
            if prod.get("kind") != "mosaic":
                continue
            sha = (prod.get("pin") or {}).get("sha256")
            local_rel = prod.get("local_path")
            if isinstance(sha, str) and len(sha) == 64 and isinstance(local_rel, str):
                target = (repo_root / local_rel).resolve()
                if target.is_file():
                    pinned_mosaics[str(prod.get("body", "")).strip().lower()] = target

    resolved: dict[str, str] = {}
    for name in body_names:
        key = name.strip().lower()
        if key in pinned_mosaics:
            resolved[name] = str(pinned_mosaics[key])
            continue
        fname = _KNOWN_TEXTURE_FILES.get(key)
        if fname and (tex_dir / fname).exists():
            resolved[name] = str((tex_dir / fname).resolve())
    return resolved


def _infer_v1_actors(spec: FilmSpec, npz_keys: set[str], summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    actors: list[dict[str, Any]] = []
    if "tracked_names" in npz_keys and "tracked_scene_xyz" in npz_keys:
        actors.append(
            {
                "id": "v1_star_field",
                "kind": "star_field_6d",
                "names_key": "tracked_names",
                "pos_key": "tracked_scene_xyz",
                "sun_pos_key": "sun_scene_xyz" if "sun_scene_xyz" in npz_keys else None,
            }
        )
    if "planet_names" in npz_keys and "planet_scene_xyz" in npz_keys:
        actors.append(
            {
                "id": "v1_planets",
                "kind": "ephemeris_bodies",
                "names_key": "planet_names",
                "pos_key": "planet_scene_xyz",
            }
        )
    if spec.template in ("gravity_grid", "gravity_sheet") or "sheet_layout" in summary:
        actors.append(
            {
                "id": "v1_potential_sheet",
                "kind": "potential_sheet",
                "palette": spec.sheet.palette,
                "grid_lines": spec.sheet.grid_lines,
                "contour_lines": spec.sheet.contour_lines,
                "grid_res": spec.sheet.grid_res,
                "half_extent_units": spec.sheet.half_extent_units,
            }
        )
    return actors


def build_scene_package(
    spec: FilmSpec,
    out_dir: Path | str,
    npz_payload: Mapping[str, Any],
    summary: Mapping[str, Any],
    data_dir: Path | str | None = None,
    actors_meta: list[dict[str, Any]] | None = None,
    camera_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a self-contained JSON scene package for Blender 5.3 scene_runner."""
    out_path = Path(out_dir)
    resolved_data = Path(data_dir) if data_dir is not None else default_data_dir()
    tex_dir = resolved_data / "textures"
    npz_keys = set(npz_payload.keys())

    referenced_bodies: list[str] = []
    if spec.subjects is not None:
        referenced_bodies.extend(spec.subjects.planets)
        for m_list in spec.subjects.moons.values():
            referenced_bodies.extend(m_list)
    for actor in spec.actors:
        if hasattr(actor, "bodies"):
            for item in getattr(actor, "bodies"):
                if isinstance(item, str):
                    referenced_bodies.append(item)
                elif isinstance(item, dict) and item.get("name"):
                    referenced_bodies.append(str(item["name"]))
                elif getattr(item, "name", None):
                    referenced_bodies.append(str(item.name))
        if getattr(actor, "primary_name", None):
            referenced_bodies.append(str(actor.primary_name))
        if hasattr(actor, "body"):
            referenced_bodies.append(str(getattr(actor, "body")))
    if "planet_names" in npz_payload:
        referenced_bodies.extend(str(x) for x in npz_payload["planet_names"])
    if "seated_names" in npz_payload:
        referenced_bodies.extend(str(x) for x in npz_payload["seated_names"])

    if spec.timeline is not None:
        timeline_dict = spec.timeline.model_dump()
    else:
        assert spec.epoch is not None
        timeline_dict = {
            "kind": "integrated_clock",
            "start_yr": float(spec.epoch.start_yr),
            "clock_schedule": [k.model_dump() for k in spec.epoch.clock_schedule],
            "start_utc": None,
            "end_utc": None,
            "param_name": None,
            "param_start": None,
            "param_end": None,
            "label": "",
        }

    cam_dict = spec.camera.model_dump()
    if camera_settings:
        cam_dict.update(dict(camera_settings))

    frame_dict = spec.frame.model_dump()
    frame_dict["damped_spin_disclosed"] = (
        spec.frame.spin_mode == "damped_visual"
        or any(getattr(a, "spin_mode", None) == "damped_visual" for a in spec.actors)
    )

    actors_out = (
        list(actors_meta)
        if actors_meta is not None
        else _infer_v1_actors(spec, npz_keys, summary)
    )

    bg_file = "bg_stars_hyg.npz" if (out_path / "bg_stars_hyg.npz").exists() else None
    manifest_file = "frame_manifest.json" if (out_path / "frame_manifest.json").exists() else None

    return {
        "package_version": 2,
        "schema_version": int(spec.schema_version),
        "slug": str(spec.slug),
        "template": str(spec.template),
        "mode": str(spec.mode),
        "resolution": [int(spec.resolution[0]), int(spec.resolution[1])],
        "fps": int(spec.fps),
        "duration_sec": float(spec.duration_sec),
        "num_frames": int(summary.get("num_frames", int(round(spec.duration_sec * spec.fps)))),
        "visual_bar": spec.visual_bar,
        "look": spec.look.model_dump(),
        "frame": frame_dict,
        "timeline": timeline_dict,
        "scale_map": spec.scale_map.model_dump(),
        "sheet": spec.sheet.model_dump(),
        "camera": cam_dict,
        "hud": {
            "hook": spec.hook.model_dump() if spec.hook is not None else None,
            **spec.hud.model_dump(),
        },
        "palette": dict(PALETTE),
        "textures_dir": str(tex_dir.resolve()) if tex_dir.exists() else str(tex_dir),
        "resolved_textures": _resolve_texture_map(tex_dir, referenced_bodies),
        "actors": actors_out,
        "truth_array_keys": sorted(npz_keys),
        "truth_frames_file": "truth_frames.npz",
        "frame_manifest_file": manifest_file,
        "bg_stars_file": bg_file,
    }


def write_scene_package(package: Mapping[str, Any], path: Path | str) -> Path:
    """Write scene_package.json cleanly."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
    return out
