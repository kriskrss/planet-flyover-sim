"""Archetype nearest_neighbor: the inner Solar System from above, with a
bright tether from Earth to whichever planet is nearest that day.

Scene truth comes from sim_core.nearest_neighbor: heliocentric positions
from the DE421-driven daily bake, mapped through the declared
solar_system_log_v1 scale map. The Sun sits at the origin. Each planet
carries a faint ribbon along its true path for the film span. The tether
is a coral ribbon rebuilt on every rendered frame from Earth's scene
position to the nearest planet's scene position for that frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.camera_rigs import (
    apply_camera_pose,
    camera_settings_from_manifest,
    create_camera,
)
from blender_kit.compat_53 import (
    PALETTE_HEX,
    configure_eevee_render,
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
    update_motion_blur_for_frame,
)
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

PLANET_RADII: dict[str, float] = {
    "Mercury": 0.13,
    "Venus": 0.20,
    "Earth": 0.21,
    "Mars": 0.16,
    "Jupiter": 0.50,
    "Saturn": 0.44,
    "Uranus": 0.28,
    "Neptune": 0.27,
}

PLANET_TRAIL_COLORS: dict[str, str] = {
    "Mercury": "#B8A89A",
    "Venus": "#E8C88A",
    "Earth": "#7FB2E5",
    "Mars": "#E08A5A",
    "Jupiter": "#D8B28A",
    "Saturn": "#E5D29A",
    "Uranus": "#9AD8D8",
    "Neptune": "#7F9AE5",
}

SUN_RADIUS = 0.55
TETHER_RADIUS = 0.035
TETHER_SEGMENTS = 14
PATH_POINT_CAP = 420

PLANET_PERIOD_DAYS: dict[str, int] = {
    "Mercury": 88,
    "Venus": 225,
    "Earth": 365,
    "Mars": 687,
    "Jupiter": 4333,
    "Saturn": 10759,
    "Uranus": 30687,
    "Neptune": 60190,
}
PATH_POINT_CAP = 900


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    indices = np.unique(np.round(np.linspace(0, len(points) - 1, max_points)).astype(int))
    return points[indices]


def _tether_points(earth_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    """Straight Earth-to-nearest line, sampled for the tube builder."""
    u = np.linspace(0.0, 1.0, TETHER_SEGMENTS, dtype=np.float64)[:, None]
    return earth_xyz[None, :] * (1.0 - u) + target_xyz[None, :] * u


def render_nearest_neighbor_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the nearest neighbour scene from baked truth and render PNG frames."""
    import bpy

    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path if manifest_path is not None else (out_dir / "frame_manifest.json")
    if not m_path.exists():
        m_path = truth_path.parent / "frame_manifest.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing frame_manifest.json at {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    width = int(manifest["width"])
    height = int(manifest["height"])
    fps = int(manifest["fps"])
    frames_meta: list[dict[str, Any]] = manifest["frames"]
    n_frames = len(frames_meta)

    with np.load(truth_path, allow_pickle=False) as truth:
        planet_names = [str(n) for n in truth["planet_names"]]
        planet_scene = truth["planet_scene_xyz"].astype(np.float64)
        earth_dist_au = truth["planet_earth_dist_au"].astype(np.float64)
        nearest_idx = truth["nearest_planet_idx"].astype(np.int64)
        daily_scene = truth["daily_planet_scene_xyz"].astype(np.float64)

    earth_idx = planet_names.index("Earth")

    bg_path = truth_path.parent / "bg_stars_hyg.npz"
    if not bg_path.exists():
        bg_path = out_dir / "bg_stars_hyg.npz"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.65, size=0.68)

    if bg_path.exists():
        with np.load(bg_path, allow_pickle=False) as bg:
            bg_xyz = bg["scene_xyz"].astype(np.float32)
            bg_mag = bg["mag"].astype(np.float64)
            bg_ci = bg["ci"].astype(np.float64)
        if len(bg_xyz) > 0:
            bg_attrs = starfield_attributes_from_hyg(
                bg_xyz,
                bg_mag,
                bg_ci,
                mag_limit=9.5,
                min_radius=0.55,
                max_radius=1.15,
                min_strength=0.25,
                max_strength=1.6,
            )
            build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=2,
            )

    sun_obj = make_hero_planet(
        "Sun", radius=SUN_RADIUS, location=(0.0, 0.0, 0.0), segments=48, rings=24
    )
    light_data = bpy.data.lights.new(name="SunLight", type="POINT")
    light_data.energy = 2500.0
    light_obj = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = sun_obj
    light_obj.location = (0.0, 0.0, 0.0)

    planet_objs: dict[str, Any] = {}
    for idx, name in enumerate(planet_names):
        planet_objs[name] = make_hero_planet(
            name,
            radius=PLANET_RADII[name],
            location=tuple(planet_scene[0, idx]),
            segments=40,
            rings=24,
        )

    # Faint ribbons along each planet's true path. Inner planets trace
    # one full orbit at daily density so the ribbon stays a smooth loop;
    # outer planets trace the film span, where their daily angular step
    # is small. Sparse sampling would cut chords across the orbit.
    for idx, name in enumerate(planet_names):
        n_days = min(len(daily_scene), PLANET_PERIOD_DAYS[name] + 1)
        path_all = daily_scene[:n_days, idx, :]
        stride = max(1, int(np.ceil(len(path_all) / PATH_POINT_CAP)))
        pts = path_all[::stride]
        if len(pts) >= 2:
            build_tapered_trail_ribbon(
                name=f"{name}Path",
                points_xyz=pts,
                radius=0.014,
                color_hex=PLANET_TRAIL_COLORS[name],
                head_strength=0.85,
                tail_strength=0.30,
                tail_alpha=0.20,
                radial_segments=6,
                taper_tail_ratio=0.85,
                smooth_subdivisions=2,
            )

    tether = build_tapered_trail_ribbon(
        name="EarthTether",
        points_xyz=_tether_points(
            planet_scene[0, earth_idx], planet_scene[0, int(nearest_idx[0])]
        ),
        radius=TETHER_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=5.2,
        tail_strength=5.2,
        tail_alpha=1.0,
        radial_segments=8,
        taper_tail_ratio=0.92,
        smooth_subdivisions=1,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        last_idx = max(0, n_frames - 1)
        render_set = {
            0,
            int(round(0.25 * last_idx)),
            int(round(0.60 * last_idx)),
            int(round(0.90 * last_idx)),
        }
        png_dir = out_dir / "preview_3d"
    else:
        render_set = set(range(n_frames))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    anchors_frames: list[dict[str, Any]] = []
    n_planets = len(planet_names)

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        for idx, name in enumerate(planet_names):
            planet_objs[name].location = tuple(planet_scene[f_idx, idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {name: planet_scene[f_idx, idx] for idx, name in enumerate(planet_names)}
        meta_map = {
            name: {
                "value_text": f"{float(earth_dist_au[f_idx, idx]):.2f} AU",
                "priority": float(n_planets - idx),
            }
            for idx, name in enumerate(planet_names)
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={name: float(PLANET_RADII[name]) for name in planet_names})
        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": float(m_frame["t_sec"]),
                "t_yr": float(m_frame["t_yr"]),
                "rate_label": str(m_frame["rate_label"]),
                "anchors": proj,
            }
        )

        if f_idx in render_set:
            out_png = png_dir / f"frame_{f_idx:04d}.png"
            if not force and out_png.exists() and out_png.stat().st_size > 0:
                continue
            update_trail_ribbon(
                tether,
                points_xyz=_tether_points(
                    planet_scene[f_idx, earth_idx],
                    planet_scene[f_idx, int(nearest_idx[f_idx])],
                ),
                radius=TETHER_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.92,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render nearest_neighbor scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_nearest_neighbor_scene(
        truth_path=args.truth,
        out_dir=args.out,
        manifest_path=args.manifest,
        preview=bool(args.preview),
        force=bool(args.force),
        samples=int(args.samples),
        lens_mm=float(args.lens),
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
