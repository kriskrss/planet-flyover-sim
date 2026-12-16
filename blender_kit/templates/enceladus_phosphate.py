"""Blender scene builder for the enceladus_phosphate template (Enceladus's Ocean: 100x Earth's Phosphate).

One continuous shot of a grain-count chart. The horizontal axis is
log10 grains surveyed, the vertical axis is film time from the
start of the count (bottom of the frame) through the completed
survey of 345 grains (top of the frame). Two curves draw themselves
as the film runs: grains surveyed rising linearly to 345, and
phosphate grains stepping up to 9 at nine fixed grain numbers. A
gold line marks the completed survey at 345 grains. Every position
comes from truth_frames.npz (the enceladus_phosphate bake); the
template only draws. Marker sizes are set for visibility and
disclosed in SCRIPT.md.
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
    make_emissive_material,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

SURVEYED_ICE = "#6EC6E8"
PHOSPHATE_GOLD = "#FFD27D"
COMPLETE_GOLD = "#FFD27D"
AXIS_SILVER = "#C8D2DC"
GRID_DIM = "#3A4756"

CURVE_DEFS = (
    ("Surveyed", "curve_surveyed_scene_xyz", "grains_surveyed_frame", SURVEYED_ICE, 0.09, 6.0, "{:.0f}", 1.0),
    ("Phosphate", "curve_phosphate_scene_xyz", "phosphate_grains_frame", PHOSPHATE_GOLD, 0.09, 3.5, "{:.0f}", 0.9),
)

CURVE_POINT_CAP = 200


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _make_body(name: str, radius: float, color_hex: str, strength: float, location: Any) -> Any:
    """Create one smooth emissive sphere body at location."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=float(radius),
        location=tuple(float(v) for v in location),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(make_emissive_material(f"{name}Mat", color_hex, strength=strength))
    return obj


def render_enceladus_phosphate_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the enceladus_phosphate scene from baked truth and render PNG frames."""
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
        curves = {
            name: truth[curve_key].astype(np.float64)
            for name, curve_key, _, _, _, _, _, _ in CURVE_DEFS
        }
        counts = {
            name: truth[count_key].astype(np.float64)
            for name, _, count_key, _, _, _, _, _ in CURVE_DEFS
        }
        complete_line = truth["complete_line_xyz"].astype(np.float64)
        complete_top = truth["complete_top_xyz"].astype(np.float64)
        axis_time = truth["axis_time_xyz"].astype(np.float64)
        axis_count = truth["axis_count_xyz"].astype(np.float64)
        gridlines = [
            truth[key].astype(np.float64)
            for key in (
                "gridline_1_xyz",
                "gridline_10_xyz",
                "gridline_100_xyz",
                "gridline_1000_xyz",
            )
        ]
        body_names = [str(n) for n in truth["body_names"]]
        body_radii = {
            name: float(r)
            for name, r in zip(body_names, truth["body_radius_units"].astype(np.float64))
        }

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

    # Static chart furniture: axes, decade gridlines and the gold
    # line marking the completed 345-grain survey.
    for label, pts, color, radius, strength in (
        ("AxisTime", axis_time, AXIS_SILVER, 0.03, 0.8),
        ("AxisCount", axis_count, AXIS_SILVER, 0.03, 0.8),
        ("CompleteLine", complete_line, COMPLETE_GOLD, 0.035, 1.2),
    ):
        build_tapered_trail_ribbon(
            name=label,
            points_xyz=pts,
            radius=radius,
            color_hex=color,
            head_strength=strength,
            tail_strength=strength,
            tail_alpha=0.9,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )
    for idx, pts in enumerate(gridlines):
        build_tapered_trail_ribbon(
            name=f"Gridline{idx}",
            points_xyz=pts,
            radius=0.015,
            color_hex=GRID_DIM,
            head_strength=0.4,
            tail_strength=0.4,
            tail_alpha=0.9,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # One growing ribbon and one glow marker per count. The ribbon
    # starts as two points and is extended to the current frame each
    # time its frame renders, so each curve draws itself as time runs.
    ribbons: dict[str, Any] = {}
    markers: dict[str, Any] = {}
    for name, _, _, color, radius, strength, _, _ in CURVE_DEFS:
        ribbons[name] = build_tapered_trail_ribbon(
            name=f"Curve_{name}",
            points_xyz=curves[name][:2],
            radius=radius,
            color_hex=color,
            head_strength=2.6,
            tail_strength=2.6,
            tail_alpha=1.0,
            radial_segments=8,
            taper_tail_ratio=1.0,
            smooth_subdivisions=1,
        )
        markers[name] = _make_body(
            f"Marker_{name}", body_radii[name], color, strength, curves[name][0]
        )

    cam = create_camera(scene, clip_start=0.05, clip_end=5000.0, **camera_settings_from_manifest(manifest, lens_mm))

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

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {"Complete": complete_top}
        meta_map: dict[str, Any] = {
            "Complete": {"value_text": "345", "priority": 0.7},
        }
        radii_map: dict[str, float] = {}
        for name, _, _, _, _, _, fmt, priority in CURVE_DEFS:
            tip = curves[name][f_idx]
            markers[name].location = tuple(float(v) for v in tip)
            pts_map[name] = tip
            meta_map[name] = {
                "value_text": fmt.format(float(counts[name][f_idx])),
                "priority": priority,
            }
            radii_map[name] = body_radii[name]

        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world=radii_map)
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
            for name, _, _, _, radius, _, _, _ in CURVE_DEFS:
                k = max(2, f_idx + 1)
                update_trail_ribbon(
                    ribbons[name],
                    points_xyz=_subsample(curves[name][:k], CURVE_POINT_CAP),
                    radius=radius,
                    radial_segments=8,
                    taper_tail_ratio=1.0,
                    smooth_subdivisions=1,
                )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render enceladus_phosphate scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_enceladus_phosphate_scene(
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
