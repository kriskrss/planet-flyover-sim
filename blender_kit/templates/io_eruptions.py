"""Blender scene builder for the io_eruptions template (Io's Synchronised Eruptions).

One continuous shot of a power timeline chart. The horizontal axis
is log10 power in terawatts, the vertical axis is film time from
the onset of the brightening (26 Dec 2024 00:43 UTC, bottom of the
frame) through the end of the Juno/JIRAM pass (27 Dec 2024 01:56
UTC, top of the frame). Five curves draw themselves as the film
runs: the main feature rising from the old Pfd454 level of 34 GW
to its measured 200 TW, and P139, PV18, feature B and Illyrikon A
rising with it. A gold line marks Surt 2001 at 80 TW, and a cyan
line marks the start of the JIRAM pass. Every position comes from
truth_frames.npz (the io_eruptions bake); the template only draws.
Marker sizes are set for visibility and disclosed in SCRIPT.md.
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

MAIN_CORAL = "#FF5964"
P139_AMBER = "#F7A072"
PV18_CYAN = "#4CC9F0"
FEATURE_B_SILVER = "#E8E8E8"
ILLYRIKON_GOLD = "#E8C86A"
SURT_GOLD = "#FFD27D"
AXIS_SILVER = "#C8D2DC"
GRID_DIM = "#3A4756"

CURVE_DEFS = (
    ("Main feature", "curve_main_scene_xyz", "power_main_tw_frame", MAIN_CORAL, 0.09, 6.0, "{:.1f}", 1.0),
    ("P139", "curve_p139_scene_xyz", "power_p139_tw_frame", P139_AMBER, 0.06, 3.5, "{:.2f}", 0.9),
    ("PV18", "curve_pv18_scene_xyz", "power_pv18_tw_frame", PV18_CYAN, 0.06, 3.5, "{:.2f}", 0.85),
    ("Feature B", "curve_b_scene_xyz", "power_b_tw_frame", FEATURE_B_SILVER, 0.06, 3.5, "{:.2f}", 0.8),
    ("Illyrikon A", "curve_illyrikon_scene_xyz", "power_illyrikon_tw_frame", ILLYRIKON_GOLD, 0.06, 3.5, "{:.3f}", 0.75),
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


def render_io_eruptions_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the io_eruptions scene from baked truth and render PNG frames."""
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
        powers = {
            name: truth[power_key].astype(np.float64)
            for name, _, power_key, _, _, _, _, _ in CURVE_DEFS
        }
        surt_line = truth["surt_line_xyz"].astype(np.float64)
        surt_top = truth["surt_top_xyz"].astype(np.float64)
        window_marker = truth["window_marker_xyz"].astype(np.float64)
        axis_time = truth["axis_time_xyz"].astype(np.float64)
        axis_power = truth["axis_power_xyz"].astype(np.float64)
        gridlines = [
            truth[key].astype(np.float64)
            for key in (
                "gridline_001_xyz",
                "gridline_01_xyz",
                "gridline_1_xyz",
                "gridline_10_xyz",
                "gridline_100_xyz",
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

    # Static chart furniture: axes, decade gridlines, the Surt 2001
    # reference line and the JIRAM pass-start marker.
    for label, pts, color, radius, strength in (
        ("AxisTime", axis_time, AXIS_SILVER, 0.03, 0.8),
        ("AxisPower", axis_power, AXIS_SILVER, 0.03, 0.8),
        ("SurtLine", surt_line, SURT_GOLD, 0.035, 1.2),
        ("WindowMarker", window_marker, PV18_CYAN, 0.03, 1.0),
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

    # One growing ribbon and one glow marker per hot spot. The ribbon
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

        pts_map: dict[str, Any] = {"Surt 2001": surt_top}
        meta_map: dict[str, Any] = {
            "Surt 2001": {"value_text": "80 TW", "priority": 0.7},
        }
        radii_map: dict[str, float] = {}
        for name, _, _, _, _, _, fmt, priority in CURVE_DEFS:
            tip = curves[name][f_idx]
            markers[name].location = tuple(float(v) for v in tip)
            pts_map[name] = tip
            meta_map[name] = {
                "value_text": fmt.format(float(powers[name][f_idx])) + " TW",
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
    parser = argparse.ArgumentParser(description="Render io_eruptions scene in Blender.")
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

    anchors_path = render_io_eruptions_scene(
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
