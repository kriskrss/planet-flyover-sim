"""Blender scene builder for the ligeia_mare template (Titan's Ligeia Mare Is 170 Metres Deep).

One continuous shot of a bathymetry cross-section chart. The
horizontal axis is distance along Cassini's T91 altimetry track,
0 to 300 km left to right. The vertical axis is depth below the
liquid surface, 0 to 170 m top to bottom. A gold radar pulse rides
the surface line while the seafloor profile draws itself below it,
from one shore to the other, and a thin sounding line drops from
the pulse to the seafloor at every frame. A gold line marks the
170 m greatest depth. Every position comes from truth_frames.npz
(the ligeia_mare bake); the template only draws. Marker sizes are
set for visibility and disclosed in SCRIPT.md.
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

PROFILE_ICE = "#6EC6E8"
PULSE_GOLD = "#FFD27D"
MAXDEPTH_GOLD = "#FFD27D"
AXIS_SILVER = "#C8D2DC"
GRID_DIM = "#3A4756"
SOUNDING_SILVER = "#8A99AA"

# The one growing curve: the seafloor profile, drawn as the pulse
# flies the track. (curve key, truth count key, colour, radius,
# marker strength, value format, docked-label priority)
CURVE_DEFS = (
    ("Profile", "curve_profile_scene_xyz", "depth_m_frame", PROFILE_ICE, 0.09, 6.0, "{:.0f}", 0.9),
)

# The two moving markers: the radar pulse on the surface and the
# seafloor point under it. (name, curve key, truth count key, colour,
# value format, docked-label priority)
MARKER_DEFS = (
    ("Pulse", "curve_surface_scene_xyz", "distance_km_frame", PULSE_GOLD, "{:.0f}", 1.0),
    ("Seafloor", "curve_profile_scene_xyz", "depth_m_frame", PROFILE_ICE, "{:.0f}", 0.9),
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


def render_ligeia_mare_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the ligeia_mare scene from baked truth and render PNG frames."""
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
        marker_curves = {
            name: truth[curve_key].astype(np.float64)
            for name, curve_key, _, _, _, _ in MARKER_DEFS
        }
        marker_counts = {
            name: truth[count_key].astype(np.float64)
            for name, _, count_key, _, _, _ in MARKER_DEFS
        }
        surface_line = truth["surface_line_xyz"].astype(np.float64)
        max_depth_line = truth["max_depth_line_xyz"].astype(np.float64)
        max_depth_end = truth["max_depth_end_xyz"].astype(np.float64)
        axis_depth = truth["axis_depth_xyz"].astype(np.float64)
        gridlines = [
            truth[key].astype(np.float64)
            for key in (
                "gridline_50_xyz",
                "gridline_100_xyz",
                "gridline_150_xyz",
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

    # Static chart furniture: the liquid surface line, the gold line
    # marking the 170 m greatest depth, the depth axis, and dim
    # gridlines at 50, 100 and 150 m.
    for label, pts, color, radius, strength in (
        ("SurfaceLine", surface_line, AXIS_SILVER, 0.03, 0.8),
        ("MaxDepthLine", max_depth_line, MAXDEPTH_GOLD, 0.035, 1.2),
        ("AxisDepth", axis_depth, AXIS_SILVER, 0.03, 0.8),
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

    # One growing ribbon for the seafloor profile, one glow marker
    # per moving point, and one sounding line rebuilt every rendered
    # frame from the pulse down to the seafloor.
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
    for name, _, _, color, _, _ in MARKER_DEFS:
        markers[name] = _make_body(
            f"Marker_{name}", body_radii[name], color, 6.0 if name == "Pulse" else 3.5,
            marker_curves[name][0],
        )
    sounding = build_tapered_trail_ribbon(
        name="Sounding",
        points_xyz=np.array(
            [marker_curves["Pulse"][0], marker_curves["Pulse"][0] + np.array([0.01, 0.0, 0.0])]
        ),
        radius=0.02,
        color_hex=SOUNDING_SILVER,
        head_strength=0.9,
        tail_strength=0.9,
        tail_alpha=0.9,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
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

        pts_map: dict[str, Any] = {"MaxDepth": max_depth_end}
        meta_map: dict[str, Any] = {
            "MaxDepth": {"value_text": "170 m", "priority": 0.7},
        }
        radii_map: dict[str, float] = {}
        for name, _, _, _, fmt, priority in MARKER_DEFS:
            tip = marker_curves[name][f_idx]
            markers[name].location = tuple(float(v) for v in tip)
            pts_map[name] = tip
            meta_map[name] = {
                "value_text": fmt.format(float(marker_counts[name][f_idx])),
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
            pulse_pt = marker_curves["Pulse"][f_idx]
            floor_pt = marker_curves["Seafloor"][f_idx]
            if float(np.linalg.norm(floor_pt - pulse_pt)) < 0.01:
                # Frame 0: the pulse sits on the shore, so the sounding
                # has zero length. Give it a hair-length stub rather
                # than a degenerate ribbon.
                floor_pt = pulse_pt + np.array([0.01, 0.0, 0.0])
            update_trail_ribbon(
                sounding,
                points_xyz=np.array([pulse_pt, floor_pt]),
                radius=0.02,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render ligeia_mare scene in Blender.")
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

    anchors_path = render_ligeia_mare_scene(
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
