"""Render the precession scene in Blender (EEVEE).

One continuous shot. The camera opens close on the north celestial
pole marker where it sits beside Thuban in 3000 BCE, then widens
until the pole's full circle stands in the frame among the fixed
stars. The marker travels the circle as the years run: past Thuban,
past Polaris, and on toward Vega. Each star carries a label with its
live distance from the pole; while the pole is inside a star's
marked window the label names it the North Star of its age and a
mint halo opens around it. Every position comes from
truth_frames.npz (the precession bake); the template only draws.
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

# Disc sizes are set for visibility and disclosed in SCRIPT.md; the
# geometry itself comes from the bake's declared sphere.
STAR_RADII = {"Thuban": 0.34, "Polaris": 0.40, "Vega": 0.48}
STAR_COLORS = {"Thuban": "#E8EEFF", "Polaris": "#FFEFC0", "Vega": "#CFE0FF"}
DEFAULT_STAR_RADIUS = 0.36
DEFAULT_STAR_COLOR = "#E8EEFF"
POLE_RADIUS = 0.30
NEP_RADIUS = 0.15
HALO_SCALE = 2.1
TRAIL_RADIUS = 0.05
RING_TUBE_RADIUS = 0.03
SPOKE_RADIUS = 0.018
TRAIL_POINT_CAP = 1600
POLE_COLOR = "#FFB35C"
HALO_COLOR = "#A8E6CF"
RING_COLOR = "#D8DEE8"
SPOKE_COLOR = "#7FB2E5"


def _format_year(year: float) -> str:
    """Format an astronomical year as '2830 BCE' or '13,789 CE'."""
    y = int(np.floor(float(year) + 0.5))
    if y >= 1:
        return f"{y:,} CE"
    return f"{1 - y:,} BCE"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    stride = int(np.ceil(len(pts) / float(max_points)))
    out = pts[::stride]
    if not np.array_equal(out[-1], pts[-1]):
        out = np.vstack([out, pts[-1]])
    return out


def _sphere(name: str, radius: float, color_hex: str, strength: float, location):
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=16, radius=radius, location=tuple(location)
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(
        make_emissive_material(f"{name}_Mat", color_hex, strength=strength)
    )
    return obj


def _halo_ring(name: str, radius: float, location):
    """A thin ring in the tangent plane at a star, marking its era.

    The ring is a torus centred on the star with its axis along the
    star's own direction, so it reads as a circle around the star
    from any viewpoint near the pole's circle. Its object origin sits
    at the star, so the per-frame scale toggle shrinks it in place,
    the way the retrograde bake toggles its station dots.
    """
    import bpy
    from mathutils import Vector

    direction = Vector(tuple(float(v) for v in location)).normalized()
    bpy.ops.mesh.primitive_torus_add(
        major_segments=40,
        minor_segments=8,
        major_radius=radius,
        minor_radius=0.035,
        location=tuple(location),
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(direction)
    obj.data.materials.append(
        make_emissive_material(f"{name}_Mat", HALO_COLOR, strength=1.8)
    )
    return obj


def render_precession_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the precession scene from baked truth and render PNG frames."""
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
        star_names = [str(n) for n in truth["star_names"]]
        star_scene = truth["star_scene_xyz"].astype(np.float64)
        pole_scene = truth["pole_scene_xyz"].astype(np.float64)
        circle_points = truth["circle_points_xyz"].astype(np.float64)
        nep_scene = truth["nep_scene_xyz"].astype(np.float64)
        circle_center = truth["circle_center_xyz"].astype(np.float64)
        sep_frame = truth["sep_deg_frame"].astype(np.float64)
        closest_year = truth["closest_year"].astype(np.float64)
        era_start = truth["era_start_frame"].astype(np.int64)
        era_end = truth["era_end_frame"].astype(np.int64)
        dense_years = truth["dense_years"].astype(np.float64)
        dense_pole = truth["dense_pole_scene_xyz"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)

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

    # The pole's full circle, drawn once, closed back to its start.
    build_tapered_trail_ribbon(
        name="PoleCircle",
        points_xyz=circle_points,
        radius=RING_TUBE_RADIUS,
        color_hex=RING_COLOR,
        head_strength=0.55,
        tail_strength=0.55,
        tail_alpha=0.30,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=2,
    )

    nep_obj = _sphere("EclipticPole", NEP_RADIUS, RING_COLOR, 1.6, nep_scene)

    star_objs = []
    halo_objs = []
    for i, name in enumerate(star_names):
        star_objs.append(
            _sphere(
                f"Star_{name}",
                STAR_RADII.get(name, DEFAULT_STAR_RADIUS),
                STAR_COLORS.get(name, DEFAULT_STAR_COLOR),
                5.0,
                star_scene[i],
            )
        )
        halo_objs.append(
            _halo_ring(
                f"Halo_{name}",
                STAR_RADII.get(name, DEFAULT_STAR_RADIUS) * HALO_SCALE,
                star_scene[i],
            )
        )

    # The spoke from the circle's centre to the pole marker, rebuilt
    # per rendered frame, and the pole's travelled path along the
    # circle, drawn from the dense truth samples up to each frame.
    spoke_obj = build_tapered_trail_ribbon(
        name="PoleSpoke",
        points_xyz=np.stack([circle_center, pole_scene[0]]),
        radius=SPOKE_RADIUS,
        color_hex=SPOKE_COLOR,
        head_strength=1.2,
        tail_strength=1.2,
        tail_alpha=0.5,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )
    trail_obj = build_tapered_trail_ribbon(
        name="PolePath",
        points_xyz=dense_pole[:2],
        radius=TRAIL_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=2.4,
        tail_strength=0.95,
        tail_alpha=0.6,
        radial_segments=8,
        taper_tail_ratio=0.35,
        smooth_subdivisions=1,
    )
    pole_obj = _sphere("PoleMarker", POLE_RADIUS, POLE_COLOR, 6.0, pole_scene[0])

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

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        pole_obj.location = tuple(pole_scene[f_idx])
        for i in range(len(star_names)):
            active = int(era_start[i]) <= f_idx <= int(era_end[i])
            s = 1.0 if active else 0.0001
            halo_objs[i].scale = (s, s, s)

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        nearest = int(np.argmin(sep_frame[f_idx]))
        pts_map: dict[str, np.ndarray] = {"The Pole": pole_scene[f_idx]}
        meta_map: dict[str, dict[str, Any]] = {
            "The Pole": {
                "value_text": (
                    f"{star_names[nearest].upper()} "
                    f"{float(sep_frame[f_idx, nearest]):.2f} DEG"
                ),
                "priority": 1.5,
            }
        }
        for i, name in enumerate(star_names):
            pts_map[name] = star_scene[i]
            if int(era_start[i]) <= f_idx <= int(era_end[i]):
                value = "NORTH STAR"
            else:
                value = f"{float(sep_frame[f_idx, i]):.2f} DEG"
            meta_map[name] = {"value_text": value, "priority": 1.0}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={name: float(STAR_RADII.get(name, DEFAULT_STAR_RADIUS)) for name in star_names})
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
                spoke_obj,
                points_xyz=np.stack([circle_center, pole_scene[f_idx]]),
                radius=SPOKE_RADIUS,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            k = int(np.searchsorted(dense_years, float(t_yr[f_idx]), side="right"))
            k = max(2, min(k, len(dense_pole)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_pole[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.35,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render precession scene in Blender.")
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

    anchors_path = render_precession_scene(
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
