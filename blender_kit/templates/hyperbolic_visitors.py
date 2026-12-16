"""Blender scene builder for the hyperbolic_visitors template (Three Visitors).

One continuous shot, top-down on the ecliptic. The Sun sits at the
centre with faint reference rings at the planet distances, Earth's
ring in cyan. The three visitors arrive one at a time in the order
they came. Each is a bright point with a coral trail that draws
behind it from the baked quarter-day samples; its path bends once
around the Sun and leaves. When a visitor's leg of the film ends,
its full open path stays behind as a faint silver curve, so by the
final seconds all three paths share the frame. Every position comes
from truth_frames.npz (the hyperbolic bake); the template only draws.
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

# Disc and ribbon sizes are set for visibility and disclosed in
# SCRIPT.md; the path geometry itself comes from the bake's declared
# scale map.
SUN_RADIUS = 0.50
VISITOR_RADIUS = 0.22
TRAIL_RADIUS = 0.05
PATH_RADIUS = 0.028
RING_RADIUS = 0.018
EARTH_RING_RADIUS = 0.024
TRAIL_POINT_CAP = 1600
SILVER = "#C7D2DC"
RING_GREY = "#8A97A5"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _circle_points(radius: float, n: int = 180) -> np.ndarray:
    """Closed circle of points in the ecliptic plane at the given radius."""
    ang = np.linspace(0.0, 2.0 * np.pi, n + 1)
    return np.stack(
        [radius * np.cos(ang), radius * np.sin(ang), np.zeros(n + 1)], axis=1
    ).astype(np.float64)


def _sphere(name: str, radius: float, material: Any, location: Any) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=float(radius), location=tuple(location)
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(material)
    return obj


def render_hyperbolic_visitors_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the hyperbolic_visitors scene from baked truth and render PNG frames."""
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
        names = [str(n) for n in truth["visitor_names"]]
        active_idx = truth["active_idx_frame"].astype(np.int64)
        visitor_scene = truth["visitor_scene_xyz"].astype(np.float64)
        dist_au = truth["dist_au_frame"].astype(np.float64)
        days_from_peri = truth["days_from_peri_frame"].astype(np.float64)
        ring_names = [str(n) for n in truth["ring_names"]]
        ring_radii = truth["ring_radii_units"].astype(np.float64)
        dense_days = [truth[f"dense{k}_t_days"].astype(np.float64) for k in range(len(names))]
        dense_scene = [
            truth[f"dense{k}_scene_xyz"].astype(np.float64) for k in range(len(names))
        ]

    n_visitors = len(names)
    leg_len = n_frames // n_visitors
    leg_end = [(k + 1) * leg_len for k in range(n_visitors)]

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

    # The Sun: one emissive gold sphere at the centre.
    _sphere(
        "Sun",
        SUN_RADIUS,
        make_emissive_material("SunMat", PALETTE_HEX["core_gold"], strength=6.0),
        (0.0, 0.0, 0.0),
    )

    # Faint reference rings at the planet distances. Earth's ring is
    # the film's yardstick for the inside-1-AU counts, drawn cyan.
    for rname, rradius in zip(ring_names, ring_radii):
        is_earth = rname == "Earth"
        build_tapered_trail_ribbon(
            name=f"Ring_{rname}",
            points_xyz=_circle_points(float(rradius)),
            radius=EARTH_RING_RADIUS if is_earth else RING_RADIUS,
            color_hex=PALETTE_HEX["cyan_wave"] if is_earth else RING_GREY,
            head_strength=0.85 if is_earth else 0.5,
            tail_strength=0.85 if is_earth else 0.5,
            tail_alpha=0.55 if is_earth else 0.45,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # Each visitor's full open path, faint silver. A path appears
    # once its visitor's leg has ended, and stays for the rest of
    # the film.
    path_objs = []
    for k in range(n_visitors):
        obj = build_tapered_trail_ribbon(
            name=f"Path_{k}",
            points_xyz=_subsample(dense_scene[k], 1600),
            radius=PATH_RADIUS,
            color_hex=SILVER,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.32,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )
        obj.hide_render = True
        path_objs.append(obj)

    # The active visitor: one bright point of light, repositioned
    # every frame, plus the bright trail it draws behind itself.
    visitor_obj = _sphere(
        "Visitor",
        VISITOR_RADIUS,
        make_emissive_material("VisitorMat", PALETTE_HEX["core_white"], strength=6.0),
        visitor_scene[0],
    )
    trail_obj = build_tapered_trail_ribbon(
        name="VisitorTrail",
        points_xyz=dense_scene[0][:2],
        radius=TRAIL_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=2.6,
        tail_strength=0.9,
        tail_alpha=0.55,
        radial_segments=8,
        taper_tail_ratio=0.30,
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

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        k = int(active_idx[f_idx])
        visitor_obj.location = tuple(visitor_scene[f_idx])
        for j, pobj in enumerate(path_objs):
            pobj.hide_render = f_idx < leg_end[j]

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        dist = float(dist_au[f_idx])
        value_text = f"{dist:,.2f} AU" if dist < 100.0 else f"{dist:,.1f} AU"
        name = names[k]
        pts_map = {name: visitor_scene[f_idx]}
        meta_map = {name: {"value_text": value_text, "priority": 1.0}}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={name: float(VISITOR_RADIUS)})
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
            k_dense = int(
                np.searchsorted(dense_days[k], float(days_from_peri[f_idx]), side="right")
            )
            k_dense = max(2, min(k_dense, len(dense_scene[k])))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_scene[k][:k_dense], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.30,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render hyperbolic_visitors scene in Blender.")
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

    anchors_path = render_hyperbolic_visitors_scene(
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
