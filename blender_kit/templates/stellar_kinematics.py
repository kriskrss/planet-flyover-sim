"""Blender scene builder for the stellar_kinematics template (The Star That Replaces Proxima Centauri).

The camera starts on a wide shot of the solar neighbourhood
and slowly pushes in toward the cluster over the film (v2, Dec 9,
2026; dist 75 to 30), so the stars, trails and the snapping line
read large by the end. The Sun sits at the origin while Proxima
Centauri, Alpha Centauri AB, Barnard's Star, Ross 248 and Gliese
445 advance along straight paths from their present positions at
their measured space velocities, over 60,000 years at one constant
clock rate. Each star grows a tapered trail behind it as it
travels, and a bright gold line joins the Sun to whichever star is
nearest at each moment, snapping to the next star when the lead
changes. The camera drifts slowly around the neighbourhood so the
trails read in three dimensions. Barnard's Star races to 23.76 ly
and slips out of the top of the frame in the last ~1.5 s; the
other four stars stay in frame. Every position comes from
truth_frames.npz (the stellar_kinematics bake, HYG v4.4 with Gaia
DR3 rows). The template only draws.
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
    update_motion_blur_for_frame,
    update_scene_frame,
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

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the star geometry itself comes from the bake's
# declared display mapping (1 unit per 1 light-year).
TRAIL_RADIUS = 0.05
TRAIL_POINT_CAP = 150
LINE_RADIUS = 0.03
SUN_GOLD = "#FFD27A"
SUN_STRENGTH = 1.5
MARKER_STRENGTH = 3.0
TRAIL_STRENGTH = 0.9
LINE_STRENGTH = 2.0
STAR_COLORS = {
    "Proxima Centauri": "#FFB84D",
    "Alpha Centauri AB": "#FFE9A8",
    "Barnard's Star": "#E8E8E8",
    "Ross 248": "#FF7A6B",
    "Gliese 445": "#6FE3FF",
}


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _set_line(obj: Any, start: tuple[float, float, float], end: tuple[float, float, float]) -> None:
    """Point a unit cylinder from start to end (axis Z, depth 2)."""
    from mathutils import Vector

    a = Vector(start)
    b = Vector(end)
    d = b - a
    length = float(d.length)
    obj.location = tuple((a + b) / 2.0)
    obj.scale = (LINE_RADIUS, LINE_RADIUS, max(length / 2.0, 1e-6))
    if length > 1e-9:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized())


def render_stellar_kinematics_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the stellar_kinematics scene from baked truth and render PNG frames."""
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
        star_scene = truth["star_scene_xyz"].astype(np.float64)
        trail_scene = truth["star_trail_scene_xyz"].astype(np.float64)
        trail_t_yr = truth["star_trail_t_yr"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        star_names = [str(n) for n in truth["star_names"]]
        star_radius = truth["star_radius_units"].astype(np.float64)
        star_presence = truth["star_presence_frame"]
        dist_frame = truth["star_dist_ly_frame"].astype(np.float64)
        nearest_frame = truth["nearest_idx_frame"].astype(np.int64)
        sun_radius = float(truth["sun_radius_units"])
        sun_presence = truth["sun_presence_frame"]

    n_stars = len(star_names)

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

    # The Sun at the origin: a warm gold emissive disc.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=sun_radius,
        location=(0.0, 0.0, 0.0),
    )
    sun_obj = bpy.context.active_object
    sun_obj.name = "Sun"
    for poly in sun_obj.data.polygons:
        poly.use_smooth = True
    sun_obj.data.materials.append(
        make_emissive_material("SunDisc", SUN_GOLD, strength=SUN_STRENGTH)
    )

    # One small emissive marker per star, each in its own colour so
    # the trails and the markers match.
    star_objs: list[Any] = []
    for i in range(n_stars):
        color = STAR_COLORS.get(star_names[i], "#FFFFFF")
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=16,
            ring_count=8,
            radius=float(star_radius[i]),
            location=tuple(star_scene[0, i]),
        )
        obj = bpy.context.active_object
        obj.name = star_names[i]
        for poly in obj.data.polygons:
            poly.use_smooth = True
        obj.data.materials.append(
            make_emissive_material(f"Star_{star_names[i]}", color, strength=MARKER_STRENGTH)
        )
        star_objs.append(obj)

    # Growing trails: one tapered ribbon per star, starting as a
    # two-point stub and lengthened every rendered frame to the
    # path travelled so far.
    trail_objs: list[Any] = []
    for i in range(n_stars):
        color = STAR_COLORS.get(star_names[i], "#FFFFFF")
        obj = build_tapered_trail_ribbon(
            name=f"Trail_{star_names[i]}",
            points_xyz=trail_scene[:2, i],
            radius=TRAIL_RADIUS,
            color_hex=color,
            head_strength=TRAIL_STRENGTH,
            tail_strength=TRAIL_STRENGTH,
            tail_alpha=0.55,
            radial_segments=4,
            taper_tail_ratio=0.30,
            smooth_subdivisions=1,
        )
        trail_objs.append(obj)

    # The nearest-neighbour line: a thin gold cylinder from the Sun
    # to the nearest star, re-pointed every rendered frame.
    line_mat = make_emissive_material("NearestLine", SUN_GOLD, strength=LINE_STRENGTH)
    bpy.ops.mesh.primitive_cylinder_add(
        radius=1.0,
        depth=2.0,
        vertices=12,
        location=(0.0, 0.0, 0.0),
    )
    line_obj = bpy.context.active_object
    line_obj.name = "NearestLine"
    line_obj.data.materials.append(line_mat)
    _set_line(line_obj, (0.0, 0.0, 0.0), tuple(star_scene[0, int(nearest_frame[0])]))

    cam = create_camera(
        scene,
        clip_start=0.05,
        clip_end=2500.0,
        **camera_settings_from_manifest(manifest, lens_mm),
    )

    if preview:
        last_idx = max(0, n_frames - 1)
        render_set = {
            0,
            int(round(0.25 * last_idx)),
            415,
            555,
            660,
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

        for i, obj in enumerate(star_objs):
            obj.location = tuple(star_scene[f_idx, i])

        apply_camera_pose(
            cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up")
        )
        update_motion_blur_for_frame(
            scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"])
        )
        update_scene_frame(scene, f_idx)

        # Labels name the Sun and all five stars; the docked column
        # keeps the nearest star first in priority, and the HUD card
        # carries the counts, so a dropped label loses only a name,
        # not a number. The stars move slowly, so their anchor
        # heights cross rarely; if Gate B2 reports overlaps, the
        # fix is to drop Barnard's Star first (it never takes the
        # lead) and then the star farthest from the lead. In the v2
        # push-in Barnard's Star leaves the frame near the end; its
        # anchor is still projected here (in_frame False) and the
        # layout solver fades its label out, which is the accepted
        # behaviour for an exiting hero.
        pts_map: dict[str, Any] = {}
        meta_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        if bool(sun_presence[f_idx]):
            pts_map["SUN"] = (0.0, 0.0, 0.0)
            meta_map["SUN"] = {"value_text": "0.00 LY", "priority": 0.9}
            radii_map["SUN"] = sun_radius
        near_i = int(nearest_frame[f_idx])
        for i, name in enumerate(star_names):
            if not bool(star_presence[f_idx, i]):
                continue
            label = name.upper()
            pts_map[label] = star_scene[f_idx, i]
            meta_map[label] = {
                "value_text": f"{float(dist_frame[f_idx, i]):.2f} LY",
                "priority": 1.0 if i == near_i else 0.7,
            }
            radii_map[label] = float(star_radius[i])
        proj = project_world_points(
            scene, cam, pts_map, extra_meta=meta_map, radii_world=radii_map
        )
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
            # Grow each trail to the path travelled so far, and
            # re-point the nearest line at the current leader.
            k = int(np.searchsorted(trail_t_yr, float(t_yr[f_idx]) - float(t_yr[0]), side="right"))
            k = max(2, min(k, len(trail_t_yr)))
            for i, obj in enumerate(trail_objs):
                update_trail_ribbon(
                    obj,
                    points_xyz=_subsample(trail_scene[:k, i], TRAIL_POINT_CAP),
                    radius=TRAIL_RADIUS,
                    radial_segments=4,
                    taper_tail_ratio=0.30,
                    smooth_subdivisions=1,
                )
            _set_line(
                line_obj,
                (0.0, 0.0, 0.0),
                tuple(star_scene[f_idx, int(nearest_frame[f_idx])]),
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(
        out_dir / "screen_anchors.json", width, height, fps, anchors_frames
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render stellar_kinematics scene in Blender.")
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

    anchors_path = render_stellar_kinematics_scene(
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
