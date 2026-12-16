"""Archetype belt_rollup: the whole belt gathered into one ball.

Scene truth comes from sim_core.belt_rollup: the four largest belt
members drawn at their true relative sizes (one shared
units-per-km factor from the bake) in a loose field, with a seeded
crowd of small rocks standing for the countless smaller members.
Over the film's declared gather windows the members and rocks
travel in straight lines to the centre and shrink away as they
arrive, the rolled ball grows there as the cube root of the
gathered share, and the Moon slides in beside the finished ball at
its true relative size. Every position, scale and radius comes
from truth_frames.npz; the template only draws.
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
    hex_to_linear_rgba,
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
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0


def _make_matte_material(name: str, hex_color: str, roughness: float = 0.95) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _make_unit_sphere(name: str, material: Any, segments: int = 48, rings: int = 24) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments,
        ring_count=rings,
        radius=1.0,
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(material)
    return obj


def render_belt_rollup_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the belt roll-up scene from baked truth and render PNG frames."""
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
        names = [str(n) for n in truth["member_names"]]
        member_hexes = [str(s) for s in truth["member_hex"]]
        member_radius_km = truth["member_radius_km"].astype(np.float64)
        member_radius_units = truth["member_radius_units"].astype(np.float64)
        member_xyz = truth["member_centre_xyz"].astype(np.float64)
        member_scale = truth["member_scale_frame"].astype(np.float64)
        member_u = truth["member_u_frame"].astype(np.float64)
        ball_centre = truth["ball_centre_xyz"].astype(np.float64)
        ball_radius_frame = truth["ball_radius_frame"].astype(np.float64)
        ball_diameter_km = float(truth["ball_diameter_km"])
        moon_xyz = truth["moon_centre_xyz"].astype(np.float64)
        moon_u = truth["moon_u_frame"].astype(np.float64)
        moon_radius_units = float(truth["moon_radius_units"])
        moon_diameter_km = float(truth["moon_diameter_km"])
        rock_start = truth["rock_start_xyz"].astype(np.float64)
        rock_radius_units = truth["rock_radius_units"].astype(np.float64)
        rock_shape = truth["rock_shape"].astype(np.float64)
        rock_u = truth["rock_u_frame"].astype(np.float64)
        rock_scale = truth["rock_scale_frame"].astype(np.float64)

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

    # The members: matte spheres built at their true drawn radii;
    # the per-frame scale from the bake shrinks them away as they
    # arrive at the centre.
    member_objs: list[Any] = []
    for i, name in enumerate(names):
        mat = _make_matte_material(f"Mat_{name}", member_hexes[i] or "#9A8F83")
        obj = _make_unit_sphere(f"Member_{name}", mat)
        r = float(member_radius_units[i])
        obj.scale = (r, r, r)
        obj.location = tuple(member_xyz[i, 0])
        member_objs.append(obj)

    # The crowd: one low-poly ico sphere per rock, shaped by the
    # bake's seeded per-rock axis factors.
    rock_mat = _make_matte_material("Mat_Rock", "#8D8378")
    rock_objs: list[Any] = []
    for j in range(len(rock_start)):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1,
            radius=1.0,
            location=tuple(rock_start[j]),
        )
        obj = bpy.context.active_object
        obj.name = f"Rock_{j:03d}"
        for poly in obj.data.polygons:
            poly.use_smooth = True
        obj.data.materials.append(rock_mat)
        rock_objs.append(obj)

    # The rolled ball and the Moon: unit spheres scaled per frame.
    ball_obj = _make_unit_sphere("RolledBall", _make_matte_material("Mat_Ball", "#8A7D6B"))
    moon_obj = _make_unit_sphere("Moon", _make_matte_material("Mat_Moon", "#C9C9C7", roughness=0.9))

    # Light: a sun for even modelling light, plus a point accent.
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = SUN_ENERGY
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (np.deg2rad(38.0), 0.0, np.deg2rad(-18.0))
    point_data = bpy.data.lights.new(name="FieldLight", type="POINT")
    point_data.energy = POINT_ENERGY
    point_obj = bpy.data.objects.new(name="FieldLight", object_data=point_data)
    scene.collection.objects.link(point_obj)
    point_obj.location = (0.0, -7.0, 15.0)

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
        for i, obj in enumerate(member_objs):
            obj.location = tuple(member_xyz[i, f_idx])
            s = float(member_scale[i, f_idx]) * float(member_radius_units[i])
            obj.scale = (s, s, s)
        centre = ball_centre[f_idx]
        for j, obj in enumerate(rock_objs):
            u = float(rock_u[j, f_idx])
            pos = rock_start[j] + u * (centre - rock_start[j])
            obj.location = tuple(pos)
            s = float(rock_scale[j, f_idx]) * float(rock_radius_units[j])
            obj.scale = tuple(
                s * float(rock_shape[j, k]) for k in range(3)
            )
        ball_obj.location = tuple(centre)
        br = float(ball_radius_frame[f_idx])
        ball_obj.scale = (br, br, br)
        moon_obj.location = tuple(moon_xyz[f_idx])
        moon_obj.scale = (moon_radius_units, moon_radius_units, moon_radius_units)

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        meta_map: dict[str, Any] = {}
        for i, name in enumerate(names):
            if float(member_scale[i, f_idx]) > 0.1 and float(member_u[i, f_idx]) < 0.55:
                pts_map[name] = member_xyz[i, f_idx]
                radii_map[name] = float(member_radius_units[i])
                meta_map[name] = {
                    "value_text": f"{float(member_radius_km[i]):,.1f} KM RADIUS",
                    "priority": 1.0 if name == "Ceres" else 2.0 + 0.1 * i,
                }
        if br > 0.3:
            pts_map["The whole belt"] = centre
            radii_map["The whole belt"] = float(ball_radius_frame[f_idx])
            meta_map["The whole belt"] = {
                "value_text": f"{ball_diameter_km:,.0f} KM WIDE",
                "priority": 1.0,
            }
        if float(moon_u[f_idx]) > 0.05:
            pts_map["The Moon"] = moon_xyz[f_idx]
            radii_map["The Moon"] = float(moon_radius_units)
            meta_map["The Moon"] = {
                "value_text": f"{moon_diameter_km:,.1f} KM WIDE",
                "priority": 1.5,
            }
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
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render belt_rollup scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec (member colours)")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    anchors_path = render_belt_rollup_scene(
        truth_path=args.truth,
        out_dir=args.out,
        spec_path=args.spec,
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
