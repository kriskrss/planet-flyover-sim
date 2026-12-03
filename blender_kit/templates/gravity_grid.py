"""Archetype gravity_grid: bodies seated on a matte sheet of curved potential.

One unbroken sheet carries the Sun's basin, Jupiter's dimple on its slope,
and a black hole throat across a flat bridge. The sheet deforms live: every
body's dimple travels with it. No on-screen text (hud.mode none).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.compat_53 import (
    configure_eevee_render,
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
)
from blender_kit.galaxy_builder import build_point_cloud_starfield
from blender_kit.materials import (
    bv_to_linear_rgb,
    make_black_hole_throat_material,
    make_emissive_material,
    make_hero_planet,
    make_moon_material,
    make_silicone_sheet_material,
    make_test_sphere_material,
)
from blender_kit.project_2d import write_screen_anchors
from blender_kit.sheet_mesh import create_sheet_object, gravity_core, update_sheet

_core = gravity_core()
well_eps = _core.well_eps
well_weight = _core.well_weight

PREVIEW_FRACTIONS = (0.02, 0.25, 0.55, 0.70, 0.88, 0.96)


def _spec_sheet_params(spec_path: Path | None) -> dict[str, Any]:
    """Read the sheet block's few numbers straight from the spec text.

    The template runs in Blender's system python, which has no pydantic;
    the values are simple scalars in the spec's sheet block.
    """
    params: dict[str, Any] = {
        "grid_res": 384,
        "half_extent_units": 95.0,
        "grid_lines": False,
    }
    if spec_path is not None and spec_path.exists():
        text = spec_path.read_text(encoding="utf-8")
        m = re.search(r"grid_res:\s*(\d+)", text)
        if m:
            params["grid_res"] = int(m.group(1))
        m = re.search(r"half_extent_units:\s*([\d.]+)", text)
        if m:
            params["half_extent_units"] = float(m.group(1))
        m = re.search(r"grid_lines:\s*(true|false)", text)
        if m:
            params["grid_lines"] = m.group(1) == "true"
    return params


def render_gravity_grid_scene(
    spec_path: Path | None,
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the gravity sheet scene from baked truth and render PNG frames."""
    import bpy
    from mathutils import Vector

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

    summary_path = truth_path.parent / "truth_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    layout = summary["sheet_layout"]
    masses: dict[str, float] = layout["masses_msun"]
    radii: dict[str, float] = layout["sphere_radii"]
    sun_w = float(layout["sun_well_weight"])
    gamma = float(layout["mass_exponent"])
    bh_center = layout.get("bh_center_xy", [62.0, 0.0])
    has_bh = bool(summary.get("compact_objects"))
    throat_cfg = (
        {
            "x": float(bh_center[0]),
            "y": float(bh_center[1]),
            "rh": float(layout["rh_units"]),
            "core_depth": float(layout["bh_throat_depth"]),
            "r_cut": 30.0,
            "w_bh": 2.4,
        }
        if has_bh
        else None
    )

    with np.load(truth_path, allow_pickle=False) as truth:
        seated_names = [str(n) for n in truth["seated_names"]]
        seated_xyz = truth["seated_xyz"].astype(np.float64)
        planet_names = [str(n) for n in truth["planet_names"]]
        planet_scene_xyz = truth["planet_scene_xyz"].astype(np.float64)
        moon_names = [str(n) for n in truth["moons_names"]]
        orbit_xy = {
            key[len("orbit_xy_"):]: truth[key].astype(np.float64)
            for key in truth.files
            if key.startswith("orbit_xy_")
        }

    sheet_params = _spec_sheet_params(spec_path)

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex="#080A0E")
    setup_fog_glow_compositor(scene, threshold=1.1, strength=0.5, size=0.7)

    sheet_mat = make_silicone_sheet_material(
        base_hex="#33373E",
        grid_lines=bool(sheet_params["grid_lines"]),
        half_extent=float(sheet_params["half_extent_units"]),
    )
    sheet_obj, sheet_uv = create_sheet_object(
        "GravitySheet", int(sheet_params["grid_res"]), sheet_mat
    )

    # Wireframe grid overlay (Sai's reference images, Dec 2, 2026): a
    # coarse copy of the same sheet carrying glowing grid lines, so the
    # wells read by line convergence, not shading alone. The fine sheet
    # stays beneath as the shadowed surface.
    import bpy as _bpy

    grid_base_mat = _bpy.data.materials.new("Mat_GridBase")
    grid_base_mat.use_nodes = True
    _bsdf = grid_base_mat.node_tree.nodes.get("Principled BSDF")
    if _bsdf is not None:
        _bsdf.inputs["Base Color"].default_value = (0.012, 0.014, 0.018, 1.0)
        _bsdf.inputs["Roughness"].default_value = 1.0
    grid_line_mat = make_emissive_material("Mat_GridLine", "#A9CFE8", strength=1.15)
    grid_obj, grid_uv = create_sheet_object("GravityGridLines", 96, grid_base_mat)
    grid_obj.data.materials.append(grid_line_mat)
    wire_mod = grid_obj.modifiers.new("GridWire", "WIREFRAME")
    wire_mod.thickness = 0.02
    wire_mod.use_replace = False
    wire_mod.material_offset = 1

    # Orbit lines: one flat strip per planet, draped on the sheet each
    # frame (xy baked, z follows the sheet surface + 0.05).
    orbit_objs: dict[str, Any] = {}
    orbit_mat = make_emissive_material("Mat_OrbitLine", "#8FA9C4", strength=0.55)
    for oname, oxy in orbit_xy.items():
        n_pts = len(oxy)
        tang = np.roll(oxy, -1, axis=0) - np.roll(oxy, 1, axis=0)
        tlen = np.linalg.norm(tang, axis=1, keepdims=True)
        perp = np.stack([-tang[:, 1], tang[:, 0]], axis=1) / np.maximum(tlen, 1e-9)
        verts = np.zeros((2 * n_pts, 3), dtype=np.float64)
        verts[0::2, :2] = oxy + perp * 0.035
        verts[1::2, :2] = oxy - perp * 0.035
        faces = []
        for i in range(n_pts):
            j = (i + 1) % n_pts
            faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1))
        omesh = _bpy.data.meshes.new(f"Orbit_{oname}_Mesh")
        omesh.from_pydata(verts.tolist(), [], faces)
        omesh.update()
        omesh.materials.append(orbit_mat)
        oobj = _bpy.data.objects.new(f"Orbit_{oname}", omesh)
        _bpy.context.scene.collection.objects.link(oobj)
        orbit_objs[oname] = (oobj, oxy, verts.copy())

    # Backdrop stars, as in Sai's reference frames: a dim shell of
    # points far behind the sheet.
    rng_stars = np.random.default_rng(99)
    dirs = rng_stars.normal(size=(2200, 3))
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    star_pos = (dirs * rng_stars.uniform(500.0, 900.0, size=(2200, 1))).astype(np.float32)
    star_col = np.ones((2200, 4), dtype=np.float32)
    for i in range(2200):
        star_col[i, :3] = bv_to_linear_rgb(float(rng_stars.uniform(-0.2, 0.6)))
    build_point_cloud_starfield(
        "BackdropStars",
        star_pos,
        rng_stars.uniform(0.7, 1.8, size=2200).astype(np.float32),
        star_col,
        rng_stars.uniform(0.3, 1.1, size=2200).astype(np.float32),
        subdivisions=1,
    )

    # Black hole throat: an open black shaft lining the sheet's funnel core.
    # The top sits at z -5.8, just below the sheet surface at the shaft's
    # radius (the sheet is at -5.57 there; -17.0 at the centre), so the
    # shaft reads as a hole, never as a pillar rising out of the sheet.
    if has_bh:
        bpy.ops.mesh.primitive_cylinder_add(
            radius=float(layout["rh_units"]),
            depth=17.0,
            vertices=48,
            end_fill_type="NOTHING",
            location=(float(bh_center[0]), float(bh_center[1]), -14.3),
        )
        throat_obj = bpy.context.active_object
        throat_obj.name = "BlackHoleThroat"
        throat_obj.data.materials.append(make_black_hole_throat_material())

    body_objs: dict[str, Any] = {}
    seated_index = {name: i for i, name in enumerate(seated_names)}
    for name in seated_names:
        start = tuple(seated_xyz[0, seated_index[name]])
        if name.startswith("BH test"):
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=radii[name], segments=24, ring_count=16, location=start
            )
            obj = bpy.context.active_object
            obj.name = name.replace(" ", "_")
            obj.data.materials.append(make_test_sphere_material())
        elif name in moon_names:
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=radii[name], segments=24, ring_count=16, location=start
            )
            obj = bpy.context.active_object
            obj.name = name
            obj.data.materials.append(make_moon_material(name))
        else:
            obj = make_hero_planet(
                name,
                radius=radii[name],
                location=start,
                segments=40,
                rings=24,
            )
        body_objs[name] = obj

    sun_obj = body_objs["Sun"]
    light_data = bpy.data.lights.new(name="SunLight", type="POINT")
    light_data.energy = 2500.0
    light_data.use_shadow = False
    sun_light = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(sun_light)
    # NOT parented to the Sun: the hero Sun object carries a scale, and a
    # parented light inherits that scale in EEVEE, which dims it hard
    # (found Dec 2, 2026: white sheet rendered 23 parented, 62 free).
    # The frame loop places the light on the Sun each frame instead.
    sun_light.location = tuple(float(v) for v in seated_xyz[0, seated_index["Sun"]])

    # Grazing area key light: low, wide, soft, so dimples shade by slope.
    # It follows the camera target, as does a soft top fill, so every act
    # is lit the same way.
    key_data = bpy.data.lights.new(name="SheetKey", type="AREA")
    key_data.energy = 15000.0
    key_data.shape = "RECTANGLE"
    key_data.size = 42.0
    key_data.size_y = 26.0
    key_obj = bpy.data.objects.new(name="SheetKey", object_data=key_data)
    scene.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new(name="SheetFill", type="AREA")
    fill_data.energy = 4000.0
    fill_data.shape = "DISK"
    fill_data.size = 60.0
    fill_obj = bpy.data.objects.new(name="SheetFill", object_data=fill_data)
    scene.collection.objects.link(fill_obj)

    # The sheet's main light: a strong point above the camera target.
    # The first build's area lights alone left the sheet black at this
    # scene's scale (a fresh 5000 W point at +18 lit it at once,
    # Dec 2, 2026 diagnostics); this light carries the sheet, the areas
    # shape the slopes.
    glow_data = bpy.data.lights.new(name="SheetGlow", type="POINT")
    glow_data.energy = 22000.0
    # No shadow from the overhead point light: its hard shadow pooled
    # under Jupiter as a sharp black ellipse that read as a second
    # black hole under the planet (Sai's note on the v4 cut, Dec 2,
    # 2026). The two area lights keep their soft shadows.
    glow_data.use_shadow = False
    glow_obj = bpy.data.objects.new(name="SheetGlow", object_data=glow_data)
    scene.collection.objects.link(glow_obj)

    def place_lights(target_xyz: tuple[float, float, float]) -> None:
        tx, ty, _ = target_xyz
        key_obj.location = (tx + 16.0, ty - 22.0, 30.0)
        direction = Vector((tx, ty, 0.0)) - key_obj.location
        key_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        fill_obj.location = (tx, ty, 48.0)
        fill_obj.rotation_euler = (0.0, 0.0, 0.0)
        glow_obj.location = (tx, ty, 20.0)

    cam = create_camera(scene, lens_mm=float(lens_mm), clip_start=0.05, clip_end=2500.0)

    if preview:
        last_idx = max(0, n_frames - 1)
        render_set = {int(round(fr * last_idx)) for fr in PREVIEW_FRACTIONS}
        png_dir = out_dir / "preview_3d"
    else:
        render_set = set(range(n_frames))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    planet_index = {name: i for i, name in enumerate(planet_names)}
    moon_seated0 = seated_names.index(moon_names[0]) if moon_names else len(seated_names)

    def frame_wells(f: int) -> list[dict[str, Any]]:
        wells: list[dict[str, Any]] = []
        for name in planet_names:
            c = planet_scene_xyz[f, planet_index[name]]
            w = well_weight(masses[name], sun_well_weight=sun_w, gamma=gamma)
            wells.append(
                {
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "W": w,
                    "eps": well_eps(name, w),
                    "r_cut": 30.0 if name == "Sun" else 8.0,
                }
            )
        for j, name in enumerate(moon_names):
            c = seated_xyz[f, moon_seated0 + j]
            w = well_weight(masses[name], sun_well_weight=sun_w, gamma=gamma)
            wells.append(
                {
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "W": w,
                    "eps": well_eps(name, w),
                    "r_cut": 8.0,
                }
            )
        return wells

    anchors_frames: list[dict[str, Any]] = []
    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        for name, obj in body_objs.items():
            obj.location = tuple(seated_xyz[f_idx, seated_index[name]])
        sun_light.location = tuple(seated_xyz[f_idx, seated_index["Sun"]])

        target = m_frame["cam_target"]
        place_lights((float(target[0]), float(target[1]), float(target[2])))
        wells_f = frame_wells(f_idx)
        update_sheet(
            sheet_obj,
            sheet_uv,
            center_xy=(float(target[0]), float(target[1])),
            half_extent=float(sheet_params["half_extent_units"]),
            wells=wells_f,
            throat=throat_cfg,
        )
        update_sheet(
            grid_obj,
            grid_uv,
            center_xy=(float(target[0]), float(target[1])),
            half_extent=float(sheet_params["half_extent_units"]),
            wells=wells_f,
            throat=throat_cfg,
        )
        grid_obj.location = (float(target[0]), float(target[1]), 0.03)
        for oname, (oobj, oxy, overts) in orbit_objs.items():
            z_line, _n = _core.evaluate_sheet_height_and_normals(
                oxy, wells_f, throat=throat_cfg
            )
            overts[0::2, 2] = z_line + 0.05
            overts[1::2, 2] = z_line + 0.05
            omesh = oobj.data
            omesh.vertices.foreach_set("co", overts.astype(np.float32).ravel())
            omesh.update()

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"])
        update_scene_frame(scene, f_idx)

        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": float(m_frame["t_sec"]),
                "t_yr": float(m_frame["t_yr"]),
                "rate_label": str(m_frame["rate_label"]),
                "anchors": {},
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
    parser = argparse.ArgumentParser(description="Render gravity_grid scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec.yaml")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 6 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_gravity_grid_scene(
        spec_path=args.spec,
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
