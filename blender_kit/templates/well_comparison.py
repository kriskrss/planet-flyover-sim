"""Archetype well_comparison: two or three worlds side by side over their wells.

Scene truth comes from sim_core/well_comparison: Earth and Uranus
drawn at their true relative sizes (one shared units-per-km
factor from the bake), each resting over a funnel well whose depth
is its escape speed on the well ladder scale (the log map on
surface potential in sim_core/rogue_well_math.py). Earth sits at
2.27 units, Uranus deeper at 3.18 units, yet Uranus's 1-bar
surface pull is 8.87 m/s2 against Earth's 9.82 m/s2, because its
radius is four times wider. The Sirius B film adds a third well:
Earth, luminous blue-white Sirius A (2.06 solar masses, depth
8.18) and tiny white-hot Sirius B (1.02 solar masses, depth
11.52), whose escape speed runs to 6,800 km/s. Sirius A's disc
is drawn at 3.60 units, 1/47 of its true relative size, so all
three wells fit one sheet; Earth and Sirius B keep their true
relative sizes. The sheet is one mesh whose height field is the
sum of the funnels; a coarse ribbon grid lines follow the sheet
exactly, in the gravity sheet films' manner. Bright tangent slope
lines mark where each body's 1-bar surface meets its funnel wall:
each is the tangent to its funnel profile at the body's drawn
radius, on the body's outer side, and it draws in over the
film's declared window. Every position, depth and slope comes
from truth_frames.npz; the template only draws.
"""

from __future__ import annotations

import argparse
import json
import math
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
from blender_kit.materials import (
    make_emissive_material,
    make_hero_planet,
    make_silicone_sheet_material,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors


def _well_comparison_math() -> Any:
    """Load sim_core.well_comparison_math without the package __init__.

    Inside Blender the system python has no astropy, and sim_core's
    __init__ imports it. well_comparison_math.py needs only NumPy, so
    load it straight from its file (the sheet_mesh pattern).
    """
    try:
        import sim_core.well_comparison_math as mod

        return mod
    except ImportError:
        import importlib.util

        path = Path(__file__).resolve().parents[2] / "sim_core" / "well_comparison_math.py"
        spec = importlib.util.spec_from_file_location("well_comparison_math", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


funnel_z = _well_comparison_math().funnel_z

# Sheet extent is derived from the baked row (the Uranus film's
# 32 x 18 sheet, from a 27-unit row, is the reference): the sheet
# reaches 2 units past the farthest funnel rim in x and in y,
# at the Uranus film's grid step of about 0.118 units.
SHEET_MARGIN = 2.0
SHEET_STEP = 32.0 / 272.0
LINE_STEP = 0.85
LINE_HALF_WIDTH = 0.02
LINE_LIFT = 0.02
SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0
SLOPE_LINE_HALF_THICKNESS = 0.05
SLOPE_MARKER_RADIUS = 0.09


def _sheet_extent(bodies: list[dict[str, float]], rim: float) -> tuple[float, float]:
    """Sheet half-width and half-depth from the baked row."""
    half_x = max(abs(b["x_units"]) + rim for b in bodies) + SHEET_MARGIN
    half_y = rim + SHEET_MARGIN
    return half_x, half_y


def _sheet_grid(half_x: float, half_y: float) -> tuple[np.ndarray, np.ndarray, list]:
    """Regular grid over the sheet extent; returns xs, ys, faces."""
    nx = int(round(2.0 * half_x / SHEET_STEP)) + 1
    ny = int(round(2.0 * half_y / SHEET_STEP)) + 1
    xs = np.linspace(-half_x, half_x, nx)
    ys = np.linspace(-half_y, half_y, ny)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, b, d, c))
    return xs, ys, faces


def _sheet_heights(
    xs: np.ndarray,
    ys: np.ndarray,
    bodies: list[dict[str, float]],
    rim: float,
) -> np.ndarray:
    """Resting (full-depth) sheet height at every grid point."""
    gx, gy = np.meshgrid(xs, ys)
    z = np.zeros_like(gx)
    for body in bodies:
        r = np.hypot(gx - body["x_units"], gy)
        z = z + funnel_z(r, body["depth_units"], body["eps_units"], rim)
    return z


def _build_sheet_object(
    name: str,
    xs: np.ndarray,
    ys: np.ndarray,
    z: np.ndarray,
    faces: list,
    material: Any,
) -> Any:
    import bpy

    nx = len(xs)
    ny = len(ys)
    verts = np.zeros((nx * ny, 3), dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    verts[:, 0] = gx.ravel()
    verts[:, 1] = gy.ravel()
    verts[:, 2] = z.ravel()
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _funnel_heights_at(
    xs: np.ndarray,
    ys: np.ndarray,
    bodies: list[dict[str, float]],
    rim: float,
) -> np.ndarray:
    """Sheet height at scattered (x, y) points (no grid assumed)."""
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    z = np.zeros_like(xs_arr)
    for body in bodies:
        r = np.hypot(xs_arr - body["x_units"], ys_arr)
        z = z + funnel_z(r, body["depth_units"], body["eps_units"], rim)
    return z


def _build_grid_lines(
    bodies: list[dict[str, Any]], rim: float, half_x: float, half_y: float
):
    """Square grid lines as ribbons hugging the resting sheet.

    One ribbon per grid line, sampled every 0.125 units from the
    sheet height field and lifted a hair above it. Returns the
    object plus the (x, y) of every vertex in order, so a stages
    film can re-seat the ribbons on its morphing sheet each
    frame: the ribbon widths never change, only their heights.
    """
    import bpy

    def _z(px: float, py: float) -> float:
        return float(
            _sheet_heights(np.array([px]), np.array([py]), bodies, rim)[0, 0]
        )

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    xs_v: list[float] = []
    ys_v: list[float] = []

    def _ribbon(points: list[tuple[float, float]], along_x: bool) -> None:
        base = len(verts)
        for px, py in points:
            z = _z(px, py) + LINE_LIFT
            if along_x:
                verts.append((px, py - LINE_HALF_WIDTH, z))
                verts.append((px, py + LINE_HALF_WIDTH, z))
                xs_v.extend((px, px))
                ys_v.extend((py - LINE_HALF_WIDTH, py + LINE_HALF_WIDTH))
            else:
                verts.append((px - LINE_HALF_WIDTH, py, z))
                verts.append((px + LINE_HALF_WIDTH, py, z))
                xs_v.extend((px - LINE_HALF_WIDTH, px + LINE_HALF_WIDTH))
                ys_v.extend((py, py))
        for i in range(len(points) - 1):
            a = base + 2 * i
            faces.append((a, a + 1, a + 3, a + 2))

    sample = 0.125
    gx = -half_x
    while gx <= half_x + 1e-6:
        ys = np.arange(-half_y, half_y + 1e-6, sample)
        _ribbon([(float(gx), float(y)) for y in ys], along_x=False)
        gx += LINE_STEP
    gy = -half_y
    while gy <= half_y + 1e-6:
        xs_line = np.arange(-half_x, half_x + 1e-6, sample)
        _ribbon([(float(x), float(gy)) for x in xs_line], along_x=True)
        gy += LINE_STEP

    mesh = bpy.data.meshes.new("WellGridLinesMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("WellGridLines", mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(make_emissive_material("Mat_GridLine", "#A9CFE8", strength=0.9))
    return obj, np.asarray(xs_v, dtype=np.float64), np.asarray(ys_v, dtype=np.float64)


def _build_orbit_ring(name: str, color_hex: str, strength: float = 2.0) -> Any:
    """A flat annulus at unit radius, scaled per frame.

    The ring is built in the XY plane at radius 1.0 (inner 0.97,
    outer 1.03); the render loop scales it to the baked orbit
    radius and seats it on the funnel surface each frame.
    """
    import bpy

    segments = 96
    inner = 0.97
    outer = 1.03
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * (i + 1) / segments
        base = 4 * i
        verts.append((inner * math.cos(a0), inner * math.sin(a0), 0.0))
        verts.append((outer * math.cos(a0), outer * math.sin(a0), 0.0))
        verts.append((outer * math.cos(a1), outer * math.sin(a1), 0.0))
        verts.append((inner * math.cos(a1), inner * math.sin(a1), 0.0))
        faces.append((base, base + 1, base + 2, base + 3))
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(
        make_emissive_material(f"Mat_{name}", color_hex, strength=strength)
    )
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _build_slope_line(
    name: str,
    point_xyz: tuple[float, float, float],
    dir_xyz: tuple[float, float, float],
    half_len: float,
    material: Any,
) -> Any:
    """Bright tangent slope line: a thin box along the tangent.

    The box is centred on the surface point and runs half_len
    either side of it along the tangent direction, in the
    radial-vertical plane. Its X scale carries the draw-in: at
    scale 0 the line has zero length, at 1 its full length.
    """
    import bpy

    length = 2.0 * float(half_len)
    bpy.ops.mesh.primitive_cube_add(location=point_xyz)
    obj = bpy.context.active_object
    obj.name = name
    # Rotation about Y maps +X to (cos a, 0, -sin a); the tangent
    # direction is (dir_x, 0, dir_z), so a = atan2(-dir_z, dir_x).
    obj.rotation_euler = (
        0.0,
        math.atan2(-float(dir_xyz[2]), float(dir_xyz[0])),
        0.0,
    )
    obj.scale = (length / 2.0, SLOPE_LINE_HALF_THICKNESS, SLOPE_LINE_HALF_THICKNESS)
    obj.data.materials.append(material)
    return obj


def render_well_comparison_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the well comparison scene from baked truth and render PNG frames."""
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
        names = [str(n) for n in truth["body_names"]]
        xs_units = truth["body_x_units"].astype(np.float64)
        radius_km = truth["body_radius_km"].astype(np.float64)
        radius_units = truth["body_radius_units"].astype(np.float64)
        depth_units = truth["body_depth_units"].astype(np.float64)
        eps_units = truth["body_eps_units"].astype(np.float64)
        centre_xyz = truth["body_centre_xyz"].astype(np.float64)
        body_texture = [str(s) for s in truth["body_texture"]]
        body_hex = [str(s) for s in truth["body_hex"]] if "body_hex" in truth.files else [""] * len(names)
        body_strength = (
            truth["body_emissive_strength"].astype(np.float64)
            if "body_emissive_strength" in truth.files
            else np.full(len(names), 2.0)
        )
        body_g = truth["body_g_ms2"].astype(np.float64)
        body_v_esc = truth["body_v_esc_kms"].astype(np.float64)
        body_label_text = (
            [str(s) for s in truth["body_label_text"]]
            if "body_label_text" in truth.files
            else None
        )
        slope_points = truth["slope_point_xyz"].astype(np.float64)
        slope_dirs = truth["slope_dir_xyz"].astype(np.float64)
        slope_half_len = float(truth["slope_half_len_units"])
        slope_scale = truth["slope_scale_frame"].astype(np.float64)
        depth_frame = truth["well_depth_frame"].astype(np.float64)
        rim = float(truth["funnel_rim_units"])
        ref_name = str(truth["reference_name"])
        # A stages film morphs one well: per-frame drawn radius,
        # slope line, disc colour and orbit ring. The keys are
        # absent on the fixed films, which render exactly as
        # before. Every stage key is guarded by a literal `in`
        # check here, so the template/truth-keys test treats
        # them as optional: the fixed films do not carry them.
        stages_mode = (
            "body_radius_units_frame" in truth.files
            and "body_hex_frame" in truth.files
            and "body_emissive_frame" in truth.files
            and "body_label_text_frame" in truth.files
            and "slope_point_xyz_frame" in truth.files
            and "slope_dir_xyz_frame" in truth.files
            and "orbit_ring_radius_frame" in truth.files
            and "orbit_ring_z_frame" in truth.files
            and "orbit_ring_color" in truth.files
        )
        if stages_mode:
            radius_units_frame = truth["body_radius_units_frame"].astype(np.float64)
            hex_frame = [str(s) for s in truth["body_hex_frame"]]
            emissive_frame = truth["body_emissive_frame"].astype(np.float64)
            label_text_frame = [
                [str(s) for s in row]
                for row in truth["body_label_text_frame"]
            ]
            slope_points_frame = truth["slope_point_xyz_frame"].astype(np.float64)
            slope_dirs_frame = truth["slope_dir_xyz_frame"].astype(np.float64)
            ring_radius_frame = truth["orbit_ring_radius_frame"].astype(np.float64)
            ring_z_frame = truth["orbit_ring_z_frame"].astype(np.float64)
            ring_color = str(truth["orbit_ring_color"])
        else:
            radius_units_frame = None
            hex_frame = None
            emissive_frame = None
            label_text_frame = None
            slope_points_frame = None
            slope_dirs_frame = None
            ring_radius_frame = None
            ring_z_frame = None
            ring_color = ""

    bodies = [
        {
            "x_units": float(xs_units[i]),
            "depth_units": float(depth_units[i]),
            "eps_units": float(eps_units[i]),
        }
        for i in range(len(names))
    ]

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

    # The sheet: one mesh, height field = the funnels at full
    # depth. The wells are static, so the sheet never scales. Its
    # extent follows the baked row so every funnel fits on it.
    sheet_mat = make_silicone_sheet_material(base_hex="#33373E")
    half_x, half_y = _sheet_extent(bodies, rim)
    xs_fine, ys_fine, faces_fine = _sheet_grid(half_x, half_y)
    z_rest = _sheet_heights(xs_fine, ys_fine, bodies, rim)
    sheet_obj = _build_sheet_object("WellSheet", xs_fine, ys_fine, z_rest, faces_fine, sheet_mat)
    sheet_gx, sheet_gy = np.meshgrid(xs_fine, ys_fine)
    sheet_coords = np.zeros((sheet_gx.size, 3), dtype=np.float64)
    sheet_coords[:, 0] = sheet_gx.ravel()
    sheet_coords[:, 1] = sheet_gy.ravel()

    # Grid lines as thin ribbons that follow the sheet exactly.
    # A stages film re-seats them every frame from the baked
    # per-frame depths (see the render loop).
    grid_obj, grid_xs, grid_ys = _build_grid_lines(bodies, rim, half_x, half_y)
    grid_coords = np.zeros((len(grid_xs), 3), dtype=np.float64)
    grid_coords[:, 0] = grid_xs
    grid_coords[:, 1] = grid_ys

    # The bodies: textured planets wear their kit textures; a
    # body with a hex colour is an emissive sphere (the Sirius
    # stars: blue-white Sirius A, white-hot Sirius B). A stages
    # film builds its one body at unit radius and scales it per
    # frame from the baked drawn radius, swapping its emissive
    # material as the stages change colour.
    body_objs: list[Any] = []
    stage_mats: dict[str, Any] = {}
    if stages_mode:
        assert hex_frame is not None and emissive_frame is not None
        for hx, st in zip(hex_frame, emissive_frame):
            if hx not in stage_mats:
                stage_mats[hx] = make_emissive_material(
                    f"Mat_Body_stage_{len(stage_mats)}",
                    hx,
                    strength=float(st),
                )
    for i, name in enumerate(names):
        texture = body_texture[i] or None
        loc = tuple(centre_xyz[i, 0])
        if texture:
            obj = make_hero_planet(
                texture,
                radius=float(radius_units[i]),
                location=loc,
                segments=64,
                rings=32,
            )
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=64,
                ring_count=32,
                radius=1.0 if stages_mode else float(radius_units[i]),
                location=loc,
            )
            obj = bpy.context.active_object
            for poly in obj.data.polygons:
                poly.use_smooth = True
            if stages_mode:
                assert hex_frame is not None
                obj.data.materials.append(stage_mats[hex_frame[0]])
            elif body_hex[i]:
                obj.data.materials.append(
                    make_emissive_material(
                        f"Mat_Body_{name}",
                        body_hex[i],
                        strength=float(body_strength[i]),
                    )
                )
        obj.name = f"Body_{name}"
        body_objs.append(obj)

    # Tangent slope lines, one per body, drawn in over the bake's
    # slope window. A small marker sits on each surface point.
    slope_mat = make_emissive_material("Mat_SlopeLine", "#FFD27A", strength=2.0)
    slope_objs: list[Any] = []
    marker_objs: list[Any] = []
    for i, name in enumerate(names):
        line = _build_slope_line(
            f"Slope_{name}",
            tuple(slope_points[i]),
            tuple(slope_dirs[i]),
            slope_half_len,
            slope_mat,
        )
        slope_objs.append(line)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=32,
            ring_count=16,
            radius=SLOPE_MARKER_RADIUS,
            location=tuple(slope_points[i]),
        )
        marker = bpy.context.active_object
        marker.name = f"SlopeMarker_{name}"
        for poly in marker.data.polygons:
            poly.use_smooth = True
        marker.data.materials.append(slope_mat)
        marker_objs.append(marker)

    # Jupiter's orbit ring, stages films only: a flat cyan
    # annulus that widens with the stages and rides the funnel.
    ring_obj: Any = None
    if stages_mode:
        ring_obj = _build_orbit_ring("OrbitRing", ring_color, strength=2.0)

    # Light: a sun for even modelling light, plus a point accent
    # above the row so the wells shade into their depths.
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = SUN_ENERGY
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (np.deg2rad(38.0), 0.0, np.deg2rad(-18.0))
    point_data = bpy.data.lights.new(name="RowLight", type="POINT")
    point_data.energy = POINT_ENERGY
    point_obj = bpy.data.objects.new(name="RowLight", object_data=point_data)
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

    eps_factor = float(eps_units[0] / radius_units[0]) if stages_mode else 0.0
    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        k = float(slope_scale[f_idx])
        k_draw = max(k, 1e-4)
        if stages_mode:
            assert radius_units_frame is not None
            assert hex_frame is not None
            assert slope_points_frame is not None
            assert slope_dirs_frame is not None
            assert ring_radius_frame is not None
            assert ring_z_frame is not None
            # The sheet morphs: re-seat every vertex from the
            # baked per-frame funnel, and the grid ribbons with it.
            bodies_frame = [
                {
                    "x_units": float(xs_units[0]),
                    "depth_units": float(depth_frame[0, f_idx]),
                    "eps_units": eps_factor * float(radius_units_frame[0, f_idx]),
                }
            ]
            sheet_coords[:, 2] = _sheet_heights(
                xs_fine, ys_fine, bodies_frame, rim
            ).ravel()
            sheet_obj.data.vertices.foreach_set("co", sheet_coords.ravel())
            sheet_obj.data.update()
            grid_coords[:, 2] = (
                _funnel_heights_at(grid_xs, grid_ys, bodies_frame, rim)
                + LINE_LIFT
            )
            grid_obj.data.vertices.foreach_set("co", grid_coords.ravel())
            grid_obj.data.update()
            # The disc scales to its stage size and swaps colour.
            r_now = float(radius_units_frame[0, f_idx])
            body_objs[0].scale = (r_now, r_now, r_now)
            body_objs[0].material_slots[0].material = stage_mats[
                hex_frame[f_idx]
            ]
            # The orbit ring widens and rides the funnel surface.
            assert ring_obj is not None
            ring_r = float(ring_radius_frame[f_idx])
            ring_obj.scale = (ring_r, ring_r, ring_r)
            ring_obj.location = (0.0, 0.0, float(ring_z_frame[f_idx]))
            # The slope line follows the morphing funnel wall.
            for i, obj in enumerate(slope_objs):
                obj.location = tuple(slope_points_frame[i, f_idx])
                obj.rotation_euler = (
                    0.0,
                    math.atan2(
                        -float(slope_dirs_frame[i, f_idx, 2]),
                        float(slope_dirs_frame[i, f_idx, 0]),
                    ),
                    0.0,
                )
                obj.scale.x = slope_half_len * k_draw
            for i, marker in enumerate(marker_objs):
                marker.location = tuple(slope_points_frame[i, f_idx])
                marker.scale = (k_draw, k_draw, k_draw)
        else:
            for i, obj in enumerate(slope_objs):
                obj.scale.x = slope_half_len * k_draw
            for marker in marker_objs:
                marker.scale = (k_draw, k_draw, k_draw)
        for i, obj in enumerate(body_objs):
            obj.location = tuple(centre_xyz[i, f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {names[i]: centre_xyz[i, f_idx] for i in range(len(names))}
        if body_label_text is not None:
            if stages_mode:
                assert label_text_frame is not None
                meta_map = {
                    names[i]: {
                        "value_text": label_text_frame[f_idx][i],
                        "priority": 1.0 if names[i] == ref_name else 2.0 + 0.1 * i,
                    }
                    for i in range(len(names))
                }
            else:
                meta_map = {
                    names[i]: {
                        "value_text": body_label_text[i],
                        "priority": 1.0 if names[i] == ref_name else 2.0 + 0.1 * i,
                    }
                    for i in range(len(names))
                }
        else:
            meta_map = {
                names[i]: {
                    "value_text": (
                        f"ESCAPE {float(body_v_esc[i]):.2f} KM/S · "
                        f"PULL {float(body_g[i]):.2f} M/S2"
                    ),
                    "priority": 1.0 if names[i] == ref_name else 2.0 + 0.1 * i,
                }
                for i in range(len(names))
            }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={names[i]: float(radius_units[i]) for i in range(len(names))})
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
    parser = argparse.ArgumentParser(description="Render well_comparison scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec (body textures and colours)")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    anchors_path = render_well_comparison_scene(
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
