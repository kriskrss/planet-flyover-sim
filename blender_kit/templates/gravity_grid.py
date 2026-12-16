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

from blender_kit.camera_rigs import (
    apply_camera_pose,
    camera_settings_from_manifest,
    create_camera,
)
from blender_kit.compat_53 import (
    configure_eevee_render,
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
    update_motion_blur_for_frame,
)
from blender_kit.galaxy_builder import build_point_cloud_starfield
from blender_kit.materials import (
    bv_to_linear_rgb,
    hex_to_linear_rgba,
    make_black_hole_throat_material,
    make_emissive_material,
    make_hero_planet,
    make_moon_material,
    make_silicone_sheet_material,
    make_test_sphere_material,
)
from blender_kit.preview_plan import select_preview_frames
from blender_kit.project_2d import write_screen_anchors
from blender_kit.shard_cli import add_shard_args, resolve_frame_range
from blender_kit.sheet_mesh import create_sheet_object, gravity_core, update_sheet

_core = gravity_core()
well_eps = _core.well_eps
well_weight = _core.well_weight

PREVIEW_FRACTIONS = (0.02, 0.25, 0.55, 0.70, 0.88, 0.96)

# Marker lines (sheet.marker_rungs) render only at or beyond this
# camera distance: the wide framings (bridge and pull-back), never
# the tight stops. See the marker block in render_gravity_grid_scene.
MARKER_MIN_DIST = 100.0


def _spec_sheet_params(
    spec_path: Path | None,
    out_dir: Path | None = None,
    truth_path: Path | None = None,
) -> dict[str, Any]:
    """Read validated sheet parameters from scene_package.json, with YAML fallback for legacy bakes."""
    params: dict[str, Any] = {
        "grid_res": 384,
        "half_extent_units": 95.0,
        "grid_lines": False,
        "contour_lines": True,
        "palette": "matte_grey",
        "marker_rungs": [],
    }
    pkg_candidates: list[Path] = []
    if out_dir is not None:
        pkg_candidates.append(Path(out_dir) / "scene_package.json")
    if truth_path is not None:
        pkg_candidates.append(Path(truth_path).parent / "scene_package.json")
    for pkg_p in pkg_candidates:
        if pkg_p.exists():
            pkg = json.loads(pkg_p.read_text(encoding="utf-8"))
            sheet_cfg = pkg.get("sheet")
            if isinstance(sheet_cfg, dict):
                for key in params:
                    if key in sheet_cfg:
                        params[key] = sheet_cfg[key]
                return params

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
        m = re.search(r"contour_lines:\s*(true|false)", text)
        if m:
            params["contour_lines"] = m.group(1) == "true"
        m = re.search(r"palette:\s*(\w+)", text)
        if m:
            params["palette"] = m.group(1)
        m = re.search(r"marker_rungs:\s*(.+)", text)
        if m:
            params["marker_rungs"] = [
                s.strip() for s in m.group(1).split(",") if s.strip()
            ]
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
    frame_start: int | None = None,
    frame_end: int | None = None,
    anchors_out: Path | None = None,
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
        # Optional per-frame well tracks (Brief 49, Fix #4): a bake whose
        # wells morph over time (W(t) / eps(t)) stores per-frame arrays as
        # well_W_<name> / well_eps_<name> / well_rcut_<name> in the truth
        # npz, or as lists under "well_tracks" in truth_summary.json.
        # frame_wells resolves them through resolve_wells_at_frame; when
        # no track exists the static values are used, unchanged.
        well_tracks: dict[str, dict[str, np.ndarray]] = {}
        for key in truth.files:
            for prefix, field in (("well_W_", "W"), ("well_eps_", "eps"), ("well_rcut_", "r_cut")):
                if key.startswith(prefix):
                    well_tracks.setdefault(key[len(prefix):], {})[field] = truth[key].astype(np.float64)
    for name, fields in (summary.get("well_tracks") or {}).items():
        for field, values in fields.items():
            well_tracks.setdefault(name, {})[field] = np.asarray(values, dtype=np.float64)

    sheet_params = _spec_sheet_params(spec_path, out_dir=out_dir, truth_path=truth_path)
    neon = sheet_params.get("palette") == "neon"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex="#010103" if neon else "#080A0E")
    setup_fog_glow_compositor(scene, threshold=1.1, strength=0.5, size=0.7)

    sheet_mat = make_silicone_sheet_material(
        base_hex="#060714" if neon else "#33373E",
        grid_lines=True if neon else bool(sheet_params["grid_lines"]),
        contour_lines=bool(sheet_params.get("contour_lines", True)),
        palette="neon" if neon else "matte_grey",
        half_extent=float(sheet_params["half_extent_units"]),
    )
    sheet_obj, sheet_uv = create_sheet_object(
        "GravitySheet", int(sheet_params["grid_res"]), sheet_mat, uniform=True
    )

    import bpy as _bpy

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

    # Ladder films (the-well-ladder): rungs with no texture in the kit
    # get a plain matte sphere in the colour declared in the bake's
    # sheet_layout, since make_hero_planet raises on unknown names.
    ladder_hex: dict[str, str] = layout.get("ladder_body_hex", {})

    def _ladder_matte_material(name: str, hex_col: str) -> Any:
        mat = bpy.data.materials.new(f"Mat_Ladder_{name}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            rgba = hex_to_linear_rgba(hex_col, alpha=1.0)
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = 0.95
            if neon:
                # Neon grade: a ladder body glows in its own colour.
                # Near-black rungs (the two black holes) get no emission
                # and stay dark silhouettes against the glowing grid.
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                if lum > 0.02:
                    bsdf.inputs["Emission Color"].default_value = rgba
                    bsdf.inputs["Emission Strength"].default_value = 1.8
        return mat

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
        elif name in ladder_hex:
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=radii[name], segments=32, ring_count=24, location=start
            )
            obj = bpy.context.active_object
            obj.name = name
            obj.data.materials.append(_ladder_matte_material(name, ladder_hex[name]))
        elif name in moon_names:
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=radii[name], segments=32, ring_count=20, location=start
            )
            obj = bpy.context.active_object
            obj.name = name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(make_moon_material(name))
        else:
            obj = make_hero_planet(
                name,
                radius=radii[name],
                location=start,
                segments=40,
                rings=24,
            )
            if neon and layout.get("ladder_wells"):
                # Neon grade for the textured rungs (Earth, Jupiter):
                # raise the fill emission the planet material already
                # carries, so the body glows with its own texture and
                # keeps its identity. The Sun's material is a pure
                # emission node with no Principled BSDF, so it is
                # untouched by this branch.
                for mat in obj.data.materials:
                    if mat is None or not mat.use_nodes:
                        continue
                    for node in mat.node_tree.nodes:
                        if node.type != "BSDF_PRINCIPLED":
                            continue
                        strength_in = node.inputs.get("Emission Strength")
                        if strength_in is not None and strength_in.default_value < 0.5:
                            strength_in.default_value = 0.55
        body_objs[name] = obj

    # Black hole accretion rings (reference grammar, Dec 3, 2026): a
    # glowing ring lying in the sheet plane around each black hole
    # body, at 1.7x the horizon radius. A display element, not a
    # to-scale structure. The two sub-resolution black holes carry
    # rings far below the visible scale, which is harmless.
    ring_objs: dict[str, Any] = {}
    if neon:
        ring_mat = make_emissive_material("Mat_AccretionRing", "#FF9A3C", strength=3.2)
        for bh_name in layout.get("ladder_black_holes", []):
            if bh_name not in body_objs:
                continue
            r_bh = float(radii[bh_name])
            bpy.ops.mesh.primitive_torus_add(
                major_radius=1.7 * r_bh,
                minor_radius=max(0.02 * r_bh, 1e-9),
                major_segments=72,
                minor_segments=10,
                location=tuple(seated_xyz[0, seated_index[bh_name]]),
            )
            robj = bpy.context.active_object
            robj.name = f"Ring_{bh_name}"
            robj.data.materials.append(ring_mat)
            ring_objs[bh_name] = robj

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

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        if PREVIEW_FRACTIONS != (0.02, 0.25, 0.55, 0.70, 0.88, 0.96):
            last_idx = max(0, n_frames - 1)
            render_set = {int(round(fr * last_idx)) for fr in PREVIEW_FRACTIONS}
        else:
            render_set = set(select_preview_frames(manifest, spec_path=spec_path))
        png_dir = out_dir / "preview_3d"
        loop_start, loop_end = 0, n_frames
    else:
        loop_start, loop_end = resolve_frame_range(n_frames, frame_start, frame_end)
        render_set = set(range(loop_start, loop_end))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    planet_index = {name: i for i, name in enumerate(planet_names)}
    moon_seated0 = seated_names.index(moon_names[0]) if moon_names else len(seated_names)

    # Ladder films declare each rung's well outright in the bake's
    # sheet_layout (the mass formula cannot carry the row past the Sun);
    # those wells are used as declared instead of recomputed.
    ladder_wells: dict[str, Any] = layout.get("ladder_wells", {})

    # Marker lines for the wide framings (Sai's rule, Dec 3, 2026):
    # in the pull-back the smallest wells shrink below visibility, so
    # each rung named in the spec's sheet.marker_rungs carries a thin
    # glowing vertical line from the plane (z=0) down to its funnel
    # bottom (z=-depth, depth = W/eps of its declared well). The frame
    # loop renders them only in wide framings (camera distance at or
    # beyond MARKER_MIN_DIST), never in the tight stops.
    marker_objs: list[Any] = []
    if neon and ladder_wells:
        marker_mat = make_emissive_material(
            "Mat_MarkerLine", "#FFFFFF", strength=2.4
        )
        for mname in sheet_params.get("marker_rungs", []):
            if mname not in ladder_wells or mname not in seated_index:
                continue
            lw = ladder_wells[mname]
            m_depth = float(lw["W"]) / float(lw["eps"])
            mx = float(seated_xyz[0, seated_index[mname]][0])
            bpy.ops.mesh.primitive_cylinder_add(
                radius=0.055,
                depth=m_depth,
                vertices=10,
                location=(mx, 0.0, -0.5 * m_depth),
            )
            mobj = bpy.context.active_object
            mobj.name = f"Marker_{mname}"
            mobj.data.materials.append(marker_mat)
            mobj.hide_render = True
            marker_objs.append(mobj)

    def frame_wells(f: int) -> list[dict[str, Any]]:
        # Brief 49 (Fix #4): build the well spec with per-frame W / eps /
        # r_cut tracks where the bake supplied them (well_tracks), then
        # resolve the whole list through resolve_wells_at_frame so
        # time-varying W(t) / eps(t) morphing runs in Blender, not only
        # in unit tests. Without tracks every value is a scalar and the
        # resolved wells are identical to the old static behaviour.
        spec: list[dict[str, Any]] = []
        for name in planet_names:
            c = planet_scene_xyz[f, planet_index[name]]
            track = well_tracks.get(name, {})
            if name in ladder_wells:
                lw = ladder_wells[name]
                w_static = float(lw["W"])
                eps_static = float(lw["eps"])
                rcut_static = float(lw["r_cut"])
            else:
                w_static = well_weight(masses[name], sun_well_weight=sun_w, gamma=gamma)
                eps_static = well_eps(name, w_static)
                rcut_static = 30.0 if name == "Sun" else 8.0
            spec.append(
                {
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "W": track.get("W", w_static),
                    "eps": track.get("eps", eps_static),
                    "r_cut": track.get("r_cut", rcut_static),
                }
            )
        for j, name in enumerate(moon_names):
            c = seated_xyz[f, moon_seated0 + j]
            track = well_tracks.get(name, {})
            w_static = well_weight(masses[name], sun_well_weight=sun_w, gamma=gamma)
            spec.append(
                {
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "W": track.get("W", w_static),
                    "eps": track.get("eps", well_eps(name, w_static)),
                    "r_cut": track.get("r_cut", 8.0),
                }
            )
        return _core.resolve_wells_at_frame(spec, f)

    anchors_frames: list[dict[str, Any]] = []
    for f_idx in range(loop_start, loop_end):
        m_frame = frames_meta[f_idx]
        for name, obj in body_objs.items():
            obj.location = tuple(seated_xyz[f_idx, seated_index[name]])
        for name, robj in ring_objs.items():
            robj.location = tuple(seated_xyz[f_idx, seated_index[name]])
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
            multi_well=True,
        )
        for oname, (oobj, oxy, overts) in orbit_objs.items():
            z_line, _n = _core.evaluate_sheet_height_and_normals(
                oxy, wells_f, throat=throat_cfg
            )
            overts[0::2, 2] = z_line + 0.05
            overts[1::2, 2] = z_line + 0.05
            omesh = oobj.data
            omesh.vertices.foreach_set("co", overts.astype(np.float32).ravel())
            omesh.update()

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        if marker_objs:
            cam_dist = float(
                np.linalg.norm(
                    np.asarray(m_frame["cam_pos"], dtype=np.float64)
                    - np.asarray(m_frame["cam_target"], dtype=np.float64)
                )
            )
            for mobj in marker_objs:
                mobj.hide_render = cam_dist < MARKER_MIN_DIST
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

    out_anchors = Path(anchors_out) if anchors_out is not None else (out_dir / "screen_anchors.json")
    return write_screen_anchors(out_anchors, width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render gravity_grid scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec.yaml")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render keyframe-smart preview stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    add_shard_args(parser)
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
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        anchors_out=Path(args.anchors_out) if args.anchors_out else None,
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
