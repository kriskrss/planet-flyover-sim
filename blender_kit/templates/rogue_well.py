"""Archetype rogue_well: one planet's well, on two sheets.

Scene truth comes from sim_core.rogue_well. The bound view sets
the Sun's vast funnel on a sheet with the rogue planet's own
well riding its slope: both funnels are the sheet line's Plummer
profile (sim_core.gravity_sheet.evaluate_sheet_height_and_normals)
with centre depths from the well ladder scale, and both bodies
seat on the full sheet with the sheet line's seat lift, lower
poles at their funnels' lowest points. The rogue view shows the
same planet and the same well on a sheet that is flat and level
to its edges: the well is the only dent. Grid lines are ribbons
sampled from the same height fields, in the size-weight film's
manner. Every depth, size and seat comes from truth_frames.npz;
the template only draws.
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
from blender_kit.materials import (
    make_emissive_material,
    make_silicone_sheet_material,
)
from blender_kit.preview_plan import select_preview_frames
from blender_kit.project_2d import project_world_points, write_screen_anchors
from blender_kit.shard_cli import add_shard_args, resolve_frame_range
from blender_kit.sheet_mesh import gravity_core

_gs = gravity_core()
evaluate_sheet = _gs.evaluate_sheet_height_and_normals

LINE_STEP = 1.6
LINE_SAMPLE = 0.2
LINE_HALF_WIDTH = 0.02
LINE_LIFT = 0.02
SUN_ENERGY = 2.6
SUN_LIGHT_ENERGY = 9000.0
ROGUE_LIGHT_ENERGY = 2500.0

# Label groups (the horizon crossing lesson): the bound labels
# hold while the camera is on the bound sheet, no labels at all
# during the swing, and the rogue label enters on its own once
# the camera arrives, so no label ever jumps between groups.
BOUND_LABEL_END_SEC = 12.5
ROGUE_LABEL_START_SEC = 18.5


def _sheet_heights(
    xs: np.ndarray, ys: np.ndarray, wells: list[dict[str, float]]
) -> np.ndarray:
    """Sheet height at every grid point, from the sheet line's field."""
    gx, gy = np.meshgrid(xs, ys)
    xy = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    z, _n = evaluate_sheet(xy, wells)
    return z.reshape(gx.shape)


def _build_sheet_object(
    name: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    nx: int,
    ny: int,
    wells: list[dict[str, float]],
    material: Any,
) -> Any:
    import bpy

    xs = np.linspace(cx - sx / 2.0, cx + sx / 2.0, nx)
    ys = np.linspace(cy - sy / 2.0, cy + sy / 2.0, ny)
    z = _sheet_heights(xs, ys, wells)
    gx, gy = np.meshgrid(xs, ys)
    verts = np.zeros((nx * ny, 3), dtype=np.float64)
    verts[:, 0] = gx.ravel()
    verts[:, 1] = gy.ravel()
    verts[:, 2] = z.ravel()
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, b, d, c))
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _build_grid_lines(
    name: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    wells: list[dict[str, float]],
) -> Any:
    """Square grid lines as ribbons hugging the sheet exactly."""
    import bpy

    def _z(px: float, py: float) -> float:
        z, _n = evaluate_sheet(np.array([[px, py]]), wells)
        return float(z[0]) + LINE_LIFT

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []

    def _ribbon(points: list[tuple[float, float]], along_x: bool) -> None:
        base = len(verts)
        for px, py in points:
            z = _z(px, py)
            if along_x:
                verts.append((px, py - LINE_HALF_WIDTH, z))
                verts.append((px, py + LINE_HALF_WIDTH, z))
            else:
                verts.append((px - LINE_HALF_WIDTH, py, z))
                verts.append((px + LINE_HALF_WIDTH, py, z))
        for i in range(len(points) - 1):
            a = base + 2 * i
            faces.append((a, a + 1, a + 3, a + 2))

    x0, x1 = cx - sx / 2.0, cx + sx / 2.0
    y0, y1 = cy - sy / 2.0, cy + sy / 2.0
    gx = x0
    while gx <= x1 + 1e-6:
        ys = np.arange(y0, y1 + 1e-6, LINE_SAMPLE)
        _ribbon([(float(gx), float(y)) for y in ys], along_x=False)
        gx += LINE_STEP
    gy = y0
    while gy <= y1 + 1e-6:
        xs_line = np.arange(x0, x1 + 1e-6, LINE_SAMPLE)
        _ribbon([(float(x), float(gy)) for x in xs_line], along_x=True)
        gy += LINE_STEP

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.materials.append(make_emissive_material(f"Mat_{name}", "#A9CFE8", strength=0.9))
    return obj


def _make_matte_material(name: str, hex_color: str) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = 0.92
    return mat


def _make_body(name: str, radius: float, location: Any, material: Any) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=64,
        ring_count=32,
        radius=float(radius),
        location=tuple(float(v) for v in location),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(material)
    return obj


def render_rogue_well_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
    frame_start: int | None = None,
    frame_end: int | None = None,
    anchors_out: Path | None = None,
) -> Path:
    """Build the rogue well scene from baked truth and render PNG frames."""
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
        radius_km = truth["body_radius_km"].astype(np.float64)
        radius_units = truth["body_radius_units"].astype(np.float64)
        body_hexes = [str(s) for s in truth["body_hex"]]
        planet_name = str(truth["planet_name"])
        planet_mass_mjup = float(truth["body_mass_mjup"][names.index(planet_name)])
        sun_well = {
            "x": float(truth["sun_well_x"]),
            "y": 0.0,
            "W": float(truth["sun_well_W"]),
            "eps": float(truth["sun_well_eps"]),
            "r_cut": float(truth["sun_well_r_cut"]),
        }
        planet_well_bound = {
            "x": float(truth["planet_bound_x"]),
            "y": 0.0,
            "W": float(truth["planet_well_W"]),
            "eps": float(truth["planet_well_eps"]),
            "r_cut": float(truth["planet_well_r_cut"]),
        }
        rogue_cx = float(truth["rogue_centre_x"])
        planet_well_rogue = dict(planet_well_bound, x=rogue_cx)
        sun_seat = truth["sun_seat_xyz"].astype(np.float64)
        planet_bound_seat = truth["planet_bound_seat_xyz"].astype(np.float64)
        planet_rogue_seat = truth["planet_rogue_seat_xyz"].astype(np.float64)
        bound_cx = float(truth["bound_sheet_cx"])
        bound_sx = float(truth["bound_sheet_sx"])
        bound_sy = float(truth["bound_sheet_sy"])
        rogue_sx = float(truth["rogue_sheet_sx"])
        rogue_sy = float(truth["rogue_sheet_sy"])

    sun_i = names.index("Sun")
    planet_i = names.index(planet_name)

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

    # The two sheets. The bound sheet carries the Sun's funnel and
    # the planet's well on its slope; the rogue sheet carries the
    # same planet well alone on the flat.
    sheet_mat = make_silicone_sheet_material(base_hex="#33373E")
    _build_sheet_object(
        "BoundSheet",
        bound_cx, 0.0, bound_sx, bound_sy, 400, 188,
        [sun_well, planet_well_bound],
        sheet_mat,
    )
    _build_grid_lines(
        "BoundGridLines", bound_cx, 0.0, bound_sx, bound_sy,
        [sun_well, planet_well_bound],
    )
    _build_sheet_object(
        "RogueSheet",
        rogue_cx, 0.0, rogue_sx, rogue_sy, 325, 188,
        [planet_well_rogue],
        sheet_mat,
    )
    _build_grid_lines(
        "RogueGridLines", rogue_cx, 0.0, rogue_sx, rogue_sy,
        [planet_well_rogue],
    )

    # The bodies. The Sun is drawn lit, with an emissive surface
    # and a warm point light of its own: it is a star, and its
    # light falls across the bound sheet. The planet is a matte
    # body in both views (the texture kit holds no surface for
    # it), in a deep red stand-in colour stated in SCRIPT.md.
    _make_body(
        "Body_Sun",
        float(radius_units[sun_i]),
        sun_seat,
        make_emissive_material("Mat_Sun", body_hexes[sun_i] or "#FFD9A0", strength=1.4),
    )
    planet_mat = _make_matte_material("Mat_Planet", body_hexes[planet_i] or "#8A3B26")
    _make_body(
        "Body_PlanetBound",
        float(radius_units[planet_i]),
        planet_bound_seat,
        planet_mat,
    )
    _make_body(
        "Body_PlanetRogue",
        float(radius_units[planet_i]),
        planet_rogue_seat,
        planet_mat,
    )

    # Light: a sun for even modelling light, the star's own warm
    # point light, and a soft accent over the rogue sheet so its
    # one well shades into its depth.
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = SUN_ENERGY
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (np.deg2rad(38.0), 0.0, np.deg2rad(-18.0))
    point_data = bpy.data.lights.new(name="SunLight", type="POINT")
    point_data.energy = SUN_LIGHT_ENERGY
    point_data.color = (1.0, 0.72, 0.42)
    point_obj = bpy.data.objects.new(name="SunLight", object_data=point_data)
    scene.collection.objects.link(point_obj)
    point_obj.location = (
        float(sun_seat[0]),
        float(sun_seat[1]) - 4.0,
        float(sun_seat[2]) + 3.0,
    )
    rogue_data = bpy.data.lights.new(name="RogueLight", type="POINT")
    rogue_data.energy = ROGUE_LIGHT_ENERGY
    rogue_obj = bpy.data.objects.new(name="RogueLight", object_data=rogue_data)
    scene.collection.objects.link(rogue_obj)
    rogue_obj.location = (
        rogue_cx - 4.0,
        -8.0,
        float(planet_rogue_seat[2]) + 20.0,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        render_set = set(select_preview_frames(manifest, spec_path=spec_path))
        png_dir = out_dir / "preview_3d"
        loop_start, loop_end = 0, n_frames
    else:
        loop_start, loop_end = resolve_frame_range(n_frames, frame_start, frame_end)
        render_set = set(range(loop_start, loop_end))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(loop_start, loop_end):
        m_frame = frames_meta[f_idx]

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        t_now = float(m_frame["t_sec"])
        pts_map: dict[str, Any] = {}
        meta_map: dict[str, Any] = {}
        if t_now < BOUND_LABEL_END_SEC:
            pts_map["Sun"] = sun_seat
            meta_map["Sun"] = {
                "value_text": f"RADIUS {float(radius_km[sun_i]):,.0f} KM",
                "priority": 1.4,
            }
            pts_map[planet_name] = planet_bound_seat
            meta_map[planet_name] = {
                "value_text": f"{planet_mass_mjup:.1f} JUPITER MASSES",
                "priority": 1.0,
            }
        elif t_now >= ROGUE_LABEL_START_SEC:
            pts_map[planet_name] = planet_rogue_seat
            meta_map[planet_name] = {
                "value_text": f"{planet_mass_mjup:.1f} JUPITER MASSES",
                "priority": 1.0,
            }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={"Sun": float(radius_units[sun_i]), planet_name: float(radius_units[planet_i])})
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

    out_anchors = Path(anchors_out) if anchors_out is not None else (out_dir / "screen_anchors.json")
    return write_screen_anchors(out_anchors, width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render rogue_well scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec (body colours)")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    add_shard_args(parser)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    anchors_path = render_rogue_well_scene(
        truth_path=args.truth,
        out_dir=args.out,
        spec_path=args.spec,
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
