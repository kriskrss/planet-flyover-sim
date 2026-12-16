"""Archetype size_weight_wells: three worlds in a row over their wells.

Scene truth comes from sim_core.size_weight: Mercury, Ganymede and
Titan drawn at their true relative sizes (one shared units-per-km
factor from the bake), each resting over a funnel well whose depth
is its surface gravity under the bake's stated mapping (one unit
of depth per 1 m/s^2). The sheet is one mesh whose height field is
the sum of the three funnels; because the funnel profile is linear
in depth, the whole sheet's Z scales by the bake's well ramp, so
the wells grow from flat while the bodies settle to rest with
their lower poles at their funnels' lowest points. A coarse
ribbon grid lines follow the sheet exactly, in the
gravity sheet films' manner. Every position and depth comes from
truth_frames.npz; the template only draws.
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
    make_hero_planet,
    make_silicone_sheet_material,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors
def _size_weight_math() -> Any:
    """Load sim_core.size_weight_math without the package __init__.

    Inside Blender the system python has no astropy, and sim_core's
    __init__ imports it. size_weight_math.py needs only NumPy, so
    load it straight from its file (the sheet_mesh pattern).
    """
    try:
        import sim_core.size_weight_math as mod

        return mod
    except ImportError:
        import importlib.util

        path = Path(__file__).resolve().parents[2] / "sim_core" / "size_weight_math.py"
        spec = importlib.util.spec_from_file_location("size_weight_math", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


funnel_z = _size_weight_math().funnel_z

SHEET_X = 32.0
SHEET_Y = 16.0
SHEET_NX = 272
SHEET_NY = 136
LINE_STEP = 0.85
LINE_HALF_WIDTH = 0.02
LINE_LIFT = 0.02
SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0


def _sheet_grid(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Regular grid over the sheet extent; returns xs, ys, faces."""
    xs = np.linspace(-SHEET_X / 2.0, SHEET_X / 2.0, nx)
    ys = np.linspace(-SHEET_Y / 2.0, SHEET_Y / 2.0, ny)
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


def _make_matte_material(name: str, hex_color: str) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = 0.92
    return mat


def _build_grid_lines(bodies: list[dict[str, Any]], rim: float):
    """Square grid lines as ribbons hugging the resting sheet.

    One ribbon per grid line, sampled every 0.125 units from the
    sheet height field and lifted a hair above it. The object's Z
    scale carries the well ramp in the frame loop, like the sheet's.
    """
    import bpy

    def _z(px: float, py: float) -> float:
        return float(
            _sheet_heights(np.array([px]), np.array([py]), bodies, rim)[0, 0]
        )

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []

    def _ribbon(points: list[tuple[float, float]], along_x: bool) -> None:
        base = len(verts)
        for px, py in points:
            z = _z(px, py) + LINE_LIFT
            if along_x:
                verts.append((px, py - LINE_HALF_WIDTH, z))
                verts.append((px, py + LINE_HALF_WIDTH, z))
            else:
                verts.append((px - LINE_HALF_WIDTH, py, z))
                verts.append((px + LINE_HALF_WIDTH, py, z))
        for i in range(len(points) - 1):
            a = base + 2 * i
            faces.append((a, a + 1, a + 3, a + 2))

    sample = 0.125
    gx = -SHEET_X / 2.0
    while gx <= SHEET_X / 2.0 + 1e-6:
        ys = np.arange(-SHEET_Y / 2.0, SHEET_Y / 2.0 + 1e-6, sample)
        _ribbon([(float(gx), float(y)) for y in ys], along_x=False)
        gx += LINE_STEP
    gy = -SHEET_Y / 2.0
    while gy <= SHEET_Y / 2.0 + 1e-6:
        xs_line = np.arange(-SHEET_X / 2.0, SHEET_X / 2.0 + 1e-6, sample)
        _ribbon([(float(x), float(gy)) for x in xs_line], along_x=True)
        gy += LINE_STEP

    mesh = bpy.data.meshes.new("WellGridLinesMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("WellGridLines", mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(make_emissive_material("Mat_GridLine", "#A9CFE8", strength=0.9))
    return obj


def render_size_weight_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the size-and-weight wells scene from baked truth and render PNG frames."""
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
        body_hexes = [str(s) for s in truth["body_hex"]]
        ramp = truth["well_ramp_frame"].astype(np.float64)
        rim = float(truth["funnel_rim_units"])
        ref_name = str(truth["reference_name"])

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

    # The sheet: one mesh, height field = the three funnels at full
    # depth; per frame its Z scales by the bake's well ramp.
    sheet_mat = make_silicone_sheet_material(base_hex="#33373E")
    xs_fine, ys_fine, faces_fine = _sheet_grid(SHEET_NX, SHEET_NY)
    z_rest = _sheet_heights(xs_fine, ys_fine, bodies, rim)
    sheet_obj = _build_sheet_object("WellSheet", xs_fine, ys_fine, z_rest, faces_fine, sheet_mat)

    # Grid lines as thin ribbons that follow the sheet exactly. A
    # wireframe-modifier copy draws triangulation diagonals and its
    # coarse facets cut through the fine sheet inside the funnels
    # (both seen at the first preview gate), so the lines are built
    # as geometry sampled from the same height field.
    grid_obj = _build_grid_lines(bodies, rim)

    # The bodies: Mercury wears its own texture; the two moons are
    # matte colours (no texture in the kit), credited in SCRIPT.md.
    body_objs: list[Any] = []
    for i, name in enumerate(names):
        texture = body_texture[i] or None
        body_hex = body_hexes[i] or None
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
                radius=float(radius_units[i]),
                location=loc,
            )
            obj = bpy.context.active_object
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(
                _make_matte_material(f"Mat_{name}", body_hex or "#B0B0B0")
            )
        obj.name = f"Body_{name}"
        body_objs.append(obj)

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

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        k = float(ramp[f_idx])
        sheet_obj.scale = (1.0, 1.0, k)
        grid_obj.scale = (1.0, 1.0, k)
        for i, obj in enumerate(body_objs):
            obj.location = tuple(centre_xyz[i, f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {names[i]: centre_xyz[i, f_idx] for i in range(len(names))}
        meta_map = {
            names[i]: {
                "value_text": f"{float(radius_km[i]):,.1f} KM RADIUS",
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
    parser = argparse.ArgumentParser(description="Render size_weight_wells scene in Blender.")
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
    anchors_path = render_size_weight_scene(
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
