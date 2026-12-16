"""Blender scene builder for the uranus_daylight template (Forty-Two Years of
Daylight on Uranus).

One continuous top-down shot. The Sun sits at the focus of Uranus's drawn
orbit. Uranus runs one full equinox-to-equinox orbit on its true DE421 path
while its spin axis stays pointed at one fixed spot in space: the cyan axis
arrow never moves, the rings stay in the equatorial plane, and the lit
hemisphere of the globe swings around as the planet travels, so the south
pole faces the Sun at the 1985 solstice, the Sun crosses the equator at the
2007 equinox, and the north pole faces the Sun at the 2030 solstice. The
day/night shading is a real directional Sun light aimed from Uranus at the
Sun each frame, not a painted terminator. Every position, every angle and
every stamp comes from truth_frames.npz (the uranus_daylight bake). The
template only draws.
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
    set_material_render_method,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
    update_motion_blur_for_frame,
)
from blender_kit.curves_gn import build_arrowhead, update_arrowhead
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the orbit geometry itself comes from the bake's
# declared display mapping.
TRAIL_RADIUS = 0.05
RING_RADIUS = 0.02
TRAIL_POINT_CAP = 1500
ARROW_SHAFT_RADIUS = 0.15
ARROW_HEAD_RADIUS = 0.45
ARROW_HEAD_FRACTION = 0.25
SILVER = "#F4F7FA"
URANUS_CYAN = "#7FE3E0"
AXIS_CYAN = "#4CC9F0"
SUN_LAMP_ENERGY = 3.0


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _quat_from_to(vec_from: np.ndarray, vec_to: np.ndarray):
    """Quaternion rotating vec_from onto vec_to (mathutils)."""
    from mathutils import Vector

    v_from = Vector(tuple(float(v) for v in vec_from)).normalized()
    v_to = Vector(tuple(float(v) for v in vec_to)).normalized()
    return v_from.rotation_difference(v_to)


def render_uranus_daylight_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the uranus_daylight scene from baked truth and render PNG frames."""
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
        body_scene = truth["star_scene_xyz"].astype(np.float64)
        dense_scene = truth["dense_star_scene_xyz"].astype(np.float64)
        dense_t_yr = truth["dense_t_yr"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        dist_mkm = truth["dist_mkm_frame"].astype(np.float64)
        ellipse_scene = truth["ellipse_scene_xyz"].astype(np.float64)
        body_name = str(truth["kepler_names"][0])
        sun_radius = float(truth["sun_radius_units"])
        body_radius = float(truth["star_radius_units"])
        axis_length = float(truth["axis_length_units"])
        pole_dir = truth["pole_dir_ecl"].astype(np.float64)
        pole_dir = pole_dir / np.linalg.norm(pole_dir)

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

    # The Sun at the focus: a gold emissive sphere.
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
        make_emissive_material("FocusSun", PALETTE_HEX["core_gold"], strength=6.0)
    )

    # Real directional sunlight, aimed from Uranus at the Sun each
    # frame: this is what shades the globe's day and night sides.
    sun_lamp_data = bpy.data.lights.new(name="SunLight", type="SUN")
    sun_lamp_data.energy = SUN_LAMP_ENERGY
    sun_lamp = bpy.data.objects.new(name="SunLight", object_data=sun_lamp_data)
    scene.collection.objects.link(sun_lamp)
    sun_lamp.rotation_mode = "QUATERNION"

    # Uranus: a textured globe with its real rings, in the schematic
    # matte style. The IAU pole is set in the ecliptic frame (the
    # scene frame): the UV sphere's pole axis is local +Z, so the
    # rotation maps +Z onto the baked ecliptic pole direction. The
    # rings are parented to the globe and inherit the pole.
    body_obj = make_hero_planet(
        "Uranus",
        radius=body_radius,
        location=tuple(body_scene[0]),
        surface_style="schematic_matte",
        add_uranus_ring=True,
    )
    pole_quat = _quat_from_to(np.array([0.0, 0.0, 1.0]), pole_dir)
    body_obj.rotation_mode = "QUATERNION"
    body_obj.rotation_quaternion = (pole_quat.w, pole_quat.x, pole_quat.y, pole_quat.z)

    # The spin axis arrow: fixed in space, pointing at the north pole
    # from Uranus's centre. It never moves direction; only its origin
    # rides with the planet.
    axis_obj = build_arrowhead(
        name="SpinAxis",
        origin=tuple(body_scene[0]),
        direction=tuple(pole_dir),
        length=axis_length,
        shaft_radius=ARROW_SHAFT_RADIUS,
        head_radius=ARROW_HEAD_RADIUS,
        head_fraction=ARROW_HEAD_FRACTION,
        segments=12,
        material=make_emissive_material("SpinAxisMat", AXIS_CYAN, strength=4.0),
    )

    # Faint full ellipse under the trail: the drawn orbit, closed.
    if len(ellipse_scene) >= 8:
        ring_pts = np.vstack([ellipse_scene, ellipse_scene[0]])
        build_tapered_trail_ribbon(
            name="OrbitRing",
            points_xyz=_subsample(ring_pts, 3000),
            radius=RING_RADIUS,
            color_hex=SILVER,
            head_strength=0.55,
            tail_strength=0.55,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The bright trail Uranus draws behind itself, rebuilt per frame.
    trail_obj = build_tapered_trail_ribbon(
        name="UranusTrail",
        points_xyz=dense_scene[:2],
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
            211,
            int(round(0.50 * last_idx)),
            688,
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
        body_obj.location = tuple(body_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        value_text = f"{float(dist_mkm[f_idx]):.1f} M KM"
        pts_map = {body_name: body_scene[f_idx]}
        meta_map = {body_name: {"value_text": value_text, "priority": 1.0}}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={body_name: float(body_radius)})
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
            k = int(np.searchsorted(dense_t_yr, float(t_yr[f_idx]), side="right"))
            k = max(2, min(k, len(dense_scene)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_scene[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.30,
                smooth_subdivisions=1,
            )
            # The axis arrow rides with Uranus; its direction is fixed.
            update_arrowhead(axis_obj, tuple(body_scene[f_idx]), tuple(pole_dir))
            # Aim the sunlight from Uranus at the Sun.
            sun_dir = body_scene[f_idx] / max(np.linalg.norm(body_scene[f_idx]), 1e-9)
            lamp_quat = _quat_from_to(np.array([0.0, 0.0, -1.0]), sun_dir)
            sun_lamp.rotation_quaternion = (lamp_quat.w, lamp_quat.x, lamp_quat.y, lamp_quat.z)
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render uranus_daylight scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 5 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_uranus_daylight_scene(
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
