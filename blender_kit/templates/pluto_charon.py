"""Archetype pluto_charon: Pluto and Charon circling their saddle.

Scene truth comes from sim_core.pluto_charon: the barycenter at
the origin, and both bodies circling it on the two circles the
bake computed, at true relative size against their separation
under one shared units-per-km factor. A small gold ring and
marker sit on the barycenter itself, in open space outside
Pluto's disc. Charon carries a small patch on the side that faces Pluto, and
Pluto carries one on the far side from Charon; both patches hold
their places for the whole film, the way the two bodies keep the
same faces toward each other in truth. Pluto's patch stands for
Sputnik Planitia, the heart, which sits on the line through the
pair, on the far side of Pluto from Charon. Every position, scale
and radius comes from truth_frames.npz; the template only draws.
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
from blender_kit.materials import build_tapered_trail_ribbon
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0
CIRCLE_RADIUS = 0.014
PLUTO_CIRCLE_COLOR = "#8FA8BF"
CHARON_CIRCLE_COLOR = "#5F7185"
SADDLE_RING_RADIUS = 0.30
SADDLE_RING_TUBE = 0.016
GOLD = "#FFD27D"
PATCH_EMBED = 0.80
PATCH_SIZE = 0.32


def _make_matte_material(name: str, hex_color: str, roughness: float = 0.95) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _make_sphere(name: str, mat: Any, radius: float = 1.0) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=radius,
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def render_pluto_charon_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the Pluto and Charon scene from baked truth and render PNG frames."""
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
        pluto_radius_km = float(truth["pluto_radius_km"])
        charon_radius_km = float(truth["charon_radius_km"])
        pluto_radius_units = float(truth["pluto_radius_units"])
        charon_radius_units = float(truth["charon_radius_units"])
        d_pluto_km = float(truth["d_pluto_km"])
        d_charon_km = float(truth["d_charon_km"])
        bary_height_km = float(truth["bary_height_pluto_km"])
        pluto_xyz = truth["pluto_scene_xyz"].astype(np.float64)
        charon_xyz = truth["charon_scene_xyz"].astype(np.float64)
        pluto_circle_xyz = truth["pluto_circle_scene_xyz"].astype(np.float64)
        charon_circle_xyz = truth["charon_circle_scene_xyz"].astype(np.float64)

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

    # The two circles the bodies ride, faint, closed on themselves.
    if len(pluto_circle_xyz) >= 8:
        build_tapered_trail_ribbon(
            name="PlutoCircle",
            points_xyz=_subsample(pluto_circle_xyz, 3000),
            radius=CIRCLE_RADIUS,
            color_hex=PLUTO_CIRCLE_COLOR,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )
    if len(charon_circle_xyz) >= 8:
        build_tapered_trail_ribbon(
            name="CharonCircle",
            points_xyz=_subsample(charon_circle_xyz, 3000),
            radius=CIRCLE_RADIUS,
            color_hex=CHARON_CIRCLE_COLOR,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The saddle itself: a small gold ring in the orbit plane and
    # a gold marker sphere on the point, both at the origin.
    ring_ang = np.linspace(0.0, 2.0 * np.pi, 129)
    saddle_ring_xyz = np.stack(
        [
            SADDLE_RING_RADIUS * np.cos(ring_ang),
            SADDLE_RING_RADIUS * np.sin(ring_ang),
            np.zeros(129),
        ],
        axis=1,
    )
    build_tapered_trail_ribbon(
        name="SaddleRing",
        points_xyz=saddle_ring_xyz,
        radius=SADDLE_RING_TUBE,
        color_hex=GOLD,
        head_strength=0.7,
        tail_strength=0.7,
        tail_alpha=0.45,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )
    gold_mat = _make_matte_material("Mat_Saddle", GOLD, roughness=0.6)
    _make_sphere("SaddleMarker", gold_mat, radius=0.085)

    # The two bodies, matte spheres at their true drawn radii.
    pluto_mat = _make_matte_material("Mat_Pluto", "#C9A86A")
    charon_mat = _make_matte_material("Mat_Charon", "#8E8578")
    pluto_obj = _make_sphere("Pluto", pluto_mat, radius=pluto_radius_units)
    charon_obj = _make_sphere("Charon", charon_mat, radius=charon_radius_units)

    # The face patches: small spheres half sunk into each body.
    # Charon's is dark and rides the side facing Pluto. Pluto's
    # is pale (the heart) and rides the far side, on the line
    # through the pair. Both hold their places all film long.
    pluto_patch_mat = _make_matte_material("Mat_PlutoPatch", "#EBD9AC")
    charon_patch_mat = _make_matte_material("Mat_CharonPatch", "#575046")
    pluto_patch = _make_sphere(
        "PlutoPatch", pluto_patch_mat, radius=PATCH_SIZE * pluto_radius_units
    )
    charon_patch = _make_sphere(
        "CharonPatch", charon_patch_mat, radius=PATCH_SIZE * charon_radius_units
    )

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
    origin = np.zeros(3, dtype=np.float64)

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        p_pos = pluto_xyz[f_idx]
        c_pos = charon_xyz[f_idx]
        pluto_obj.location = tuple(p_pos)
        charon_obj.location = tuple(c_pos)
        # The facing direction of each body: toward its partner.
        to_charon = c_pos - p_pos
        to_charon = to_charon / float(np.linalg.norm(to_charon))
        to_pluto = -to_charon
        pluto_patch.location = tuple(p_pos - to_charon * (pluto_radius_units * PATCH_EMBED))
        charon_patch.location = tuple(c_pos + to_pluto * (charon_radius_units * PATCH_EMBED))

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {
            "Pluto": p_pos,
            "Charon": c_pos,
            "Barycenter": origin,
        }
        meta_map: dict[str, Any] = {
            "Pluto": {
                "value_text": f"{d_pluto_km:,.0f} KM FROM THE POINT",
                "priority": 1.0,
            },
            "Charon": {
                "value_text": f"{d_charon_km:,.0f} KM FROM THE POINT",
                "priority": 1.2,
            },
            "Barycenter": {
                "value_text": f"{bary_height_km:,.0f} KM ABOVE PLUTO",
                "priority": 1.5,
            },
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={"Pluto": float(pluto_radius_units), "Charon": float(charon_radius_units)})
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
    parser = argparse.ArgumentParser(description="Render pluto_charon scene in Blender.")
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
    anchors_path = render_pluto_charon_scene(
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
