"""Archetype phobos_decay: Phobos spiralling into Mars.

Scene truth comes from sim_core.phobos_decay: Mars at the origin
at its true size against Phobos's orbit (one shared units-per-km
factor from the bake), and Phobos circling close and fast on a
tightening spiral whose radius at every frame is the tidal model's
true radius for that frame's year. The drawn circling is slowed to
a readable rate whose speed-up keeps the true period ratio; the
faint ribbon under Phobos traces the whole drawn spiral, and the
gold ring marks the rigid Roche limit the bake computed from the
two published densities. At the crossing Phobos breaks up: it
shrinks away while the bake's seeded pieces spread from its place
around the circle into a ring. Phobos itself is drawn enlarged, as
the bake declares, since at the orbit scale it would be a speck.
Every position, scale and radius comes from truth_frames.npz; the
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
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
    update_motion_blur_for_frame,
)
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import build_tapered_trail_ribbon, make_hero_planet
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0
SPIRAL_RADIUS = 0.016
SPIRAL_COLOR = "#BFE3DD"
ROCHE_RADIUS = 0.022
ROCHE_COLOR = "#FFD27D"
ROCHE_LABEL_ANGLE_RAD = -0.6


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


def render_phobos_decay_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the Phobos decay scene from baked truth and render PNG frames."""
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
        mars_radius_km = float(truth["mars_radius_km"])
        mars_radius_units = float(truth["mars_radius_units"])
        phobos_radius_units = float(truth["phobos_radius_units"])
        phobos_xyz = truth["phobos_scene_xyz"].astype(np.float64)
        phobos_scale = truth["phobos_scale_frame"].astype(np.float64)
        orbit_radius_frame = truth["orbit_radius_km_frame"].astype(np.float64)
        spiral_xyz = truth["spiral_scene_xyz"].astype(np.float64)
        roche_ring_xyz = truth["roche_ring_scene_xyz"].astype(np.float64)
        roche_km = float(truth["roche_rigid_km"])
        roche_units = float(truth["roche_radius_units"])
        frag_offset = truth["fragment_offset_rad"].astype(np.float64)
        frag_radius_units = truth["fragment_radius_units"].astype(np.float64)
        frag_size_units = truth["fragment_size_units"].astype(np.float64)
        frag_shape = truth["fragment_shape"].astype(np.float64)
        frag_z_units = truth["fragment_z_units"].astype(np.float64)
        frag_u = truth["fragment_u_frame"].astype(np.float64)
        frag_scale = truth["fragment_scale_frame"].astype(np.float64)
        breakup_angle = float(truth["breakup_angle_rad"])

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

    # Mars: the kit's textured hero planet at the bake's drawn
    # radius, which keeps its true size against the orbit.
    mars_obj = make_hero_planet(
        "Mars",
        radius=mars_radius_units,
        location=(0.0, 0.0, 0.0),
        segments=64,
        rings=32,
    )
    mars_obj.name = "Mars"

    # The drawn spiral, faint, under Phobos's path.
    if len(spiral_xyz) >= 8:
        build_tapered_trail_ribbon(
            name="SpiralPath",
            points_xyz=_subsample(spiral_xyz, 3000),
            radius=SPIRAL_RADIUS,
            color_hex=SPIRAL_COLOR,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.28,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The Roche limit ring, gold, closed back to its start point.
    if len(roche_ring_xyz) >= 8:
        build_tapered_trail_ribbon(
            name="RocheRing",
            points_xyz=_subsample(roche_ring_xyz, 3000),
            radius=ROCHE_RADIUS,
            color_hex=ROCHE_COLOR,
            head_strength=0.6,
            tail_strength=0.6,
            tail_alpha=0.35,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # Phobos: a matte rocky sphere, drawn enlarged per the bake.
    phobos_mat = _make_matte_material("Mat_Phobos", "#8A7A68")
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=1.0,
        location=tuple(phobos_xyz[0]),
    )
    phobos_obj = bpy.context.active_object
    phobos_obj.name = "Phobos"
    for poly in phobos_obj.data.polygons:
        poly.use_smooth = True
    phobos_obj.data.materials.append(phobos_mat)

    # The pieces: one low-poly ico sphere each, placed per frame
    # from the bake's spread progress.
    frag_mat = _make_matte_material("Mat_Fragment", "#7A6A58")
    frag_objs: list[Any] = []
    for j in range(len(frag_offset)):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1,
            radius=1.0,
            location=(0.0, 0.0, 0.0),
        )
        obj = bpy.context.active_object
        obj.name = f"Fragment_{j:03d}"
        for poly in obj.data.polygons:
            poly.use_smooth = True
        obj.data.materials.append(frag_mat)
        frag_objs.append(obj)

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
    roche_label_pt = np.array(
        [
            roche_units * np.cos(ROCHE_LABEL_ANGLE_RAD),
            roche_units * np.sin(ROCHE_LABEL_ANGLE_RAD),
            0.0,
        ]
    )
    ring_label_pt = np.array(
        [
            roche_units * np.cos(breakup_angle + np.pi),
            roche_units * np.sin(breakup_angle + np.pi),
            0.0,
        ]
    )

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        phobos_obj.location = tuple(phobos_xyz[f_idx])
        s = float(phobos_scale[f_idx]) * phobos_radius_units
        phobos_obj.scale = (s, s, s)
        for j, obj in enumerate(frag_objs):
            ang = breakup_angle + float(frag_u[j, f_idx]) * float(frag_offset[j])
            r = float(frag_radius_units[j])
            obj.location = (
                r * np.cos(ang),
                r * np.sin(ang),
                float(frag_z_units[j]),
            )
            fs = float(frag_scale[j, f_idx]) * float(frag_size_units[j])
            obj.scale = tuple(fs * float(frag_shape[j, kk]) for kk in range(3))

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {
            "Mars": origin,
            "Roche limit": roche_label_pt,
        }
        radii_map: dict[str, float] = {
            "Mars": float(mars_radius_units),
            "Roche limit": float(roche_units),
        }
        meta_map: dict[str, Any] = {
            "Mars": {
                "value_text": f"{mars_radius_km:,.1f} KM RADIUS",
                "priority": 2.0,
            },
            "Roche limit": {
                "value_text": f"{roche_km:,.0f} KM FROM CENTRE",
                "priority": 1.5,
            },
        }
        if float(phobos_scale[f_idx]) > 0.1:
            pts_map["Phobos"] = phobos_xyz[f_idx]
            radii_map["Phobos"] = float(phobos_scale[f_idx]) * float(phobos_radius_units)
            meta_map["Phobos"] = {
                "value_text": f"{float(orbit_radius_frame[f_idx]):,.0f} KM OUT",
                "priority": 1.0,
            }
        elif float(np.mean(frag_u[:, f_idx])) > 0.6:
            pts_map["The ring"] = ring_label_pt
            radii_map["The ring"] = float(roche_units)
            meta_map["The ring"] = {
                "value_text": "PHOBOS, SPREAD INTO A RING",
                "priority": 1.0,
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
    parser = argparse.ArgumentParser(description="Render phobos_decay scene in Blender.")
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
    anchors_path = render_phobos_decay_scene(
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
