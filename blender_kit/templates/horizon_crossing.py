"""Archetype horizon_crossing: one star, two black holes.

Scene truth comes from sim_core.horizon_crossing. Two staged
encounters stand side by side, each at its own declared scale.
At Sagittarius A* (horizon drawn 0.55 units in radius) the
Sun-like star falls from 2.2 disruption radii, stretching as the
tide formula in the bake says, and at the computed disruption
radius (drawn as three gold great circles, 5.02 units) it gives
way to the bake's seeded stream pieces, which arc on around the
hole. At M87* (horizon drawn 3.2 units) the same star falls the
same staged way, shows no visible stretch, and crosses the
horizon whole. Every position, scale and radius comes from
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
    build_tapered_trail_ribbon,
    ensure_node_tree,
    make_planet_pbr_material,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0
RT_RING_COLOR = "#FFD27D"
FRAG_HEX = "#D8C9A8"
AU_KM = 149597870.7
LABEL_SGRA_END_SEC = 13.0
LABEL_M87_START_SEC = 17.5
STREAM_LABEL_START_SEC = 9.6


def _make_matte_material(name: str, hex_color: str, roughness: float = 0.95) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _make_emission_material(name: str, color: tuple[float, float, float], strength: float):
    """A flat emission material: pure black for the disc, warm for the ring."""
    import bpy

    mat = bpy.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    emit.inputs["Strength"].default_value = float(strength)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _build_black_hole(name: str, centre: np.ndarray, rs_units: float) -> None:
    """The black sphere and its photon ring, per the swap film's build."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=float(rs_units),
        location=tuple(float(v) for v in centre),
    )
    disc = bpy.context.active_object
    disc.name = f"BlackHole_{name}"
    for poly in disc.data.polygons:
        poly.use_smooth = True
    disc.data.materials.append(
        _make_emission_material(f"Mat_BlackHole_{name}", (0.0, 0.0, 0.0), 1.0)
    )

    bpy.ops.mesh.primitive_torus_add(
        major_segments=96,
        minor_segments=12,
        major_radius=float(1.3 * rs_units),
        minor_radius=float(max(0.02, 0.06 * rs_units)),
        location=tuple(float(v) for v in centre),
    )
    ring = bpy.context.active_object
    ring.name = f"PhotonRing_{name}"
    ring.data.materials.append(
        _make_emission_material(f"Mat_PhotonRing_{name}", (1.0, 0.83, 0.55), 9.0)
    )


def _make_star(name: str) -> Any:
    """A unit sphere wearing the kit's emissive Sun material."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=1.0,
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(make_planet_pbr_material("Sun"))
    return obj


def render_horizon_crossing_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the horizon crossing scene from baked truth and render PNG frames."""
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
        bh_names = [str(n) for n in truth["bh_names"]]
        rs_km = truth["bh_rs_km"].astype(np.float64)
        rt_km = truth["bh_rt_km"].astype(np.float64)
        rs_units = truth["bh_rs_units"].astype(np.float64)
        rt_units = truth["bh_rt_units"].astype(np.float64)
        centres = truth["bh_centre_units"].astype(np.float64)
        km_per_unit = truth["bh_km_per_unit"].astype(np.float64)
        star1_xyz = truth["star1_xyz"].astype(np.float64)
        star1_scale = truth["star1_scale"].astype(np.float64)
        star1_rot = truth["star1_rot_z"].astype(np.float64)
        star1_r_units = truth["star1_r_units"].astype(np.float64)
        star2_xyz = truth["star2_xyz"].astype(np.float64)
        star2_scale = truth["star2_scale"].astype(np.float64)
        star2_rot = truth["star2_rot_z"].astype(np.float64)
        star2_r_units = truth["star2_r_units"].astype(np.float64)
        frag_xyz = truth["frag_xyz"].astype(np.float64)
        frag_scale = truth["frag_scale"].astype(np.float64)
        frag_rot = truth["frag_rot_z"].astype(np.float64)
        frag_u = truth["frag_u"].astype(np.float64)
        rt_rings = truth["rt_rings_xyz"].astype(np.float64)

    sgra_i = bh_names.index("Sagittarius A*")
    m87_i = bh_names.index("M87*")
    sgra_c = centres[sgra_i]
    m87_c = centres[m87_i]
    n_frag = frag_xyz.shape[0]
    mid_frag = n_frag // 2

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

    # The two holes: black sphere and photon ring at each centre.
    _build_black_hole("SgrA", sgra_c, float(rs_units[sgra_i]))
    _build_black_hole("M87", m87_c, float(rs_units[m87_i]))

    # The disruption radius at Sagittarius A*: three gold circles.
    for i, ring in enumerate(rt_rings):
        build_tapered_trail_ribbon(
            name=f"DisruptionRing_{i}",
            points_xyz=np.asarray(ring, dtype=np.float64),
            radius=0.02,
            color_hex=RT_RING_COLOR,
            head_strength=0.6,
            tail_strength=0.6,
            tail_alpha=0.35,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The star, twice: the same unit sphere build in each encounter.
    star1_obj = _make_star("Star_SgrA")
    star2_obj = _make_star("Star_M87")

    # The stream pieces: one low-poly ico sphere each, placed per
    # frame from the bake's seeded spread.
    frag_mat = _make_matte_material("Mat_StreamPiece", FRAG_HEX)
    frag_objs: list[Any] = []
    for j in range(n_frag):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1,
            radius=1.0,
            location=(0.0, 0.0, 0.0),
        )
        obj = bpy.context.active_object
        obj.name = f"StreamPiece_{j:03d}"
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

    # Label anchors. The labels are written in two groups, one per
    # encounter, with no labels at all during the camera swing, the
    # hill spheres lesson: a group entering on one frame has no
    # previous positions to jump from.
    sgra_rim = sgra_c + np.array(
        [0.71 * float(rs_units[sgra_i]), 0.0, 0.71 * float(rs_units[sgra_i])]
    )
    m87_rim = m87_c + np.array(
        [0.71 * float(rs_units[m87_i]), 0.0, 0.71 * float(rs_units[m87_i])]
    )

    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]

        star1_obj.location = tuple(star1_xyz[f_idx])
        star1_obj.scale = tuple(float(v) for v in star1_scale[f_idx])
        star1_obj.rotation_euler = (0.0, 0.0, float(star1_rot[f_idx]))
        star2_obj.location = tuple(star2_xyz[f_idx])
        star2_obj.scale = tuple(float(v) for v in star2_scale[f_idx])
        star2_obj.rotation_euler = (0.0, 0.0, float(star2_rot[f_idx]))
        for j, obj in enumerate(frag_objs):
            obj.location = tuple(frag_xyz[j, f_idx])
            obj.scale = tuple(float(v) for v in frag_scale[j, f_idx])
            obj.rotation_euler = (0.0, 0.0, float(frag_rot[j, f_idx]))

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        t_now = float(m_frame["t_sec"])
        pts_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        meta_map: dict[str, Any] = {}
        if t_now < LABEL_SGRA_END_SEC:
            _rs_units = float(rs_km[sgra_i]) / max(float(km_per_unit[sgra_i]), 1e-9)
            radii_map["Sagittarius A*"] = _rs_units
            radii_map["Event horizon"] = _rs_units
            pts_map["Sagittarius A*"] = sgra_c
            meta_map["Sagittarius A*"] = {
                "value_text": "4.15 MILLION SUNS",
                "priority": 1.2,
            }
            pts_map["Event horizon"] = sgra_rim
            meta_map["Event horizon"] = {
                "value_text": f"RADIUS {float(rs_km[sgra_i]):,.0f} KM",
                "priority": 1.45,
            }
            # No label for the disruption radius: its ring top
            # projects into the settled panel's corner in the
            # encounter views, and the panel pass draws over the
            # label (the hill spheres rim label fault). Both panel
            # forms print the radius, and the first form's notes
            # name the gold rings.
            if float(star1_scale[f_idx][0]) > 0.05:
                dist_km = float(star1_r_units[f_idx]) * float(km_per_unit[sgra_i])
                pts_map["The star"] = star1_xyz[f_idx]
                meta_map["The star"] = {
                    "value_text": f"{dist_km:,.0f} KM OUT",
                    "priority": 1.0,
                }
            elif t_now >= STREAM_LABEL_START_SEC and float(frag_u[mid_frag, f_idx]) > 0.3:
                pts_map["The stream"] = frag_xyz[mid_frag, f_idx]
                meta_map["The stream"] = {
                    "value_text": "THE STAR, TORN INTO A STREAM",
                    "priority": 1.0,
                }
        elif t_now >= LABEL_M87_START_SEC:
            _rs_units = float(rs_km[m87_i]) / max(float(km_per_unit[m87_i]), 1e-9)
            radii_map["M87*"] = _rs_units
            radii_map["Event horizon"] = _rs_units
            pts_map["M87*"] = m87_c
            meta_map["M87*"] = {
                "value_text": "6.5 BILLION SUNS",
                "priority": 1.2,
            }
            pts_map["Event horizon"] = m87_rim
            meta_map["Event horizon"] = {
                "value_text": f"RADIUS {float(rs_km[m87_i]):,.0f} KM",
                "priority": 1.45,
            }
            if float(star2_scale[f_idx][0]) > 0.05:
                dist_au = (
                    float(star2_r_units[f_idx]) * float(km_per_unit[m87_i]) / AU_KM
                )
                pts_map["The star"] = star2_xyz[f_idx]
                meta_map["The star"] = {
                    "value_text": f"{dist_au:,.0f} AU OUT",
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
    parser = argparse.ArgumentParser(description="Render horizon_crossing scene in Blender.")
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
    anchors_path = render_horizon_crossing_scene(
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
