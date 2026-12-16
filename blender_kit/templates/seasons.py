"""Blender scene builder for the seasons template (Why Northern Winter Is Shorter).

One continuous top-down shot. The Sun sits at the focus of Earth's
drawn orbit. Earth runs one full DE421 year, from the March equinox
of 2026 to the March equinox of 2027, while a translucent gold wedge
shades the area swept since the current season began, resetting at
each equinox and solstice. Four thin spokes mark the season
boundaries on the orbit. The drawn ellipse carries the measured
semi-major axis with the eccentricity multiplied by the declared
exaggeration; Earth is placed at its true anomaly for each instant,
and every position comes from truth_frames.npz (the seasons bake).
The template only draws.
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
from blender_kit.curves_gn import build_swept_area_fan
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the orbit geometry itself comes from the bake's
# declared display mapping.
TRAIL_RADIUS = 0.05
RING_RADIUS = 0.02
SPOKE_RADIUS = 0.03
TRAIL_POINT_CAP = 1500
SILVER = "#F4F7FA"
EARTH_BLUE = "#8EC9E8"
WEDGE_GOLD = "#FFD27D"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _make_wedge_material() -> Any:
    """Translucent gold emission for the swept-area wedge."""
    import bpy

    mat = bpy.data.materials.new("SeasonWedge")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(WEDGE_GOLD, alpha=1.0)
    emit.inputs["Strength"].default_value = 1.1
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.30
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    set_material_render_method(mat, "BLENDED")
    return mat


def render_seasons_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the seasons scene from baked truth and render PNG frames."""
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
        quad_frame = truth["quadrant_frame"].astype(np.int64)
        quad_dense = truth["quadrant_dense"].astype(np.int64)
        crossing_jds = truth["crossing_jds"].astype(np.float64)
        dense_jd = truth["dense_jd"].astype(np.float64)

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

    # Earth: one pale blue point of light on the orbit.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=body_radius,
        location=tuple(body_scene[0]),
    )
    body_obj = bpy.context.active_object
    body_obj.name = body_name
    for poly in body_obj.data.polygons:
        poly.use_smooth = True
    body_obj.data.materials.append(
        make_emissive_material("SeasonBody", EARTH_BLUE, strength=5.0)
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

    # Season boundary spokes: thin lines from the Sun to the orbit at
    # each crossing, at the dense sample nearest the crossing date.
    for qi, jd_cross in enumerate(crossing_jds[:4]):
        k = int(np.searchsorted(dense_jd, float(jd_cross)))
        k = max(0, min(k, len(dense_scene) - 1))
        end = dense_scene[k]
        mid = 0.5 * end
        spoke = build_tapered_trail_ribbon(
            name=f"SeasonSpoke{qi}",
            points_xyz=np.stack([np.zeros(3), mid, end]),
            radius=SPOKE_RADIUS,
            color_hex=SILVER,
            head_strength=1.1,
            tail_strength=1.1,
            tail_alpha=0.85,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The bright trail Earth draws behind itself, rebuilt per frame.
    trail_obj = build_tapered_trail_ribbon(
        name="SeasonTrail",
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

    wedge_mat = _make_wedge_material()
    wedge_obj: Any = None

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
            # Wedge: the fan from the Sun through this season's dense
            # samples, from the season's first sample to now.
            q = int(quad_frame[f_idx])
            same = np.where(quad_dense[:k] == q)[0]
            if wedge_obj is not None:
                mesh = wedge_obj.data
                bpy.data.objects.remove(wedge_obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)
                wedge_obj = None
            if len(same) >= 2:
                wedge_pts = _subsample(dense_scene[same[0]:k], 720)
                wedge_obj = build_swept_area_fan(
                    "SeasonWedge", (0.0, 0.0, 0.0), wedge_pts, material=wedge_mat
                )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render seasons scene in Blender.")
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

    anchors_path = render_seasons_scene(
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
