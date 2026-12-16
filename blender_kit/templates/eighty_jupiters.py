"""Archetype eighty_jupiters: Jupiter and the smallest star, side by side.

Scene truth comes from sim_core.eighty_jupiters: Jupiter and
EBLM J0555-57Ab drawn at their true relative sizes (one shared
units-per-km factor from the bake), so the star's drawn radius is
the true 0.84 of Jupiter's while it carries about 85 times
Jupiter's mass. Jupiter wears its own texture. The star is drawn
lit, with an emissive surface and its own point light: it is a
star, and the lighting is a drawing choice stated in SCRIPT.md.
Both bodies hold their places for the whole film; the camera
makes one slow push-in. Every position and size comes from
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
from blender_kit.materials import make_emissive_material, make_hero_planet
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
STAR_LIGHT_ENERGY = 9000.0


def render_eighty_jupiters_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the eighty Jupiters scene from baked truth and render PNG frames."""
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
        centre_xyz = truth["body_centre_xyz"].astype(np.float64)
        body_texture = [str(s) for s in truth["body_texture"]]
        body_hexes = [str(s) for s in truth["body_hex"]]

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

    # The bodies: Jupiter wears its own texture; the star is an
    # emissive sphere (it burns hydrogen, so it shines), with a
    # warm point light of its own so its light falls on Jupiter.
    body_objs: list[Any] = []
    star_idx = 1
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
                add_saturn_ring=False,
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
                make_emissive_material(
                    f"Mat_{name}", body_hexes[i] or "#D84315", strength=1.4
                )
            )
        obj.name = f"Body_{name}"
        body_objs.append(obj)

    # Light: a sun for even modelling light, plus the star's own
    # warm point light just outside its surface.
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = SUN_ENERGY
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (np.deg2rad(38.0), 0.0, np.deg2rad(-18.0))
    star_loc = centre_xyz[star_idx, 0]
    point_data = bpy.data.lights.new(name="StarLight", type="POINT")
    point_data.energy = STAR_LIGHT_ENERGY
    point_data.color = (1.0, 0.55, 0.30)
    point_obj = bpy.data.objects.new(name="StarLight", object_data=point_data)
    scene.collection.objects.link(point_obj)
    point_obj.location = (
        float(star_loc[0]),
        float(star_loc[1]) - 4.0,
        float(star_loc[2]) + 2.0,
    )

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
        for i, obj in enumerate(body_objs):
            obj.location = tuple(centre_xyz[i, f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {names[i]: centre_xyz[i, f_idx] for i in range(len(names))}
        meta_map = {
            names[i]: {
                "value_text": f"{float(radius_km[i]):,.0f} KM RADIUS",
                "priority": 1.0 if i == star_idx else 2.0,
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
    parser = argparse.ArgumentParser(description="Render eighty_jupiters scene in Blender.")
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
    anchors_path = render_eighty_jupiters_scene(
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
