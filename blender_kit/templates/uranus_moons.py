"""Blender scene builder for the uranus_moons template (Uranus's 29th Moon).

One continuous pull-back, top-down on Uranus's equatorial plane.
The camera opens close on Uranus's thin rings and the 14 inner
small moons gliding in a flat cyan disc, then pulls back to
0.70 million km while all five large moons come into view and
S/2025 U1, the moon Webb found on 2 February 2025, lights up in
coral at 10 seconds and the confirmed-moons counter ticks 28 to
29 in step with it. Every position comes from truth_frames.npz
(the uranus_moons bake, NASA/JPL pinned satellite catalogue).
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
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_motion_blur_for_frame,
    update_scene_frame,
)
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the orbit geometry itself comes from the bake's
# declared display mapping (1 unit per 1,000,000 km). The ring
# annulus is drawn at true scale: the main rings span 41,800 to
# 51,149 km, so 0.0418 to 0.0511 units, with Cordelia just inside
# the outer edge and Ophelia just outside, as in reality.
INNER_TRAIL_RADIUS = 0.0015
OUTER_TRAIL_RADIUS = 0.002
REF_CYAN = "#6FE3FF"
NEW_CORAL = "#FF5964"
URANUS_CYAN = "#A8D8E8"
RING_BLUE_GREY = "#7A9BA8"
OUTER_TRAIL_STRENGTH = 0.9
INNER_TRAIL_STRENGTH = 0.9
NEW_TRAIL_STRENGTH = 0.9
MARKER_STRENGTH = 3.0
URANUS_STRENGTH = 1.5
RING_STRENGTH = 0.55
RING_INNER_UNITS = 0.0418
RING_OUTER_UNITS = 0.0511
RING_SEGMENTS = 64
# The new moon scales and fades in over this many frames from its
# reveal frame (0.5 s at 30 fps), matching the bake's reveal.
REVEAL_FRAMES = 15


def _smoothstep(u: float) -> float:
    """Smoothstep of u clamped to [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _emission_node(mat: Any) -> Any:
    """The single Emission node of a pure-emission material."""
    for node in mat.node_tree.nodes:
        if node.type == "EMISSION":
            return node
    raise ValueError(f"material {mat.name} has no Emission node")


def _build_ring_annulus(
    name: str, inner: float, outer: float, segments: int, material: Any
) -> Any:
    """Flat annulus mesh in the XY plane (Uranus's display ring)."""
    import bpy

    verts: list[tuple[float, float, float]] = []
    for i in range(segments):
        ang = 2.0 * np.pi * i / segments
        verts.append((inner * np.cos(ang), inner * np.sin(ang), 0.0))
    for i in range(segments):
        ang = 2.0 * np.pi * i / segments
        verts.append((outer * np.cos(ang), outer * np.sin(ang), 0.0))
    faces: list[tuple[int, int, int, int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j, segments + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def render_uranus_moons_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the uranus_moons scene from baked truth and render PNG frames."""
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
        moon_scene = truth["moon_scene_xyz"].astype(np.float64)
        trail_scene = truth["moon_trail_scene_xyz"].astype(np.float64)
        moon_names = [str(n) for n in truth["moon_names"]]
        moon_groups = [str(g) for g in truth["moon_groups"]]
        moon_is_new = truth["moon_is_new"].astype(bool)
        moon_reveal = truth["moon_reveal_frame"].astype(np.int64)
        moon_a_km = truth["moon_a_km"].astype(np.float64)
        moon_radius = truth["moon_radius_units"].astype(np.float64)
        moon_presence = truth["moon_presence_frame"]
        uranus_radius = float(truth["uranus_radius_units"])
        uranus_presence = truth["uranus_presence_frame"]
        camera_dist = truth["camera_dist_frame"].astype(np.float64)

    n_moons = len(moon_names)
    regular_idx = [i for i, g in enumerate(moon_groups) if g == "regular"]
    new_idx = [i for i in range(n_moons) if bool(moon_is_new[i])]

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

    # Uranus at the origin: a pale cyan emissive disc with a thin
    # flat display ring in the equatorial plane, drawn at true
    # scale (41,800 to 51,149 km).
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=uranus_radius,
        location=(0.0, 0.0, 0.0),
    )
    uranus_obj = bpy.context.active_object
    uranus_obj.name = "Uranus"
    for poly in uranus_obj.data.polygons:
        poly.use_smooth = True
    uranus_obj.data.materials.append(
        make_emissive_material("UranusDisc", URANUS_CYAN, strength=URANUS_STRENGTH)
    )
    ring_mat = make_emissive_material("UranusRing", RING_BLUE_GREY, strength=RING_STRENGTH)
    _build_ring_annulus("UranusRing", RING_INNER_UNITS, RING_OUTER_UNITS, RING_SEGMENTS, ring_mat)

    # One small emissive marker per moon: the known moons cyan,
    # S/2025 U1 coral.
    reg_mat = make_emissive_material(
        "RegularMoon", REF_CYAN, strength=MARKER_STRENGTH
    )
    new_mat = make_emissive_material(
        "NewMoon", NEW_CORAL, strength=MARKER_STRENGTH
    )
    moon_objs: list[Any] = []
    for i in range(n_moons):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=16,
            ring_count=8,
            radius=float(moon_radius[i]),
            location=tuple(moon_scene[0, i]),
        )
        obj = bpy.context.active_object
        obj.name = moon_names[i]
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bool(moon_is_new[i]):
            obj.data.materials.append(new_mat)
        else:
            obj.data.materials.append(reg_mat)
        # The new moon starts at zero scale and grows in from its
        # reveal frame; the known moons are full size from frame 0.
        if bool(moon_is_new[i]):
            obj.scale = (0.0, 0.0, 0.0)
        moon_objs.append(obj)

    # Closed orbit trails: cyan for the known moons, coral for
    # S/2025 U1. The new moon's trail has its own material so it
    # fades in with its marker over the same 15 frames.
    inner_mat = make_emissive_material(
        "InnerTrail", REF_CYAN, strength=INNER_TRAIL_STRENGTH
    )
    for i in regular_idx:
        if bool(moon_is_new[i]):
            continue
        build_tapered_trail_ribbon(
            name=f"Trail_{moon_names[i]}",
            points_xyz=trail_scene[i],
            radius=INNER_TRAIL_RADIUS,
            color_hex=REF_CYAN,
            head_strength=INNER_TRAIL_STRENGTH,
            tail_strength=INNER_TRAIL_STRENGTH,
            tail_alpha=0.55,
            radial_segments=4,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
            material=inner_mat,
        )
    new_trail_objs: list[Any] = []
    new_trail_emit: list[Any] = []
    for i in new_idx:
        mat = make_emissive_material(
            f"NewTrail_{moon_names[i]}", NEW_CORAL, strength=0.0
        )
        obj = build_tapered_trail_ribbon(
            name=f"Trail_{moon_names[i]}",
            points_xyz=trail_scene[i],
            radius=OUTER_TRAIL_RADIUS,
            color_hex=NEW_CORAL,
            head_strength=NEW_TRAIL_STRENGTH,
            tail_strength=NEW_TRAIL_STRENGTH,
            tail_alpha=1.0,
            radial_segments=4,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
            material=mat,
        )
        obj.hide_render = True
        new_trail_objs.append(obj)
        new_trail_emit.append(_emission_node(mat))

    cam = create_camera(
        scene,
        clip_start=0.05,
        clip_end=2500.0,
        **camera_settings_from_manifest(manifest, lens_mm),
    )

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
        dist = float(camera_dist[f_idx])

        for i, obj in enumerate(moon_objs):
            obj.location = tuple(moon_scene[f_idx, i])
            if bool(moon_is_new[i]):
                s = _smoothstep((f_idx - int(moon_reveal[i])) / REVEAL_FRAMES)
                obj.scale = (s, s, s)
        for k, i in enumerate(new_idx):
            a = _smoothstep((f_idx - int(moon_reveal[i])) / REVEAL_FRAMES)
            new_trail_emit[k].inputs["Strength"].default_value = NEW_TRAIL_STRENGTH * a
            new_trail_objs[k].hide_render = a <= 0.0

        apply_camera_pose(
            cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up")
        )
        update_motion_blur_for_frame(
            scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"])
        )
        update_scene_frame(scene, f_idx)

        # Labels name the moons a viewer can follow. Miranda, the
        # smallest of the five large moons, anchors the inner
        # system; S/2025 U1 names itself once revealed. The counter
        # itself lives in the HUD card, not in a label, so the
        # docked column never carries a ticking number.
        pts_map: dict[str, Any] = {}
        meta_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        miranda_i = moon_names.index("Miranda")
        if bool(moon_presence[f_idx, miranda_i]):
            label = "MIRANDA"
            pts_map[label] = moon_scene[f_idx, miranda_i]
            meta_map[label] = {
                "value_text": f"{float(moon_a_km[miranda_i]):,.0f} KM",
                "priority": 1.0,
            }
            radii_map[label] = float(moon_radius[miranda_i])
        new_i = moon_names.index("S2025_U_1")
        if bool(moon_presence[f_idx, new_i]):
            label = "S/2025 U1"
            pts_map[label] = moon_scene[f_idx, new_i]
            meta_map[label] = {
                "value_text": "ABOUT 56,000 KM",
                "priority": 1.0,
            }
            radii_map[label] = float(moon_radius[new_i])
        proj = project_world_points(
            scene, cam, pts_map, extra_meta=meta_map, radii_world=radii_map
        )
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

    return write_screen_anchors(
        out_dir / "screen_anchors.json", width, height, fps, anchors_frames
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render uranus_moons scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_uranus_moons_scene(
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
