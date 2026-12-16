"""Archetype barycenter: the Sun looping around the Solar System
barycenter, drawn at true scale.

Scene truth comes from sim_core.barycenter: DE421-driven daily
positions for the Sun and the eight planets, integrated over 66 years.
The scene is centred on the barycenter. A fixed cyan diamond and ring
mark the barycenter at the origin. The Sun is a disc whose radius is
its true radius under the same declared linear scale as its offsets,
so the viewer can see the barycenter cross the Sun's surface as the
state changes. A fading coral trail draws the Sun centre's path over
the trailing six years. The planets sit far outside this close frame
at true scale and are not drawn.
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
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

MARKER_RADIUS = 0.34
MARKER_COLOR = "#4CC9F0"
RING_MAJOR_RADIUS = 0.62
RING_MINOR_RADIUS = 0.022
TRAIL_DAYS = 2200
TRAIL_POINT_CAP = 420
TRAIL_RADIUS = 0.05


def _trail_points(
    daily_sun: np.ndarray, day: int, window_days: int, cap: int
) -> np.ndarray:
    """Sun centre path over the trailing window, ending at the current day."""
    lo = max(0, int(day) - int(window_days))
    hi = max(int(day), 1)
    pts = daily_sun[lo : hi + 1]
    stride = max(1, int(np.ceil(len(pts) / cap)))
    sub = pts[::stride]
    if not np.array_equal(sub[-1], pts[-1]):
        sub = np.concatenate([sub, pts[-1:]], axis=0)
    return sub


def _build_barycenter_marker(scene: Any) -> None:
    """Fixed diamond (octahedron) plus a flat reticle ring at the origin."""
    import bmesh
    import bpy

    mat = make_emissive_material("BarycenterMarker_Mat", MARKER_COLOR, strength=5.0)
    r = MARKER_RADIUS
    mesh = bpy.data.meshes.new("BarycenterMarker_Mesh")
    bm = bmesh.new()
    verts = [
        bm.verts.new(v)
        for v in [
            (r, 0.0, 0.0),
            (-r, 0.0, 0.0),
            (0.0, r, 0.0),
            (0.0, -r, 0.0),
            (0.0, 0.0, r),
            (0.0, 0.0, -r),
        ]
    ]
    for face in [
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ]:
        bm.faces.new([verts[i] for i in face])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("BarycenterMarker", mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=RING_MAJOR_RADIUS,
        minor_radius=RING_MINOR_RADIUS,
        major_segments=64,
        minor_segments=8,
        location=(0.0, 0.0, 0.0),
    )
    ring = bpy.context.active_object
    ring.name = "BarycenterRing"
    ring.data.materials.append(mat)


def render_barycenter_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the barycenter scene from baked truth and render PNG frames."""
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
        sun_scene = truth["sun_scene_xyz"].astype(np.float64)
        daily_sun_scene = truth["daily_sun_scene_xyz"].astype(np.float64)
        frame_day = truth["frame_day_index"].astype(np.int64)
        sun_radius_units = float(truth["sun_radius_units"])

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

    sun_obj = make_hero_planet(
        "Sun",
        radius=sun_radius_units,
        location=tuple(sun_scene[0]),
        segments=64,
        rings=32,
    )
    light_data = bpy.data.lights.new(name="SunLight", type="POINT")
    light_data.energy = 2500.0
    light_obj = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = sun_obj
    light_obj.location = (0.0, 0.0, 0.0)

    _build_barycenter_marker(scene)

    trail = build_tapered_trail_ribbon(
        name="SunCenterTrail",
        points_xyz=_trail_points(daily_sun_scene, int(frame_day[0]), TRAIL_DAYS, TRAIL_POINT_CAP),
        radius=TRAIL_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=5.0,
        tail_strength=0.25,
        tail_alpha=0.05,
        radial_segments=6,
        taper_tail_ratio=0.25,
        smooth_subdivisions=1,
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
        sun_obj.location = tuple(sun_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        # No tracked labels in this film: the barycenter panel pass in
        # hud_overlay.composite draws the distance, state, and share
        # from truth. Anchors stay empty so the layout solver places
        # only the hook and the clock.
        proj = project_world_points(scene, cam, {})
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
            update_trail_ribbon(
                trail,
                points_xyz=_trail_points(
                    daily_sun_scene, int(frame_day[f_idx]), TRAIL_DAYS, TRAIL_POINT_CAP
                ),
                radius=TRAIL_RADIUS,
                radial_segments=6,
                taper_tail_ratio=0.25,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render barycenter scene in Blender.")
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

    anchors_path = render_barycenter_scene(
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
