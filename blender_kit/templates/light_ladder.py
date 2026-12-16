"""Blender scene builder for the light_ladder template.

Voyager 1 crosses one light-day: a signal pulse leaves Earth and
races a ladder of rung rings, Moon, the Sun's distance, Neptune's
distance, and Voyager 1 itself at one light-day. The pulse ring
expands under the bake's staged signal clock, a bright pulse head
rides the ray out to Voyager's marker, and each rung marker carries
its true one-way light time as its label value. Every position and
readout comes from truth_frames.npz, computed in
sim_core.light_ladder from defined constants, NASA's published
crossing, and one DE421 read for Neptune; the template only draws.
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
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc sizes are set for visibility; positions, ring radii and the
# pulse motion come from the bake's declared scale map and clock.
BODY_COLORS = {
    "Earth": "#7FB2E5",
    "Moon": "#C9C9C9",
    "Sun": "#FFC85C",
    "Neptune": "#8AA8E8",
    "Voyager 1": "#FFFFFF",
}
BODY_STRENGTH = {
    "Earth": 1.6,
    "Moon": 1.2,
    "Sun": 6.0,
    "Neptune": 1.4,
    "Voyager 1": 5.0,
}
RUNG_COLORS = ["#9AA7B4", "#E8C98A", "#8AA8E8", "#35D0FF"]
PULSE_TUBE_RADIUS = 0.05


def _circle_points(radius: float, n: int = 160) -> np.ndarray:
    """Closed circle of points in the scene plane at the given radius."""
    ang = np.linspace(0.0, 2.0 * np.pi, n + 1)
    return np.stack(
        [radius * np.cos(ang), radius * np.sin(ang), np.zeros(n + 1)], axis=1
    ).astype(np.float64)


def _sphere(name: str, radius: float, material: Any, location: Any) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=float(radius), location=tuple(location)
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(material)
    return obj


def render_light_ladder_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the light_ladder scene from baked truth and render PNG frames."""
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
        body_names = [str(n) for n in truth["body_names"]]
        body_xyz = truth["body_centre_xyz"].astype(np.float64)
        body_radii = truth["body_radius_units"].astype(np.float64)
        rung_units = truth["rung_radius_units"].astype(np.float64)
        rung_light_sec = truth["rung_light_sec"].astype(np.float64)
        pulse_units = truth["pulse_radius_units_frame"].astype(np.float64)
        pulse_head = truth["pulse_head_xyz"].astype(np.float64)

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
                bg_xyz, bg_mag, bg_ci,
                mag_limit=9.5, min_radius=0.55, max_radius=1.15,
                min_strength=0.25, max_strength=1.6,
            )
            build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=2,
            )

    body_objs: dict[str, Any] = {}
    for idx, name in enumerate(body_names):
        pos = body_xyz[idx, 0] if body_xyz.ndim == 3 else body_xyz[idx]
        body_objs[name] = _sphere(
            f"Body_{name.replace(' ', '_')}",
            float(body_radii[idx]),
            make_emissive_material(
                f"BodyMat_{name.replace(' ', '_')}",
                BODY_COLORS.get(name, "#CCCCCC"),
                strength=BODY_STRENGTH.get(name, 1.2),
            ),
            pos,
        )

    # The rung rings: one circle per ladder rung, in rung order.
    for r_idx, radius in enumerate(rung_units):
        build_tapered_trail_ribbon(
            name=f"RungRing_{r_idx}",
            points_xyz=_circle_points(float(radius)),
            radius=0.035 if r_idx == 3 else 0.022,
            color_hex=RUNG_COLORS[r_idx],
            head_strength=1.6 if r_idx == 3 else 0.8,
            tail_strength=1.6 if r_idx == 3 else 0.8,
            tail_alpha=0.9,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    pulse_obj = build_tapered_trail_ribbon(
        name="SignalPulse",
        points_xyz=_circle_points(0.001),
        radius=PULSE_TUBE_RADIUS,
        color_hex=PALETTE_HEX["core_white"],
        head_strength=2.8,
        tail_strength=2.8,
        tail_alpha=0.9,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )

    ray_obj = build_tapered_trail_ribbon(
        name="SignalRay",
        points_xyz=np.array([[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0]]),
        radius=0.028,
        color_hex=PALETTE_HEX["cyan_wave"],
        head_strength=1.2,
        tail_strength=1.2,
        tail_alpha=0.8,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )

    head_obj = _sphere(
        "PulseHead", 0.13,
        make_emissive_material("PulseHeadMat", PALETTE_HEX["core_white"], strength=6.0),
        pulse_head[0],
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

    def _rung_value(name: str) -> str:
        if name == "Earth":
            return "SIGNAL LEAVES HERE"
        if name == "Moon":
            return f"{float(rung_light_sec[0]):.1f} LIGHT-SECONDS"
        if name == "Sun":
            return f"{float(rung_light_sec[1]) / 60.0:.1f} LIGHT-MINUTES"
        if name == "Neptune":
            return f"{float(rung_light_sec[2]) / 3600.0:.2f} LIGHT-HOURS"
        return "24.00 LIGHT-HOURS"

    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        t_sec = float(m_frame["t_sec"])

        head_obj.location = tuple(pulse_head[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {}
        meta_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        for idx, name in enumerate(body_names):
            pos = body_xyz[idx, f_idx] if body_xyz.ndim == 3 else body_xyz[idx]
            pts_map[name] = pos
            meta_map[name] = {"value_text": _rung_value(name), "priority": 1.0 - 0.05 * idx}
            radii_map[name] = float(body_radii[idx])
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world=radii_map)
        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": t_sec,
                "t_yr": float(m_frame["t_yr"]),
                "rate_label": str(m_frame["rate_label"]),
                "anchors": proj,
            }
        )

        if f_idx in render_set:
            out_png = png_dir / f"frame_{f_idx:04d}.png"
            if not force and out_png.exists() and out_png.stat().st_size > 0:
                continue
            r = max(float(pulse_units[f_idx]), 0.001)
            update_trail_ribbon(
                pulse_obj,
                points_xyz=_circle_points(r),
                radius=PULSE_TUBE_RADIUS,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            head = pulse_head[f_idx]
            end = head if float(np.linalg.norm(head)) > 1e-6 else np.array([1e-4, 0.0, 0.0])
            update_trail_ribbon(
                ray_obj,
                points_xyz=np.array(
                    [[0.0, 0.0, 0.0], [float(end[0]), float(end[1]), float(end[2])]]
                ),
                radius=0.028,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render light_ladder scene in Blender.")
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

    anchors_path = render_light_ladder_scene(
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
