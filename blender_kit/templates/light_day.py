"""Blender scene builder for the light_day template (One Light-Day Away).

One continuous shot in two phases. Phase one holds on the Sun: the
eight planets ride their true DE421 scene positions inside a bright
cyan ring at one light-day, a white pulse ring expands from the Sun
and reaches the ring exactly one simulated day in, and Voyager 1
creeps outward just inside the ring. Phase two pulls back in one
unbroken move: the whole one-light-day system shrinks toward a point
while a silver scale line grows from the Sun out to Proxima
Centauri's marker, until both fit the frame and the readout settles.
Every position and readout comes from truth_frames.npz, computed in
sim_core.light_day from a table of defined constants and cited epoch
values; the template only draws.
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

# Disc sizes are set for visibility; positions, distances and the
# ring radius come from the bake's declared scale map.
SUN_RADIUS = 0.45
VOYAGER_RADIUS = 0.17
PROXIMA_RADIUS = 0.30
PLANET_RADII = {
    "Mercury": 0.13, "Venus": 0.16, "Earth": 0.16, "Mars": 0.14,
    "Jupiter": 0.24, "Saturn": 0.22, "Uranus": 0.18, "Neptune": 0.18,
}
PLANET_COLORS = {
    "Mercury": "#B8B2A7", "Venus": "#E8C98A", "Earth": "#7FB2E5",
    "Mars": "#E08A6D", "Jupiter": "#E3C9A0", "Saturn": "#EAD9A8",
    "Uranus": "#A8D8D8", "Neptune": "#8AA8E8",
}
PULSE_TUBE_RADIUS = 0.05
FADE_FRAMES = 45
SCALE_LINE_START_SEC = 17.0
SCALE_LINE_FULL_SEC = 24.0
SILVER = "#C7D2DC"


def _circle_points(radius: float, n: int = 160) -> np.ndarray:
    """Closed circle of points in the scene plane at the given radius."""
    ang = np.linspace(0.0, 2.0 * np.pi, n + 1)
    return np.stack(
        [radius * np.cos(ang), radius * np.sin(ang), np.zeros(n + 1)], axis=1
    ).astype(np.float64)


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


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


def render_light_day_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the light_day scene from baked truth and render PNG frames."""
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
        planet_scene = truth["planet_scene_xyz"].astype(np.float64)
        planet_names = [str(n) for n in truth["planet_names"]]
        orbit_radii = truth["planet_orbit_radii_units"].astype(np.float64)
        voy_scene = truth["voyager_scene_xyz"].astype(np.float64)
        voy_hours = truth["voyager_light_hours_frame"].astype(np.float64)
        voy_days = truth["voyager_light_days_frame"].astype(np.float64)
        pulse_r_units = truth["pulse_radius_units_frame"].astype(np.float64)
        elapsed_days = truth["elapsed_days_frame"].astype(np.float64)
        proxima_pos = truth["proxima_pos_scene"].astype(np.float64)
        ring_units = float(truth["ring_radius_units"])
        proxima_ld = float(truth["proxima_light_days"])
        phase2_t = float(truth["phase2_t_sec"])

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

    sun_obj = _sphere(
        "Sun", SUN_RADIUS,
        make_emissive_material("SunMat", PALETTE_HEX["core_gold"], strength=6.0),
        (0.0, 0.0, 0.0),
    )

    planet_objs: dict[str, Any] = {}
    for idx, name in enumerate(planet_names):
        if name == "Sun":
            continue
        planet_objs[name] = _sphere(
            f"Planet_{name}",
            PLANET_RADII.get(name, 0.15),
            make_emissive_material(
                f"PlanetMat_{name}", PLANET_COLORS.get(name, "#CCCCCC"), strength=1.1
            ),
            planet_scene[0, idx],
        )
        if idx - 1 < len(orbit_radii) and orbit_radii[idx - 1] > 0.0:
            build_tapered_trail_ribbon(
                name=f"Orbit_{name}",
                points_xyz=_circle_points(float(orbit_radii[idx - 1])),
                radius=0.016,
                color_hex="#8A97A5",
                head_strength=0.55,
                tail_strength=0.55,
                tail_alpha=0.5,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )

    # The one-light-day ring: the film's yardstick, drawn bright cyan.
    build_tapered_trail_ribbon(
        name="LightDayRing",
        points_xyz=_circle_points(ring_units),
        radius=0.04,
        color_hex=PALETTE_HEX["cyan_wave"],
        head_strength=1.6,
        tail_strength=1.6,
        tail_alpha=0.9,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )

    pulse_obj = build_tapered_trail_ribbon(
        name="LightPulse",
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

    voyager_obj = _sphere(
        "Voyager", VOYAGER_RADIUS,
        make_emissive_material("VoyagerMat", PALETTE_HEX["core_white"], strength=5.0),
        voy_scene[0],
    )
    proxima_obj = _sphere(
        "Proxima", PROXIMA_RADIUS,
        make_emissive_material("ProximaMat", PALETTE_HEX["core_gold"], strength=5.0),
        proxima_pos,
    )

    scale_line_obj = build_tapered_trail_ribbon(
        name="ScaleLine",
        points_xyz=np.array([[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0]]),
        radius=0.03,
        color_hex=SILVER,
        head_strength=0.9,
        tail_strength=0.9,
        tail_alpha=0.8,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    arrival_idx = (
        int(np.argmax(elapsed_days >= 1.0)) if np.any(elapsed_days >= 1.0) else n_frames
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
        t_sec = float(m_frame["t_sec"])

        for name, obj in planet_objs.items():
            obj.location = tuple(planet_scene[f_idx, planet_names.index(name)])
        voyager_obj.location = tuple(voy_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        if t_sec < phase2_t:
            voy_value = f"{float(voy_hours[f_idx]):.2f} light-hours"
        else:
            voy_value = f"{float(voy_days[f_idx]):.2f} light-days"
        pts_map = {
            "Voyager 1": voy_scene[f_idx],
            "Proxima Centauri": proxima_pos,
        }
        meta_map = {
            "Voyager 1": {"value_text": voy_value, "priority": 1.0},
            "Proxima Centauri": {
                "value_text": f"{proxima_ld:,.0f} light-days",
                "priority": 0.9,
            },
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={"Proxima Centauri": float(PROXIMA_RADIUS)})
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
            # Light pulse: expands to the ring in one simulated day,
            # then thins into the ring and parks inside the Sun.
            if f_idx <= arrival_idx:
                r = max(float(pulse_r_units[f_idx]), 0.001)
                tube = PULSE_TUBE_RADIUS
            elif f_idx <= arrival_idx + FADE_FRAMES:
                k = (f_idx - arrival_idx) / FADE_FRAMES
                r = ring_units * (1.0 - 0.012 * k)
                tube = PULSE_TUBE_RADIUS * (1.0 - k) + 0.004 * k
            else:
                r, tube = 0.001, 0.004
            update_trail_ribbon(
                pulse_obj,
                points_xyz=_circle_points(r),
                radius=tube,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            # Scale line: grows from the Sun to Proxima across the
            # pull-back, then holds.
            frac = _smoothstep(
                (t_sec - SCALE_LINE_START_SEC) / (SCALE_LINE_FULL_SEC - SCALE_LINE_START_SEC)
            )
            end = proxima_pos * max(frac, 1e-4)
            update_trail_ribbon(
                scale_line_obj,
                points_xyz=np.array(
                    [[0.0, 0.0, 0.0], [float(end[0]), float(end[1]), float(end[2])]]
                ),
                radius=0.03,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render light_day scene in Blender.")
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

    anchors_path = render_light_day_scene(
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
