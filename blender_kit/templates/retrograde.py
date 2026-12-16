"""Render the retrograde scene in Blender (EEVEE).

One continuous shot in two phases. The camera opens on the true
top-down view: the Sun, the Earth's orbit and Mars's orbit, both
planets travelling the same way around, and a cyan sight line drawn
from the Earth through Mars to the marker where that line meets the
star band. The marker slides along the band as the view from the
Earth changes; when the Earth overtakes Mars on the inside track,
the marker slows, stops, and slides backward. The camera then
settles on the band for the sky view while the marker draws its
apparent path across the band and turns at the two station points,
which stay marked with mint dots. Every position comes from
truth_frames.npz (the retrograde bake); the template only draws.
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

# Disc sizes are set for visibility and disclosed in SCRIPT.md; the
# geometry itself comes from the bake's declared scale map.
SUN_RADIUS = 0.7
EARTH_RADIUS = 0.30
MARS_RADIUS = 0.24
MARKER_RADIUS = 0.17
STATION_RADIUS = 0.13
TRAIL_RADIUS = 0.045
SIGHT_RADIUS = 0.02
RING_TUBE_RADIUS = 0.010
BAND_TUBE_RADIUS = 0.028
TRAIL_POINT_CAP = 1600
EARTH_RING_COLOR = "#7FB2E5"
MARS_RING_COLOR = "#C9CDD4"
BAND_RING_COLOR = "#D8DEE8"
MARKER_COLOR = "#F7A072"
STATION_COLOR = "#A8E6CF"
BAND_LATITUDES_DEG = (-15.0, 0.0, 15.0)


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    stride = int(np.ceil(len(pts) / float(max_points)))
    out = pts[::stride]
    if not np.array_equal(out[-1], pts[-1]):
        out = np.vstack([out, pts[-1]])
    return out


def _circle_points(radius_xy: float, z: float, n: int = 160) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.stack(
        [radius_xy * np.cos(ang), radius_xy * np.sin(ang), np.full(n, z)], axis=1
    )
    return np.vstack([pts, pts[0]])


def _sphere(name: str, radius: float, color_hex: str, strength: float, location):
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=16, radius=radius, location=tuple(location)
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(
        make_emissive_material(f"{name}_Mat", color_hex, strength=strength)
    )
    return obj


def render_retrograde_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the retrograde scene from baked truth and render PNG frames."""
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
        earth_scene = truth["earth_scene_xyz"].astype(np.float64)
        mars_scene = truth["mars_scene_xyz"].astype(np.float64)
        marker_scene = truth["marker_scene_xyz"].astype(np.float64)
        dense_earth_scene = truth["dense_earth_scene_xyz"].astype(np.float64)
        dense_mars_scene = truth["dense_mars_scene_xyz"].astype(np.float64)
        dense_marker_scene = truth["dense_marker_scene_xyz"].astype(np.float64)
        dense_t_yr = truth["dense_t_yr"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        earth_sun_au = truth["earth_sun_dist_au_frame"].astype(np.float64)
        mars_earth_au = truth["mars_earth_dist_au_frame"].astype(np.float64)
        station1_frame = int(truth["station1_frame"])
        station2_frame = int(truth["station2_frame"])
        station1_marker = truth["station1_marker_scene"].astype(np.float64)
        station2_marker = truth["station2_marker_scene"].astype(np.float64)
        station1_text = str(truth["station1_date_text"])
        station2_text = str(truth["station2_date_text"])
        band_radius = float(truth["band_radius_units"])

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
        "Sun", radius=SUN_RADIUS, location=(0.0, 0.0, 0.0), segments=48, rings=24
    )
    light_data = bpy.data.lights.new(name="SunLight", type="POINT")
    light_data.energy = 70000.0
    # The light sits inside the Sun sphere; with shadows on, the sphere
    # would shade every planet in the scene (gravity_grid precedent).
    light_data.use_shadow = False
    light_obj = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = sun_obj
    light_obj.location = (0.0, 0.0, 0.0)

    earth_obj = make_hero_planet(
        "Earth",
        radius=EARTH_RADIUS,
        location=tuple(earth_scene[0]),
        segments=40,
        rings=24,
    )
    mars_obj = make_hero_planet(
        "Mars",
        radius=MARS_RADIUS,
        location=tuple(mars_scene[0]),
        segments=40,
        rings=24,
    )

    # Faint rings along each planet's orbit: one full period of dense
    # samples, closed back to its start point.
    dense_days = (dense_t_yr - dense_t_yr[0]) * 365.25
    for name, dense, period_days, color in (
        ("EarthOrbit", dense_earth_scene, 365.25, EARTH_RING_COLOR),
        ("MarsOrbit", dense_mars_scene, 686.98, MARS_RING_COLOR),
    ):
        ring_pts = dense[dense_days <= period_days + 0.26]
        if len(ring_pts) >= 8:
            ring_closed = np.vstack([ring_pts, ring_pts[0]])
            build_tapered_trail_ribbon(
                name=name,
                points_xyz=ring_closed,
                radius=RING_TUBE_RADIUS,
                color_hex=color,
                head_strength=0.7,
                tail_strength=0.7,
                tail_alpha=0.4,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=2,
            )

    # Reference rings of the star band: circles on the band sphere at
    # three heights, so the marker's height against the band reads.
    for lat_deg in BAND_LATITUDES_DEG:
        lat = np.radians(lat_deg)
        build_tapered_trail_ribbon(
            name=f"BandRing{int(lat_deg):+d}",
            points_xyz=_circle_points(
                band_radius * float(np.cos(lat)), band_radius * float(np.sin(lat))
            ),
            radius=BAND_TUBE_RADIUS,
            color_hex=BAND_RING_COLOR,
            head_strength=0.55,
            tail_strength=0.55,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=2,
        )

    # The sight line from the Earth through Mars to the marker,
    # rebuilt per rendered frame. The three points are collinear by
    # construction, so no smoothing is applied.
    sight_obj = build_tapered_trail_ribbon(
        name="SightLine",
        points_xyz=np.stack([earth_scene[0], mars_scene[0], marker_scene[0]]),
        radius=SIGHT_RADIUS,
        color_hex=PALETTE_HEX["cyan_wave"],
        head_strength=1.6,
        tail_strength=1.6,
        tail_alpha=0.55,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )

    # The marker's apparent path along the band, drawn from the dense
    # truth samples up to each rendered frame's timestamp.
    trail_obj = build_tapered_trail_ribbon(
        name="ApparentPath",
        points_xyz=dense_marker_scene[:2],
        radius=TRAIL_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=2.4,
        tail_strength=0.95,
        tail_alpha=0.6,
        radial_segments=8,
        taper_tail_ratio=0.35,
        smooth_subdivisions=1,
    )

    marker_obj = _sphere(
        "ApparentMarker", MARKER_RADIUS, MARKER_COLOR, 6.0, marker_scene[0]
    )
    station1_obj = _sphere(
        "Station1Dot", STATION_RADIUS, STATION_COLOR, 3.0, station1_marker
    )
    station2_obj = _sphere(
        "Station2Dot", STATION_RADIUS, STATION_COLOR, 3.0, station2_marker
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
        earth_obj.location = tuple(earth_scene[f_idx])
        mars_obj.location = tuple(mars_scene[f_idx])
        marker_obj.location = tuple(marker_scene[f_idx])
        s1 = 1.0 if f_idx >= station1_frame else 0.0001
        s2 = 1.0 if f_idx >= station2_frame else 0.0001
        station1_obj.scale = (s1, s1, s1)
        station2_obj.scale = (s2, s2, s2)

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {
            "Earth": earth_scene[f_idx],
            "Mars": mars_scene[f_idx],
        }
        meta_map = {
            "Earth": {
                "value_text": f"{float(earth_sun_au[f_idx]):.2f} AU",
                "priority": 1.5,
            },
            "Mars": {
                "value_text": f"{float(mars_earth_au[f_idx]):.2f} AU",
                "priority": 2.0,
            },
        }
        if f_idx >= station1_frame:
            pts_map["Station 1"] = station1_marker
            meta_map["Station 1"] = {"value_text": station1_text, "priority": 1.0}
        if f_idx >= station2_frame:
            pts_map["Station 2"] = station2_marker
            meta_map["Station 2"] = {"value_text": station2_text, "priority": 1.0}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={"Earth": float(EARTH_RADIUS), "Mars": float(MARS_RADIUS)})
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
                sight_obj,
                points_xyz=np.stack(
                    [earth_scene[f_idx], mars_scene[f_idx], marker_scene[f_idx]]
                ),
                radius=SIGHT_RADIUS,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=0,
            )
            k = int(np.searchsorted(dense_t_yr, float(t_yr[f_idx]), side="right"))
            k = max(2, min(k, len(dense_marker_scene)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_marker_scene[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.35,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render retrograde scene in Blender.")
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

    anchors_path = render_retrograde_scene(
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
