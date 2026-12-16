"""Blender scene builder for the clipper_detour template (Europa Clipper).

One continuous shot from above the ecliptic. The Sun sits at the
origin; Earth, Mars and Jupiter run their true DE421 paths for the
5.5 years from launch (14 Oct 2024) to Jupiter arrival (Apr 2030),
with their true orbit rings drawn faint underneath. Europa Clipper
flies three Lambert legs: Earth to Mars, Mars back to Earth, then
Earth out to Jupiter, with the bright trail marking the path already
flown. Every position comes from truth_frames.npz (the
clipper_detour bake); the template only draws. Disc sizes are set
for visibility and disclosed in SCRIPT.md.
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

TRAIL_RADIUS = 0.055
RING_RADIUS = 0.022
TRAIL_POINT_CAP = 1500
SILVER = "#F4F7FA"
EARTH_BLUE = "#8FB8E8"
MARS_RUST = "#E07A52"
JUPITER_CREAM = "#E8D9B0"
CLIPPER_WHITE = "#FFFFFF"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _make_body(name: str, radius: float, color_hex: str, strength: float, location: Any) -> Any:
    """Create one smooth emissive sphere body at location."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=float(radius),
        location=tuple(float(v) for v in location),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(make_emissive_material(f"{name}Mat", color_hex, strength=strength))
    return obj


def render_clipper_detour_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the clipper_detour scene from baked truth and render PNG frames."""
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
        body_scene = truth["body_xyz"].astype(np.float64)
        dense_clipper = truth["dense_clipper_scene_xyz"].astype(np.float64)
        dense_t_yr = truth["dense_t_yr"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        date_text = [str(d) for d in truth["date_text_frame"]]
        earth_orbit = truth["earth_orbit_scene_xyz"].astype(np.float64)
        mars_orbit = truth["mars_orbit_scene_xyz"].astype(np.float64)
        jupiter_orbit = truth["jupiter_orbit_scene_xyz"].astype(np.float64)
        dist_sun = truth["dist_sun_au_frame"].astype(np.float64)
        earth_dist = truth["earth_dist_au_frame"].astype(np.float64)
        mars_dist = truth["mars_dist_au_frame"].astype(np.float64)
        jupiter_dist = truth["jupiter_dist_au_frame"].astype(np.float64)
        radii = {
            name: float(r)
            for name, r in zip(body_names, truth["body_radius_units"].astype(np.float64))
        }

    sun_i = body_names.index("Sun")
    earth_i = body_names.index("Earth")
    mars_i = body_names.index("Mars")
    jupiter_i = body_names.index("Jupiter")
    clipper_i = body_names.index("Europa Clipper")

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

    sun_obj = _make_body("Sun", radii["Sun"], PALETTE_HEX["core_gold"], 6.0, body_scene[0, sun_i])
    earth_obj = _make_body("Earth", radii["Earth"], EARTH_BLUE, 3.2, body_scene[0, earth_i])
    mars_obj = _make_body("Mars", radii["Mars"], MARS_RUST, 3.2, body_scene[0, mars_i])
    jupiter_obj = _make_body("Jupiter", radii["Jupiter"], JUPITER_CREAM, 3.2, body_scene[0, jupiter_i])
    clipper_obj = _make_body("Europa Clipper", radii["Europa Clipper"], CLIPPER_WHITE, 6.0, body_scene[0, clipper_i])

    for name, orbit, color in (
        ("EarthOrbit", earth_orbit, SILVER),
        ("MarsOrbit", mars_orbit, MARS_RUST),
        ("JupiterOrbit", jupiter_orbit, JUPITER_CREAM),
    ):
        ring_pts = np.vstack([orbit, orbit[0]])
        build_tapered_trail_ribbon(
            name=name,
            points_xyz=_subsample(ring_pts, 1200),
            radius=RING_RADIUS,
            color_hex=color,
            tail_alpha=0.55,
            radial_segments=8,
            taper_tail_ratio=0.30,
            smooth_subdivisions=1,
        )

    trail_obj = build_tapered_trail_ribbon(
        name="ClipperTrail",
        points_xyz=_subsample(dense_clipper[:2], TRAIL_POINT_CAP),
        radius=TRAIL_RADIUS,
        color_hex=CLIPPER_WHITE,
        tail_alpha=0.55,
        radial_segments=8,
        taper_tail_ratio=0.30,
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
        sun_obj.location = tuple(body_scene[f_idx, sun_i])
        earth_obj.location = tuple(body_scene[f_idx, earth_i])
        mars_obj.location = tuple(body_scene[f_idx, mars_i])
        jupiter_obj.location = tuple(body_scene[f_idx, jupiter_i])
        clipper_obj.location = tuple(body_scene[f_idx, clipper_i])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, Any] = {
            "Europa Clipper": body_scene[f_idx, clipper_i],
            "Earth": body_scene[f_idx, earth_i],
            "Mars": body_scene[f_idx, mars_i],
            "Jupiter": body_scene[f_idx, jupiter_i],
            "Sun": body_scene[f_idx, sun_i],
        }
        meta_map: dict[str, Any] = {
            "Europa Clipper": {"value_text": date_text[f_idx], "priority": 1.0},
            "Earth": {"value_text": f"{float(earth_dist[f_idx]):.2f} AU", "priority": 0.7},
            "Mars": {"value_text": f"{float(mars_dist[f_idx]):.2f} AU", "priority": 0.9},
            "Jupiter": {"value_text": f"{float(jupiter_dist[f_idx]):.2f} AU", "priority": 0.8},
            "Sun": {"value_text": f"{float(dist_sun[f_idx]):.2f} AU", "priority": 0.8},
        }
        radii_map: dict[str, float] = {
            "Europa Clipper": radii["Europa Clipper"],
            "Earth": radii["Earth"],
            "Mars": radii["Mars"],
            "Jupiter": radii["Jupiter"],
            "Sun": radii["Sun"],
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
            # dense_t_yr counts years since launch, so the lookup
            # needs the frame's time since launch, not its absolute year.
            t_rel = float(t_yr[f_idx]) - float(t_yr[0])
            k = int(np.searchsorted(dense_t_yr, t_rel, side="right"))
            k = max(2, min(k, len(dense_clipper)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_clipper[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.30,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render clipper_detour scene in Blender.")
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

    anchors_path = render_clipper_detour_scene(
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
