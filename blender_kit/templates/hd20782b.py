"""Blender scene builder for the hd20782b template (The Planet That Dives Like a Comet).

One continuous top-down shot. The star HD 20782 sits at the focus
of the planet's drawn orbit, and the camera holds on the ellipse
centre so the whole stretched orbit stays in frame. HD 20782 b runs
two full orbits: it coasts slowly out at 2.70 AU, falls inward, and
whips around the star at 0.06 AU in days. Three dashed cyan circles
centred on the star mark the orbit distances of Mercury, Earth and
Mars. The drawn ellipse is the true orbit (eccentricity 0.956) at
the bake's declared linear scale; every position comes from
truth_frames.npz (the hd20782b bake). The template only draws.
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

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the orbit geometry itself comes from the bake's
# declared display mapping.
TRAIL_RADIUS = 0.06
RING_RADIUS = 0.02
DASH_RADIUS = 0.04
TRAIL_POINT_CAP = 1500
SILVER = "#F4F7FA"
PLANET_AMBER = "#FFB27D"
REF_CYAN = "#6FE3FF"
DASH_COUNT = 44
DASH_FRACTION = 0.52


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _build_dashed_circle(name: str, radius_units: float) -> None:
    """Draw one dashed reference circle around the star at the origin.

    Each dash is a short ribbon arc; the gaps between dashes are
    what make the circle read as a reference overlay rather than
    another orbit.
    """
    step = 2.0 * np.pi / DASH_COUNT
    for k in range(DASH_COUNT):
        a0 = k * step
        a1 = a0 + step * DASH_FRACTION
        ang = np.linspace(a0, a1, 4)
        pts = np.stack(
            [
                radius_units * np.cos(ang),
                radius_units * np.sin(ang),
                np.zeros_like(ang),
            ],
            axis=1,
        )
        build_tapered_trail_ribbon(
            name=f"{name}Dash{k}",
            points_xyz=pts,
            radius=DASH_RADIUS,
            color_hex=REF_CYAN,
            head_strength=0.85,
            tail_strength=0.85,
            tail_alpha=0.55,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )


def render_hd20782b_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the hd20782b scene from baked truth and render PNG frames."""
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
        dist_au = truth["dist_au_frame"].astype(np.float64)
        ellipse_scene = truth["ellipse_scene_xyz"].astype(np.float64)
        body_name = str(truth["kepler_names"][0])
        sun_radius = float(truth["sun_radius_units"])
        body_radius = float(truth["star_radius_units"])
        ref_names = [str(n) for n in truth["ref_circle_names"]]
        ref_radii_au = truth["ref_circle_radii_au"].astype(np.float64)
        ref_radii_units = truth["ref_circle_radii_units"].astype(np.float64)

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

    # The star at the focus: a gold emissive sphere.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=sun_radius,
        location=(0.0, 0.0, 0.0),
    )
    sun_obj = bpy.context.active_object
    sun_obj.name = "HD 20782"
    for poly in sun_obj.data.polygons:
        poly.use_smooth = True
    sun_obj.data.materials.append(
        make_emissive_material("FocusStar", PALETTE_HEX["core_gold"], strength=6.0)
    )

    # The planet: one warm amber point of light on the orbit.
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
        make_emissive_material("DivingPlanet", PLANET_AMBER, strength=5.0)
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

    # Dashed cyan reference circles at the Mercury, Earth and Mars
    # orbit distances, centred on the star.
    for i, r_units in enumerate(ref_radii_units):
        _build_dashed_circle(f"RefCircle{i}", float(r_units))

    # The bright trail the planet draws behind itself, rebuilt per frame.
    trail_obj = build_tapered_trail_ribbon(
        name="PlanetTrail",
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

        pts_map: dict[str, Any] = {
            body_name: body_scene[f_idx],
            "HD 20782": np.zeros(3, dtype=np.float64),
        }
        meta_map: dict[str, Any] = {
            body_name: {"value_text": f"{float(dist_au[f_idx]):.2f} AU", "priority": 1.0},
            "HD 20782": {"priority": 0.8},
        }
        radii_map: dict[str, float] = {
            body_name: float(body_radius),
            "HD 20782": float(sun_radius),
        }
        for i, name in enumerate(ref_names):
            label = f"{name.upper()} ORBIT"
            pts_map[label] = np.array(
                [0.0, float(ref_radii_units[i]), 0.0], dtype=np.float64
            )
            meta_map[label] = {
                "value_text": f"{float(ref_radii_au[i]):.2f} AU",
                "priority": 0.6,
            }
            # No disc radius for the reference points: they are marks
            # on a dashed ring, not bodies, and a disc obstacle at the
            # ring's top point sits inside the docked label column,
            # where the solver's disc repulsion pushes the ring label
            # and the star label into each other (Gate B2, frame 0).
            radii_map[label] = 0.0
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
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render hd20782b scene in Blender.")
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

    anchors_path = render_hd20782b_scene(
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
