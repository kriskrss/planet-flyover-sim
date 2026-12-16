"""Blender scene builder for the kepler_orbit template (Sixteen Years Around Nothing).

One continuous shot. S2 is a bright point of light running a long
thin Kepler ellipse. Its coral trail draws behind it from the baked
half-day samples, over a faint silver ring that traces the full
ellipse. At the focus of the ellipse sits a small silver marker ring
with four ticks. The ticks stop short of the centre and nothing is
drawn at the centre itself: the point S2 circles is empty. The
camera opens wide on the whole ellipse, pushes in and rides with S2
through both pericenter whips, and eases back out to the full
ellipse for the closing readout. Every position comes from
truth_frames.npz (the kepler_orbit bake); the template only draws.

The Halley variant (bake keys sun_at_focus and
reference_ring_scene_xyz) draws the Sun at the focus in place of
the empty marker, adds the faint cyan reference ring the bake
declares (Neptune's orbit), and takes the body name, the disc
radii and the label format from the bake, so one template carries
both films.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.truth_keys import load_orbiting_body_truth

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
# declared scale map.
STAR_RADIUS = 0.24
TRAIL_RADIUS = 0.05
RING_RADIUS = 0.02
TRAIL_POINT_CAP = 1500
MARKER_RING_MAJOR = 1.5
MARKER_RING_MINOR = 0.035
MARKER_TICK_INNER = 0.78
MARKER_TICK_OUTER = 1.22
SILVER = "#F4F7FA"
REFERENCE_CYAN = "#4CC9F0"


def _format_dist_au(dist: float) -> str:
    """Format a label distance, keeping small distances honest.

    S2 never comes below 100 AU, so its labels are unchanged; a body
    that dives under 1 AU (Halley at 0.59 AU) needs the decimals so
    the label never rounds a close pass up to a whole AU.
    """
    if dist < 10.0:
        return f"{dist:.2f} AU"
    if dist < 100.0:
        return f"{dist:.1f} AU"
    return f"{dist:,.0f} AU"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _build_focus_marker(scene: Any) -> None:
    """Ring and four ticks around the focus, leaving the centre empty."""
    import bpy

    mat = make_emissive_material("FocusMarker", SILVER, strength=2.2)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=MARKER_RING_MAJOR,
        minor_radius=MARKER_RING_MINOR,
        major_segments=64,
        minor_segments=8,
        location=(0.0, 0.0, 0.0),
    )
    ring = bpy.context.active_object
    ring.name = "FocusRing"
    ring.data.materials.append(mat)

    tick_len = MARKER_TICK_OUTER - MARKER_TICK_INNER
    tick_mid = 0.5 * (MARKER_TICK_INNER + MARKER_TICK_OUTER)
    for name, loc, scale in (
        ("FocusTickPX", (tick_mid, 0.0, 0.0), (tick_len, 0.07, 0.07)),
        ("FocusTickNX", (-tick_mid, 0.0, 0.0), (tick_len, 0.07, 0.07)),
        ("FocusTickPY", (0.0, tick_mid, 0.0), (0.07, tick_len, 0.07)),
        ("FocusTickNY", (0.0, -tick_mid, 0.0), (0.07, tick_len, 0.07)),
    ):
        bpy.ops.mesh.primitive_cube_add(location=loc)
        tick = bpy.context.active_object
        tick.name = name
        tick.scale = (scale[0] * 0.5, scale[1] * 0.5, scale[2] * 0.5)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        tick.data.materials.append(mat)


def render_kepler_orbit_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the kepler_orbit scene from baked truth and render PNG frames."""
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
        resolved = load_orbiting_body_truth(truth)
        star_scene = resolved["star_scene_xyz"]
        dense_star_scene = resolved["dense_star_scene_xyz"]
        dense_t_yr = resolved["dense_t_yr"]
        t_yr = resolved["t_yr"]
        dist_au = resolved["dist_au_frame"]
        ellipse_scene = resolved["ellipse_scene_xyz"]
        body_name = str(resolved["body_name"])
        sun_at_focus = bool(resolved["sun_at_focus"])
        sun_radius = float(resolved["sun_radius_units"])
        star_radius = float(resolved["star_radius_units"])
        ref_ring_scene = resolved["reference_ring_scene_xyz"]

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

    # The orbiting body: one bright point of light. Emissive only, so
    # the fog glow blooms on the body and nowhere else.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=star_radius,
        location=tuple(star_scene[0]),
    )
    star_obj = bpy.context.active_object
    star_obj.name = body_name
    for poly in star_obj.data.polygons:
        poly.use_smooth = True
    star_obj.data.materials.append(
        make_emissive_material("KeplerStar", PALETTE_HEX["core_gold"], strength=6.0)
    )

    if sun_at_focus:
        # The Sun sits at the focus: a gold emissive sphere, sized
        # in the bake so the orbiting body still clears it at
        # pericenter. No focus marker is drawn for this variant.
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
    else:
        _build_focus_marker(scene)

    # Faint full ellipse under the trail: one full orbit of dense
    # samples, closed back to its start point.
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

    # Faint reference circle (Halley variant): the bake declares the
    # ring points, centred on the focus at the reference distance.
    if ref_ring_scene is not None and len(ref_ring_scene) >= 8:
        build_tapered_trail_ribbon(
            name="ReferenceRing",
            points_xyz=_subsample(ref_ring_scene, 3000),
            radius=RING_RADIUS,
            color_hex=REFERENCE_CYAN,
            head_strength=0.45,
            tail_strength=0.45,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The bright trail the body draws behind itself, rebuilt per rendered
    # frame from the dense truth samples up to that frame's timestamp.
    trail_obj = build_tapered_trail_ribbon(
        name="KeplerTrail",
        points_xyz=dense_star_scene[:2],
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
        star_obj.location = tuple(star_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        dist = float(dist_au[f_idx])
        value_text = _format_dist_au(dist)
        pts_map = {body_name: star_scene[f_idx]}
        meta_map = {body_name: {"value_text": value_text, "priority": 1.0}}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={body_name: float(star_radius)})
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
            k = max(2, min(k, len(dense_star_scene)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_star_scene[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.30,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render kepler_orbit scene in Blender.")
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

    anchors_path = render_kepler_orbit_scene(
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
