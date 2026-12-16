"""Blender scene builder for the great_red_spot template.

A measurement chart in Jupiter's cloud bands. Horizontal cream,
tan and brown band strips fill the frame. The Great Red Spot is a
red oval at one declared scale, 1 scene unit per 5,000 km. It
shrinks from its 1879 width of 41,000 km to the 2014 Hubble width
of 16,500 km inside a faint ghost ring that holds the 1879
outline, then runs one 90-day oscillation between 14,233 km and
12,881 km, then holds while a thin cross-section slab states the
Juno depth of 300 to 500 km. Three Earth outlines at the same
scale sit under the bands for the whole film. Every width comes
from truth_frames.npz; the template only draws.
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

# Band strips, top (small scene_x) to bottom: (x_top, x_bottom, hex, strength)
BANDS = (
    (-6.4, -4.9, "#C9A877", 0.55),
    (-4.9, -3.9, "#E8DCC2", 0.62),
    (-3.9, -2.9, "#B98A5E", 0.58),
    (-2.9, -2.2, "#EFE3C8", 0.66),
    (-2.2, -0.1, "#D9BE96", 0.60),   # the hollow the spot sits in
    (-0.1, 0.7, "#A87B52", 0.56),
    (0.7, 1.6, "#E4D3B2", 0.62),
)
BAND_HALF_WIDTH = 5.1
SPOT_COLOR = "#C1442E"
SPOT_CORE_COLOR = "#8F2D1E"
COLLAR_COLOR = "#E07856"
GHOST_COLOR = "#F4F7FA"
EARTH_COLOR = "#5FA8E8"
SLAB_COLOR = "#C1442E"
WHITE_OVAL_COLOR = "#F2EAD8"


def _flat_quad(name: str, x0: float, x1: float, y0: float, y1: float,
               z: float, material: Any, wave: float = 0.0) -> Any:
    """Flat quad in the chart plane, optional wavy long edges."""
    import bpy

    segments = 48
    verts: list[tuple[float, float, float]] = []
    for x_edge, phase in ((x0, 0.0), (x1, 0.0)):
        for i in range(segments + 1):
            y = y0 + (y1 - y0) * i / segments
            wobble = wave * np.sin(2.2 * y + phase) + 0.4 * wave * np.sin(5.1 * y + phase)
            verts.append((x_edge + float(wobble), y, z))
    faces = []
    for i in range(segments):
        faces.append((i, i + 1, segments + 1 + i + 1, segments + 1 + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def _disc(name: str, radius: float, color: str, strength: float,
          location: tuple[float, float, float]) -> Any:
    """Flattened emissive sphere used as an oval/disc body."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=24, radius=float(radius), location=location
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(make_emissive_material(f"Mat_{name}", color, strength=strength))
    return obj


def _ring_points(centre: np.ndarray, rx: float, ry: float, z: float,
                 n: int = 128) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n + 1)
    return np.column_stack(
        (centre[0] + rx * np.cos(ang), centre[1] + ry * np.sin(ang),
         np.full(n + 1, z))
    )


def render_great_red_spot_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the great_red_spot scene from baked truth and render PNG frames."""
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
        width_km = truth["width_km_frame"].astype(np.float64)
        height_km = truth["height_km_frame"].astype(np.float64)
        depth_reveal = truth["depth_reveal_frame"].astype(np.float64)
        oval_centre = truth["oval_centre_xyz"].astype(np.float64)
        km_per_unit = float(truth["km_per_unit"])
        earth_diam_units = float(truth["earth_diameter_km"]) / km_per_unit
        earth_row_x = float(truth["earth_row_x"])
        depth_slab_x = float(truth["depth_slab_x"])
        width_1879_units = float(truth["width_1879_km"]) / km_per_unit

    bg_path = truth_path.parent / "bg_stars_hyg.npz"
    if not bg_path.exists():
        bg_path = out_dir / "bg_stars_hyg.npz"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.55, size=0.68)

    if bg_path.exists():
        with np.load(bg_path, allow_pickle=False) as bg:
            bg_xyz = bg["scene_xyz"].astype(np.float32)
            bg_mag = bg["mag"].astype(np.float64)
            bg_ci = bg["ci"].astype(np.float64)
        if len(bg_xyz) > 0:
            bg_attrs = starfield_attributes_from_hyg(
                bg_xyz, bg_mag, bg_ci, mag_limit=9.5,
                min_radius=0.55, max_radius=1.15,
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

    # Jupiter's bands.
    for idx, (x0, x1, color, strength) in enumerate(BANDS):
        mat = make_emissive_material(f"Band{idx}", color, strength=strength)
        _flat_quad(f"Band{idx}", x0, x1 + 0.09, -BAND_HALF_WIDTH, BAND_HALF_WIDTH,
                   0.0, mat, wave=0.05)

    # Small white ovals and turbulent wake blobs, static furniture.
    for idx, (x, y, rx, ry) in enumerate((
        (-3.35, -3.4, 0.32, 0.62), (-3.35, 2.9, 0.28, 0.55),
        (1.15, -2.6, 0.30, 0.58), (1.15, 3.5, 0.26, 0.5),
        (-2.55, -4.15, 0.34, 0.5), (-2.35, 4.2, 0.3, 0.46),
    )):
        blob = _disc(f"WhiteOval{idx}", 1.0, WHITE_OVAL_COLOR, 0.75, (x, y, 0.03))
        blob.scale = (rx, ry, 0.05)

    # Ghost ring: the 1879 outline, held for the whole film.
    ghost_rx = 15000.0 / km_per_unit / 2.0
    build_tapered_trail_ribbon(
        name="Ghost1879",
        points_xyz=_ring_points(oval_centre, ghost_rx, width_1879_units / 2.0, 0.06),
        radius=0.022, color_hex=GHOST_COLOR,
        head_strength=0.85, tail_strength=0.85, tail_alpha=0.75,
        radial_segments=6, taper_tail_ratio=1.0, smooth_subdivisions=0,
    )

    # The spot: collar disc, main oval, darker core. Unit spheres
    # scaled per frame from the baked width and height.
    collar = _disc("SpotCollar", 1.0, COLLAR_COLOR, 0.95,
                   (float(oval_centre[0]), 0.0, 0.05))
    spot = _disc("GreatRedSpot", 1.0, SPOT_COLOR, 1.05,
                 (float(oval_centre[0]), 0.0, 0.09))
    core = _disc("SpotCore", 1.0, SPOT_CORE_COLOR, 0.95,
                 (float(oval_centre[0]), 0.0, 0.13))

    # Three Earth outlines at the same scale, under the bands.
    earth_r = earth_diam_units / 2.0
    earth_centres_y = (-earth_diam_units - 0.18, 0.0, earth_diam_units + 0.18)
    for idx, cy in enumerate(earth_centres_y):
        build_tapered_trail_ribbon(
            name=f"EarthOutline{idx}",
            points_xyz=_ring_points(
                np.array([earth_row_x, cy, 0.0]), earth_r, earth_r, 0.04
            ),
            radius=0.03, color_hex=EARTH_COLOR,
            head_strength=1.1, tail_strength=1.1, tail_alpha=0.95,
            radial_segments=6, taper_tail_ratio=1.0, smooth_subdivisions=0,
        )
        fill = _disc(f"EarthFill{idx}", 1.0, "#1D3E5E", 0.55,
                     (earth_row_x, cy, 0.02))
        fill.scale = (earth_r * 0.97, earth_r * 0.97, 0.04)

    # Depth cross-section slab, revealed in the last phase. Width
    # is the final spot width at chart scale; thickness is the
    # 500 km upper depth exaggerated sixfold (disclosed).
    slab_half_w = (13557.0 / km_per_unit) / 2.0
    slab_thick = (500.0 / km_per_unit) * 6.0
    slab_mat = make_emissive_material("DepthSlab", SLAB_COLOR, strength=1.0)
    slab = _flat_quad(
        "DepthSlab", 0.0, slab_thick,
        -slab_half_w, slab_half_w, 0.04, slab_mat,
    )
    slab.location = (depth_slab_x, 0.0, 0.0)
    # Cloud-top line over the slab.
    cloud_line = build_tapered_trail_ribbon(
        name="CloudTopLine",
        points_xyz=np.array([
            [depth_slab_x - 0.12, -slab_half_w - 0.5, 0.04],
            [depth_slab_x - 0.12, slab_half_w + 0.5, 0.04],
        ]),
        radius=0.025, color_hex=GHOST_COLOR,
        head_strength=0.9, tail_strength=0.9, tail_alpha=0.9,
        radial_segments=6, taper_tail_ratio=1.0, smooth_subdivisions=0,
    )

    cam = create_camera(
        scene, clip_start=0.05, clip_end=5000.0,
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
    earth_anchor = np.array([earth_row_x, 0.0, 0.0], dtype=np.float64)

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        ry = float(width_km[f_idx]) / km_per_unit / 2.0
        rx = float(height_km[f_idx]) / km_per_unit / 2.0
        collar.scale = (rx * 1.09, ry * 1.06, 0.05)
        spot.scale = (rx, ry, 0.07)
        core.scale = (rx * 0.52, ry * 0.55, 0.05)
        reveal = float(depth_reveal[f_idx])
        slab.hide_render = reveal <= 0.0
        cloud_line.hide_render = reveal <= 0.0
        slab.scale = (max(reveal, 0.001), 1.0, 1.0)

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"],
                          up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(
            scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"])
        )
        update_scene_frame(scene, f_idx)

        pts_map = {
            "Great Red Spot": oval_centre,
            "Earth": earth_anchor,
        }
        meta_map = {
            "Great Red Spot": {
                "value_text": f"{float(width_km[f_idx]):,.0f} KM WIDE",
                "priority": 2.0,
            },
            "Earth": {"value_text": "EARTH, SAME SCALE", "priority": 1.0},
        }
        proj = project_world_points(
            scene, cam, pts_map, extra_meta=meta_map,
            radii_world={"Great Red Spot": float(max(rx, 0.2)),
                         "Earth": float(earth_r)},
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
    parser = argparse.ArgumentParser(description="Render great_red_spot scene in Blender.")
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

    anchors_path = render_great_red_spot_scene(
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
