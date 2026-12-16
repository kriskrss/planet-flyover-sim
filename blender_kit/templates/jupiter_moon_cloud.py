"""Blender scene builder for the jupiter_moon_cloud template (Jupiter's Two-Way Moon Cloud).

One continuous fifteen-fold pull-back, top-down on Jupiter's
equatorial plane. The camera opens close on Jupiter's eight inner
regular moons gliding counterclockwise in a flat cyan disc, then
pulls back to 28 million km while the outer irregular moons' tilted
coral orbit trails fade in around them: a thick spherical swarm,
most of it running clockwise. Every position comes from
truth_frames.npz (the jupiter_moon_cloud bake, NASA/JPL pinned
satellite catalogue). The template only draws.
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
# declared display mapping (1 unit per 1,000,000 km).
INNER_TRAIL_RADIUS = 0.008
OUTER_TRAIL_RADIUS = 0.03
REF_CYAN = "#6FE3FF"
JUPITER_TAN = "#E0A860"
OUTER_TRAIL_STRENGTH = 0.9
INNER_TRAIL_STRENGTH = 0.9
MARKER_STRENGTH = 3.0
JUPITER_STRENGTH = 1.5
# The outer trails fade in with camera distance (smoothstep of the
# camera distance between these two values, in scene units).
FADE_DIST_START = 7.0
FADE_DIST_END = 25.0
FAMILY_HEADS = ("Himalia", "Ananke", "Carme", "Pasiphae")
GALILEAN_NAMES = ("Io", "Europa", "Ganymede", "Callisto")


def _fade_for_dist(dist: float) -> float:
    """Smoothstep fade of the outer swarm trails with camera distance."""
    u = (float(dist) - FADE_DIST_START) / (FADE_DIST_END - FADE_DIST_START)
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _emission_node(mat: Any) -> Any:
    """The single Emission node of a pure-emission material."""
    for node in mat.node_tree.nodes:
        if node.type == "EMISSION":
            return node
    raise ValueError(f"material {mat.name} has no Emission node")


def render_jupiter_moon_cloud_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the jupiter_moon_cloud scene from baked truth and render PNG frames."""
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
        moon_a_km = truth["moon_a_km"].astype(np.float64)
        moon_radius = truth["moon_radius_units"].astype(np.float64)
        moon_presence = truth["moon_presence_frame"]
        jupiter_radius = float(truth["jupiter_radius_units"])
        jupiter_presence = truth["jupiter_presence_frame"]
        camera_dist = truth["camera_dist_frame"].astype(np.float64)
        count_regular = int(truth["count_regular"])

    n_moons = len(moon_names)
    regular_idx = [i for i, g in enumerate(moon_groups) if g == "regular"]
    irregular_idx = [i for i, g in enumerate(moon_groups) if g != "regular"]
    family_idx = [moon_names.index(name) for name in FAMILY_HEADS]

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

    # Jupiter at the origin: a warm tan emissive disc.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=jupiter_radius,
        location=(0.0, 0.0, 0.0),
    )
    jupiter_obj = bpy.context.active_object
    jupiter_obj.name = "Jupiter"
    for poly in jupiter_obj.data.polygons:
        poly.use_smooth = True
    jupiter_obj.data.materials.append(
        make_emissive_material("JupiterDisc", JUPITER_TAN, strength=JUPITER_STRENGTH)
    )

    # One small emissive marker per moon; regulars cyan, irregulars coral.
    reg_mat = make_emissive_material(
        "RegularMoon", REF_CYAN, strength=MARKER_STRENGTH
    )
    irr_mat = make_emissive_material(
        "IrregularMoon", PALETTE_HEX["trail_coral"], strength=MARKER_STRENGTH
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
        obj.data.materials.append(reg_mat if moon_groups[i] == "regular" else irr_mat)
        moon_objs.append(obj)

    # Closed orbit trails: cyan for the flat inner disc, coral for the
    # tilted outer swarm. The outer trails share one material whose
    # emission strength fades in with camera distance.
    inner_mat = make_emissive_material(
        "InnerTrail", REF_CYAN, strength=INNER_TRAIL_STRENGTH
    )
    outer_mat = make_emissive_material(
        "OuterTrail", PALETTE_HEX["trail_coral"], strength=0.0
    )
    outer_emit = _emission_node(outer_mat)
    outer_trail_objs: list[Any] = []
    for i in regular_idx:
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
    for i in irregular_idx:
        obj = build_tapered_trail_ribbon(
            name=f"Trail_{moon_names[i]}",
            points_xyz=trail_scene[i],
            radius=OUTER_TRAIL_RADIUS,
            color_hex=PALETTE_HEX["trail_coral"],
            head_strength=OUTER_TRAIL_STRENGTH,
            tail_strength=OUTER_TRAIL_STRENGTH,
            tail_alpha=1.0,
            radial_segments=4,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
            material=outer_mat,
        )
        outer_trail_objs.append(obj)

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
        fade = _fade_for_dist(dist)
        outer_emit.inputs["Strength"].default_value = OUTER_TRAIL_STRENGTH * fade
        hide_outer = fade <= 0.0
        for obj in outer_trail_objs:
            obj.hide_render = hide_outer

        for i, obj in enumerate(moon_objs):
            obj.location = tuple(moon_scene[f_idx, i])

        apply_camera_pose(
            cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up")
        )
        update_motion_blur_for_frame(
            scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"])
        )
        update_scene_frame(scene, f_idx)

        # Labels name the moons a viewer can follow, but the docked
        # column keeps its label order from the frame each label
        # first appears, while the Galileans' anchor heights cross
        # each other constantly as they orbit. When the frozen
        # order and the anchor order disagree, the column's spacing
        # solve pools the run and the slew clamp squeezes the boxes
        # together (Gate B2: Europa vs Io, Ganymede vs Io, 118
        # frames over two crossings). The moonlets do the same
        # faster (Metis vs Thebe, 120 frames), and Jupiter's fixed
        # height is the neighbour every label collides with while
        # crossing it (Ganymede vs Jupiter, 63 frames). So only
        # Callisto carries a Galilean label: the slowest, outermost
        # Galilean, whose label never shares the column with another
        # Galilean. The HUD card still counts all eight regular
        # moons, and the narration names Io, Europa and Ganymede.
        pts_map: dict[str, Any] = {}
        meta_map: dict[str, Any] = {}
        radii_map: dict[str, float] = {}
        callisto_i = moon_names.index("Callisto")
        if bool(moon_presence[f_idx, callisto_i]):
            label = "CALLISTO"
            pts_map[label] = moon_scene[f_idx, callisto_i]
            meta_map[label] = {
                "value_text": f"{float(moon_a_km[callisto_i]) / 1e6:.1f} M KM",
                "priority": 1.0,
            }
            radii_map[label] = float(moon_radius[callisto_i])
        family_labels: list[str] = []
        # The family heads name the collisional families in the
        # swarm section. They stop when the end card comes up at
        # 25 s: the card's arrival shoves docked labels onto each
        # other (Gate B2: Ananke vs Pasiphae at the card transition).
        if dist > 25.0 and float(m_frame["t_sec"]) < 25.0:
            for i in family_idx:
                label = moon_names[i].upper()
                pts_map[label] = moon_scene[f_idx, i]
                meta_map[label] = {
                    "value_text": f"{float(moon_a_km[i]) / 1e6:.1f} M KM",
                    "priority": 0.6,
                }
                # Marks, not discs: the family heads are named points
                # in the swarm, and a disc obstacle at a swarm point
                # pushes the docked labels into each other (Gate B2).
                radii_map[label] = 0.0
                family_labels.append(label)
        proj = project_world_points(
            scene, cam, pts_map, extra_meta=meta_map, radii_world=radii_map
        )
        # Prune family heads whose docked slot would sit on another
        # label's: the docked column orders by anchor height, so two
        # anchors within 60 px of height converge slower than the
        # column's slew limit allows and their boxes overlap while
        # they pass (Gate B2: Ananke vs Pasiphae). The heads move
        # slowly, so the prune state changes slowly and the solver's
        # fade smooths the appearance.
        if family_labels:
            keep = [lbl for lbl in proj if lbl not in family_labels]
            for lbl in family_labels:
                v_here = float(proj[lbl]["v"])
                clash = any(
                    abs(v_here - float(proj[other]["v"])) < 60.0
                    for other in keep
                )
                if not clash:
                    keep.append(lbl)
            proj = {lbl: proj[lbl] for lbl in keep}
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
    parser = argparse.ArgumentParser(description="Render jupiter_moon_cloud scene in Blender.")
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

    anchors_path = render_jupiter_moon_cloud_scene(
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
