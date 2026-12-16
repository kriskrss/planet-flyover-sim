"""Archetype hill_spheres: two Hill spheres, one empty, one full.

Scene truth comes from sim_core.hill_spheres: Venus and the Pluto
system stand side by side, each inside its Hill sphere drawn as
three great-circle rings, with the stable zone (half the Hill
radius) drawn inside it in gold. Both spheres share one units
per km factor from the bake, so their drawn radii keep the true
ratio: Pluto's sphere is drawn 9.00 units wide in radius, Venus's
1.14. Venus is drawn enlarged at its sphere's centre, empty
around it. At Pluto's centre the Pluto and Charon pair rides at
one frozen moment, as film 16 treated it, and the four small
moons stand on their orbit rings, all deep inside the sphere.
Nothing moves but the camera: the film is one fixed comparison.
Every position, ring and radius comes from truth_frames.npz; the
template only draws.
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
    hex_to_linear_rgba,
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
from blender_kit.materials import build_tapered_trail_ribbon, make_hero_planet
from blender_kit.project_2d import project_world_points, write_screen_anchors

SUN_ENERGY = 2.6
POINT_ENERGY = 26000.0
HILL_COLOR = "#8FA8BF"
STABLE_COLOR = "#FFD27D"
MOON_RING_COLOR = "#5F7185"
PLUTO_HEX = "#C9A86A"
LABEL_VENUS_END_SEC = 14.0
LABEL_PLUTO_START_SEC = 21.0


def _make_matte_material(name: str, hex_color: str, roughness: float = 0.95) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color, alpha=1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _make_sphere(name: str, mat: Any, radius: float, location: np.ndarray) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=radius,
        location=tuple(float(v) for v in location),
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _draw_rings(
    name: str,
    rings_xyz: np.ndarray,
    tube: float,
    color_hex: str,
    strength: float = 0.55,
    alpha: float = 0.34,
) -> None:
    """Draw a set of great-circle rings as tapered ribbons."""
    for i, ring in enumerate(rings_xyz):
        build_tapered_trail_ribbon(
            name=f"{name}_{i}",
            points_xyz=np.asarray(ring, dtype=np.float64),
            radius=tube,
            color_hex=color_hex,
            head_strength=strength,
            tail_strength=strength,
            tail_alpha=alpha,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )


def render_hill_spheres_scene(
    truth_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the Hill spheres scene from baked truth and render PNG frames."""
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
        planet_names = [str(n) for n in truth["planet_names"]]
        hill_km = truth["planet_hill_radius_km"].astype(np.float64)
        hill_units = truth["planet_hill_radius_units"].astype(np.float64)
        stable_units = truth["planet_stable_radius_units"].astype(np.float64)
        venus_centre = truth["venus_centre_units"].astype(np.float64)
        venus_radius_km = float(truth["venus_radius_km"])
        venus_display_radius = float(truth["venus_display_radius_units"])
        pluto_pos = truth["pluto_pos_units"].astype(np.float64)
        pluto_display_radius = float(truth["pluto_display_radius_units"])
        pluto_radius_km = float(truth["pluto_radius_km"])
        d_charon_km = float(truth["d_charon_km"])
        moon_names = [str(n) for n in truth["moon_names"]]
        moon_dist_km = truth["moon_distance_km_arr"].astype(np.float64)
        moon_pos = truth["moon_pos_units"].astype(np.float64)
        moon_display_radius = truth["moon_display_radius_units"].astype(np.float64)
        moon_hexes = [str(s) for s in truth["moon_hex"]]
        moon_rings = truth["moon_ring_xyz"].astype(np.float64)
        venus_hill_rings = truth["venus_hill_rings_xyz"].astype(np.float64)
        venus_stable_rings = truth["venus_stable_rings_xyz"].astype(np.float64)
        pluto_hill_rings = truth["pluto_hill_rings_xyz"].astype(np.float64)
        pluto_stable_rings = truth["pluto_stable_rings_xyz"].astype(np.float64)

    by_name = {planet_names[i]: i for i in range(len(planet_names))}
    venus_i = by_name["Venus"]
    pluto_i = by_name["Pluto"]
    venus_hill_km = float(hill_km[venus_i])
    pluto_hill_km_val = float(hill_km[pluto_i])
    venus_stable_top = venus_centre + np.array([0.0, 0.0, float(stable_units[venus_i])])
    pluto_hill_top = np.array([0.0, 0.0, float(hill_units[pluto_i])])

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

    # The two spheres: Hill boundary rings in pale blue, the
    # stable zone's rings in gold inside them.
    _draw_rings("VenusHill", venus_hill_rings, tube=0.013, color_hex=HILL_COLOR)
    _draw_rings("VenusStable", venus_stable_rings, tube=0.013, color_hex=STABLE_COLOR, strength=0.7, alpha=0.45)
    _draw_rings("PlutoHill", pluto_hill_rings, tube=0.022, color_hex=HILL_COLOR)
    _draw_rings("PlutoStable", pluto_stable_rings, tube=0.022, color_hex=STABLE_COLOR, strength=0.7, alpha=0.45)

    # The moon orbit rings around the Pluto system barycenter.
    for i, name in enumerate(moon_names):
        build_tapered_trail_ribbon(
            name=f"Ring_{name}",
            points_xyz=moon_rings[i],
            radius=0.009,
            color_hex=MOON_RING_COLOR,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # Venus wears its texture, enlarged at its sphere's centre.
    make_hero_planet(
        "Venus",
        radius=venus_display_radius,
        location=tuple(float(v) for v in venus_centre),
        segments=64,
        rings=32,
    )

    # The Pluto pair and the four small moons, matte spheres at
    # their declared display radii and frozen places.
    pluto_mat = _make_matte_material("Mat_Pluto", PLUTO_HEX)
    _make_sphere("Pluto", pluto_mat, radius=pluto_display_radius, location=pluto_pos)
    for i, name in enumerate(moon_names):
        mat = _make_matte_material(f"Mat_{name}", moon_hexes[i] or "#A79E93")
        _make_sphere(f"Moon_{name}", mat, radius=float(moon_display_radius[i]), location=moon_pos[i])

    # Light: a sun for even modelling light, plus a point accent.
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = SUN_ENERGY
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (np.deg2rad(38.0), 0.0, np.deg2rad(-18.0))
    point_data = bpy.data.lights.new(name="FieldLight", type="POINT")
    point_data.energy = POINT_ENERGY
    point_obj = bpy.data.objects.new(name="FieldLight", object_data=point_data)
    scene.collection.objects.link(point_obj)
    point_obj.location = (0.0, -7.0, 15.0)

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

    # Anchors are fixed all film long: nothing moves but the camera.
    # The labels are written in two groups, one per half of the film,
    # with no labels at all during the camera swing. A label that
    # enters the docked column in the middle of the stack shoves the
    # labels below it by a full row in one frame, which breaks the
    # Gate B2 slew limit (seen at the first preview, when Pluto and
    # Charon entered at frames 533 and 537). A whole group entering
    # on one frame has no previous positions to jump from.
    venus_radii: dict[str, float] = {
        "Venus": float(venus_radius_km) * float(hill_units[venus_i]) / max(float(hill_km[venus_i]), 1e-9),
        "Venus sphere": float(hill_units[venus_i]),
    }
    pluto_radii: dict[str, float] = {
        "Pluto": float(pluto_radius_km) * float(hill_units[pluto_i]) / max(float(hill_km[pluto_i]), 1e-9),
    }
    venus_pts: dict[str, Any] = {
        "Venus": venus_centre,
        "Stable zone": venus_stable_top,
        "Venus sphere": venus_centre + np.array([0.0, 0.0, float(hill_units[venus_i])]),
    }
    venus_meta: dict[str, Any] = {
        "Venus": {
            "value_text": f"{venus_radius_km:,.1f} KM RADIUS",
            "priority": 1.0,
        },
        "Stable zone": {
            "value_text": "EMPTY: NO MOONS",
            "priority": 1.3,
        },
        "Venus sphere": {
            "value_text": f"RADIUS {venus_hill_km:,.0f} KM",
            "priority": 1.45,
        },
    }
    # No rim label for Pluto's sphere: its top point projects into
    # the settled panel's corner in the final view, and the panel
    # pass draws over the label (seen at the first preview). Both
    # panel forms print the sphere's radius instead.
    pluto_pts: dict[str, Any] = {
        "Pluto": pluto_pos,
    }
    pluto_meta: dict[str, Any] = {
        "Pluto": {
            "value_text": f"{pluto_radius_km:,.1f} KM RADIUS",
            "priority": 1.1,
        },
    }
    moon_priorities = {"Charon": 1.2, "Hydra": 1.5, "Nix": 1.6, "Kerberos": 1.7, "Styx": 1.8}
    for i, name in enumerate(moon_names):
        pluto_pts[name] = moon_pos[i]
        if name == "Charon":
            value_text = f"{d_charon_km:,.0f} KM FROM THE CENTRE"
        else:
            value_text = f"{float(moon_dist_km[i]):,.0f} KM OUT"
        pluto_meta[name] = {
            "value_text": value_text,
            "priority": moon_priorities.get(name, 1.9),
        }

    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        t_now = float(m_frame["t_sec"])
        if t_now < LABEL_VENUS_END_SEC:
            frame_pts, frame_meta = venus_pts, venus_meta
            frame_radii = venus_radii
        elif t_now < LABEL_PLUTO_START_SEC:
            frame_pts, frame_meta = {}, {}
            frame_radii = {}
        else:
            frame_pts, frame_meta = pluto_pts, pluto_meta
            frame_radii = pluto_radii
        proj = project_world_points(scene, cam, frame_pts, extra_meta=frame_meta, radii_world=frame_radii)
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

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render hill_spheres scene in Blender.")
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
    anchors_path = render_hill_spheres_scene(
        truth_path=args.truth,
        out_dir=args.out,
        spec_path=args.spec,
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
