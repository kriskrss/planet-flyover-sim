"""Blender scene builder for the betelgeuse_companion template.

Betelgeuse sits at the origin as a large orange emissive disc.
One scene unit is one stellar radius, so the disc radius is 1.0
units and Siwarha, the probable companion, runs a circular orbit
at 2.3 units, inside a faint atmosphere band in the orbital plane
that reaches past the orbit. The companion starts behind the star,
crosses in front of the disc halfway through the one 2,110 day
orbit, and only then grows a pale trailing wake arc, matching the
Hubble wake that appears just after the front crossing (Dupree et
al. 2026). The companion marker is enlarged for visibility. Every
position comes from truth_frames.npz; the template only draws.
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
    ensure_node_tree,
    hex_to_linear_rgba,
    reset_scene,
    set_material_render_method,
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
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

STAR_COLOR = "#F25C1F"
STAR_STRENGTH = 1.0
COMPANION_COLOR = "#9FD8FF"
COMPANION_STRENGTH = 2.2
ATMOSPHERE_COLOR = "#FF9A4D"
ORBIT_RING_COLOR = "#F4F7FA"
WAKE_COLOR = "#A8E6CF"
WAKE_RADIUS = 0.07


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _make_atmosphere_material(name: str, color_hex: str, alpha: float) -> Any:
    """Faint emissive material fading out with the band_factor attribute.

    band_factor runs 1 at the surface to 0 at the outer edge of
    the band, so the atmosphere thins with radius and has no hard
    outer edge on screen.
    """
    import bpy

    mat = bpy.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "band_factor"
    attr.attribute_type = "GEOMETRY"
    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = "POWER"
    pow_node.inputs[1].default_value = 1.6
    nt.links.new(attr.outputs["Fac"], pow_node.inputs[0])
    alpha_map = nt.nodes.new("ShaderNodeMapRange")
    alpha_map.inputs["From Min"].default_value = 0.0
    alpha_map.inputs["From Max"].default_value = 1.0
    alpha_map.inputs["To Min"].default_value = 0.0
    alpha_map.inputs["To Max"].default_value = float(alpha)
    nt.links.new(pow_node.outputs["Value"], alpha_map.inputs["Value"])
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
    emit.inputs["Strength"].default_value = 0.8
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha_map.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    set_material_render_method(mat, "BLENDED")
    return mat


def _build_atmosphere_band(name: str, inner: float, outer: float, material: Any) -> Any:
    """Flat annulus in the orbital plane, from the surface outward.

    The band is a diagram of the extended atmosphere in the plane
    of the orbit. It runs past the companion orbit so the orbit
    reads as sitting inside the atmosphere.
    """
    import bpy

    segments = 128
    rings = 10
    verts: list[tuple[float, float, float]] = []
    factors: list[float] = []
    for r_idx in range(rings):
        u = r_idx / (rings - 1)
        radius = inner + (outer - inner) * u
        for i in range(segments):
            ang = 2.0 * np.pi * i / segments
            verts.append((radius * np.cos(ang), radius * np.sin(ang), 0.0))
            factors.append(1.0 - u)
    faces: list[tuple[int, int, int, int]] = []
    for r_idx in range(rings - 1):
        base0 = r_idx * segments
        base1 = (r_idx + 1) * segments
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((base0 + i, base0 + j, base1 + j, base1 + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    attr = mesh.attributes.new(name="band_factor", type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", np.asarray(factors, dtype=np.float32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def render_betelgeuse_companion_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the betelgeuse_companion scene from baked truth and render PNG frames."""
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
        names = [str(n) for n in truth["companion_names"]]
        star_name, companion_name = names[0], names[1]
        companion_scene = truth["companion_scene_xyz"].astype(np.float64)
        orbit_scene = truth["orbit_scene_xyz"].astype(np.float64)
        star_radius_units = float(truth["star_radius_units"])
        companion_radius_units = float(truth["companion_radius_units"])
        atmosphere_outer = float(truth["atmosphere_outer_units"])
        wake_start_frame = int(truth["wake_start_frame"])
        wake_arc_frames = int(truth["wake_arc_frames"])
        orbit_radii = float(truth["orbit_radii"])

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

    # The extended atmosphere band in the orbital plane, drawn
    # first so the star and the companion sit over it.
    atmo_mat = _make_atmosphere_material("AtmosphereBand", ATMOSPHERE_COLOR, alpha=0.22)
    _build_atmosphere_band(
        "AtmosphereBand", star_radius_units * 1.01, atmosphere_outer, atmo_mat
    )

    # Betelgeuse: a large orange emissive sphere at the origin,
    # with the point light that lights the scene.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=64,
        ring_count=32,
        radius=star_radius_units,
        location=(0.0, 0.0, 0.0),
    )
    star_obj = bpy.context.active_object
    star_obj.name = "Betelgeuse"
    for poly in star_obj.data.polygons:
        poly.use_smooth = True
    star_obj.data.materials.append(
        make_emissive_material("Mat_Betelgeuse", STAR_COLOR, strength=STAR_STRENGTH)
    )
    light_data = bpy.data.lights.new(name="StarLight", type="POINT")
    light_data.energy = 1500.0
    light_obj = bpy.data.objects.new(name="StarLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = star_obj
    light_obj.location = (0.0, 0.0, 0.0)

    # Siwarha: a small pale emissive marker, enlarged for
    # visibility. Its size is not to scale; SCRIPT.md says so.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=companion_radius_units,
        location=tuple(companion_scene[0]),
    )
    companion_obj = bpy.context.active_object
    companion_obj.name = "Siwarha"
    for poly in companion_obj.data.polygons:
        poly.use_smooth = True
    companion_obj.data.materials.append(
        make_emissive_material(
            "Mat_Siwarha", COMPANION_COLOR, strength=COMPANION_STRENGTH
        )
    )

    # Faint full orbit ring under the companion.
    if len(orbit_scene) >= 8:
        ring_pts = np.vstack([orbit_scene, orbit_scene[0]])
        build_tapered_trail_ribbon(
            name="OrbitRing",
            points_xyz=_subsample(ring_pts, 720),
            radius=0.016,
            color_hex=ORBIT_RING_COLOR,
            head_strength=0.5,
            tail_strength=0.5,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    # The wake: a pale tapered arc trailing the companion. It is
    # hidden until the front crossing, then grows behind the
    # companion up to a fixed arc length, per the Hubble wake that
    # appears just after the companion passes in front.
    wake_obj = build_tapered_trail_ribbon(
        name="Wake",
        points_xyz=companion_scene[wake_start_frame : wake_start_frame + 2],
        radius=WAKE_RADIUS,
        color_hex=WAKE_COLOR,
        head_strength=0.9,
        tail_strength=0.08,
        tail_alpha=0.03,
        radial_segments=8,
        taper_tail_ratio=0.12,
        smooth_subdivisions=0,
    )
    wake_obj.hide_render = True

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
    origin = np.zeros(3, dtype=np.float64)

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        companion_obj.location = tuple(companion_scene[f_idx])

        if f_idx >= wake_start_frame:
            lo = max(wake_start_frame, f_idx - wake_arc_frames)
            wake_pts = companion_scene[lo : f_idx + 1]
            if len(wake_pts) >= 2:
                wake_obj.hide_render = False
                update_trail_ribbon(
                    wake_obj,
                    _subsample(wake_pts, 160),
                    radius=WAKE_RADIUS,
                    radial_segments=8,
                    taper_tail_ratio=0.12,
                    smooth_subdivisions=0,
                )
            else:
                wake_obj.hide_render = True
        else:
            wake_obj.hide_render = True

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {star_name: origin, companion_name: companion_scene[f_idx]}
        meta_map = {
            star_name: {
                "value_text": "RADIUS ABOUT 700 SUNS",
                "priority": 1.0,
            },
            companion_name: {
                "value_text": f"PROBABLY THERE, {orbit_radii:.1f} RADII OUT",
                "priority": 2.0,
            },
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={star_name: float(star_radius_units), companion_name: float(companion_radius_units)})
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
    parser = argparse.ArgumentParser(description="Render betelgeuse_companion scene in Blender.")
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

    anchors_path = render_betelgeuse_companion_scene(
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
