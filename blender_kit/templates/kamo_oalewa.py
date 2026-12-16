"""kamo_oalewa template: Sun-Earth-asteroid N-body scene in Blender.

The scene is built from the bake's declared display mapping: the Sun
at the focus, Earth and Kamo'oalewa on their measured ellipses for
the first half, then the frame blends over three seconds into
Earth's co-rotating frame, where the asteroid's yearly
overtake-and-lag winds into a closed kidney-bean loop around Earth.
Earth is a textured globe; the asteroid is a plain grey rock (it has
no PBR texture); the Sun is a gold emissive sphere that rides with
its scene position, so it stays at the focus in the first half and
circles Earth in the second. A gold ring marks Earth's Hill sphere
at five times its true radius (declared in SCRIPT.md); the two live
trails and the two faint static ellipse rings are shown only while
the frame is still Sun-centred. The sunlight is a real directional
Sun lamp aimed from Earth at the Sun each rendered frame.

Sizes are set for visibility and disclosed in SCRIPT.md; the orbit
geometry itself comes from the bake.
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
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the orbit geometry itself comes from the bake's
# declared display mapping.
EARTH_TRAIL_RADIUS = 0.05
KAMO_TRAIL_RADIUS = 0.08
RING_RADIUS = 0.02
TRAIL_POINT_CAP = 1500
SILVER = "#F4F7FA"
KAMO_CORAL = "#FF8A66"
HILL_GOLD = "#E8C15A"
SUN_LAMP_ENERGY = 3.0
KAMO_GREY_HEX = "#8A8D91"
AU_KM = 149597870.7


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def _quat_from_to(vec_from: np.ndarray, vec_to: np.ndarray):
    """Quaternion rotating vec_from onto vec_to (mathutils)."""
    from mathutils import Vector

    v_from = Vector(tuple(float(v) for v in vec_from)).normalized()
    v_to = Vector(tuple(float(v) for v in vec_to)).normalized()
    return v_from.rotation_difference(v_to)


def _make_grey_rock(name: str, radius: float, location: tuple[float, float, float]):
    """Plain grey Principled rock: Kamo'oalewa has no PBR texture."""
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
    mat = bpy.data.materials.new(f"{name}_Rock")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*hex_to_linear_rgba(KAMO_GREY_HEX, alpha=1.0)[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Metallic"].default_value = 0.0
    obj.data.materials.append(mat)
    return obj


def render_kamo_oalewa_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the kamo_oalewa scene from baked truth and render PNG frames."""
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
        kamo_scene = truth["kamo_scene_xyz"].astype(np.float64)
        sun_scene = truth["sun_scene_xyz"].astype(np.float64)
        dense_earth = truth["dense_earth_scene_xyz"].astype(np.float64)
        dense_kamo = truth["dense_kamo_scene_xyz"].astype(np.float64)
        dense_t_sec = truth["dense_t_sec"].astype(np.float64)
        t_sec = truth["t_sec"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        frame_blend = truth["frame_blend"].astype(np.float64)
        rel_dist_mkm = truth["rel_dist_mkm_frame"].astype(np.float64)
        _bn = [str(x) for x in truth["body_names"]] if "body_names" in truth.files else []
        asteroid_name = _bn[1] if len(_bn) > 1 else "Kamo'oalewa"
        sun_dist_mkm = truth["sun_dist_mkm_frame"].astype(np.float64)
        earth_ellipse = truth["earth_ellipse_scene_xyz"].astype(np.float64)
        kamo_ellipse = truth["kamo_ellipse_scene_xyz"].astype(np.float64)
        earth_radius = float(truth["earth_radius_units"])
        sun_radius = float(truth["sun_radius_units"])
        asteroid_radius = float(truth["asteroid_radius_units"])
        hill_radius = float(truth["hill_radius_units"])
        hill_ring_width = float(truth["hill_ring_width_units"])
        hill_ring_opacity = float(truth["hill_ring_opacity"])
        blend_start_dense_idx = int(truth["blend_start_dense_idx"])
        earth_trail_radius = float(truth["earth_trail_radius_units"]) if "earth_trail_radius_units" in truth.files else EARTH_TRAIL_RADIUS
        kamo_trail_radius = float(truth["asteroid_trail_radius_units"]) if "asteroid_trail_radius_units" in truth.files else KAMO_TRAIL_RADIUS
        ring_radius = float(truth["ellipse_ring_radius_units"]) if "ellipse_ring_radius_units" in truth.files else RING_RADIUS
        is_capture = "variant_capture" in truth.files and float(truth["variant_capture"]) > 0.5
        capture_start_t = float(truth["capture_start_t_sec"]) if is_capture and "capture_start_t_sec" in truth.files else 0.0
        capture_end_t = float(truth["capture_end_t_sec"]) if is_capture and "capture_end_t_sec" in truth.files else 0.0
        blend_start_t = float(truth["blend_start_sec"]) if "blend_start_sec" in truth.files else 11.0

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

    # The Sun: a gold emissive sphere that rides with its scene
    # position, so it stays at the focus in the first half and
    # circles Earth in the second.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=sun_radius,
        location=tuple(sun_scene[0]),
    )
    sun_obj = bpy.context.active_object
    sun_obj.name = "Sun"
    for poly in sun_obj.data.polygons:
        poly.use_smooth = True
    sun_obj.data.materials.append(
        make_emissive_material("FocusSun", PALETTE_HEX["core_gold"], strength=6.0)
    )

    # Real directional sunlight, aimed from Earth at the Sun each
    # rendered frame: this is what shades Earth's day and night sides.
    sun_lamp_data = bpy.data.lights.new(name="SunLight", type="SUN")
    sun_lamp_data.energy = SUN_LAMP_ENERGY
    sun_lamp = bpy.data.objects.new(name="SunLight", object_data=sun_lamp_data)
    scene.collection.objects.link(sun_lamp)
    sun_lamp.rotation_mode = "QUATERNION"

    # Earth: a textured globe in the schematic matte style.
    earth_obj = make_hero_planet(
        "Earth",
        radius=earth_radius,
        location=tuple(earth_scene[0]),
        surface_style="schematic_matte",
        add_saturn_ring=False,
        add_uranus_ring=False,
    )

    # Kamo'oalewa: a plain grey rock; it has no PBR texture.
    kamo_obj = _make_grey_rock(
        asteroid_name, asteroid_radius, tuple(kamo_scene[0])
    )

    # Earth's Hill sphere as a gold ring at five times its true
    # radius (declared in SCRIPT.md). The ring rides with Earth.
    n_ring = 65
    theta = np.linspace(0.0, 2.0 * np.pi, n_ring)
    hill_pts = np.stack(
        [
            hill_radius * np.cos(theta),
            hill_radius * np.sin(theta),
            np.zeros_like(theta),
        ],
        axis=1,
    )
    hill_pts = np.vstack([hill_pts, hill_pts[0]])
    hill_obj = build_tapered_trail_ribbon(
        name="HillRing",
        points_xyz=hill_pts,
        radius=hill_ring_width,
        color_hex=HILL_GOLD,
        head_strength=hill_ring_opacity,
        tail_strength=hill_ring_opacity,
        tail_alpha=hill_ring_opacity,
        radial_segments=6,
        taper_tail_ratio=1.0,
        smooth_subdivisions=0,
    )
    hill_obj.location = tuple(earth_scene[0])

    # Faint static ellipses under the trails: the two drawn orbits,
    # shown only while the frame is still Sun-centred.
    def _ellipse_ring(name: str, pts: np.ndarray, color: str) -> Any:
        closed = np.vstack([pts, pts[0]])
        return build_tapered_trail_ribbon(
            name=name,
            points_xyz=_subsample(closed, 3000),
            radius=ring_radius,
            color_hex=color,
            head_strength=0.55,
            tail_strength=0.55,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
        )

    earth_ring = _ellipse_ring("EarthOrbitRing", earth_ellipse, SILVER)
    kamo_ring = _ellipse_ring("KamoOrbitRing", kamo_ellipse, KAMO_CORAL)

    # The live trails, rebuilt per rendered frame. Earth's trail
    # freezes when the frame starts blending; Kamo'oalewa's stays
    # live, so it winds into the kidney-bean loop.
    earth_trail = build_tapered_trail_ribbon(
        name="EarthTrail",
        points_xyz=dense_earth[:2],
        radius=earth_trail_radius,
        color_hex=SILVER,
        head_strength=2.6,
        tail_strength=0.9,
        tail_alpha=0.55,
        radial_segments=8,
        taper_tail_ratio=0.30,
        smooth_subdivisions=1,
    )
    kamo_trail = build_tapered_trail_ribbon(
        name="KamoTrail",
        points_xyz=dense_kamo[:2],
        radius=kamo_trail_radius,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=3.0,
        tail_strength=0.9,
        tail_alpha=0.60,
        radial_segments=8,
        taper_tail_ratio=0.30,
        smooth_subdivisions=1,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        # Opening, blend start, fully co-rotating, loop closes, end.
        render_set = {0, 330, 420, 720, n_frames - 1}
        if is_capture:
            cap_mid = int(0.5 * (capture_start_t + capture_end_t) * fps)
            render_set = {0, int(blend_start_t * fps),
                          int(capture_start_t * fps) + 30,
                          cap_mid, int(capture_end_t * fps) + 30,
                          n_frames - 1}
        png_dir = out_dir / "preview_3d"
    else:
        render_set = set(range(n_frames))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        earth_obj.location = tuple(earth_scene[f_idx])
        kamo_obj.location = tuple(kamo_scene[f_idx])
        sun_obj.location = tuple(sun_scene[f_idx])
        hill_obj.location = tuple(earth_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        sun_au = float(sun_dist_mkm[f_idx]) / (AU_KM / 1.0e6)
        pts_map = {
            "Earth": earth_scene[f_idx],
            asteroid_name: kamo_scene[f_idx],
            "Sun": sun_scene[f_idx],
        }
        meta_map = {
            "Earth": {"value_text": f"{sun_au:.2f} AU FROM THE SUN", "priority": 1.0},
            asteroid_name: {"value_text": f"{float(rel_dist_mkm[f_idx]):.1f} M KM FROM EARTH", "priority": 0.9},
            "Sun": {"priority": 0.8},
        }
        proj = project_world_points(
            scene,
            cam,
            pts_map,
            extra_meta=meta_map,
            radii_world={
                "Earth": float(earth_radius),
                asteroid_name: float(asteroid_radius),
                "Sun": float(sun_radius),
            },
        )
        # The docked label column stacks labels by their screen height,
        # and Earth and Kamo'oalewa ride within one label height of each
        # other for the whole wide first half: their labels would sit on
        # top of each other. Kamo'oalewa is labelled only when its screen
        # height clears Earth's by a full label height plus the gate
        # margin; until then the counter panel names the colour key
        # (Earth silver, Kamo'oalewa coral) so the two dots still read.
        # In the co-rotating half Earth's label is gone but Earth is a
        # big centred globe, so the rule there is stricter: Kamo'oalewa's
        # label is hidden while it would sit on the globe (visible globe
        # radius ~135 px + label half-height 22 px + margin = 170 px).
        # Without this the label crosses the globe whenever Kamo'oalewa
        # passes Earth's height (frame 899 of the first preview).
        show_kamo = True
        if asteroid_name in proj and "Earth" in proj:
            sep = abs(float(proj[asteroid_name]["v"]) - float(proj["Earth"]["v"]))
            if float(frame_blend[f_idx]) > 0.0:
                if sep < 170.0 * min(1.0, float(earth_radius)):
                    show_kamo = False
            elif sep < 60.0:
                show_kamo = False
        # Once the frame has left the Sun-centred view, Earth is the
        # big centred globe and its label would sit on top of
        # Kamo'oalewa's label below the disc, so Earth is not labelled
        # in the co-rotating half. The badge names the frame and the
        # card carries Earth's Sun distance.
        if float(frame_blend[f_idx]) > 0.0:
            proj.pop("Earth", None)
        if not show_kamo:
            proj.pop(asteroid_name, None)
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
            k = int(np.searchsorted(dense_t_sec, float(t_sec[f_idx]), side="right"))
            k = max(2, min(k, len(dense_kamo)))
            k_earth = min(k, blend_start_dense_idx)
            k_earth = max(2, k_earth)
            if is_capture:
                # The capture trail restarts at the frame blend: earlier
                # points sit in Sun-centred coordinates and would draw
                # a straight bar across the Earth-centred view. Earth's
                # own trail is a dot under its disc in this frame.
                if float(t_sec[f_idx]) < blend_start_t:
                    earth_pts = dense_earth[:k_earth]
                    kamo_pts = dense_kamo[:k]
                else:
                    dot = earth_scene[f_idx].copy()
                    earth_pts = np.stack([dot, dot + np.array([0.0, 0.0, 0.001])])
                    # Relativize to Earth: in scene coordinates Earth
                    # itself travels ~20 units across the film, so the
                    # raw dense points draw Earth's path as a straight
                    # bar. The capture story is the arc around Earth,
                    # so plot each past point at its Earth-relative
                    # offset from Earth's current position.
                    _seg = slice(
                        blend_start_dense_idx, max(k, blend_start_dense_idx + 2)
                    )
                    kamo_pts = (
                        dense_kamo[_seg] - dense_earth[_seg] + earth_scene[f_idx]
                    )
                update_trail_ribbon(
                    earth_trail,
                    points_xyz=_subsample(earth_pts, TRAIL_POINT_CAP),
                    radius=earth_trail_radius,
                    radial_segments=8,
                    taper_tail_ratio=0.30,
                    smooth_subdivisions=1,
                )
                update_trail_ribbon(
                    kamo_trail,
                    points_xyz=_subsample(kamo_pts, TRAIL_POINT_CAP),
                    radius=kamo_trail_radius,
                    radial_segments=8,
                    taper_tail_ratio=0.30,
                    smooth_subdivisions=1,
                )
            if not is_capture:
                update_trail_ribbon(
                    earth_trail,
                    points_xyz=_subsample(dense_earth[:k_earth], TRAIL_POINT_CAP),
                    radius=earth_trail_radius,
                    radial_segments=8,
                    taper_tail_ratio=0.30,
                    smooth_subdivisions=1,
                )
                update_trail_ribbon(
                    kamo_trail,
                    points_xyz=_subsample(dense_kamo[:k], TRAIL_POINT_CAP),
                    radius=kamo_trail_radius,
                    radial_segments=8,
                    taper_tail_ratio=0.30,
                    smooth_subdivisions=1,
                )
            # The static ellipses are inertial: hide them once the
            # frame has left the Sun-centred view.
            in_sun_frame = float(frame_blend[f_idx]) <= 0.01
            earth_ring.hide_render = not in_sun_frame
            kamo_ring.hide_render = not in_sun_frame
            # Aim the sunlight from Earth at the Sun.
            to_sun = sun_scene[f_idx] - earth_scene[f_idx]
            sun_dir = to_sun / max(np.linalg.norm(to_sun), 1e-9)
            lamp_quat = _quat_from_to(np.array([0.0, 0.0, -1.0]), sun_dir)
            sun_lamp.rotation_quaternion = (lamp_quat.w, lamp_quat.x, lamp_quat.y, lamp_quat.z)
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render kamo_oalewa scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 5 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_kamo_oalewa_scene(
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
