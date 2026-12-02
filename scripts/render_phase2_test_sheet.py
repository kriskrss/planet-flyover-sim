"""Render a 4-frame 1080x1920 Phase 2 composite test sheet for Hydrogen visual audit."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


HOOK_LINES = [
    "The Sun orbits the Milky Way",
    "at 230 km per second.",
]

TRACKED_STARS = [
    "Sirius",
    "Alpha Centauri",
    "Vega",
    "Arcturus",
    "Capella",
    "Rigel",
    "Procyon",
    "Betelgeuse",
    "Altair",
    "Aldebaran",
    "Antares",
    "Spica",
    "Pollux",
    "Deneb",
]


def _prepare_scene_payload(out_dir: Path) -> Path:
    import numpy as np

    from sim_core.catalogues import HYGCatalogue, sun_galactocentric_state
    from sim_core.constants import PC_TO_LY, default_data_dir
    from sim_core.integrators import MilkyWayPotential, integrate_galactic_orbits
    from sim_core.scale_maps import apply_scale_map
    from verify.verify_spec import lint_text

    # Lint all on-screen text against channel hard fails 12 and 13.
    rate_labels = [
        "HUMAN LIFETIME PACE",
        "STAR CLOCK x10,000",
        "STAR CLOCK x175,000",
        "STAR CLOCK x500,000",
    ]
    for idx, line in enumerate(HOOK_LINES):
        errs = lint_text(line, f"hook_lines[{idx}]")
        if errs:
            raise ValueError(f"Hook text lint failure: {errs}")
    for idx, rlabel in enumerate(rate_labels):
        errs = lint_text(rlabel, f"rate_labels[{idx}]")
        if errs:
            raise ValueError(f"Rate label lint failure: {errs}")

    data_dir = default_data_dir()
    hyg = HYGCatalogue(data_dir / "hyg_v44.csv.gz")
    sun_p0, sun_v0, _ = sun_galactocentric_state(r0_kpc=8.178)
    star_recs = [hyg.get_star(name) for name in TRACKED_STARS]

    pos0 = np.stack([sun_p0] + [r.gc_pos_kpc for r in star_recs], axis=0)
    vel0 = np.stack([sun_v0] + [r.gc_vel_kpc_myr for r in star_recs], axis=0)

    # Integrate densely from -6.0 Myr to +12.5 Myr so the Sun's trailing ribbon is long and smooth.
    pot = MilkyWayPotential()
    t_past = np.linspace(0.0, -6.0, 90)
    past_sim = integrate_galactic_orbits(pos0[:1], vel0[:1], t_past, potential=pot, max_dt_myr=0.04)
    sun_past_kpc = past_sim["pos_kpc"][::-1, 0, :]

    frame_epochs_myr = np.array([0.0, 0.25, 4.2, 12.5], dtype=np.float64)
    t_dense = np.linspace(0.0, 12.5, 160)
    fwd_sim = integrate_galactic_orbits(pos0, vel0, t_dense, potential=pot, max_dt_myr=0.04)

    # Full continuous solar trajectory in scene coordinates.
    all_sun_kpc = np.vstack([sun_past_kpc[:-1], fwd_sim["pos_kpc"][:, 0, :]])
    dummy_stars = np.zeros((len(all_sun_kpc), 1, 3), dtype=np.float64)
    mapped_sun_trail = apply_scale_map(
        "galactic_neighborhood_v1",
        sun_gc_kpc=all_sun_kpc,
        bodies_gc_kpc=dummy_stars,
        galaxy_radius_units=42.0,
        galaxy_radius_kpc=15.0,
        local_bubble_exaggeration=14.0,
    )["sun_scene_xyz"]

    # Map tracked stars at exact frame epochs (0, 0.25, 4.2, 12.5 Myr).
    epoch_indices = [int(np.argmin(np.abs(t_dense - t_val))) for t_val in frame_epochs_myr]
    sun_frames_kpc = fwd_sim["pos_kpc"][epoch_indices, 0, :]
    stars_frames_kpc = fwd_sim["pos_kpc"][epoch_indices, 1:, :]
    dist_ly = np.linalg.norm(stars_frames_kpc - sun_frames_kpc[:, None, :], axis=-1) * (1000.0 * PC_TO_LY)

    mapped_frames = apply_scale_map(
        "galactic_neighborhood_v1",
        sun_gc_kpc=sun_frames_kpc,
        bodies_gc_kpc=stars_frames_kpc,
        galaxy_radius_units=42.0,
        galaxy_radius_kpc=15.0,
        local_bubble_exaggeration=14.0,
    )

    # Background HYG stars around the Sun at t=0.
    bg = hyg.background_stars(mag_limit=5.8)
    bg_gc_kpc = sun_p0[None, :] + (bg["pos_pc"] / 1000.0)
    bg_mapped = apply_scale_map(
        "galactic_neighborhood_v1",
        sun_gc_kpc=sun_p0[None, :],
        bodies_gc_kpc=bg_gc_kpc[None, :, :],
        galaxy_radius_units=42.0,
        galaxy_radius_kpc=15.0,
        local_bubble_exaggeration=14.0,
    )["bodies_scene_xyz"][0]

    # Sample up to 2000 local stars so foreground starfield is dense and colorful without clutter.
    keep_n = min(1800, len(bg_mapped))
    order_mag = np.argsort(bg["mag"])[:keep_n]

    # Past trail index anchor.
    n_past = len(sun_past_kpc) - 1
    frames_info = []
    camera_poses = [
        {"dist": 12.5, "elev_deg": 18.0, "azim_deg": -38.0, "target_mode": "sun"},
        {"dist": 26.0, "elev_deg": 38.0, "azim_deg": -15.0, "target_mode": "blend_25"},
        {"dist": 60.0, "elev_deg": 62.0, "azim_deg": 32.0, "target_mode": "blend_65"},
        {"dist": 94.0, "elev_deg": 74.0, "azim_deg": 72.0, "target_mode": "center"},
    ]

    for f_idx, e_idx in enumerate(epoch_indices):
        trail_end = n_past + e_idx + 1
        trail_start = max(0, trail_end - 110)
        stars_dict = {}
        for s_idx, s_name in enumerate(TRACKED_STARS):
            stars_dict[s_name] = {
                "xyz": [float(v) for v in mapped_frames["bodies_scene_xyz"][f_idx, s_idx]],
                "dist_ly": float(dist_ly[f_idx, s_idx]),
                "mag": float(star_recs[s_idx].mag),
                "ci": float(star_recs[s_idx].ci),
            }
        frames_info.append(
            {
                "frame": f_idx,
                "t_sec": float(f_idx * 8.0),
                "t_yr": float(t_dense[e_idx] * 1e6),
                "rate_label": rate_labels[f_idx],
                "sun_xyz": [float(v) for v in mapped_frames["sun_scene_xyz"][f_idx]],
                "trail_xyz": mapped_sun_trail[trail_start:trail_end].tolist(),
                "camera": camera_poses[f_idx],
                "stars": stars_dict,
            }
        )

    payload = {
        "hook_lines": HOOK_LINES,
        "frames": frames_info,
        "bg_stars": {
            "xyz": bg_mapped[order_mag].tolist(),
            "mag": bg["mag"][order_mag].tolist(),
            "ci": bg["ci"][order_mag].tolist(),
        },
    }
    payload_path = out_dir / "phase2_scene_payload.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload_path


def _blender_render_3d(payload_path: Path, out_dir: Path) -> None:
    import bpy
    import numpy as np

    from blender_kit.camera_rigs import apply_camera_pose, create_camera
    from blender_kit.compat_53 import (
        PALETTE_HEX,
        configure_eevee_render,
        reset_scene,
        setup_fog_glow_compositor,
        setup_observatory_world,
        update_scene_frame,
    )
    from blender_kit.galaxy_builder import (
        build_point_cloud_starfield,
        build_procedural_galaxy,
        starfield_attributes_from_hyg,
    )
    from blender_kit.materials import (
        build_tapered_trail_ribbon,
        bv_to_linear_rgb,
        make_hero_planet,
        update_trail_ribbon,
    )
    from blender_kit.project_2d import project_world_points, write_screen_anchors

    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    scene = reset_scene()
    configure_eevee_render(scene, width=1080, height=1920, samples=16, fps=30)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.65, size=0.68)

    # Procedural golden spiral galaxy with dark Sgr A* marker + cyan wave curves.
    build_procedural_galaxy(
        name="MilkyWay",
        radius_units=42.0,
        n_stars=7500,
        solar_radius_units=22.9,
        include_sgr_a=True,
        include_cyan_waves=True,
        seed=42,
    )

    # HYG point-cloud local starfield around Sun.
    bg = payload["bg_stars"]
    bg_attrs = starfield_attributes_from_hyg(
        np.asarray(bg["xyz"], dtype=np.float32),
        np.asarray(bg["mag"], dtype=np.float64),
        np.asarray(bg["ci"], dtype=np.float64),
        mag_limit=5.8,
        min_radius=0.04,
        max_radius=0.19,
        min_strength=0.40,
        max_strength=3.6,
    )
    build_point_cloud_starfield(
        name="HYG_Starfield",
        positions=bg_attrs["positions"],
        radii=bg_attrs["radii"],
        colors_linear=bg_attrs["colors"],
        strengths=bg_attrs["strengths"],
        subdivisions=1,
    )

    # Hero Sun + 2K NASA textured planets (Earth and Saturn) near frame 0 solar position.
    sun0 = np.asarray(payload["frames"][0]["sun_xyz"], dtype=np.float64)
    sun_obj = make_hero_planet("Sun", radius=1.05, location=tuple(sun0), segments=48, rings=24)

    sun_light_data = bpy.data.lights.new("SunKeyLight", "POINT")
    sun_light_data.energy = 1400.0
    sun_light_data.color = (1.0, 0.94, 0.84)
    sun_light = bpy.data.objects.new("SunKeyLight", sun_light_data)
    scene.collection.objects.link(sun_light)
    sun_light.location = tuple(sun0)

    earth_offset = np.array([2.25, -1.65, 0.45])
    saturn_offset = np.array([-2.95, 1.85, -0.40])
    earth_obj = make_hero_planet("Earth", radius=0.92, location=tuple(sun0 + earth_offset))
    saturn_obj = make_hero_planet("Saturn", radius=0.72, location=tuple(sun0 + saturn_offset))

    # Tracked named stars rendered as point-cloud spheres so dots sit cleanly on 3D stars.
    f0_stars = payload["frames"][0]["stars"]
    tracked_names = list(f0_stars.keys())
    t_pos0 = np.asarray([f0_stars[n]["xyz"] for n in tracked_names], dtype=np.float32)
    t_col = np.ones((len(tracked_names), 4), dtype=np.float32)
    t_rad = np.full(len(tracked_names), 0.22, dtype=np.float32)
    t_str = np.full(len(tracked_names), 3.4, dtype=np.float32)
    for idx, n in enumerate(tracked_names):
        r, g, b = bv_to_linear_rgb(f0_stars[n]["ci"])
        t_col[idx, :3] = [r, g, b]
    tracked_mesh_obj = build_point_cloud_starfield(
        name="TrackedStars",
        positions=t_pos0,
        radii=t_rad,
        colors_linear=t_col,
        strengths=t_str,
        subdivisions=2,
    )

    trail_obj = build_tapered_trail_ribbon(
        name="SunTrail",
        points_xyz=payload["frames"][0]["trail_xyz"],
        radius=0.20,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=5.2,
        tail_strength=0.12,
        tail_alpha=0.04,
        radial_segments=10,
        taper_tail_ratio=0.14,
        smooth_subdivisions=2,
    )

    cam = create_camera(scene, lens_mm=50.0, clip_start=0.05, clip_end=2500.0)
    anchors_frames: list[dict[str, Any]] = []

    for f_info in payload["frames"]:
        f_idx = int(f_info["frame"])
        sun_xyz = np.asarray(f_info["sun_xyz"], dtype=np.float64)

        sun_obj.location = tuple(sun_xyz)
        sun_light.location = tuple(sun_xyz)
        earth_obj.location = tuple(sun_xyz + earth_offset)
        saturn_obj.location = tuple(sun_xyz + saturn_offset)

        # Update tracked star mesh vertex positions directly for this epoch.
        mesh = tracked_mesh_obj.data
        for v_idx, s_name in enumerate(tracked_names):
            mesh.vertices[v_idx].co = tuple(f_info["stars"][s_name]["xyz"])
        mesh.update()

        update_trail_ribbon(
            trail_obj,
            points_xyz=f_info["trail_xyz"],
            radius=0.20,
            radial_segments=10,
            taper_tail_ratio=0.14,
            smooth_subdivisions=2,
        )

        cam_cfg = f_info["camera"]
        t_mode = cam_cfg["target_mode"]
        if t_mode == "sun":
            tgt = sun_xyz
        elif t_mode == "blend_25":
            tgt = sun_xyz * 0.72
        elif t_mode == "blend_65":
            tgt = sun_xyz * 0.25
        else:
            tgt = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        el = math.radians(float(cam_cfg["elev_deg"]))
        az = math.radians(float(cam_cfg["azim_deg"]))
        dist = float(cam_cfg["dist"])
        cam_pos = tgt + np.array(
            [
                dist * math.cos(el) * math.cos(az),
                dist * math.cos(el) * math.sin(az),
                dist * math.sin(el),
            ]
        )
        apply_camera_pose(cam, cam_pos, tgt)
        update_scene_frame(scene, f_idx)

        pts_map = {s_name: f_info["stars"][s_name]["xyz"] for s_name in tracked_names}
        meta_map = {
            s_name: {
                "dist_ly": f_info["stars"][s_name]["dist_ly"],
                "priority": float(len(tracked_names) - i),
            }
            for i, s_name in enumerate(tracked_names)
        }
        # Also track Earth and Sgr A* at frames where they are hero subjects.
        if f_idx == 0:
            pts_map["Earth"] = tuple(earth_obj.location)
            meta_map["Earth"] = {"value_text": "1.0 AU", "priority": 50.0}
        if f_idx >= 2:
            pts_map["Sgr A*"] = (0.0, 0.0, 0.0)
            meta_map["Sgr A*"] = {"value_text": "26,670 ly", "priority": 50.0}

        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map)
        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": f_info["t_sec"],
                "t_yr": f_info["t_yr"],
                "rate_label": f_info["rate_label"],
                "anchors": proj,
            }
        )

        scene.render.filepath = str(out_dir / f"raw_frame_{f_idx:04d}.png")
        bpy.ops.render.render(write_still=True)

    write_screen_anchors(out_dir / "screen_anchors.json", 1080, 1920, 30, anchors_frames)


def _composite_and_verify_hud(payload_path: Path, out_dir: Path) -> None:
    from PIL import Image

    from blender_kit.project_2d import load_screen_anchors
    from hud_overlay.draw_hud import composite_hud_over_3d, format_star_clock, render_hud_frame
    from hud_overlay.layout_solver import HudLayoutSolver
    from verify.verify_hud_bounds import verify_hud_bounds

    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    anchors_data = load_screen_anchors(out_dir / "screen_anchors.json")
    hook_lines = payload["hook_lines"]

    solver = HudLayoutSolver(mode="right_column_docked", max_visible_labels=12)
    layouts = solver.solve_sequence(
        frames_anchors=anchors_data["frames"],
        hook_lines=hook_lines,
        distance_unit="ly",
        distance_decimals=1,
    )

    # Assert Gate B2 bounds across all 4 frames (skip slew check because 4 frames jump across 0/25/60/90%).
    gate = verify_hud_bounds(
        anchors_or_path=anchors_data,
        solved_layouts=layouts,
        min_margin_px=6.0,
        max_slew_px=5000.0,
    )
    if not gate.passed:
        raise RuntimeError(f"Phase 2 test sheet HUD bounds failed: {gate.errors}")
    print("Test sheet HUD bounds:", json.dumps(gate.metrics))

    panels: list[Image.Image] = []
    for idx, layout in enumerate(layouts):
        f_info = payload["frames"][idx]
        hud_img = render_hud_frame(
            layout=layout,
            hook_lines=hook_lines,
            clock_text=format_star_clock(f_info["t_yr"]),
            rate_label=f_info["rate_label"],
            supersample=2,
        )
        raw_png = out_dir / f"raw_frame_{idx:04d}.png"
        comp_png = out_dir / f"frame_{idx}.png"
        composite_hud_over_3d(raw_png, hud_img, comp_png)
        panels.append(Image.open(comp_png).convert("RGB"))

    # Build 4-up contact sheet (half-size panels: 540x960 each -> 2160x960 horizontal strip).
    pw, ph = 540, 960
    sheet = Image.new("RGB", (pw * 4, ph), (5, 7, 11))
    for i, p in enumerate(panels):
        sheet.paste(p.resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 0))
    sheet.save(out_dir / "test_sheet_4up.png", format="PNG")
    print(f"Wrote 4 composite frames + test_sheet_4up.png in {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase 2 4-frame composite test sheet.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "phase2_audit")
    parser.add_argument("--render-3d", type=Path, default=None, help="Internal Blender pass flag")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    if args.render_3d is not None:
        _blender_render_3d(args.render_3d, args.out)
        return 0

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_path = _prepare_scene_payload(out_dir)

    cmd = [
        "blender",
        "-b",
        "--python-use-system-env",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--render-3d",
        str(payload_path),
        "--out",
        str(out_dir),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender render failed:\n{proc.stdout}\n{proc.stderr}")

    _composite_and_verify_hud(payload_path, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
