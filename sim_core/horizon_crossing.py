"""Crossing the Horizon Whole bake: two black holes, one star.

Truth method: a constants computation from published values, in
the manner of the light-day, size-weight, belt roll-up and Hill
sphere bakes. The table is declared in the film spec:

- Sagittarius A*: mass 4.15 x 10^6 solar masses (Gillessen et al.
  2017 and the GRAVITY Collaboration 2019, the value film 4 used).
- M87*: mass 6.5 x 10^9 solar masses (Event Horizon Telescope
  Collaboration 2019).
- The star: one Sun-like star, 1 solar mass and 1 solar radius,
  695,700 km (NASA Sun Fact Sheet). The solar mass in kg is the
  fact-sheet value 1.9885 x 10^30 kg.

From those values the bake computes, for each hole, the
Schwarzschild radius 2 G M / c^2 and the star's tidal disruption
radius R_star (M / m)^(1/3), and their ratio. At Sagittarius A*
the ratio comes out about 9.12: the disruption radius sits far
outside the horizon, so the star comes apart in the open. At
M87* it comes out about 0.068: the disruption radius lies
inside the horizon, so the star crosses whole.

The encounters themselves are staged drawings of those computed
outcomes, not integrations, and SCRIPT.md and GATE.md say so.
Each star falls on a declared staged path toward its hole,
stretching by the tide's own scaling (the drawn stretch factor
1 + 1.4 (r_t / r)^3, which is 2.4 at the disruption radius and
about 1.0004 at M87*'s horizon, so the second star shows no
visible stretch, the honest result). At Sagittarius A* the star
gives way at the computed disruption radius to a seeded field
of 90 stream pieces that arc on around the hole; at M87* the
star reaches the horizon whole and shrinks away across it.

Two display mappings are declared, not hidden. First, the two
encounters cannot share one true scale and stay readable (the
horizons differ by a factor of about 1,566), so each encounter
is drawn at its own scale: Sagittarius A*'s horizon at 0.55
units of radius, M87*'s at 3.2 units, and the panel states the
scales. Inside each encounter the horizon and the disruption
radius keep their true ratio. Second, the star is drawn
enlarged at both scales (about 9.6 times at the first, about
2,590 times at the second), since at either encounter scale its
true size would be a speck; the settled panel and SCRIPT.md
state the enlargements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.horizon_crossing_math import (
    circle_points,
    schwarzschild_radius_km,
    smoothstep,
    tidal_radius_km,
    tidal_stretch,
    window_u,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "TWO STAGED ENCOUNTERS"
RATE_TEXT = "DRAWN FROM THE COMPUTED RADII"
PLANES = ("xy", "xz", "yz")

ENC1_START_R_RT = 2.2
ENC1_THETA_START_DEG = 130.0
ENC1_THETA_END_DEG = 96.0
ENC2_START_R_RS = 2.6
ENC2_THETA_START_DEG = 125.0
ENC2_THETA_END_DEG = 101.0


def horizon_crossing_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared values."""
    cfg = spec.subjects.horizon_crossing
    if cfg is None:
        raise ValueError("horizon_crossing template requires subjects.horizon_crossing")
    sun_kg = float(cfg.sun_mass_kg)
    star_mass_kg = float(cfg.star_mass_msun) * sun_kg
    star_radius_km = float(cfg.star_radius_km)

    holes: list[dict[str, Any]] = []
    for name, mass_msun, centre_x, rs_units in (
        ("Sagittarius A*", float(cfg.sagra_mass_msun), float(cfg.sgra_centre_x_units), float(cfg.sgra_rs_units)),
        ("M87*", float(cfg.m87_mass_msun), float(cfg.m87_centre_x_units), float(cfg.m87_rs_units)),
    ):
        mass_kg = mass_msun * sun_kg
        rs_km = schwarzschild_radius_km(mass_kg)
        rt_km = tidal_radius_km(star_radius_km, mass_kg, star_mass_kg)
        km_per_unit = rs_km / rs_units
        holes.append(
            {
                "name": name,
                "mass_msun": mass_msun,
                "mass_kg": mass_kg,
                "rs_km": rs_km,
                "rt_km": rt_km,
                "ratio": rt_km / rs_km,
                "centre_units": np.array([centre_x, 0.0, 0.0], dtype=np.float64),
                "rs_units": rs_units,
                "rt_units": (rt_km / rs_km) * rs_units,
                "km_per_unit": km_per_unit,
                "star_true_radius_units": star_radius_km / km_per_unit,
                "star_enlargement": float(cfg.star_display_radius_units)
                / (star_radius_km / km_per_unit),
            }
        )
    return {
        "holes": holes,
        "by_name": {h["name"]: h for h in holes},
        "star_mass_kg": star_mass_kg,
        "star_radius_km": star_radius_km,
        "star_display_radius_units": float(cfg.star_display_radius_units),
    }


def _star_track(
    t_sec: np.ndarray,
    centre: np.ndarray,
    r_start_units: float,
    r_end_units: float,
    theta_start_deg: float,
    theta_end_deg: float,
    t_start: float,
    t_end: float,
    power_r: float,
    power_theta: float,
    km_per_unit: float,
    rt_km: float,
    star_display_radius: float,
    shrink: np.ndarray,
) -> dict[str, np.ndarray]:
    """One staged infall: per-frame position, scale and rotation.

    The star's centre follows the declared staged path (radius
    easing from r_start to r_end over [t_start, t_end] while the
    angle sweeps between the declared ends). The stretch at each
    frame is the tide formula at the star's drawn distance, the
    same formula for both encounters. shrink is the caller's
    per-frame visibility factor (fade in, crossing shrink).
    """
    u = np.clip((t_sec - t_start) / (t_end - t_start), 0.0, 1.0)
    r_units = r_end_units + (r_start_units - r_end_units) * (1.0 - u**power_r)
    theta = np.deg2rad(
        theta_end_deg + (theta_start_deg - theta_end_deg) * (1.0 - u**power_theta)
    )
    stretch = np.array(
        [tidal_stretch(r * km_per_unit, rt_km) for r in r_units], dtype=np.float64
    )
    perp = 1.0 / np.sqrt(stretch)
    scale = np.stack(
        [
            star_display_radius * stretch * shrink,
            star_display_radius * perp * shrink,
            star_display_radius * perp * shrink,
        ],
        axis=1,
    )
    xyz = centre[None, :] + np.stack(
        [r_units * np.cos(theta), r_units * np.sin(theta), np.zeros_like(r_units)],
        axis=1,
    )
    return {
        "xyz": xyz,
        "scale": scale,
        "rot_z": theta,
        "r_units": r_units,
        "theta_rad": theta,
        "stretch": stretch,
        "shrink": shrink,
    }


def bake_horizon_crossing(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a horizon_crossing film."""
    cfg = spec.subjects.horizon_crossing
    if cfg is None:
        raise ValueError("horizon_crossing template requires subjects.horizon_crossing")
    table = horizon_crossing_table(spec)
    sgra = table["by_name"]["Sagittarius A*"]
    m87 = table["by_name"]["M87*"]
    star_display = table["star_display_radius_units"]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    t_dis = float(cfg.enc1_disruption_sec)
    t_freeze = float(cfg.enc1_freeze_sec)
    t2_start = float(cfg.enc2_start_sec)
    t2_cross = float(cfg.enc2_crossing_sec)

    # Encounter 1: the star falls from 2.2 disruption radii to the
    # disruption radius, stretching as it comes, and shrinks away
    # over the 1.2 seconds after the crossing of that radius.
    shrink1 = 1.0 - window_u(t_sec, t_dis, t_dis + 1.2)
    star1 = _star_track(
        t_sec,
        sgra["centre_units"],
        ENC1_START_R_RT * sgra["rt_units"],
        sgra["rt_units"],
        ENC1_THETA_START_DEG,
        ENC1_THETA_END_DEG,
        0.0,
        t_dis,
        2.2,
        1.3,
        sgra["km_per_unit"],
        sgra["rt_km"],
        star_display,
        shrink1,
    )
    theta_disrupt = float(star1["theta_rad"][int(round(t_dis * float(spec.fps)))])

    # The stream pieces: a seeded field that takes over at the
    # disruption radius and arcs on around the hole. Each piece
    # has its own delay, speed, end radius and wrap angle from the
    # seed; the pieces freeze at enc1_freeze_sec, when the camera
    # leaves the first encounter.
    rng = np.random.default_rng(int(cfg.fragment_seed))
    n_frag = int(cfg.fragment_count)
    frag_delay = rng.uniform(0.0, 1.6, n_frag)
    frag_speed = rng.uniform(0.7, 1.35, n_frag)
    frag_r_end = rng.uniform(0.62, 1.50, n_frag)
    frag_swing = np.deg2rad(35.0 + 130.0 * (frag_speed - 0.7) / 0.65)
    frag_z = rng.uniform(-0.07, 0.07, n_frag)
    frag_size = rng.uniform(0.045, 0.11, n_frag)
    t_eff = np.minimum(t_sec, t_freeze)
    frag_xyz = np.zeros((n_frag, n_frames, 3), dtype=np.float64)
    frag_scale = np.zeros((n_frag, n_frames, 3), dtype=np.float64)
    frag_rot = np.zeros((n_frag, n_frames), dtype=np.float64)
    frag_u_all = np.zeros((n_frag, n_frames), dtype=np.float64)
    for j in range(n_frag):
        u = window_u(t_eff, t_dis + float(frag_delay[j]), t_dis + float(frag_delay[j]) + 5.2)
        su = smoothstep(u)
        r_j = sgra["rt_units"] * (1.0 - su * (1.0 - float(frag_r_end[j]) / sgra["rt_units"]))
        theta_j = theta_disrupt - su * float(frag_swing[j])
        vis = smoothstep(u / 0.18) * np.clip(
            (r_j - 0.98 * sgra["rs_units"]) / (0.35 * sgra["rs_units"]), 0.0, 1.0
        )
        length = float(frag_size[j]) * (1.0 + 2.2 * u) * vis
        width = float(frag_size[j]) * vis
        frag_xyz[j] = sgra["centre_units"][None, :] + np.stack(
            [
                r_j * np.cos(theta_j),
                r_j * np.sin(theta_j),
                float(frag_z[j]) * su,
            ],
            axis=1,
        )
        frag_scale[j] = np.stack(
            [length, np.full(n_frames, width), np.full(n_frames, width)], axis=1
        )
        # The pieces lie along the stream: their long axis follows
        # the direction across the radius, the wrap direction.
        frag_rot[j] = theta_j - np.pi / 2.0
        frag_u_all[j] = u

    # Encounter 2: the same star fades in far out at its own
    # scale, falls to the horizon with the same stretch formula
    # (which gives it no visible stretch there), and shrinks away
    # across the horizon over 0.9 seconds.
    shrink2 = window_u(t_sec, t2_start, t2_start + 0.6) * (
        1.0 - window_u(t_sec, t2_cross, t2_cross + 0.9)
    )
    star2 = _star_track(
        t_sec,
        m87["centre_units"],
        ENC2_START_R_RS * m87["rs_units"],
        m87["rs_units"],
        ENC2_THETA_START_DEG,
        ENC2_THETA_END_DEG,
        t2_start,
        t2_cross,
        2.0,
        1.2,
        m87["km_per_unit"],
        m87["rt_km"],
        star_display,
        shrink2,
    )

    # The disruption radius rings for the first encounter: three
    # great circles at the drawn disruption radius.
    rt_rings = np.stack(
        [circle_points(sgra["rt_units"], plane) + sgra["centre_units"] for plane in PLANES],
        axis=0,
    )

    npz_payload.update(
        {
            "bh_names": np.asarray([h["name"] for h in table["holes"]]),
            "bh_mass_msun": np.asarray([h["mass_msun"] for h in table["holes"]]),
            "bh_mass_kg": np.asarray([h["mass_kg"] for h in table["holes"]]),
            "bh_rs_km": np.asarray([h["rs_km"] for h in table["holes"]]),
            "bh_rt_km": np.asarray([h["rt_km"] for h in table["holes"]]),
            "bh_ratio": np.asarray([h["ratio"] for h in table["holes"]]),
            "bh_rs_units": np.asarray([h["rs_units"] for h in table["holes"]]),
            "bh_rt_units": np.asarray([h["rt_units"] for h in table["holes"]]),
            "bh_centre_units": np.stack([h["centre_units"] for h in table["holes"]], axis=0),
            "bh_km_per_unit": np.asarray([h["km_per_unit"] for h in table["holes"]]),
            "star_mass_kg": np.asarray(table["star_mass_kg"], dtype=np.float64),
            "star_radius_km": np.asarray(table["star_radius_km"], dtype=np.float64),
            "star_display_radius_units": np.asarray(star_display, dtype=np.float64),
            "star_enlargement": np.asarray(
                [h["star_enlargement"] for h in table["holes"]], dtype=np.float64
            ),
            "star1_xyz": star1["xyz"],
            "star1_scale": star1["scale"],
            "star1_rot_z": star1["rot_z"],
            "star1_r_units": star1["r_units"],
            "star1_stretch": star1["stretch"],
            "star2_xyz": star2["xyz"],
            "star2_scale": star2["scale"],
            "star2_rot_z": star2["rot_z"],
            "star2_r_units": star2["r_units"],
            "star2_stretch": star2["stretch"],
            "frag_xyz": frag_xyz.astype(np.float32),
            "frag_scale": frag_scale.astype(np.float32),
            "frag_rot_z": frag_rot.astype(np.float32),
            "frag_u": frag_u_all.astype(np.float32),
            "rt_rings_xyz": rt_rings,
            "theta_disrupt_rad": np.asarray(theta_disrupt, dtype=np.float64),
            "enc1_disruption_sec": np.asarray(t_dis, dtype=np.float64),
            "enc1_freeze_sec": np.asarray(t_freeze, dtype=np.float64),
            "enc2_start_sec": np.asarray(t2_start, dtype=np.float64),
            "enc2_crossing_sec": np.asarray(t2_cross, dtype=np.float64),
            "fragment_count": np.asarray(n_frag, dtype=np.int64),
        }
    )
    summary["horizon_crossing"] = {
        "star_mass_kg": table["star_mass_kg"],
        "star_radius_km": table["star_radius_km"],
        "star_display_radius_units": star_display,
        "holes": [
            {
                "name": h["name"],
                "mass_msun": h["mass_msun"],
                "rs_km": round(h["rs_km"], 1),
                "rt_km": round(h["rt_km"], 1),
                "ratio": round(h["ratio"], 4),
                "rs_units": h["rs_units"],
                "rt_units": round(h["rt_units"], 4),
                "km_per_unit": round(h["km_per_unit"], 1),
                "star_true_radius_units": round(h["star_true_radius_units"], 6),
                "star_enlargement": round(h["star_enlargement"], 2),
            }
            for h in table["holes"]
        ],
        "rs_ratio_m87_over_sgra": round(m87["rs_km"] / sgra["rs_km"], 2),
        "enc1_stretch_at_disruption": round(float(star1["stretch"][int(round(t_dis * float(spec.fps)))]), 4),
        "enc2_stretch_at_horizon": round(float(star2["stretch"][int(round(t2_cross * float(spec.fps)))]), 6),
        "fragment_count": n_frag,
        "fragment_seed": int(cfg.fragment_seed),
    }
    if cfg.values_source:
        summary["credits"].append(f"Body values: {cfg.values_source}.")
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice directions on a far sphere.
    hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
    hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    bg_pos_pc = hyg_slice["pos_pc"]
    if len(bg_pos_pc) > 0:
        norms = np.linalg.norm(bg_pos_pc, axis=-1, keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        bg_scene_xyz = (bg_pos_pc / safe) * BG_SPHERE_RADIUS_UNITS
    else:
        bg_scene_xyz = np.zeros((0, 3), dtype=np.float64)
    np.savez_compressed(
        out_path / "bg_stars_hyg.npz",
        hyg_id=hyg_slice["hyg_id"],
        scene_xyz=bg_scene_xyz.astype(np.float32),
        dist_ly=hyg_slice["dist_ly"].astype(np.float32),
        mag=hyg_slice["mag"].astype(np.float32),
        absmag=hyg_slice["absmag"].astype(np.float32),
        ci=hyg_slice["ci"].astype(np.float32),
    )
    summary["bg_stars_count"] = int(len(bg_scene_xyz))

    # Frame manifest: camera targets are the two hole centres.
    # The clock states plainly what the film is: two staged
    # encounters drawn from the computed radii.
    sgra_track = np.tile(sgra["centre_units"], (n_frames, 1))
    m87_track = np.tile(m87["centre_units"], (n_frames, 1))
    anchor_map: dict[str, np.ndarray] = {"sgra": sgra_track, "m87": m87_track}
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    manifest = build_frame_manifest(
        slug=spec.slug,
        template=spec.template,
        mode=spec.mode,
        width=spec.resolution[0],
        height=spec.resolution[1],
        fps=spec.fps,
        duration_sec=spec.duration_sec,
        hook_lines=spec.hook.lines,
        hook_color=spec.hook.color,
        hud_cfg=spec.hud.model_dump(),
        scale_map_cfg=spec.scale_map.model_dump(),
        sun_galactic_cfg=spec.subjects.sun_galactic.model_dump(),
        tracked_stars=[],
        t_sec=t_sec,
        t_yr=t_yr,
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=sgra_track,
        camera_poses=camera_poses,
        galaxy_rotation_sign=1.0,
        omega_gal_rad_per_myr=0.0,
        camera_keyframes=[kf.model_dump() for kf in spec.camera.keyframes],
        camera_settings={
            "dist_interp": spec.camera.dist_interp,
            "sensor_fit": spec.camera.sensor_fit,
            "fov_x_deg": spec.camera.fov_x_deg,
            "lens_mm": float(cam_interp.rig.lens_mm),
            "lens_mm_spec": float(spec.camera.lens_mm),
            "motion_blur": bool(spec.camera.motion_blur),
            "motion_blur_shutter": float(spec.camera.motion_blur_shutter),
            "max_ang_vel_deg_s": float(spec.camera.max_ang_vel_deg_s),
        },
    )
    for frame_meta in manifest["frames"]:
        frame_meta["clock_text"] = CLOCK_TEXT
        frame_meta["rate_label"] = RATE_TEXT
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
