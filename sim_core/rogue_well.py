"""A Well With No Sun bake: one rogue planet, two sheets.

Truth method: a constants computation from published values, in
the manner of the light-day, size-weight, belt roll-up, Hill
sphere, horizon crossing and eighty Jupiters bakes. The declared
table:

- Jupiter: radius 69,911 km, mass 1.8982 x 10^27 kg (NASA
  Planetary Fact Sheet). Declared only as the conversion body:
  the planet's published values are stated in Jupiter units.
- PSO J318.5-22, a free-floating planet with no host star: mass
  6.5 Jupiter masses and radius 1.53 Jupiter radii (Liu et al.
  2013, ApJ 777, L20, the discovery paper, at the Beta Pictoris
  moving group age of 12 Myr the paper adopts: mass 6.5 (-1.0,
  +1.3) Jupiter masses, radius 1.53 (-0.03, +0.02) Jupiter
  radii, log g 3.86 from the same evolutionary models).
- The Sun: radius 695,700 km, mass 1.9885 x 10^30 kg (NASA Sun
  Fact Sheet).

From those values the bake computes the planet's mass in
kilograms and in Suns, its radius in kilometres, its mean
density, surface gravity and escape speed, and the Sun's escape
speed. (The planet's computed log g is 3.86, the discovery
paper's own model value.)

Well depth follows the well ladder scale, the gravity sheet
line's declared depth measure (sim_core/gravity_sheet.py, the
played scale Sai settled on Dec 3, 2026): depth is a log map on
surface potential, depth = 17 x log10(1 + (v_esc / v_ref)^2) /
log10(1 + (c / v_ref)^2), with v_ref the Moon's escape speed
derived through the ladder's own ladder_reference_v_esc from
the ladder film's declared Moon rung (3.694 x 10^-8 solar
masses, 1,737.0 km). The Moon lands at 0.50 units and a black
hole, whose escape speed is c, lands on the 17-unit cap. Every
depth in this film comes out of that one map, computed through
the gravity sheet module's own functions: the planet's well is
5.73 units deep, the Sun's is 8.05 (the ladder film's own Sun
rung, from its declared inputs, reads 8.05 as well).

The contrast: the same planet set at the declared distance of
1 AU from the Sun. The sheet there sits inside the Sun's well
at the ladder depth of the local escape speed (42.12 km/s,
giving a sink of 4.16 units), and the slope it rides is the
Sun's pull at that distance, 5.93 mm/s^2. The rogue planet's
sheet sits at zero: flat, level, unsunk, its own well the only
dent.

Display mapping: body sizes follow the ladder's power map on
true radius (ladder_display_radius), so the Sun draws at 0.675
units and the planet at 0.447, the same sizes the ladder scale
gives them. Each funnel is the sheet line's Plummer profile
(evaluate_sheet_height_and_normals) with its centre depth set
by the ladder map; the funnel widths (eps) and mouths (r_cut)
are declared display choices, as on the ladder rungs, and set
width only, never depth. Each body seats on the full sheet with
the sheet line's z-only seat lift (seat_spheres_on_sheet), so
its lower pole rests at its funnel's lowest point. The bound
view's drawn sink and slope at the planet's seat, measured off
the drawn Sun funnel in the summary, are display readings of
the drawn profile; the panel prints the computed physical sink
and slope at 1 AU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core import gravity_sheet as gs
from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.rogue_well_math import (
    body_stats,
    ladder_depth,
    orbit_escape_speed_km_s,
    planet_mass_kg,
    planet_radius_km,
    star_pull_ms2,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"


def rogue_well_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared values."""
    cfg = spec.subjects.rogue_well
    if cfg is None:
        raise ValueError("rogue_well template requires subjects.rogue_well")

    # The ladder scale's reference: the Moon rung of
    # the-well-ladder, through the ladder's own function, so this
    # film's depths sit on the ladder film's scale exactly.
    v_ref = gs.ladder_reference_v_esc(
        [
            {
                "name": "Moon",
                "mass_msun": float(cfg.ladder_moon_mass_msun),
                "radius_km": float(cfg.ladder_moon_radius_km),
                "kind": "body",
            }
        ]
    )
    moon_depth = gs.ladder_display_depth(v_ref, v_ref)

    p_mass_kg = planet_mass_kg(float(cfg.planet_mass_mjup), float(cfg.jupiter_mass_kg))
    p_radius_km = planet_radius_km(
        float(cfg.planet_radius_rjup), float(cfg.jupiter_radius_km)
    )
    p_stats = body_stats(p_radius_km, p_mass_kg)
    s_stats = body_stats(float(cfg.sun_radius_km), float(cfg.sun_mass_kg))
    p_depth = gs.ladder_display_depth(p_stats["v_esc_kms"], v_ref)
    s_depth = gs.ladder_display_depth(s_stats["v_esc_kms"], v_ref)
    if not s_depth > p_depth:
        raise ValueError("rogue_well: the star's well must run deeper than the planet's")

    orbit_km = float(cfg.orbit_distance_au) * float(cfg.au_km)
    orbit_v = orbit_escape_speed_km_s(float(cfg.sun_mass_kg), orbit_km)
    sink_depth = gs.ladder_display_depth(orbit_v, v_ref)
    pull_ms2 = star_pull_ms2(float(cfg.sun_mass_kg), orbit_km)

    planet = {
        "name": str(cfg.planet_name),
        "mass_mjup": float(cfg.planet_mass_mjup),
        "radius_rjup": float(cfg.planet_radius_rjup),
        "mass_kg": p_mass_kg,
        "mass_msun": p_mass_kg / float(cfg.sun_mass_kg),
        "radius_km": p_radius_km,
        "density_kg_m3": p_stats["density_kg_m3"],
        "g_ms2": p_stats["g_ms2"],
        "log_g_cgs": float(np.log10(p_stats["g_ms2"] * 100.0)),
        "v_esc_kms": p_stats["v_esc_kms"],
        "depth_units": p_depth,
        "radius_units": gs.ladder_display_radius(p_radius_km),
        "hex": str(cfg.planet_hex or ""),
    }
    sun = {
        "name": "Sun",
        "mass_kg": float(cfg.sun_mass_kg),
        "mass_mjup": float(cfg.sun_mass_kg) / float(cfg.jupiter_mass_kg),
        "radius_km": float(cfg.sun_radius_km),
        "density_kg_m3": s_stats["density_kg_m3"],
        "g_ms2": s_stats["g_ms2"],
        "v_esc_kms": s_stats["v_esc_kms"],
        "depth_units": s_depth,
        "radius_units": gs.ladder_display_radius(float(cfg.sun_radius_km)),
        "hex": str(cfg.sun_hex or ""),
    }

    sun_well = {
        "x": float(cfg.sun_x_units),
        "y": 0.0,
        "W": s_depth * float(cfg.sun_funnel_eps),
        "eps": float(cfg.sun_funnel_eps),
        "r_cut": float(cfg.sun_funnel_r_cut),
    }
    planet_well_bound = {
        "x": float(cfg.planet_x_units),
        "y": 0.0,
        "W": p_depth * float(cfg.planet_funnel_eps),
        "eps": float(cfg.planet_funnel_eps),
        "r_cut": float(cfg.planet_funnel_r_cut),
    }
    planet_well_rogue = dict(planet_well_bound, x=float(cfg.rogue_centre_x_units))

    bound_xy = np.array(
        [[float(cfg.sun_x_units), 0.0], [float(cfg.planet_x_units), 0.0]],
        dtype=np.float64,
    )
    bound_radii = np.array([sun["radius_units"], planet["radius_units"]])
    bound_seated = gs.seat_spheres_on_sheet(
        bound_xy,
        bound_radii,
        [sun_well, planet_well_bound],
        eta=[gs.seat_eta("Sun"), gs.seat_eta(str(cfg.planet_name))],
    )
    rogue_seated = gs.seat_spheres_on_sheet(
        np.array([[float(cfg.rogue_centre_x_units), 0.0]], dtype=np.float64),
        np.array([planet["radius_units"]]),
        [planet_well_rogue],
        eta=[gs.seat_eta(str(cfg.planet_name))],
    )

    # Display readings at the bound planet's seat: the drawn Sun
    # funnel's height and slope there, from the drawn profile.
    seat_xy = np.array([[float(cfg.planet_x_units), 0.0]], dtype=np.float64)
    _z, normals = gs.evaluate_sheet_height_and_normals(seat_xy, [sun_well])
    z_sun_only, _n = gs.evaluate_sheet_height_and_normals(seat_xy, [sun_well])
    drawn_sink = float(-z_sun_only[0])
    n_z = float(normals[0, 2])
    drawn_slope = float(np.sqrt(max(0.0, 1.0 / (n_z * n_z) - 1.0))) if n_z > 0 else 0.0

    return {
        "planet": planet,
        "sun": sun,
        "bodies": [sun, planet],
        "v_ref_km_s": float(v_ref),
        "depth_cap": float(gs.LADDER_DEPTH_CAP),
        "moon_depth_units": float(moon_depth),
        "orbit_distance_au": float(cfg.orbit_distance_au),
        "orbit_distance_km": orbit_km,
        "orbit_escape_kms": float(orbit_v),
        "sink_depth_units": float(sink_depth),
        "star_pull_ms2": float(pull_ms2),
        "star_pull_mms2": float(pull_ms2 * 1000.0),
        "sun_well": sun_well,
        "planet_well_bound": planet_well_bound,
        "planet_well_rogue": planet_well_rogue,
        "sun_seat_xyz": bound_seated[0],
        "planet_bound_seat_xyz": bound_seated[1],
        "planet_rogue_seat_xyz": rogue_seated[0],
        "drawn_sink_units": drawn_sink,
        "drawn_slope_units": drawn_slope,
        "ladder_depth_check": float(
            ladder_depth(p_stats["v_esc_kms"], float(v_ref))
        ),
    }


def bake_rogue_well(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a rogue_well film."""
    cfg = spec.subjects.rogue_well
    if cfg is None:
        raise ValueError("rogue_well template requires subjects.rogue_well")
    table = rogue_well_table(spec)
    planet = table["planet"]
    sun = table["sun"]
    bodies = table["bodies"]
    names = [b["name"] for b in bodies]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    npz_payload.update(
        {
            "body_names": np.asarray(names),
            "body_hex": np.asarray([b["hex"] for b in bodies]),
            "body_radius_km": np.asarray([b["radius_km"] for b in bodies]),
            "body_mass_kg": np.asarray([b["mass_kg"] for b in bodies]),
            "body_mass_mjup": np.asarray(
                [sun["mass_mjup"], planet["mass_mjup"]]
            ),
            "body_density_kg_m3": np.asarray([b["density_kg_m3"] for b in bodies]),
            "body_g_ms2": np.asarray([b["g_ms2"] for b in bodies]),
            "body_v_esc_kms": np.asarray([b["v_esc_kms"] for b in bodies]),
            "body_depth_units": np.asarray([b["depth_units"] for b in bodies]),
            "body_radius_units": np.asarray([b["radius_units"] for b in bodies]),
            "planet_name": np.asarray(str(cfg.planet_name)),
            "planet_radius_rjup": np.asarray(
                float(cfg.planet_radius_rjup), dtype=np.float64
            ),
            "planet_log_g_cgs": np.asarray(planet["log_g_cgs"], dtype=np.float64),
            "v_ref_km_s": np.asarray(table["v_ref_km_s"], dtype=np.float64),
            "depth_cap": np.asarray(table["depth_cap"], dtype=np.float64),
            "moon_depth_units": np.asarray(
                table["moon_depth_units"], dtype=np.float64
            ),
            "orbit_distance_au": np.asarray(
                table["orbit_distance_au"], dtype=np.float64
            ),
            "orbit_distance_km": np.asarray(
                table["orbit_distance_km"], dtype=np.float64
            ),
            "orbit_escape_kms": np.asarray(
                table["orbit_escape_kms"], dtype=np.float64
            ),
            "sink_depth_units": np.asarray(
                table["sink_depth_units"], dtype=np.float64
            ),
            "star_pull_ms2": np.asarray(table["star_pull_ms2"], dtype=np.float64),
            "star_pull_mms2": np.asarray(table["star_pull_mms2"], dtype=np.float64),
            "sun_well_x": np.asarray(table["sun_well"]["x"], dtype=np.float64),
            "sun_well_W": np.asarray(table["sun_well"]["W"], dtype=np.float64),
            "sun_well_eps": np.asarray(table["sun_well"]["eps"], dtype=np.float64),
            "sun_well_r_cut": np.asarray(
                table["sun_well"]["r_cut"], dtype=np.float64
            ),
            "planet_well_W": np.asarray(
                table["planet_well_bound"]["W"], dtype=np.float64
            ),
            "planet_well_eps": np.asarray(
                table["planet_well_bound"]["eps"], dtype=np.float64
            ),
            "planet_well_r_cut": np.asarray(
                table["planet_well_bound"]["r_cut"], dtype=np.float64
            ),
            "planet_bound_x": np.asarray(float(cfg.planet_x_units), dtype=np.float64),
            "rogue_centre_x": np.asarray(
                float(cfg.rogue_centre_x_units), dtype=np.float64
            ),
            "sun_seat_xyz": np.asarray(table["sun_seat_xyz"], dtype=np.float64),
            "planet_bound_seat_xyz": np.asarray(
                table["planet_bound_seat_xyz"], dtype=np.float64
            ),
            "planet_rogue_seat_xyz": np.asarray(
                table["planet_rogue_seat_xyz"], dtype=np.float64
            ),
            "bound_sheet_cx": np.asarray(float(cfg.bound_sheet_cx), dtype=np.float64),
            "bound_sheet_sx": np.asarray(float(cfg.bound_sheet_sx), dtype=np.float64),
            "bound_sheet_sy": np.asarray(float(cfg.bound_sheet_sy), dtype=np.float64),
            "rogue_sheet_sx": np.asarray(float(cfg.rogue_sheet_sx), dtype=np.float64),
            "rogue_sheet_sy": np.asarray(float(cfg.rogue_sheet_sy), dtype=np.float64),
            "drawn_sink_units": np.asarray(
                table["drawn_sink_units"], dtype=np.float64
            ),
            "drawn_slope_units": np.asarray(
                table["drawn_slope_units"], dtype=np.float64
            ),
        }
    )
    summary["rogue_well"] = {
        "depth_measure": (
            "well ladder scale: log map on surface potential, "
            "depth = 17 x log10(1 + (v_esc/v_ref)^2) / log10(1 + (c/v_ref)^2), "
            "v_ref the Moon's escape speed"
        ),
        "v_ref_km_s": round(table["v_ref_km_s"], 5),
        "depth_cap": table["depth_cap"],
        "moon_depth_units": round(table["moon_depth_units"], 4),
        "orbit_distance_au": table["orbit_distance_au"],
        "orbit_distance_km": table["orbit_distance_km"],
        "orbit_escape_kms": round(table["orbit_escape_kms"], 2),
        "sink_depth_units": round(table["sink_depth_units"], 4),
        "star_pull_ms2": table["star_pull_ms2"],
        "star_pull_mms2": round(table["star_pull_mms2"], 3),
        "drawn_sink_units_at_planet_seat": round(table["drawn_sink_units"], 4),
        "drawn_slope_units_at_planet_seat": round(table["drawn_slope_units"], 5),
        "sun_well": table["sun_well"],
        "planet_well_bound": table["planet_well_bound"],
        "planet_well_rogue": table["planet_well_rogue"],
        "bodies": [
            {
                "name": b["name"],
                "radius_km": b["radius_km"],
                "mass_kg": b["mass_kg"],
                "density_kg_m3": round(b["density_kg_m3"], 1),
                "density_g_cm3": round(b["density_kg_m3"] / 1000.0, 3),
                "g_ms2": round(b["g_ms2"], 3),
                "v_esc_kms": round(b["v_esc_kms"], 2),
                "depth_units": round(b["depth_units"], 4),
                "radius_units": round(b["radius_units"], 4),
            }
            for b in bodies
        ],
        "planet_extra": {
            "mass_mjup": planet["mass_mjup"],
            "radius_rjup": planet["radius_rjup"],
            "mass_msun": round(planet["mass_msun"], 5),
            "log_g_cgs": round(planet["log_g_cgs"], 3),
        },
        "seats": {
            "sun": [float(v) for v in table["sun_seat_xyz"]],
            "planet_bound": [float(v) for v in table["planet_bound_seat_xyz"]],
            "planet_rogue": [float(v) for v in table["planet_rogue_seat_xyz"]],
        },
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

    # Frame manifest: both views are fixed; only the camera moves.
    # The clock states plainly that no time passes.
    sun_seat = np.asarray(table["sun_seat_xyz"], dtype=np.float64)
    planet_bound = np.asarray(table["planet_bound_seat_xyz"], dtype=np.float64)
    planet_rogue = np.asarray(table["planet_rogue_seat_xyz"], dtype=np.float64)
    bound_target = np.array(
        [
            0.5 * (float(cfg.sun_x_units) + float(cfg.planet_x_units)),
            0.0,
            0.5 * (sun_seat[2] + planet_bound[2]),
        ],
        dtype=np.float64,
    )
    rogue_target = np.array(
        [float(cfg.rogue_centre_x_units), 0.0, planet_rogue[2] + 0.6],
        dtype=np.float64,
    )
    mid_target = np.array(
        [
            0.5 * (bound_target[0] + rogue_target[0]),
            0.0,
            1.5,
        ],
        dtype=np.float64,
    )
    anchor_map: dict[str, np.ndarray] = {
        "sun": np.tile(sun_seat, (n_frames, 1)),
        "planet_bound": np.tile(planet_bound, (n_frames, 1)),
        "planet_rogue": np.tile(planet_rogue, (n_frames, 1)),
        "bound": np.tile(bound_target, (n_frames, 1)),
        "rogue": np.tile(rogue_target, (n_frames, 1)),
        "mid": np.tile(mid_target, (n_frames, 1)),
    }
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
        sun_scene_xyz=np.tile(sun_seat, (n_frames, 1)),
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
