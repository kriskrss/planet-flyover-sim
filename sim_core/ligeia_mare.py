"""Titan's Ligeia Mare bathymetry bake: Cassini RADAR altimetry, flyby T91.

Truth method: this is a bathymetry-profile film, not an orbital
integration and not a dated timeline. Mastrogiuseppe et al.
(Geophysical Research Letters 41, 1432-1437, 2014) built the depth
profile of Ligeia Mare from Cassini RADAR nadir altimetry collected
during the 23 May 2013 (T91) flyby, from about 1,600 km altitude
along a nearly 300 km track across the sea. The greatest depth is
about 160-170 m, and the seabed slope is gentler towards the
northern shore. The low signal loss through the liquid (loss
tangent about 3-4 x 10^-5) requires a nearly pure methane-ethane
composition, about 71% CH4, 12% C2H6, 17% N2. Ligeia Mare spans
about 126,000 km2, larger than Lake Superior, at about 79 N, 250 W.
Hayes (Cornell), working from this bathymetry, put the liquid
volume at about 9,000 km3.

The film flies the 300 km track over 30 seconds (10 km per second).
The radar pulse rides the liquid surface while the seafloor profile
draws itself below it, from one shore to the other. The profile's
exact shape is the film's schematic: a smooth rise from the first
shore to the greatest depth and a gentler fall to the far shore, as
the paper reports for the northern side. The measured values the
film prints are the 300 km track, the about 170 m greatest depth,
the 126,000 km2 area, the about 9,000 km3 volume, and the 71/12/17
composition. Every printed number is a true value from this bake;
only the drawn profile shape is schematic.

Display mapping (declared): the scene is a chart, not a view of
Titan. The horizontal axis is distance along the T91 track,
scene_y = distance_km * 0.022, so 0 km sits at scene_y = 0 and
300 km at scene_y = 6.6. The vertical axis is depth below the
liquid surface, scene_x = -10.8 + (depth_m / 170) * 8.0, so the
surface line sits at scene_x = -10.8 and the greatest depth at
scene_x = -2.8. The short depth axis keeps the deepest point clear
of the HUD clock at the bottom of the frame. A gold line marks the
170 m greatest depth. Marker sizes are set for visibility and
disclosed in SCRIPT.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

# Published values (Mastrogiuseppe et al., GRL 41, 1432-1437, 2014;
# NASA/JPL Cassini RADAR; Hayes volume estimate, Dec 2013).
TRACK_KM = 300.0
MAX_DEPTH_M = 170.0
DEEPEST_KM = 110.0
AREA_KM2 = 126000.0
VOLUME_KM3 = 9000.0
METHANE_PCT = 71.0
ETHANE_PCT = 12.0
NITROGEN_PCT = 17.0
BG_SPHERE_RADIUS_UNITS = 2000.0

# Chart mapping (declared): 0.022 scene units per track kilometre
# (300 km spans 6.6 units); depth spans 8.0 scene units from the
# surface line at scene_x = -10.8 down to the greatest depth at
# scene_x = -2.8.
KM_PER_UNIT = 0.022
SURFACE_X = -10.8
DEPTH_SPAN = 8.0

FEATURE_NAMES = ("Pulse", "Seafloor")
FEATURE_KEYS = ("pulse", "seafloor")


def _smoothstep(x: float) -> float:
    """Smooth 0-to-1 ramp with zero slope at both ends."""
    t = min(max(float(x), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _profile_depth(distance_km: float) -> float:
    """Schematic seafloor depth (m) at a distance along the track.

    Rises smoothly from the first shore (0 m) to the greatest depth
    (170 m) at 110 km, then falls smoothly back to the far shore
    (0 m) at 300 km. The fall side spans 190 km against the rise
    side's 110 km, so the far-shore slope is the gentler one, as the
    paper reports for the northern shore. The paper measures the
    300 km track, the about 170 m greatest depth and the gentle
    northern slope; the smooth shape between them is the film's
    schematic, disclosed in SCRIPT.md.
    """
    d = float(distance_km)
    if d <= DEEPEST_KM:
        return MAX_DEPTH_M * _smoothstep(d / DEEPEST_KM)
    return MAX_DEPTH_M * (1.0 - _smoothstep((d - DEEPEST_KM) / (TRACK_KM - DEEPEST_KM)))


def _depth_x(depth_m: float) -> float:
    """Chart scene_x for a depth below the liquid surface."""
    return SURFACE_X + (float(depth_m) / MAX_DEPTH_M) * DEPTH_SPAN


def _distance_y(distance_km: float) -> float:
    """Chart scene_y for a distance along the T91 track."""
    return float(distance_km) * KM_PER_UNIT


def bake_ligeia_mare(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a ligeia_mare film."""
    cfg = spec.subjects.ligeia_mare
    if cfg is None:
        raise ValueError("ligeia_mare films must declare subjects.ligeia_mare")

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    duration = float(spec.duration_sec)

    track_km = float(cfg.track_km)
    max_depth_m = float(cfg.max_depth_m)
    deepest_km = float(cfg.deepest_km)
    if track_km <= 0.0:
        raise ValueError("track_km must be positive")
    if max_depth_m <= 0.0:
        raise ValueError("max_depth_m must be positive")
    if not (0.0 < deepest_km < track_km):
        raise ValueError("deepest_km must lie strictly inside the track")
    if abs(max_depth_m - MAX_DEPTH_M) > 1e-9:
        raise ValueError("max_depth_m must be the published about 170 m")
    if abs(track_km - TRACK_KM) > 1e-9:
        raise ValueError("track_km must be the published about 300 km")
    if abs(float(cfg.area_km2) - AREA_KM2) > 1e-9:
        raise ValueError("area_km2 must be the published 126,000 km2")
    if abs(float(cfg.volume_km3) - VOLUME_KM3) > 1e-9:
        raise ValueError("volume_km3 must be the published about 9,000 km3")
    if abs(float(cfg.methane_pct) + float(cfg.ethane_pct) + float(cfg.nitrogen_pct) - 100.0) > 1e-9:
        raise ValueError("the CH4/C2H6/N2 composition must sum to 100%")

    # The pulse flies the track linearly over the film, reaching
    # exactly 300 km on the last frame.
    frac = np.arange(n_frames, dtype=np.float64) / max(n_frames - 1, 1)
    distance = track_km * frac
    depth = np.array([_profile_depth(d) for d in distance], dtype=np.float64)
    max_depth_so_far = np.maximum.accumulate(depth)

    # Hard truth checks against the published values. A failure here
    # is a wrong bake, not a rounding difference.
    if abs(float(distance[0]) - 0.0) > 1e-12:
        raise ValueError("track does not start at zero kilometres")
    if abs(float(distance[-1]) - track_km) > 1e-9:
        raise ValueError("track does not end at the published 300 km")
    if abs(float(depth[0]) - 0.0) > 1e-12:
        raise ValueError("profile does not start at the shore (0 m)")
    if abs(float(depth[-1]) - 0.0) > 1e-12:
        raise ValueError("profile does not end at the far shore (0 m)")
    # The exact greatest depth is checked at the declared deepest
    # point (no frame or grid sample lands exactly on 110 km); the
    # dense sampling and the frame sampling must come within a
    # centimetre of it.
    if abs(float(_profile_depth(deepest_km)) - max_depth_m) > 1e-12:
        raise ValueError("profile does not reach the published greatest depth")
    dense = np.array(
        [_profile_depth(d) for d in np.linspace(0.0, track_km, 10001)], dtype=np.float64
    )
    if abs(float(np.max(dense)) - max_depth_m) > 0.01:
        raise ValueError("profile does not reach the published greatest depth")
    if abs(float(np.max(depth)) - max_depth_m) > 0.01:
        raise ValueError("frame-sampled profile does not reach the published greatest depth")
    if float(np.max(depth)) > max_depth_m + 1e-9:
        raise ValueError("profile exceeds the published greatest depth")
    if np.any(depth < 0.0):
        raise ValueError("profile depth must not go below the surface")
    deepest_idx = int(np.argmax(depth))
    if abs(float(distance[deepest_idx]) - deepest_km) > track_km / max(n_frames - 1, 1):
        raise ValueError("deepest point is not at the declared distance")
    # Rise side steeper than the fall side: the northern slope is gentler.
    rise_run = deepest_km
    fall_run = track_km - deepest_km
    if not fall_run > rise_run:
        raise ValueError("the fall side must span more track than the rise side")

    # --- Display mapping: chart scene coordinates. ---
    # scene_y = distance_km * 0.022 (track runs left to right),
    # scene_x = -10.8 + (depth_m / 170) * 8.0 (surface at the top,
    # greatest depth 8.0 units below it).
    profile = np.column_stack(
        (
            [_depth_x(d) for d in depth],
            [_distance_y(d) for d in distance],
            np.zeros(n_frames),
        )
    )
    pulse = np.column_stack(
        (
            np.full(n_frames, SURFACE_X),
            [_distance_y(d) for d in distance],
            np.zeros(n_frames),
        )
    )

    chart_centre = np.array(
        [
            SURFACE_X + 0.5 * DEPTH_SPAN,
            0.5 * _distance_y(track_km),
            0.0,
        ],
        dtype=np.float64,
    )

    def _hline(x_value: float) -> np.ndarray:
        return np.array(
            [[x_value, 0.0, 0.0], [x_value, _distance_y(track_km), 0.0]],
            dtype=np.float64,
        )

    def _vline(y_value: float) -> np.ndarray:
        return np.array(
            [[SURFACE_X, y_value, 0.0], [SURFACE_X + DEPTH_SPAN, y_value, 0.0]],
            dtype=np.float64,
        )

    max_depth_x = _depth_x(max_depth_m)
    body_xyz = np.stack([pulse, profile], axis=1)
    marker_radii = np.array(
        [float(cfg.marker_radius_units), float(cfg.marker_radius_units)],
        dtype=np.float64,
    )
    clock_text_frame = np.asarray(
        [f"KM {int(round(float(d))):3d} OF {int(track_km)}" for d in distance]
    )

    npz_payload.update(
        {
            "body_names": np.asarray(FEATURE_NAMES),
            "body_xyz": body_xyz,
            "body_radius_units": marker_radii,
            "planet_names": np.asarray(FEATURE_NAMES),
            "planet_scene_xyz": body_xyz,
            "distance_km_frame": distance,
            "depth_m_frame": depth,
            "max_depth_so_far_frame": max_depth_so_far,
            "curve_profile_scene_xyz": profile,
            "curve_surface_scene_xyz": pulse,
            "surface_line_xyz": _hline(SURFACE_X),
            "max_depth_line_xyz": _hline(max_depth_x),
            "max_depth_end_xyz": np.asarray([max_depth_x, _distance_y(track_km), 0.0]),
            "gridline_50_xyz": _hline(_depth_x(50.0)),
            "gridline_100_xyz": _hline(_depth_x(100.0)),
            "gridline_150_xyz": _hline(_depth_x(150.0)),
            "axis_depth_xyz": _vline(0.0),
            "chart_centre_xyz": chart_centre,
            "track_km": np.asarray(float(track_km), dtype=np.float64),
            "max_depth_m": np.asarray(float(max_depth_m), dtype=np.float64),
            "deepest_km": np.asarray(float(deepest_km), dtype=np.float64),
            "area_km2": np.asarray(float(cfg.area_km2), dtype=np.float64),
            "volume_km3": np.asarray(float(cfg.volume_km3), dtype=np.float64),
        }
    )

    summary["ligeia_mare"] = {
        "source": "Mastrogiuseppe et al., Geophysical Research Letters 41, 1432-1437 (2014), DOI 10.1002/2013GL058707",
        "track_km": track_km,
        "max_depth_m": max_depth_m,
        "deepest_km": deepest_km,
        "area_km2": float(cfg.area_km2),
        "volume_km3": float(cfg.volume_km3),
        "composition_pct": {
            "CH4": float(cfg.methane_pct),
            "C2H6": float(cfg.ethane_pct),
            "N2": float(cfg.nitrogen_pct),
        },
        "profile_note": "schematic smooth profile: 0 m at both shores, greatest depth at 110 km, gentler fall to the far shore; the paper measures the track, the greatest depth and the gentle northern slope",
        "chart_km_per_unit": KM_PER_UNIT,
        "chart_surface_x": SURFACE_X,
        "chart_depth_span": DEPTH_SPAN,
        "km_per_sec": round(track_km / duration, 2),
    }
    summary["credits"].append(
        "Ligeia Mare bathymetry: Mastrogiuseppe et al., Geophysical Research "
        "Letters 41, 1432-1437 (2014) (DOI 10.1002/2013GL058707); NASA/JPL Cassini RADAR."
    )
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

    # Frame manifest: the camera holds on the chart centre while the
    # radar pulse flies the track; the clock shows the track distance.
    anchor_map = {
        "focus": chart_centre,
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
        sun_scene_xyz=np.tile(chart_centre, (n_frames, 1)),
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
    rate_label = f"1 SEC = {track_km / duration:.0f} KM"
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = str(clock_text_frame[idx])
        frame_meta["rate_label"] = rate_label
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
