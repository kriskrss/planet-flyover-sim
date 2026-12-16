"""Io's Synchronised Eruptions bake: Juno/JIRAM power timeline, 26-27 Dec 2024.

Truth method: this is a power-timeline film, not an orbital
integration. Juno's JIRAM camera watched Io's southern hemisphere
on 27 December 2024, 00:43 to 01:56 UTC (Mura et al., JGR Planets
2026, DOI 10.1029/2025JE009047). The film's clock runs from the
onset of the brightening, about one day before the pass (26 Dec
2024 00:43 UTC), through the end of the observation window (27 Dec
2024 01:56 UTC). The power of each hot spot is a function of the
Julian date on that clock: the old value before the onset, a smooth
rise to the value JIRAM measured during the window, then the
measured value held through the window.

The rise itself is drawn as a smooth ramp between the two measured
states. The paper dates the onset to about one day before the
observation and measures the power during the window; it does not
measure the rise shape. The ramp is normalised so the power is
exactly the old value at the onset and exactly the measured value
at the window start, so every number the film prints at the window
is a measured value.

Measured values (Mura et al. 2026, Table 1 and section 2):
- Main feature: was the known hot spot Pfd454 at 34 GW; during the
  window 140 to 260 TW (table value 200 +/- 60 TW). The most
  intense eruption ever recorded on Io, above Surt 2001 (~80 TW).
- P139: was under 80 GW, now 1.40 +/- 0.17 TW.
- PV18: was about 90 GW, now about 1 TW.
- Feature B (unnamed, south of the main feature): was dark, now
  1.7 +/- 0.2 TW.
- Illyrikon A: was 1.5 GW, now 50 GW.
All five brightened at the same time, 200 to 400 km from the main
feature in different directions. Kurdalagon Patera nearby was
unaffected.

Display mapping (declared): the scene is a chart, not a view of
Io's surface. The horizontal axis is log10 power in terawatts,
x = (log10(P_TW) + 3.0) * 2.2 scene units, so 0.001 TW sits at
x = 0 and 316 TW at x = 12.1. The vertical axis is film time,
scene_x = -t_sec * 0.60, so the film's 30 seconds span 18.0 scene
units with time running from the bottom of the frame to the top.
The Surt 2001 line sits at 80 TW. Hot-spot markers are enlarged
for visibility and disclosed in SCRIPT.md. Every printed number
is a true value from this bake; only the drawn geometry is scaled.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import DAYS_PER_JULIAN_YR
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

# Published values (Mura et al., JGR Planets 2026).
ONSET_JD = 2460670.529861111  # 26 Dec 2024 00:43 UTC, about one day before the pass
WINDOW_START_JD = 2460671.529861111  # 27 Dec 2024 00:43 UTC
WINDOW_END_JD = 2460671.5805555554  # 27 Dec 2024 01:56 UTC
BG_SPHERE_RADIUS_UNITS = 2000.0

# Chart mapping (declared): log-power axis, 2.2 units per decade
# from a 0.001 TW floor; time axis, 0.75 units per film second,
# running up the frame (scene_x = -t * 0.75).
LOG_FLOOR = -3.0
X_PER_DECADE = 2.2
Y_PER_SEC = 0.60

FEATURE_NAMES = ("Main feature", "P139", "PV18", "Feature B", "Illyrikon A")
FEATURE_KEYS = ("main", "p139", "pv18", "b", "illyrikon")

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)


def _date_time_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY HH:MM UT."""
    t = Time(float(jd), format="jd", scale="utc")
    ymd = t.ymdhms
    return (
        f"{int(ymd.day):02d} {_MONTH_ABBR[int(ymd.month) - 1]} {int(ymd.year)} "
        f"{int(ymd.hour):02d}:{int(ymd.minute):02d} UT"
    )


def _time_text(jd: float) -> str:
    """Format a Julian date as HH:MM UT."""
    t = Time(float(jd), format="jd", scale="utc")
    ymd = t.ymdhms
    return f"{int(ymd.hour):02d}:{int(ymd.minute):02d} UT"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    days = float(rate_yr_per_sec) * DAYS_PER_JULIAN_YR
    if days >= 1.0:
        return f"1 SEC = {days:.1f} DAYS"
    hours = days * 24.0
    if hours >= 1.0:
        return f"1 SEC = {hours:.1f} HOURS"
    minutes = hours * 60.0
    return f"1 SEC = {minutes:.0f} MIN"


def _power_x(power_tw: float) -> float:
    """Chart scene_y for a power in terawatts (log axis)."""
    return (math.log10(max(float(power_tw), 10.0 ** LOG_FLOOR)) - LOG_FLOOR) * X_PER_DECADE


def _rise_fraction(jd_frame: np.ndarray, centre: float = 0.5, width: float = 0.12) -> np.ndarray:
    """Normalised rise 0 at the onset, 1 at the window start.

    A logistic centred halfway through the onset day, normalised so
    the value is exactly 0 at the onset and exactly 1 at the window
    start. The paper measures the two end states and dates the
    onset; the shape between them is the film's schematic ramp.
    """
    u = (jd_frame - ONSET_JD) / (WINDOW_START_JD - ONSET_JD)
    u = np.clip(u, 0.0, 1.0)
    s = 1.0 / (1.0 + np.exp(-(u - centre) / width))
    s0 = 1.0 / (1.0 + np.exp(centre / width))
    s1 = 1.0 / (1.0 + np.exp(-(1.0 - centre) / width))
    return (s - s0) / (s1 - s0)


def bake_io_eruptions(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for an io_eruptions film."""
    cfg = spec.subjects.io_eruptions
    if cfg is None:
        raise ValueError("io_eruptions films must declare subjects.io_eruptions")

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)

    jd_frame = float(cfg.onset_jd) + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    if abs(float(jd_frame[0]) - float(cfg.onset_jd)) > 1e-9:
        raise ValueError("film clock does not start at the declared onset JD")
    if abs(float(jd_frame[-1]) - float(cfg.window_end_jd)) > 0.001:
        raise ValueError(
            f"film clock ends at JD {float(jd_frame[-1]):.6f}, not the declared "
            f"window end {float(cfg.window_end_jd):.6f}"
        )

    # Window start must land on the phase boundary frame: the power
    # curve is keyed to the clock, so the measured values hold from
    # the frame whose clock reads 00:43 UT on 27 Dec 2024.
    start_idx = int(np.searchsorted(jd_frame, float(cfg.window_start_jd)))
    if not (0 < start_idx < n_frames):
        raise ValueError("window start JD falls outside the film clock")
    if abs(float(jd_frame[start_idx]) - float(cfg.window_start_jd)) > 0.001:
        raise ValueError(
            f"window start lands at JD {float(jd_frame[start_idx]):.6f}, not the "
            f"declared {float(cfg.window_start_jd):.6f}"
        )

    rise = _rise_fraction(jd_frame, float(cfg.rise_centre), float(cfg.rise_width))
    pre = {
        "main": float(cfg.main_base_tw),
        "p139": float(cfg.p139_pre_tw),
        "pv18": float(cfg.pv18_pre_tw),
        "b": float(cfg.feature_b_pre_tw),
        "illyrikon": float(cfg.illyrikon_pre_tw),
    }
    now = {
        "main": float(cfg.main_tw),
        "p139": float(cfg.p139_tw),
        "pv18": float(cfg.pv18_tw),
        "b": float(cfg.feature_b_tw),
        "illyrikon": float(cfg.illyrikon_tw),
    }
    power: dict[str, np.ndarray] = {}
    for key in FEATURE_KEYS:
        power[key] = pre[key] + (now[key] - pre[key]) * rise
        power[key] = np.where(jd_frame >= float(cfg.window_start_jd), now[key], power[key])

    # Hard truth checks against the published values. A failure here
    # is a wrong bake, not a rounding difference.
    if abs(float(power["main"][0]) - pre["main"]) > 1e-12:
        raise ValueError("main feature does not start at the Pfd454 baseline")
    if abs(float(power["main"][start_idx]) - now["main"]) > 0.01:
        raise ValueError(
            f"main feature reads {float(power['main'][start_idx]):.3f} TW at the "
            f"window start, not the measured {now['main']:.1f} TW"
        )
    if abs(float(power["main"][-1]) - now["main"]) > 1e-12:
        raise ValueError("main feature does not hold its measured value through the window")
    for key in FEATURE_KEYS:
        if abs(float(power[key][-1]) - now[key]) > 1e-12:
            raise ValueError(f"{key} does not end at its measured value")
    if not now["main"] > float(cfg.surt_tw):
        raise ValueError("main feature must exceed the Surt 2001 line")
    if not (140.0 <= now["main"] <= 260.0):
        raise ValueError("main feature value outside the published 140-260 TW range")

    # --- Display mapping: chart scene coordinates. ---
    # scene_x = -t_sec * 0.75 (time runs up the frame),
    # scene_y = (log10(P_TW) + 3) * 2.2 (power runs left to right).
    scene_x = -t_sec * Y_PER_SEC
    curves: dict[str, np.ndarray] = {}
    for key in FEATURE_KEYS:
        scene_y = np.array([_power_x(p) for p in power[key]], dtype=np.float64)
        curves[key] = np.column_stack([scene_x, scene_y, np.zeros(n_frames)])

    chart_centre = np.array(
        [
            -0.5 * float(spec.duration_sec) * Y_PER_SEC,
            0.5 * (_power_x(10.0 ** LOG_FLOOR) + _power_x(10.0 ** 2.5)),
            0.0,
        ],
        dtype=np.float64,
    )

    def _line(y_value: float) -> np.ndarray:
        return np.array(
            [[0.0, y_value, 0.0], [-float(spec.duration_sec) * Y_PER_SEC, y_value, 0.0]],
            dtype=np.float64,
        )

    def _vline(x_value: float) -> np.ndarray:
        return np.array(
            [[x_value, 0.0, 0.0], [x_value, _power_x(10.0 ** 2.5), 0.0]],
            dtype=np.float64,
        )

    surt_y = _power_x(float(cfg.surt_tw))
    window_x = -float(t_sec[start_idx]) * Y_PER_SEC
    body_xyz = np.stack([curves[key] for key in FEATURE_KEYS], axis=1)
    marker_radii = np.array(
        [float(cfg.marker_radius_units)] + [float(cfg.marker_radius_units) * 0.8] * 4,
        dtype=np.float64,
    )
    date_time_text_frame = np.asarray([_date_time_text(jd) for jd in jd_frame])

    npz_payload.update(
        {
            "body_names": np.asarray(FEATURE_NAMES),
            "body_xyz": body_xyz,
            "body_radius_units": marker_radii,
            "planet_names": np.asarray(FEATURE_NAMES),
            "planet_scene_xyz": body_xyz,
            "jd_frame": jd_frame,
            "date_time_text_frame": date_time_text_frame,
            "power_main_tw_frame": power["main"],
            "power_p139_tw_frame": power["p139"],
            "power_pv18_tw_frame": power["pv18"],
            "power_b_tw_frame": power["b"],
            "power_illyrikon_tw_frame": power["illyrikon"],
            "curve_main_scene_xyz": curves["main"],
            "curve_p139_scene_xyz": curves["p139"],
            "curve_pv18_scene_xyz": curves["pv18"],
            "curve_b_scene_xyz": curves["b"],
            "curve_illyrikon_scene_xyz": curves["illyrikon"],
            "surt_tw": np.asarray(float(cfg.surt_tw), dtype=np.float64),
            "surt_line_xyz": _line(surt_y),
            "surt_top_xyz": np.asarray([-float(spec.duration_sec) * Y_PER_SEC, surt_y, 0.0]),
            "window_marker_xyz": _vline(window_x),
            "axis_time_xyz": np.asarray(
                [[0.0, 0.0, 0.0], [-float(spec.duration_sec) * Y_PER_SEC, 0.0, 0.0]],
                dtype=np.float64,
            ),
            "axis_power_xyz": np.asarray(
                [[0.0, 0.0, 0.0], [0.0, _power_x(10.0 ** 2.5), 0.0]],
                dtype=np.float64,
            ),
            "gridline_001_xyz": _line(_power_x(0.01)),
            "gridline_01_xyz": _line(_power_x(0.1)),
            "gridline_1_xyz": _line(_power_x(1.0)),
            "gridline_10_xyz": _line(_power_x(10.0)),
            "gridline_100_xyz": _line(_power_x(100.0)),
            "chart_centre_xyz": chart_centre,
            "window_start_t_sec": np.asarray(float(t_sec[start_idx]), dtype=np.float64),
            "window_start_jd": np.asarray(float(cfg.window_start_jd), dtype=np.float64),
            "window_end_jd": np.asarray(float(cfg.window_end_jd), dtype=np.float64),
            "onset_jd": np.asarray(float(cfg.onset_jd), dtype=np.float64),
        }
    )

    summary["io_eruptions"] = {
        "source": "Mura et al., JGR Planets 2026, DOI 10.1029/2025JE009047",
        "onset": _date_time_text(float(cfg.onset_jd)),
        "window_start": _date_time_text(float(cfg.window_start_jd)),
        "window_end": _date_time_text(float(cfg.window_end_jd)),
        "window_start_t_sec": round(float(t_sec[start_idx]), 3),
        "main_base_tw": pre["main"],
        "main_tw": now["main"],
        "main_tw_range": [float(cfg.main_tw_lo), float(cfg.main_tw_hi)],
        "surt_tw": float(cfg.surt_tw),
        "main_over_surt": round(now["main"] / float(cfg.surt_tw), 2),
        "p139_pre_tw": pre["p139"],
        "p139_tw": now["p139"],
        "pv18_pre_tw": pre["pv18"],
        "pv18_tw": now["pv18"],
        "feature_b_pre_tw": pre["b"],
        "feature_b_tw": now["b"],
        "illyrikon_pre_tw": pre["illyrikon"],
        "illyrikon_tw": now["illyrikon"],
        "rise_shape": "logistic ramp between the measured end states, normalised to 0 at onset and 1 at window start",
        "chart_x_per_decade": X_PER_DECADE,
        "chart_y_per_sec": Y_PER_SEC,
        "chart_log_floor_tw": 10.0 ** LOG_FLOOR,
    }
    summary["credits"].append(
        "Io eruption powers: Mura et al., JGR Planets 2026 (DOI 10.1029/2025JE009047)."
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
    # power curves draw themselves; the clock shows the date and time.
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
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = str(date_time_text_frame[idx])
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
