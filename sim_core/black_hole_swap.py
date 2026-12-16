"""Black hole swap bake: the Sun replaced by an equal-mass black hole.

Truth method: initial states for the Sun and the eight planets come
from the NASA JPL DE421 ephemeris at the spec epoch. The system is
integrated with the repo N-body integrator on a daily grid across the
whole film span (8 simulated years). At the midpoint of the span the
central body is swapped for a black hole of exactly the same mass.
The swap changes nothing in the integrator but the central body's
label and drawn size: the mass array, the states and the step
schedule run straight through the swap instant, because the pull of a
body at any distance outside it depends on its mass alone.

From the same daily integration the bake measures, for every planet,
the orbit size (the mean osculating semi-major axis from the
heliocentric state) and the year that size implies by Kepler's third
law, over the half before the swap and the half after it. For Earth
it also measures the year directly, from the rate at which Earth's
heliocentric ecliptic longitude sweeps around the centre. A
swap-jump test checks each planet for a step in its orbit size at
the swap instant, against the largest step of the same kind the
planet makes anywhere else in the run: a planet counts as changed
only if the swap step beats every ordinary step. The outer planets'
orbit sizes drift slowly through the whole run because the planets
pull on each other; that drift runs straight through the swap and is
reported in the summary, not hidden.

Display mapping: heliocentric AU positions are mapped to scene units
with the declared solar_system_log_v1 scale map. The centre sits at
the origin. Background stars come from the HYG v4.4 slice, placed on
a far sphere by their true ICRS directions.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
import numpy as np

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN, PLANET_MASSES_MSUN
from sim_core.helical import PLANET_ORDER
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} YR"
OBLIQUITY_RAD = math.radians(23.4392911)


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    months = float(rate_yr_per_sec) * 12.0
    if abs(months - round(months)) < 1e-9:
        m = int(round(months))
        if m == 12:
            return "1 SEC = 1 YEAR"
        return f"1 SEC = {m} MONTHS"
    return f"1 SEC = {months:.1f} MONTHS"


def schwarzschild_radius_km(mass_msun: float) -> float:
    """The Schwarzschild radius of a body of the given mass, in km."""
    rs = (2.0 * const.G * (float(mass_msun) * const.M_sun) / const.c**2).to(u.km)
    return float(rs.value)


def osculating_elements(
    helio_pos_au: np.ndarray,
    helio_vel_au_yr: np.ndarray,
    planet_masses_msun: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Osculating semi-major axis (AU) and Kepler period (days).

    helio_pos_au and helio_vel_au_yr have shape (n_days, n_planets, 3)
    and are relative to the central body. The central mass is one
    solar mass plus the planet's own mass, the two-body mu for the
    heliocentric state.
    """
    pos = np.asarray(helio_pos_au, dtype=np.float64)
    vel = np.asarray(helio_vel_au_yr, dtype=np.float64)
    masses = np.asarray(planet_masses_msun, dtype=np.float64)
    r = np.linalg.norm(pos, axis=-1)
    v2 = np.sum(vel * vel, axis=-1)
    mu = G_AU_YR_MSUN * (1.0 + masses)[None, :]
    a_au = 1.0 / (2.0 / r - v2 / mu)
    period_days = (
        2.0 * math.pi * np.sqrt(a_au**3 / mu) * DAYS_PER_JULIAN_YR
    )
    return a_au, period_days


def sweep_period_days(t_days: np.ndarray, helio_pos_au: np.ndarray) -> float:
    """Orbital period from the ecliptic longitude sweep rate.

    helio_pos_au has shape (n_days, 3) for one planet. The longitude
    is measured in the J2000 ecliptic plane; a straight line is fit
    to the unwrapped longitude over the window and the period is the
    time the fitted rate needs for one full turn.
    """
    pos = np.asarray(helio_pos_au, dtype=np.float64)
    y_e = pos[:, 1] * math.cos(OBLIQUITY_RAD) + pos[:, 2] * math.sin(OBLIQUITY_RAD)
    lon = np.unwrap(np.arctan2(y_e, pos[:, 0]))
    slope, _ = np.polyfit(np.asarray(t_days, dtype=np.float64), lon, 1)
    return float(2.0 * math.pi / slope)


def _jump_at(a_series: np.ndarray, center: int, window: int) -> float:
    """Relative step in orbit size across a centre sample."""
    lo = float(a_series[center - window : center].mean())
    hi = float(a_series[center : center + window].mean())
    return abs(hi - lo) / float(a_series[center])


def orbit_swap_stats(
    t_days: np.ndarray,
    helio_pos_au: np.ndarray,
    helio_vel_au_yr: np.ndarray,
    planet_masses_msun: np.ndarray,
    planet_names: list[str],
    swap_idx: int,
    jump_window_days: int = 90,
    control_stride_days: int = 30,
) -> dict[str, Any]:
    """Before and after orbit numbers for every planet, plus the jump test.

    The before window is samples [0, swap_idx] and the after window
    is [swap_idx, end]; the swap day itself is shared, as the swap
    happens at that day. A planet counts as changed only if the step
    in its orbit size across the swap beats the largest step it makes
    across any other window boundary in the run.
    """
    a_au, period_days = osculating_elements(
        helio_pos_au, helio_vel_au_yr, planet_masses_msun
    )
    n_days = a_au.shape[0]
    w = int(jump_window_days)
    per_planet: dict[str, dict[str, Any]] = {}
    changed_count = 0
    for j, name in enumerate(planet_names):
        series = a_au[:, j]
        swap_jump = _jump_at(series, int(swap_idx), w)
        controls = [
            _jump_at(series, c, w)
            for c in range(w, n_days - w + 1, int(control_stride_days))
            if abs(c - int(swap_idx)) > w
        ]
        control_max = max(controls) if controls else 0.0
        changed = bool(swap_jump > control_max)
        if changed:
            changed_count += 1
        per_planet[name] = {
            "a_before_au": float(series[: swap_idx + 1].mean()),
            "a_after_au": float(series[swap_idx:].mean()),
            "period_before_days": float(period_days[: swap_idx + 1, j].mean()),
            "period_after_days": float(period_days[swap_idx:, j].mean()),
            "sweep_period_before_days": sweep_period_days(
                t_days[: swap_idx + 1], helio_pos_au[: swap_idx + 1, j, :]
            ),
            "sweep_period_after_days": sweep_period_days(
                t_days[swap_idx:], helio_pos_au[swap_idx:, j, :]
            ),
            "swap_jump_pct": 100.0 * swap_jump,
            "control_jump_max_pct": 100.0 * control_max,
            "changed": changed,
        }
    return {"per_planet": per_planet, "changed_count": changed_count}


def bake_black_hole_swap(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a black_hole_swap film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    planets = [p for p in PLANET_ORDER if p in spec.subjects.planets]
    if len(planets) != len(spec.subjects.planets):
        raise ValueError("black_hole_swap supports the eight planets only")
    if "Earth" not in planets:
        raise ValueError("black_hole_swap requires Earth in subjects.planets")

    swap_cfg = spec.subjects.bh_swap
    swap_fraction = float(swap_cfg.swap_fraction) if swap_cfg is not None else 0.5
    jump_window = int(swap_cfg.jump_window_days) if swap_cfg is not None else 90

    rel_yr = t_yr - t_yr[0]
    # The daily grid covers the full clock schedule span: the last
    # frame sits one frame step before the schedule end, so add that
    # step back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    if span_yr < 4.0:
        raise ValueError("black_hole_swap span must cover at least four years")
    total_days = int(round(span_yr * DAYS_PER_JULIAN_YR))
    day_t_yr = np.arange(total_days + 1, dtype=np.float64) / DAYS_PER_JULIAN_YR
    all_t = np.unique(np.concatenate([day_t_yr, rel_yr]))
    day_idx = np.searchsorted(all_t, day_t_yr)
    frame_idx = np.searchsorted(all_t, rel_yr)

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        body_names = ["Sun"] + planets
        pos0_list, vel0_list, masses = [], [], []
        for body in body_names:
            p_au, v_au_yr = jpl.state_ssb(body, jd=float(spec.subjects.epoch_jd))
            pos0_list.append(p_au)
            vel0_list.append(v_au_yr)
            canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.lower())
            masses.append(PLANET_MASSES_MSUN[canonical])
    finally:
        jpl.close()
    masses_arr = np.asarray(masses, dtype=np.float64)

    # One integration straight through the swap. The swap is a label
    # and drawing change at the midpoint; the mass array never moves.
    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        masses_arr,
        all_t - all_t[0],
        max_dt_yr=0.5 / DAYS_PER_JULIAN_YR,
        method="yoshida4",
    )
    pos_all = sim["pos"]
    vel_all = sim["vel"]

    daily_helio = pos_all[day_idx][:, 1:, :] - pos_all[day_idx][:, 0:1, :]
    daily_hvel = vel_all[day_idx][:, 1:, :] - vel_all[day_idx][:, 0:1, :]
    t_days = day_t_yr * DAYS_PER_JULIAN_YR
    swap_day = int(round(swap_fraction * total_days))
    stats = orbit_swap_stats(
        t_days,
        daily_helio,
        daily_hvel,
        masses_arr[1:],
        planets,
        swap_day,
        jump_window_days=jump_window,
    )
    per_planet = stats["per_planet"]
    rs_km = schwarzschild_radius_km(float(masses_arr[0]))

    helio_frames = pos_all[frame_idx][:, 1:, :] - pos_all[frame_idx][:, 0:1, :]
    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")
    scene_frames = apply_scale_map(scheme, pos_au=helio_frames, **scale_params)[
        "scene_xyz"
    ]
    daily_scene = apply_scale_map(scheme, pos_au=daily_helio, **scale_params)[
        "scene_xyz"
    ]
    n_frames = len(t_yr)
    sun_scene = np.zeros((n_frames, 3), dtype=np.float64)

    swap_rel_yr = swap_fraction * span_yr
    swap_frame = int(np.searchsorted(rel_yr, swap_rel_yr - 1e-9))
    swap_frame = min(max(swap_frame, 0), n_frames - 1)

    npz_payload.update(
        {
            "planet_names": np.asarray(planets),
            "planet_helio_au": helio_frames,
            "planet_dist_au": np.linalg.norm(helio_frames, axis=-1),
            "planet_scene_xyz": scene_frames,
            "sun_scene_xyz": sun_scene,
            "daily_planet_scene_xyz": daily_scene,
            "daily_t_yr": day_t_yr + t_yr[0],
            "swap_frame": np.asarray(swap_frame, dtype=np.int64),
            "swap_day_index": np.asarray(swap_day, dtype=np.int64),
            "swap_time_yr": np.asarray(float(t_yr[0]) + swap_rel_yr, dtype=np.float64),
            "central_mass_msun": np.asarray(float(masses_arr[0]), dtype=np.float64),
            "schwarzschild_radius_km": np.asarray(rs_km, dtype=np.float64),
            "orbit_a_before_au": np.asarray(
                [per_planet[p]["a_before_au"] for p in planets], dtype=np.float64
            ),
            "orbit_a_after_au": np.asarray(
                [per_planet[p]["a_after_au"] for p in planets], dtype=np.float64
            ),
            "orbit_period_before_days": np.asarray(
                [per_planet[p]["period_before_days"] for p in planets],
                dtype=np.float64,
            ),
            "orbit_period_after_days": np.asarray(
                [per_planet[p]["period_after_days"] for p in planets],
                dtype=np.float64,
            ),
            "earth_sweep_period_before_days": np.asarray(
                per_planet["Earth"]["sweep_period_before_days"], dtype=np.float64
            ),
            "earth_sweep_period_after_days": np.asarray(
                per_planet["Earth"]["sweep_period_after_days"], dtype=np.float64
            ),
            "swap_jump_pct": np.asarray(
                [per_planet[p]["swap_jump_pct"] for p in planets], dtype=np.float64
            ),
            "control_jump_max_pct": np.asarray(
                [per_planet[p]["control_jump_max_pct"] for p in planets],
                dtype=np.float64,
            ),
            "orbit_changed": np.asarray(
                [per_planet[p]["changed"] for p in planets], dtype=bool
            ),
            "orbits_changed_count": np.asarray(
                stats["changed_count"], dtype=np.int64
            ),
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = body_names
    summary["bh_swap"] = {
        "span_yr": round(span_yr, 4),
        "total_days": int(total_days + 1),
        "swap_day_index": swap_day,
        "swap_frame": swap_frame,
        "central_mass_msun": float(masses_arr[0]),
        "schwarzschild_radius_km": round(rs_km, 4),
        "jump_window_days": jump_window,
        "orbits_changed_count": int(stats["changed_count"]),
        "planets": {
            name: {
                "a_before_au": round(per_planet[name]["a_before_au"], 6),
                "a_after_au": round(per_planet[name]["a_after_au"], 6),
                "a_diff_pct": round(
                    100.0
                    * abs(per_planet[name]["a_after_au"] - per_planet[name]["a_before_au"])
                    / per_planet[name]["a_before_au"],
                    5,
                ),
                "period_before_days": round(per_planet[name]["period_before_days"], 3),
                "period_after_days": round(per_planet[name]["period_after_days"], 3),
                "period_diff_pct": round(
                    100.0
                    * abs(
                        per_planet[name]["period_after_days"]
                        - per_planet[name]["period_before_days"]
                    )
                    / per_planet[name]["period_before_days"],
                    5,
                ),
                "sweep_period_before_days": round(
                    per_planet[name]["sweep_period_before_days"], 3
                ),
                "sweep_period_after_days": round(
                    per_planet[name]["sweep_period_after_days"], 3
                ),
                "swap_jump_pct": round(per_planet[name]["swap_jump_pct"], 5),
                "control_jump_max_pct": round(per_planet[name]["control_jump_max_pct"], 5),
                "changed": bool(per_planet[name]["changed"]),
            }
            for name in planets
        },
    }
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

    # Frame manifest with the camera anchored on the centre at the origin.
    anchor_map = {"sun": sun_scene}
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
        sun_scene_xyz=sun_scene,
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
    # Plain-words clock: elapsed years with one decimal, and the live
    # rate stated in months per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
