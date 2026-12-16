"""White dwarf transit bake: a giant planet crossing a white dwarf.

Truth method: the system is WD 1856+534 and its planet, from the
discovery paper (Vanderburg et al. 2020, Nature 585, 363): orbital
period 1.407939217 days, semi-major axis 0.0204 AU, white dwarf mass
0.518 solar masses and radius 0.01310 solar radii, planet radius
10.4 Earth radii. The orbit is circular (the published eccentricity
is consistent with zero) and is propagated by solving Kepler's
equation on a dense grid (5 simulated seconds) across the film
span, with frame positions sampled from the same propagation at the
exact frame timestamps. Positions follow the published period and
semi-major axis; speeds follow the published central mass through
the vis-viva equation. The published set is rounded and not exactly
self-consistent (the period and axis alone imply 0.572 solar masses
against the published 0.518 plus or minus 0.055), and the bake
records both the vis-viva speed and the period-implied speed so the
rounding is on the record, the same treatment the S2 film gives its
published set.

Transit geometry: the drawn orbit is edge-on, its plane holding the
line of sight, so the sky-plane separation of the two centres is
the planet's in-plane coordinate across the star. The share of the
star's disc the planet covers is the exact circle-overlap area of
the two discs at that separation, counted only while the planet is
on the near side. Because the planet's disc is the wider of the
two, a head-on crossing covers the whole star: the bake measures
how long each crossing lasts from first touch to last, and how
long the star stays fully covered inside it. The real observed
transits are not head-on (inclination 88.78 degrees, the planet's
centre passing 8.3 star radii from the star's centre, a 56 percent
dip lasting 8 minutes); the film draws the head-on case to show the
size truth, and SCRIPT.md states the observed geometry plainly.

Display mapping: focus-centred positions at the spec's linear_v1
factor (units_per_phys scene units per AU). The two discs are drawn
enlarged by one shared factor, declared in the spec and recorded
here, so their size ratio on screen is the true ratio from the
cited radii.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import (
    AU_TO_KM,
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    KMS_TO_AU_PER_YR,
)
from sim_core.kepler_orbit import propagate_kepler
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

DENSE_STEP_SEC = 5.0
BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} DAYS"
R_SUN_KM = float(const.R_sun.to(u.km).value)
R_EARTH_KM = float(const.R_earth.to(u.km).value)
R_JUP_KM = float(const.R_jup.to(u.km).value)
SEC_PER_DAY = 86400.0


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    hours = float(rate_yr_per_sec) * DAYS_PER_JULIAN_YR * 24.0
    return f"1 SEC = {hours:.1f} HOURS"


def disc_overlap_fraction(
    separation: float, star_radius: float, planet_radius: float
) -> float:
    """Share of the star's disc area covered by the planet's disc.

    Exact circle-circle overlap for two discs whose centres are
    `separation` apart, as a fraction of the star disc's area. The
    planet disc is the wider one in this system, so a separation at
    or below planet_radius - star_radius covers the star whole.
    """
    d = float(abs(separation))
    r = float(star_radius)
    big = float(planet_radius)
    if d >= big + r:
        return 0.0
    if d <= big - r:
        return 1.0
    if d <= 1e-12:
        return 1.0 if big >= r else (big * big) / (r * r)
    cos_star = (d * d + r * r - big * big) / (2.0 * d * r)
    cos_planet = (d * d + big * big - r * r) / (2.0 * d * big)
    cos_star = min(1.0, max(-1.0, cos_star))
    cos_planet = min(1.0, max(-1.0, cos_planet))
    area = (
        r * r * math.acos(cos_star)
        + big * big * math.acos(cos_planet)
        - 0.5
        * math.sqrt(
            max(
                0.0,
                (-d + r + big) * (d + r - big) * (d - r + big) * (d + r + big),
            )
        )
    )
    return float(area / (math.pi * r * r))


def coverage_series(
    pos_au: np.ndarray, star_radius_km: float, planet_radius_km: float
) -> np.ndarray:
    """Per-sample covered share of the star's disc, edge-on view.

    pos_au is the planet's focus-centred position in the orbital
    plane (x, y, 0), pericenter on +x. The viewer sits on the -y
    side, so the sky-plane separation is |x| and the planet covers
    the star only while it is on the near side (y < 0).
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    d_km = np.abs(pos[:, 0]) * AU_TO_KM
    near = pos[:, 1] < 0.0
    r = float(star_radius_km)
    big = float(planet_radius_km)
    frac = np.zeros(len(pos), dtype=np.float64)
    partial = near & (d_km > big - r) & (d_km < big + r)
    frac[near & (d_km <= big - r)] = 1.0
    for idx in np.nonzero(partial)[0]:
        frac[idx] = disc_overlap_fraction(float(d_km[idx]), r, big)
    return frac


def _crossing_times(
    t_sec: np.ndarray, d_km: np.ndarray, threshold_km: float
) -> list[float]:
    """Times at which the separation crosses a threshold, interpolated."""
    out: list[float] = []
    inside = d_km < threshold_km
    for i in range(len(t_sec) - 1):
        if inside[i] != inside[i + 1]:
            d0, d1 = float(d_km[i]), float(d_km[i + 1])
            if d1 == d0:
                out.append(float(t_sec[i]))
                continue
            w = (threshold_km - d0) / (d1 - d0)
            out.append(float(t_sec[i] + w * (t_sec[i + 1] - t_sec[i])))
    return out


def transit_stats(
    dense: dict[str, np.ndarray],
    *,
    star_radius_km: float,
    planet_radius_km: float,
) -> dict[str, Any]:
    """Measure crossings, coverage and conservation from dense samples."""
    t_yr = dense["t_yr"]
    pos = dense["pos_au"]
    vel = dense["vel_au_yr"]
    r_au = dense["r_au"]
    speed = dense["speed_kms"]
    mu = float(dense["mu"])
    t_sec = t_yr * DAYS_PER_JULIAN_YR * SEC_PER_DAY

    coverage = coverage_series(pos, star_radius_km, planet_radius_km)
    d_km = np.abs(pos[:, 0]) * AU_TO_KM
    near = pos[:, 1] < 0.0
    # The separation that drives coverage: on the far side the planet
    # is behind the star and covers none of it, which the threshold
    # crossings must respect, so mask the far side to a large value.
    d_cov = np.where(near, d_km, np.inf)

    full_edges = _crossing_times(t_sec, d_cov, planet_radius_km + star_radius_km)
    total_edges = _crossing_times(t_sec, d_cov, planet_radius_km - star_radius_km)
    full_durations = [
        full_edges[i + 1] - full_edges[i] for i in range(0, len(full_edges) - 1, 2)
    ]
    total_durations = [
        total_edges[i + 1] - total_edges[i] for i in range(0, len(total_edges) - 1, 2)
    ]

    speed2 = np.einsum("ij,ij->i", vel, vel)
    energy = 0.5 * speed2 - mu / r_au
    a_au = float(np.mean(r_au))
    energy_ref = -mu / (2.0 * a_au)
    energy_drift = float(np.max(np.abs(energy - energy_ref)) / abs(energy_ref))
    angmom = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    angmom_ref = float(np.sqrt(mu * a_au))
    angmom_drift = float(np.max(np.abs(angmom - angmom_ref)) / abs(angmom_ref))

    return {
        "coverage": coverage,
        "max_coverage_frac": float(np.max(coverage)) if len(coverage) else 0.0,
        "transit_count": int(len(full_durations)),
        "full_transit_sec_mean": float(np.mean(full_durations))
        if full_durations
        else 0.0,
        "total_coverage_sec_mean": float(np.mean(total_durations))
        if total_durations
        else 0.0,
        "vis_viva_speed_kms_mean": float(np.mean(speed)),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
    }


def bake_white_dwarf_transit(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a white_dwarf_transit film."""
    cfg = spec.subjects.transit_system
    if cfg is None:
        raise ValueError("white_dwarf_transit requires subjects.transit_system")
    mass = float(cfg.central_mass_msun)
    period_days = float(cfg.period_days)
    period_yr = period_days / DAYS_PER_JULIAN_YR
    a_au = float(cfg.semi_major_au)
    ecc = float(cfg.eccentricity)
    orbits = float(cfg.orbits)

    star_radius_km = float(cfg.star_radius_rsun) * R_SUN_KM
    planet_radius_km = float(cfg.planet_radius_rearth) * R_EARTH_KM
    ratio = planet_radius_km / star_radius_km

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    rel_yr = t_yr - t_yr[0]
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    min_span = orbits * period_yr
    if span_yr < min_span - 1e-9:
        raise ValueError(
            f"white_dwarf_transit span must cover {orbits:g} full orbits "
            f"({min_span * DAYS_PER_JULIAN_YR:.3f} days), got "
            f"{span_yr * DAYS_PER_JULIAN_YR:.3f} days"
        )

    step_yr = (DENSE_STEP_SEC / SEC_PER_DAY) / DAYS_PER_JULIAN_YR
    n_dense = int(np.ceil(span_yr / step_yr)) + 1
    dense_t = np.arange(n_dense, dtype=np.float64) * step_yr
    dense = propagate_kepler(
        semi_major_au=a_au,
        eccentricity=ecc,
        period_yr=period_yr,
        central_mass_msun=mass,
        t_yr=dense_t,
    )
    stats = transit_stats(
        dense, star_radius_km=star_radius_km, planet_radius_km=planet_radius_km
    )

    frame = propagate_kepler(
        semi_major_au=a_au,
        eccentricity=ecc,
        period_yr=period_yr,
        central_mass_msun=mass,
        t_yr=rel_yr,
    )
    frame_coverage = coverage_series(
        frame["pos_au"], star_radius_km, planet_radius_km
    )

    units_per_au = float(spec.scale_map.units_per_phys)
    frame_scene = frame["pos_au"] * units_per_au
    dense_scene = dense["pos_au"] * units_per_au
    n_frames = len(t_yr)
    star_scene = np.zeros((n_frames, 3), dtype=np.float64)

    one_orbit = dense_t <= period_yr + 1e-12
    orbit_scene = dense_scene[one_orbit]

    planet_radius_units = float(cfg.planet_radius_units)
    star_radius_units = planet_radius_units / ratio
    true_planet_units = (planet_radius_km / AU_TO_KM) * units_per_au
    enlargement = planet_radius_units / true_planet_units

    period_implied_speed_kms = (
        2.0 * math.pi * a_au / period_yr
    ) / KMS_TO_AU_PER_YR
    implied_mass_msun = (a_au**3 / period_yr**2) * (
        4.0 * math.pi * math.pi / G_AU_YR_MSUN
    )

    npz_payload.update(
        {
            "transit_names": np.asarray([cfg.star_name, cfg.planet_name]),
            "planet_pos_au": frame["pos_au"],
            "planet_scene_xyz": frame_scene,
            "star_scene_xyz": star_scene,
            "dist_au_frame": frame["r_au"],
            "speed_kms_frame": frame["speed_kms"],
            "coverage_frame": frame_coverage,
            "dense_t_yr": dense_t + t_yr[0],
            "dense_planet_scene_xyz": dense_scene,
            "orbit_scene_xyz": orbit_scene,
            "period_days": np.asarray(period_days, dtype=np.float64),
            "semi_major_au": np.asarray(a_au, dtype=np.float64),
            "eccentricity": np.asarray(ecc, dtype=np.float64),
            "central_mass_msun": np.asarray(mass, dtype=np.float64),
            "implied_mass_msun": np.asarray(implied_mass_msun, dtype=np.float64),
            "star_radius_km": np.asarray(star_radius_km, dtype=np.float64),
            "planet_radius_km": np.asarray(planet_radius_km, dtype=np.float64),
            "star_radius_rearth": np.asarray(
                star_radius_km / R_EARTH_KM, dtype=np.float64
            ),
            "planet_radius_rearth": np.asarray(
                planet_radius_km / R_EARTH_KM, dtype=np.float64
            ),
            "planet_radius_rjup": np.asarray(
                planet_radius_km / R_JUP_KM, dtype=np.float64
            ),
            "radius_ratio": np.asarray(ratio, dtype=np.float64),
            "vis_viva_speed_kms": np.asarray(
                stats["vis_viva_speed_kms_mean"], dtype=np.float64
            ),
            "period_implied_speed_kms": np.asarray(
                period_implied_speed_kms, dtype=np.float64
            ),
            "max_coverage_frac": np.asarray(
                stats["max_coverage_frac"], dtype=np.float64
            ),
            "full_transit_min": np.asarray(
                stats["full_transit_sec_mean"] / 60.0, dtype=np.float64
            ),
            "total_coverage_min": np.asarray(
                stats["total_coverage_sec_mean"] / 60.0, dtype=np.float64
            ),
            "transit_count": np.asarray(stats["transit_count"], dtype=np.int64),
            "units_per_au": np.asarray(units_per_au, dtype=np.float64),
            "planet_radius_units": np.asarray(planet_radius_units, dtype=np.float64),
            "star_radius_units": np.asarray(star_radius_units, dtype=np.float64),
            "size_enlargement": np.asarray(enlargement, dtype=np.float64),
            "energy_drift_max": np.asarray(
                stats["energy_drift_max"], dtype=np.float64
            ),
            "angmom_drift_max": np.asarray(
                stats["angmom_drift_max"], dtype=np.float64
            ),
        }
    )
    summary["energy_drift_max"] = float(stats["energy_drift_max"])
    summary["angmom_drift_max"] = float(stats["angmom_drift_max"])
    summary["white_dwarf_transit"] = {
        "star_name": cfg.star_name,
        "planet_name": cfg.planet_name,
        "central_mass_msun": mass,
        "implied_mass_msun": round(float(implied_mass_msun), 4),
        "period_days": period_days,
        "semi_major_au": a_au,
        "eccentricity": ecc,
        "orbits_in_span": orbits,
        "span_days": round(span_yr * DAYS_PER_JULIAN_YR, 4),
        "dense_samples": int(len(dense_t)),
        "dense_step_sec": DENSE_STEP_SEC,
        "star_radius_km": round(star_radius_km, 1),
        "planet_radius_km": round(planet_radius_km, 1),
        "star_radius_rearth": round(star_radius_km / R_EARTH_KM, 4),
        "planet_radius_rearth": round(planet_radius_km / R_EARTH_KM, 3),
        "planet_radius_rjup": round(planet_radius_km / R_JUP_KM, 4),
        "radius_ratio": round(ratio, 4),
        "vis_viva_speed_kms": round(stats["vis_viva_speed_kms_mean"], 2),
        "period_implied_speed_kms": round(period_implied_speed_kms, 2),
        "max_coverage_frac": round(stats["max_coverage_frac"], 6),
        "full_transit_min_mean": round(stats["full_transit_sec_mean"] / 60.0, 3),
        "total_coverage_min_mean": round(stats["total_coverage_sec_mean"] / 60.0, 3),
        "transit_count": int(stats["transit_count"]),
        "units_per_au": units_per_au,
        "planet_radius_units": planet_radius_units,
        "star_radius_units": round(star_radius_units, 5),
        "size_enlargement": round(enlargement, 3),
    }
    if cfg.elements_source:
        summary["credits"].append(f"System values: {cfg.elements_source}.")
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

    # Frame manifest: the camera stays on the star at the origin.
    anchor_map = {"star": star_scene, "planet": frame_scene}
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
        sun_scene_xyz=star_scene,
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
    # Plain-words clock: elapsed days of the planet's run, and the
    # live rate stated in hours per second from the true schedule.
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = CLOCK_TEXT_FMT.format(
            float(rel_yr[idx]) * DAYS_PER_JULIAN_YR
        )
        frame_meta["rate_label"] = _rate_label(
            float(time_curve["rate_yr_per_sec"][idx])
        )
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
