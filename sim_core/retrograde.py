"""Mars retrograde bake: why Mars appears to run backward across the sky.

Truth method: initial states for the Sun, Earth, Moon and Mars come
from the NASA JPL DE421 ephemeris at the spec epoch. The Moon rides
in the integration even though it is never drawn. Earth's path around
the Sun is set by the Earth-Moon barycenter, and an integration that
starts from Earth's instantaneous DE421 state without the Moon hands
Earth a mean orbit about half a day per year too long, which moves
the 2027 station dates by about two days. With the Moon included,
every event measured below lands within 0.01 days of the same event
sampled directly from DE421.

The four bodies run forward with the repo N-body integrator on a
12-hour grid across the whole film span: 863 days from 2 December
2024, one full lap cycle that holds the complete 2024-25 retrograde,
both oppositions that bound the cycle, and the complete 2026-27
retrograde. From the baked samples the bake measures:

- Apparent longitude and latitude. The geocentric ecliptic longitude
  and latitude of Mars: the Earth-to-Mars vector rotated from the
  DE421 frame into the J2000 ecliptic frame (obliquity 23.4392911
  degrees) before the angles are taken.
- Stations. A station is a sign change of the apparent longitude's
  rate. The bake refines each crossing by linear interpolation
  between the samples that bracket it and reports the calendar date.
  The 2026-27 pair (10 January 2027 and 1 April 2027) is the pair the
  film marks, 81.1 days apart in this bake.
- Oppositions. An opposition is a crossing of the apparent longitude
  difference (Mars minus Sun) through an odd multiple of 180 degrees.
  The synodic period is the measured gap between the two oppositions
  inside the span: 764.6 days here.
- True-view proof. The heliocentric ecliptic longitude of Mars (and,
  for the record, of the Earth) is counted for backward steps across
  every sample of the span. The count is zero: in the true view
  neither planet ever runs backward. The backward motion exists only
  in the apparent longitude, the view from the moving Earth.

Display mapping: heliocentric positions use the spec's linear_v1
factor (units_per_phys scene units per AU), centred on the Sun. The
apparent-position marker sits where the sight line from the Earth
through Mars meets the star band, a sphere of the spec's
band_radius_units around the Sun, so the marker always rides the
band and the sight line stays one straight line. Disc sizes are set
for visibility in the template and disclosed in SCRIPT.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR, PLANET_MASSES_MSUN
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BODY_ORDER = ["Sun", "Earth", "Moon", "Mars"]
EARTH_IDX = 1
MARS_IDX = 3
DENSE_STEP_DAYS = 0.5
MAX_DT_DAYS = 0.0625
OBLIQUITY_DEG = 23.4392911
BG_SPHERE_RADIUS_UNITS = 420.0
MONTHS = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
]
TWO_PI = 2.0 * np.pi


def format_jd_date(jd: float) -> str:
    """Format a Julian date as '02 DEC 2024' (UTC, tabular day)."""
    from astropy.time import Time

    t = Time(float(jd), format="jd", scale="utc")
    y, m, d = (int(x) for x in t.iso[:10].split("-"))
    return f"{d:02d} {MONTHS[m - 1]} {y}"


def jd_to_ymd(jd: float) -> tuple[int, int, int]:
    from astropy.time import Time

    t = Time(float(jd), format="jd", scale="utc")
    return tuple(int(x) for x in t.iso[:10].split("-"))  # type: ignore[return-value]


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 0.0:
        return "REAL TIME"
    days = rate * DAYS_PER_JULIAN_YR
    if days < 50.0:
        return f"1 SEC = {days:.1f} DAYS"
    months = rate * 12.0
    if months < 18.0:
        return f"1 SEC = {months:.1f} MONTHS"
    return f"1 SEC = {rate:.1f} YEARS"


def ecliptic_lonlat(vec_au: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geocentric-style ecliptic longitude (deg, unwrapped) and latitude (deg).

    The input vectors are DE421 frame coordinates. They are rotated
    about the x-axis by the J2000 obliquity into the ecliptic frame
    before the angles are taken, so the longitudes are true ecliptic
    longitudes, the measure the almanac station dates use.
    """
    vec = np.asarray(vec_au, dtype=np.float64)
    eps = np.radians(OBLIQUITY_DEG)
    x = vec[:, 0]
    y = vec[:, 1] * np.cos(eps) + vec[:, 2] * np.sin(eps)
    z = -vec[:, 1] * np.sin(eps) + vec[:, 2] * np.cos(eps)
    lon = np.degrees(np.unwrap(np.arctan2(y, x)))
    r = np.linalg.norm(vec, axis=1)
    safe = np.where(r > 0.0, r, 1.0)
    lat = np.degrees(np.arcsin(np.clip(z / safe, -1.0, 1.0)))
    return lon, lat


def _crossings(x: np.ndarray, level: float) -> list[float]:
    """Fractional sample indices where the series crosses a level.

    Samples that land exactly on the level are skipped over, so a
    crossing whose midpoint sample sits exactly on the level (an
    opposition built to fall on a sample, for instance) still
    registers, interpolated across the bracketing nonzero samples.
    A tangential touch with the same sign on both sides registers
    nothing.
    """
    out: list[float] = []
    d = np.asarray(x, dtype=np.float64) - float(level)
    prev_i = -1
    prev_sign = 0.0
    for i in range(len(d)):
        if d[i] == 0.0:
            continue
        sign = 1.0 if d[i] > 0.0 else -1.0
        if prev_sign != 0.0 and sign != prev_sign:
            frac = d[prev_i] / (d[prev_i] - d[i])
            out.append(float(prev_i + frac * (i - prev_i)))
        prev_i, prev_sign = i, sign
    return out


def apparent_marker_scene(
    earth_scene: np.ndarray,
    mars_scene: np.ndarray,
    band_radius_units: float,
) -> np.ndarray:
    """Where the Earth-to-Mars sight line meets the star band sphere.

    Solves |E + s*u| = band_radius for the positive root s, with u the
    unit vector from the Earth to Mars, so every marker lies exactly
    on the band sphere and Earth, Mars and the marker stay collinear.
    """
    earth = np.asarray(earth_scene, dtype=np.float64)
    mars = np.asarray(mars_scene, dtype=np.float64)
    rel = mars - earth
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    u = rel / np.where(dist > 0.0, dist, 1.0)
    b = np.einsum("ij,ij->i", earth, u)
    c = np.einsum("ij,ij->i", earth, earth) - float(band_radius_units) ** 2
    disc = np.maximum(b * b - c, 0.0)
    s = -b + np.sqrt(disc)
    return earth + s[:, None] * u


def retrograde_stats(
    earth_helio_au: np.ndarray,
    mars_helio_au: np.ndarray,
    sample_step_days: float = DENSE_STEP_DAYS,
) -> dict[str, Any]:
    """Measure stations, oppositions and true-view reversals from samples.

    All positions are heliocentric arrays of shape (N, 3) sampled at a
    uniform cadence. Stations and oppositions are refined by linear
    interpolation between bracketing samples and reported in days
    from the first sample. The synodic period is the gap between the
    first two oppositions found. The marked retrograde is the last
    complete station pair in the span.
    """
    earth = np.asarray(earth_helio_au, dtype=np.float64)
    mars = np.asarray(mars_helio_au, dtype=np.float64)
    step = float(sample_step_days)

    geo = mars - earth
    app_lon, app_lat = ecliptic_lonlat(geo)
    sun_lon, _ = ecliptic_lonlat(-earth)
    # Wrap the longitude difference into (-180, 180] before
    # unwrapping: the raw difference starts on either side of the
    # atan2 branch cut depending on the epoch's geometry, and the
    # wrap first puts every span on the same footing. Oppositions
    # are then the crossings of odd multiples of 180 degrees in the
    # continuous series.
    psi = np.degrees(
        np.unwrap(np.radians((app_lon - sun_lon + 180.0) % 360.0 - 180.0))
    )

    dlon = np.diff(app_lon) / step
    station_idx = _crossings(dlon, 0.0)
    station_days = [(c + 0.5) * step for c in station_idx]

    opp_days: list[float] = []
    k_lo = int(np.floor((float(psi.min()) - 180.0) / 360.0)) - 1
    k_hi = int(np.ceil((float(psi.max()) - 180.0) / 360.0)) + 1
    for k in range(k_lo, k_hi + 1):
        level = 180.0 + 360.0 * k
        for c in _crossings(psi, level):
            opp_days.append(c * step)
    opp_days = sorted(set(round(d, 9) for d in opp_days))
    opp_days = [float(d) for d in opp_days if 0.0 <= d <= (len(earth) - 1) * step]

    synodic_days = float(opp_days[1] - opp_days[0]) if len(opp_days) >= 2 else float("nan")

    # A retrograde pair runs from a prograde-to-retrograde station to
    # the next station; pairs alternate with prograde gaps, and the
    # station sequence starts with a station 1 in this span, so the
    # retrograde pairs are (0, 1), (2, 3), ...
    retro_pairs = [(station_days[i], station_days[i + 1]) for i in range(0, len(station_days) - 1, 2)]
    marked = retro_pairs[-1] if retro_pairs else (float("nan"), float("nan"))

    mars_helio_lon, _ = ecliptic_lonlat(mars)
    earth_helio_lon, _ = ecliptic_lonlat(earth)
    mars_reversals = int(np.count_nonzero(np.diff(mars_helio_lon) < 0.0))
    earth_reversals = int(np.count_nonzero(np.diff(earth_helio_lon) < 0.0))

    # Per-sample apparent motion state: backward where the apparent
    # longitude's rate is negative. The derivative lives on the
    # half-step grid; pad the ends with the nearest value.
    backward_samples = np.zeros(len(earth), dtype=bool)
    if len(dlon):
        b = dlon < 0.0
        backward_samples[:-1] = b
        backward_samples[-1] = b[-1]

    return {
        "app_lon_deg": app_lon,
        "app_lat_deg": app_lat,
        "station_days": [float(d) for d in station_days],
        "opposition_days": [float(d) for d in opp_days],
        "synodic_days": synodic_days,
        "retro_pairs": [(float(a), float(b)) for a, b in retro_pairs],
        "marked_station_days": (float(marked[0]), float(marked[1])),
        "marked_retro_days": float(marked[1] - marked[0]) if retro_pairs else float("nan"),
        "mars_helio_reversals": mars_reversals,
        "earth_helio_reversals": earth_reversals,
        "backward_samples": backward_samples,
    }


def bake_retrograde(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a retrograde film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    rel_yr = t_yr - t_yr[0]
    # The dense grid covers the full clock schedule span: the last
    # frame sits one frame step before the schedule end, so add it back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    span_days = span_yr * DAYS_PER_JULIAN_YR
    epoch_jd = float(spec.subjects.epoch_jd)

    n_dense = int(np.ceil(span_days / DENSE_STEP_DAYS)) + 1
    dense_days = np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
    dense_t_yr = dense_days / DAYS_PER_JULIAN_YR
    all_t = np.unique(np.concatenate([dense_t_yr, rel_yr]))
    dense_idx = np.searchsorted(all_t, dense_t_yr)
    frame_idx = np.searchsorted(all_t, rel_yr)

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        pos0_list, vel0_list, masses = [], [], []
        for body in BODY_ORDER:
            p_au, v_au_yr = jpl.state_ssb(body, jd=epoch_jd)
            pos0_list.append(p_au)
            vel0_list.append(v_au_yr)
            canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.lower())
            masses.append(PLANET_MASSES_MSUN[canonical])
    finally:
        jpl.close()
    masses_arr = np.asarray(masses, dtype=np.float64)

    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        masses_arr,
        all_t - all_t[0],
        max_dt_yr=MAX_DT_DAYS / DAYS_PER_JULIAN_YR,
        method="yoshida4",
    )
    pos_all = sim["pos"]
    sun_all = pos_all[:, 0, :]
    earth_helio_all = pos_all[:, EARTH_IDX, :] - sun_all
    mars_helio_all = pos_all[:, MARS_IDX, :] - sun_all

    dense_earth_helio = earth_helio_all[dense_idx]
    dense_mars_helio = mars_helio_all[dense_idx]
    stats = retrograde_stats(dense_earth_helio, dense_mars_helio)

    if len(stats["station_days"]) != 4 or len(stats["opposition_days"]) != 2:
        raise ValueError(
            "retrograde span must contain exactly 4 stations and 2 oppositions, "
            f"got {len(stats['station_days'])} stations and "
            f"{len(stats['opposition_days'])} oppositions over {span_days:.1f} days"
        )
    s1_day, s2_day = stats["marked_station_days"]
    opp_days = stats["opposition_days"]

    # Frame-level readouts sampled from the dense series, so the
    # on-screen counters always agree with the reported totals.
    frame_days = rel_yr * DAYS_PER_JULIAN_YR
    frame_idx_in_dense = np.clip(
        np.searchsorted(dense_days, frame_days, side="right") - 1, 0, len(dense_days) - 1
    )
    n_frames = len(t_yr)
    backward_frame = stats["backward_samples"][frame_idx_in_dense]
    station1_frame = int(np.searchsorted(frame_days, s1_day, side="left"))
    station2_frame = int(np.searchsorted(frame_days, s2_day, side="left"))
    station1_frame = min(station1_frame, n_frames - 1)
    station2_frame = min(station2_frame, n_frames - 1)

    frame_earth_helio = earth_helio_all[frame_idx]
    frame_mars_helio = mars_helio_all[frame_idx]
    earth_sun_dist_au = np.linalg.norm(frame_earth_helio, axis=1)
    mars_earth_dist_au = np.linalg.norm(frame_mars_helio - frame_earth_helio, axis=1)

    # Scene mapping: linear heliocentric scale; the marker rides the
    # star band sphere where the sight line from the Earth through
    # Mars meets it.
    units_per_phys = float(spec.scale_map.units_per_phys)
    band_radius = float(getattr(spec.scale_map, "band_radius_units", 30.0))
    earth_scene_all = earth_helio_all * units_per_phys
    mars_scene_all = mars_helio_all * units_per_phys
    marker_scene_all = apparent_marker_scene(earth_scene_all, mars_scene_all, band_radius)
    frame_earth_scene = earth_scene_all[frame_idx]
    frame_mars_scene = mars_scene_all[frame_idx]
    frame_marker_scene = marker_scene_all[frame_idx]
    dense_earth_scene = earth_scene_all[dense_idx]
    dense_mars_scene = mars_scene_all[dense_idx]
    dense_marker_scene = marker_scene_all[dense_idx]

    # The phase-two camera anchor: the marker's position at the marked
    # opposition, held fixed for the whole film.
    opp_b_idx = int(round(opp_days[-1] / DENSE_STEP_DAYS))
    band_anchor = np.repeat(marker_scene_all[dense_idx][opp_b_idx][None, :], n_frames, axis=0)
    s1_dense_idx = int(round(s1_day / DENSE_STEP_DAYS))
    s2_dense_idx = int(round(s2_day / DENSE_STEP_DAYS))
    station1_marker = marker_scene_all[dense_idx][s1_dense_idx]
    station2_marker = marker_scene_all[dense_idx][s2_dense_idx]
    # The phase-two camera target: the midpoint of the loop the
    # marker draws between the two marked stations.
    loop_mid = 0.5 * (station1_marker + station2_marker)

    station1_jd = epoch_jd + s1_day
    station2_jd = epoch_jd + s2_day
    frame_jd = epoch_jd + frame_days

    npz_payload.update(
        {
            "planet_names": np.asarray(["Earth", "Mars"]),
            "body_masses_msun": masses_arr,
            "earth_helio_au": frame_earth_helio,
            "mars_helio_au": frame_mars_helio,
            "earth_scene_xyz": frame_earth_scene,
            "mars_scene_xyz": frame_mars_scene,
            "marker_scene_xyz": frame_marker_scene,
            "band_anchor_xyz": band_anchor,
            "dense_t_yr": dense_t_yr + t_yr[0],
            "dense_days": dense_days,
            "dense_earth_scene_xyz": dense_earth_scene,
            "dense_mars_scene_xyz": dense_mars_scene,
            "dense_marker_scene_xyz": dense_marker_scene,
            "earth_sun_dist_au_frame": earth_sun_dist_au,
            "mars_earth_dist_au_frame": mars_earth_dist_au,
            "apparent_backward_frame": backward_frame,
            "station1_frame": np.asarray(station1_frame, dtype=np.int64),
            "station2_frame": np.asarray(station2_frame, dtype=np.int64),
            "station1_marker_scene": station1_marker,
            "station2_marker_scene": station2_marker,
            "station1_date_text": np.asarray(format_jd_date(station1_jd)),
            "station2_date_text": np.asarray(format_jd_date(station2_jd)),
            "station1_jd": np.asarray(station1_jd, dtype=np.float64),
            "station2_jd": np.asarray(station2_jd, dtype=np.float64),
            "synodic_days": np.asarray(stats["synodic_days"], dtype=np.float64),
            "marked_retro_days": np.asarray(stats["marked_retro_days"], dtype=np.float64),
            "mars_helio_reversals": np.asarray(
                stats["mars_helio_reversals"], dtype=np.int64
            ),
            "earth_helio_reversals": np.asarray(
                stats["earth_helio_reversals"], dtype=np.int64
            ),
            "band_radius_units": np.asarray(band_radius, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "epoch_jd": np.asarray(epoch_jd, dtype=np.float64),
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = ["Sun", "Earth", "Mars"]
    summary["retrograde_stats"] = {
        "epoch_jd": epoch_jd,
        "epoch_date": format_jd_date(epoch_jd),
        "span_days": round(float(span_days), 3),
        "dense_samples": int(len(dense_days)),
        "dense_step_days": DENSE_STEP_DAYS,
        "station_jds": [round(epoch_jd + d, 4) for d in stats["station_days"]],
        "station_dates": [format_jd_date(epoch_jd + d) for d in stats["station_days"]],
        "opposition_jds": [round(epoch_jd + d, 4) for d in opp_days],
        "opposition_dates": [format_jd_date(epoch_jd + d) for d in opp_days],
        "synodic_days": round(float(stats["synodic_days"]), 3),
        "retro_pairs_days": [
            [round(float(a), 3), round(float(b), 3)] for a, b in stats["retro_pairs"]
        ],
        "marked_station_dates": [
            format_jd_date(station1_jd),
            format_jd_date(station2_jd),
        ],
        "marked_retro_days": round(float(stats["marked_retro_days"]), 3),
        "app_lat_range_marked_deg": [
            round(float(np.min(stats["app_lat_deg"][s1_dense_idx : s2_dense_idx + 1])), 3),
            round(float(np.max(stats["app_lat_deg"][s1_dense_idx : s2_dense_idx + 1])), 3),
        ],
        "app_lon_swing_marked_deg": round(
            float(
                stats["app_lon_deg"][s1_dense_idx] - stats["app_lon_deg"][s2_dense_idx]
            ),
            3,
        ),
        "mars_helio_reversals": int(stats["mars_helio_reversals"]),
        "earth_helio_reversals": int(stats["earth_helio_reversals"]),
        "band_radius_units": float(band_radius),
        "units_per_au": float(units_per_phys),
        "station1_frame": station1_frame,
        "station2_frame": station2_frame,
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

    # Frame manifest: the camera opens on the Sun-centred true view
    # and settles on the star band for the sky view, per the spec
    # keyframes.
    anchor_map = {
        "sun": np.zeros((n_frames, 3), dtype=np.float64),
        "earth": frame_earth_scene,
        "band": band_anchor,
        "loop": loop_mid,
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
        sun_scene_xyz=np.zeros((n_frames, 3), dtype=np.float64),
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
    # Plain-words clock: the calendar date at each frame, and the live
    # rate stated in days per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = format_jd_date(float(frame_jd[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
