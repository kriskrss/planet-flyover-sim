"""Kamo'oalewa quasi-satellite bake: three years of Sun-Earth-asteroid
N-body motion from JPL Horizons elements, with a smooth switch from a
Sun-centred view to Earth's co-rotating frame.

Truth method: the Sun, Earth and 469219 Kamo'oalewa are integrated as a
three-body system with the Phase 3 A2 IAS15 integrator (order 15,
rtol 1e-12) from their states at the SBDB epoch JD 2460400.5
(2024-03-31). Earth's state comes straight from the NASA JPL DE421
ephemeris at that epoch; Kamo'oalewa's comes from its SBDB osculating
elements at the same epoch (a 1.00094 AU, e 0.10269, i 7.79605 deg,
node 65.7907 deg, perihelion 305.0478 deg, mean anomaly 175.153 deg).
Nothing is fitted: the orbital period is read from successive
perihelion passages of the integrated orbit, the eccentricity from
the measured perihelion and aphelion distances, and the
Earth-relative distance range and Hill-sphere clearance from the
integrated states. The film covers three years at one constant rate
(36.525 days per second): the first half shows the two nearly
overlapping heliocentric ellipses, then the frame blends over three
seconds into Earth's co-rotating frame, where Kamo'oalewa's yearly
overtake-and-lag winds into a closed kidney-bean loop around Earth.

Display mapping (declared): focus-centred positions at one linear
factor (20.0 scene units per AU). Every sample keeps the true
direction of its integrated position; the drawn radius follows an
ellipse of the measured semi-major axis with the measured
eccentricity times the spec's exaggeration (1.0: the true
eccentricity is drawn, because a 5x factor would stretch
Kamo'oalewa's drawn orbit to 0.49-1.51 AU and hide the
near-overlap that is the film's fact). The Sun stays at the focus
of both drawn ellipses. Earth's Hill sphere is drawn as a ring at
five times its true 1.50-million-kilometre radius so it reads at
phone size; the asteroid stays ten to twenty-five times outside
the true Hill radius, and the ring marks the true boundary scaled,
not the asteroid's path. Planet size and the Hill ring are set for
visibility and disclosed in SCRIPT.md. Every printed number is the
true value from this bake; only the drawn geometry is scaled.

Conservation check: the integrated three-body energy and angular
momentum are the gate's check (tolerance 1e-4); the IAS15
integrator holds them near 1e-10 over three years, and the bake
writes the integrator's own drift figures as energy_drift_max and
angmom_drift_max. The osculating elements of the asteroid are
cross-checked against the published SBDB values instead: the
measured period must agree with the published 365.772 days to
0.2 percent and the measured eccentricity with 0.10269 to 0.005.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import (
    AU_TO_KM,
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    PLANET_MASSES_MSUN,
)
from sim_core.frames import blend_inertial_to_corotating
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.kepler_orbit import solve_kepler_eccentric_anomaly
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.particles import elements_to_state
from sim_core.seasons import display_radius, ecliptic_rotate

EPOCH_JD = 2460400.5
# SBDB orbit_id 37 osculating elements at EPOCH_JD (JPL Small-Body
# Database; also listed at epoch 2024-Mar-31 in the published orbit
# table). Angles in degrees; a in AU.
KAMO_ELEMENTS = {
    "a": 1.00094,
    "e": 0.10269,
    "i": 7.79605,
    "Om": 65.7907,
    "w": 305.0478,
    "M": 175.153,
}
PUBLISHED_PERIOD_DAYS = 365.772
PUBLISHED_ECCENTRICITY = 0.10269
HILL_RADIUS_KM = 1.50e6
KAMO_MASS_MSUN = 1e-18
MU_EARTH_KM3_S2 = 398600.4418
DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
TWO_PI = 2.0 * np.pi
MU_SUN = G_AU_YR_MSUN

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)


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


def _date_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    y, m, d = t.ymdhms.year, t.ymdhms.month, t.ymdhms.day
    return f"{int(d):02d} {_MONTH_ABBR[int(m) - 1]} {int(y)}"


def _parabolic_extremum_jd(jds: np.ndarray, values: np.ndarray, idx: int) -> float:
    """Refine an extremum's Julian date by a parabola through three samples."""
    if idx <= 0 or idx >= len(jds) - 1:
        return float(jds[idx])
    x0, x1, x2 = float(jds[idx - 1]), float(jds[idx]), float(jds[idx + 1])
    y0, y1, y2 = float(values[idx - 1]), float(values[idx]), float(values[idx + 1])
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0.0:
        return x1
    a_coef = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b_coef = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a_coef == 0.0:
        return x1
    return float(-b_coef / (2.0 * a_coef))


def true_anomaly_from_mean_anomaly(mean_anomaly_rad: float, ecc: float) -> float:
    """True anomaly (rad) from mean anomaly (rad) at eccentricity ecc."""
    ecc_anomaly = float(
        solve_kepler_eccentric_anomaly(np.array([mean_anomaly_rad]), float(ecc))[0]
    )
    return float(
        math.atan2(
            math.sqrt(1.0 - float(ecc) ** 2) * math.sin(ecc_anomaly),
            math.cos(ecc_anomaly) - float(ecc),
        )
    )


def state_from_sbdb_elements(
    elements: dict[str, float], jd: float, epoch_jd: float = EPOCH_JD
) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric ecliptic state at jd from SBDB osculating elements.

    The elements are osculating at epoch_jd; the state is propagated
    on the two-body Kepler orbit from that epoch to jd. Used only to
    set the asteroid's initial state for the N-body integration; the
    film's truth comes from the integration, not this propagation.
    """
    a = float(elements["a"])
    e = float(elements["e"])
    period_yr = TWO_PI * math.sqrt(a ** 3 / MU_SUN)
    n_rad_per_day = TWO_PI / (period_yr * DAYS_PER_JULIAN_YR)
    mean_anomaly = math.radians(float(elements["M"])) + n_rad_per_day * (float(jd) - float(epoch_jd))
    nu = true_anomaly_from_mean_anomaly(mean_anomaly, e)
    pos, vel = elements_to_state(
        np.array([a]),
        np.array([e]),
        np.array([math.radians(float(elements["i"]))]),
        np.array([math.radians(float(elements["Om"]))]),
        np.array([math.radians(float(elements["w"]))]),
        np.array([nu]),
        MU_SUN,
    )
    return np.asarray(pos[0], dtype=np.float64), np.asarray(vel[0], dtype=np.float64)


def synodic_relative_position(
    rel_pos: np.ndarray, primary_pos: np.ndarray, primary_vel: np.ndarray
) -> np.ndarray:
    """Earth-relative position in the Sun-Earth synodic frame.

    x along Sun-to-primary, z along the pair's orbital angular
    momentum: the same basis blend_inertial_to_corotating builds, so
    the loop measured here is the loop the film draws.
    """
    rel = np.asarray(rel_pos, dtype=np.float64) - np.asarray(primary_pos, dtype=np.float64)
    primary = np.asarray(primary_pos, dtype=np.float64)
    vel = np.asarray(primary_vel, dtype=np.float64)
    x = primary / np.linalg.norm(primary)
    h = np.cross(primary, vel)
    z = h / np.linalg.norm(h)
    y = np.cross(z, x)
    basis = np.column_stack([x, y, z])
    return rel @ basis


def stamp_t_sec(span_days: float, days_per_sec: float) -> float:
    """Film time (seconds) at which a span of span_days completes."""
    return float(span_days) / float(days_per_sec)


def bake_kamo_oalewa(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a kamo_oalewa film."""
    cfg = spec.subjects.kamo_oalewa
    if cfg is None:
        raise ValueError("kamo_oalewa films must declare subjects.kamo_oalewa")
    start_jd = float(cfg.start_jd)
    elements = dict(cfg.elements) if getattr(cfg, "elements", None) else dict(KAMO_ELEMENTS)
    variant = str(getattr(cfg, "variant", "quasi") or "quasi")
    if variant not in ("quasi", "capture"):
        raise ValueError(f"kamo_oalewa variant must be quasi or capture, got {variant!r}")
    capture = variant == "capture"
    if getattr(cfg, "epoch_jd", None) is not None:
        epoch_jd = float(cfg.epoch_jd)
    else:
        epoch_jd = EPOCH_JD if not getattr(cfg, "elements", None) else start_jd
    if not capture and abs(start_jd - epoch_jd) > 1e-9:
        raise ValueError(
            f"kamo_oalewa start_jd {start_jd} must be the SBDB epoch {epoch_jd}"
        )
    published_period = float(cfg.published_period_days or PUBLISHED_PERIOD_DAYS)
    published_ecc = float(cfg.published_eccentricity or PUBLISHED_ECCENTRICITY)
    asteroid_name = str(cfg.asteroid)
    asteroid_full = str(cfg.asteroid_full or "469219 Kamo'oalewa")
    if str(spec.frame.kind) != "corotating":
        raise ValueError(
            f"kamo_oalewa films must declare frame.kind corotating, got {spec.frame.kind!r}"
        )
    blend_start_sec = float(spec.frame.blend_start_sec)
    blend_end_sec = float(spec.frame.blend_end_sec)
    if not blend_end_sec > blend_start_sec:
        raise ValueError("frame.blend_end_sec must be after frame.blend_start_sec")
    exaggeration = float(cfg.eccentricity_exaggeration)
    units_per_phys = float(spec.scale_map.units_per_phys)
    hill_exaggeration = float(cfg.hill_exaggeration)

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    jd_frame = start_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR

    # --- Initial states at the SBDB epoch (ecliptic J2000 frame). ---
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        earth_pos_eq, earth_vel_eq = jpl.state_heliocentric("Earth", jd=start_jd)
    finally:
        jpl.close()
    earth_pos0 = ecliptic_rotate(earth_pos_eq)
    earth_vel0 = ecliptic_rotate(earth_vel_eq)
    if getattr(cfg, "state_pos_au", None) and getattr(cfg, "state_vel_au_day", None):
        # Horizons heliocentric ecliptic state at start_jd (AU, AU/day).
        kamo_pos0 = np.asarray(cfg.state_pos_au, dtype=np.float64)
        kamo_vel0 = np.asarray(cfg.state_vel_au_day, dtype=np.float64) * DAYS_PER_JULIAN_YR
    else:
        kamo_pos0, kamo_vel0 = state_from_sbdb_elements(elements, start_jd, epoch_jd)

    # Osculating elements at the epoch, for the published cross-check.
    earth_osc = orbital_elements(earth_pos0, earth_vel0, MU_SUN)
    kamo_osc = orbital_elements(kamo_pos0, kamo_vel0, MU_SUN)

    # --- Dense grid and N-body integration. ---
    n_dense = int(np.ceil(span_days / DENSE_STEP_DAYS)) + 1
    dense_jd = start_jd + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
    dense_t_yr = (dense_jd - start_jd) / DAYS_PER_JULIAN_YR
    dense_t_sec = (dense_jd - start_jd) / days_per_sec
    frame_t_yr = t_yr - t_yr[0]
    t_union = np.union1d(frame_t_yr, dense_t_yr)
    frame_idx = np.searchsorted(t_union, frame_t_yr)
    dense_idx = np.searchsorted(t_union, dense_t_yr)
    if not np.allclose(t_union[frame_idx], frame_t_yr):
        raise ValueError("frame times missing from integration grid")
    if not np.allclose(t_union[dense_idx], dense_t_yr):
        raise ValueError("dense times missing from integration grid")

    pos0 = np.stack(
        [np.zeros(3), earth_pos0, kamo_pos0], axis=0
    ).astype(np.float64)
    vel0 = np.stack(
        [np.zeros(3), earth_vel0, kamo_vel0], axis=0
    ).astype(np.float64)
    masses = np.array(
        [1.0, float(PLANET_MASSES_MSUN["Earth"]), KAMO_MASS_MSUN], dtype=np.float64
    )
    sim = ias15_nbody(
        pos0, vel0, masses, t_union,
        G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14,
    )
    pos_all = np.asarray(sim["pos"], dtype=np.float64)  # (T, 3, 3) AU, ecliptic
    vel_all = np.asarray(sim["vel"], dtype=np.float64)  # (T, 3, 3) AU/yr
    energy_drift = float(sim["max_energy_drift"])
    angmom_drift = float(sim["max_angmom_drift"])
    n_steps = float(sim["n_steps"])
    min_step = float(sim["min_step"])
    max_step = float(sim["max_step"])

    def _rel_states(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sun_p = pos_all[idx, 0, :]
        sun_v = vel_all[idx, 0, :]
        earth_p = pos_all[idx, 1, :] - sun_p
        earth_v = vel_all[idx, 1, :] - sun_v
        kamo_p = pos_all[idx, 2, :] - sun_p
        kamo_v = vel_all[idx, 2, :] - sun_v
        return earth_p, earth_v, kamo_p, kamo_v

    frame_earth_p, frame_earth_v, frame_kamo_p, frame_kamo_v = _rel_states(frame_idx)
    dense_earth_p, dense_earth_v, dense_kamo_p, dense_kamo_v = _rel_states(dense_idx)

    # --- Measured truth from the dense integration. ---
    dense_r_kamo = np.linalg.norm(dense_kamo_p, axis=1)
    dense_r_earth = np.linalg.norm(dense_earth_p, axis=1)
    dense_rel = dense_kamo_p - dense_earth_p
    dense_rel_dist_km = np.linalg.norm(dense_rel, axis=1) * AU_TO_KM
    dense_rel_dist_mkm = dense_rel_dist_km / 1.0e6

    # Perihelion passages of Kamo'oalewa: local minima of its
    # heliocentric distance, refined by a parabola through the grid.
    passage_jds: list[float] = []
    for i in range(1, n_dense - 1):
        if dense_r_kamo[i] < dense_r_kamo[i - 1] and dense_r_kamo[i] <= dense_r_kamo[i + 1]:
            passage_jds.append(_parabolic_extremum_jd(dense_jd, dense_r_kamo, i))
    if len(passage_jds) < 2 and not capture:
        raise ValueError(
            f"expected at least 2 perihelion passages in the span, found {len(passage_jds)}"
        )
    if len(passage_jds) >= 2:
        intervals = np.diff(np.asarray(passage_jds, dtype=np.float64))
        period_days = float(np.mean(intervals))
        period_spread_days = float(np.max(intervals) - np.min(intervals))
    else:
        # Capture films span one encounter, not whole orbits: the
        # printed period is the published osculating value.
        period_days = float(published_period)
        period_spread_days = 0.0

    i_peri = int(np.argmin(dense_r_kamo))
    i_ap = int(np.argmax(dense_r_kamo))
    jd_peri = _parabolic_extremum_jd(dense_jd, dense_r_kamo, i_peri)
    jd_ap = _parabolic_extremum_jd(dense_jd, dense_r_kamo, i_ap)
    r_peri = float(np.min(dense_r_kamo))
    r_ap = float(np.max(dense_r_kamo))
    ecc_measured = (r_ap - r_peri) / (r_ap + r_peri)
    semi_major = 0.5 * (r_peri + r_ap)
    earth_r_peri = float(np.min(dense_r_earth))
    earth_r_ap = float(np.max(dense_r_earth))
    earth_semi_major = 0.5 * (earth_r_peri + earth_r_ap)
    earth_ecc = (earth_r_ap - earth_r_peri) / (earth_r_ap + earth_r_peri)
    if capture:
        # A partial window cannot measure the orbit's apsides; use
        # the published osculating elements for the drawn ellipse.
        ecc_measured = float(published_ecc)
        semi_major = float(elements["a"])
        earth_semi_major = float(earth_osc["a"])
        earth_ecc = float(earth_osc["e"])

    rel_min_mkm = float(np.min(dense_rel_dist_mkm))
    rel_max_mkm = float(np.max(dense_rel_dist_mkm))
    hill_clear_min = float(np.min(dense_rel_dist_km) / HILL_RADIUS_KM)
    hill_clear_max = float(np.max(dense_rel_dist_km) / HILL_RADIUS_KM)

    # Hard truth checks on the integration itself (see the module
    # docstring: the period and eccentricity are checked against the
    # published SBDB values, the distance range against the capture
    # zone, and the energy drift against the Gate B1 tolerance).
    if abs(period_days - published_period) / published_period > float(cfg.period_tolerance_rel):
        raise ValueError(
            f"measured period {period_days:.4f} days differs from published "
            f"{published_period} beyond the declared tolerance"
        )
    if not capture and abs(ecc_measured - published_ecc) > 0.005:
        raise ValueError(
            f"measured eccentricity {ecc_measured:.5f} differs from published "
            f"{published_ecc} by more than 0.005"
        )
    if hill_clear_min < float(cfg.min_hill_clearance):
        raise ValueError(
            f"minimum Hill clearance {hill_clear_min:.2f}x is inside the capture zone"
        )
    if rel_max_mkm > float(cfg.max_rel_dist_au) * AU_TO_KM / 1.0e6:
        raise ValueError(
            f"maximum Earth-relative distance {rel_max_mkm:.2f} M km leaves the neighbourhood"
        )
    if energy_drift > 1e-4 or angmom_drift > 1e-4:
        raise ValueError(
            f"integrator drift too large: energy {energy_drift:.3e}, angmom {angmom_drift:.3e}"
        )

    # --- Capture episode: geocentric specific energy (capture only). ---
    # The dynamical mini-moon count: energy relative to Earth,
    # v^2/2 - mu/r, negative for the published number of days,
    # without one revolution and without entering the Hill sphere.
    capture_start_jd = capture_end_jd = float("nan")
    capture_days = 0.0
    capture_sweep_deg = 0.0
    capture_rel_min_mkm = capture_rel_max_mkm = 0.0
    dense_geo_energy = np.zeros(n_dense, dtype=np.float64)
    if capture:
        dense_rel_vel = dense_kamo_v - dense_earth_v
        au_per_year_kms0 = AU_TO_KM / (DAYS_PER_JULIAN_YR * 86400.0)
        dense_rel_speed_kms = np.linalg.norm(dense_rel_vel, axis=1) * au_per_year_kms0
        dense_geo_energy = (
            0.5 * dense_rel_speed_kms ** 2 - MU_EARTH_KM3_S2 / dense_rel_dist_km
        )
        neg = dense_geo_energy < 0.0
        runs: list[tuple[int, int]] = []
        run_start = None
        for idx in range(n_dense):
            if neg[idx] and run_start is None:
                run_start = idx
            if not neg[idx] and run_start is not None:
                runs.append((run_start, idx - 1))
                run_start = None
        if run_start is not None:
            runs.append((run_start, n_dense - 1))
        if not runs:
            raise ValueError("capture film: geocentric energy never goes negative")
        i0, i1 = max(runs, key=lambda ab: ab[1] - ab[0])

        def _crossing_jd(i_before: int, i_after: int) -> float:
            e0, e1 = float(dense_geo_energy[i_before]), float(dense_geo_energy[i_after])
            frac = 0.5 if e1 == e0 else e0 / (e0 - e1)
            return float(dense_jd[i_before] + frac * (dense_jd[i_after] - dense_jd[i_before]))

        capture_start_jd = _crossing_jd(i0 - 1, i0) if i0 > 0 else float(dense_jd[i0])
        capture_end_jd = _crossing_jd(i1, i1 + 1) if i1 < n_dense - 1 else float(dense_jd[i1])
        capture_days = float(capture_end_jd - capture_start_jd)
        ang = np.unwrap(np.arctan2(dense_rel[i0:i1 + 1, 1], dense_rel[i0:i1 + 1, 0]))
        capture_sweep_deg = float(abs(np.degrees(ang[-1] - ang[0]))) if len(ang) else 0.0
        capture_rel_min_mkm = float(np.min(dense_rel_dist_mkm[i0:i1 + 1]))
        capture_rel_max_mkm = float(np.max(dense_rel_dist_mkm[i0:i1 + 1]))
        published_capture = float(cfg.published_capture_days or capture_days)
        if abs(capture_days - published_capture) > float(cfg.capture_tolerance_days):
            raise ValueError(
                f"measured bound episode {capture_days:.2f} days differs from "
                f"published {published_capture} beyond the declared tolerance"
            )
        if capture_sweep_deg >= 180.0:
            raise ValueError(
                f"capture sweep {capture_sweep_deg:.1f} degrees is not a flyby arc"
            )
        if hill_clear_min <= 1.0:
            raise ValueError(
                f"capture film enters the Hill sphere ({hill_clear_min:.2f}x); "
                "the declared story is a distant bound episode outside it"
            )

    # --- Loop closure in the co-rotating frame. ---
    # The frame locks at blend_end_sec; one Earth year later the
    # asteroid should sit almost where it sat at the lock, tracing a
    # closed kidney-bean loop. The synodic position uses the same
    # basis the blend helper builds.
    def _synodic_at(jd: float) -> np.ndarray:
        # Nearest dense samples around jd for the basis and position.
        k = int(np.searchsorted(dense_jd, jd))
        k = max(1, min(n_dense - 1, k))
        frac = (jd - dense_jd[k - 1]) / (dense_jd[k] - dense_jd[k - 1])
        ep = dense_earth_p[k - 1] + frac * (dense_earth_p[k] - dense_earth_p[k - 1])
        ev = dense_earth_v[k - 1] + frac * (dense_earth_v[k] - dense_earth_v[k - 1])
        kp = dense_kamo_p[k - 1] + frac * (dense_kamo_p[k] - dense_kamo_p[k - 1])
        return synodic_relative_position(kp, ep, ev)

    jd_lock = start_jd + blend_end_sec * days_per_sec
    jd_close = jd_lock + DAYS_PER_JULIAN_YR
    if capture:
        # No loop closes in a capture film; the stamp marks release.
        loop_closure_au = 0.0
        loop_close_stamp_t = stamp_t_sec(
            float(capture_end_jd - start_jd), days_per_sec
        )
    else:
        syn_lock = _synodic_at(jd_lock)
        syn_close = _synodic_at(jd_close)
        loop_closure_au = float(np.linalg.norm(syn_close - syn_lock))
        loop_close_stamp_t = stamp_t_sec(
            float(jd_close - start_jd), days_per_sec
        )
    # Loop size: the largest synodic radius reached while the frame
    # is fully co-rotating (blend weight 1).
    co_start_idx = int(np.searchsorted(dense_t_sec, blend_end_sec))
    loop_size_au = 0.0
    for k in range(co_start_idx, n_dense):
        p_syn = synodic_relative_position(
            dense_kamo_p[k], dense_earth_p[k], dense_earth_v[k]
        )
        loop_size_au = max(loop_size_au, float(np.linalg.norm(p_syn)))
    if not capture and loop_closure_au > 0.05:
        raise ValueError(
            f"loop closure {loop_closure_au:.4f} AU is too large for a closed loop"
        )

    # --- Display mapping: true direction, radius on the measured ellipse. ---
    ecc_disp = ecc_measured * exaggeration
    earth_ecc_disp = earth_ecc * exaggeration
    if ecc_disp >= 0.5:
        raise ValueError(f"display eccentricity {ecc_disp} too large")

    # Perihelion directions from the measured passages.
    phi_peri_kamo = float(np.arctan2(dense_kamo_p[i_peri, 1], dense_kamo_p[i_peri, 0]))
    i_peri_earth = int(np.argmin(dense_r_earth))
    phi_peri_earth = float(np.arctan2(dense_earth_p[i_peri_earth, 1], dense_earth_p[i_peri_earth, 0]))
    if capture:
        def _peri_dir(pos0: np.ndarray, vel0: np.ndarray) -> float:
            h = np.cross(pos0, vel0)
            evec = np.cross(vel0, h) / MU_SUN - pos0 / np.linalg.norm(pos0)
            return float(np.arctan2(evec[1], evec[0]))

        phi_peri_kamo = _peri_dir(kamo_pos0, kamo_vel0)
        phi_peri_earth = _peri_dir(earth_pos0, earth_vel0)

    def display_positions(
        pos_ecl: np.ndarray, semi_major_au: float, ecc_d: float, phi_peri: float
    ) -> np.ndarray:
        r = np.linalg.norm(pos_ecl, axis=1)
        theta = np.arctan2(pos_ecl[:, 1], pos_ecl[:, 0])
        nu = np.unwrap(theta - phi_peri)
        r_disp = display_radius(semi_major_au, ecc_d, nu)
        direction = pos_ecl / np.where(r > 0.0, r, 1.0)[:, None]
        return direction * r_disp[:, None] * units_per_phys

    if capture:
        # True positions at one linear factor: the Earth-relative
        # separation is the film's fact, so nothing is remapped.
        frame_earth_scene_in = frame_earth_p * units_per_phys
        frame_kamo_scene_in = frame_kamo_p * units_per_phys
        dense_earth_scene_in = dense_earth_p * units_per_phys
        dense_kamo_scene_in = dense_kamo_p * units_per_phys
    else:
        frame_earth_scene_in = display_positions(
            frame_earth_p, earth_semi_major, earth_ecc_disp, phi_peri_earth
        )
        frame_kamo_scene_in = display_positions(
            frame_kamo_p, semi_major, ecc_disp, phi_peri_kamo
        )
        dense_earth_scene_in = display_positions(
            dense_earth_p, earth_semi_major, earth_ecc_disp, phi_peri_earth
        )
        dense_kamo_scene_in = display_positions(
            dense_kamo_p, semi_major, ecc_disp, phi_peri_kamo
        )
    frame_sun_scene_in = np.zeros((n_frames, 3), dtype=np.float64)
    dense_sun_scene_in = np.zeros((n_dense, 3), dtype=np.float64)

    # Drawn velocities (scene units per year) for the synodic basis:
    # central differences of the drawn positions over the time array.
    frame_earth_vel_scene = np.gradient(frame_earth_scene_in, frame_t_yr, axis=0)
    dense_earth_vel_scene = np.gradient(dense_earth_scene_in, dense_t_yr, axis=0)

    def _blend(pos_in, r_prim, r_sec, v_prim, v_sec, t_arr):
        return blend_inertial_to_corotating(
            pos_in,
            r_prim,
            r_sec,
            v_prim,
            v_sec,
            t_arr,
            blend_start_sec=blend_start_sec,
            blend_end_sec=blend_end_sec,
            origin_mode="secondary",
        )

    zeros_f = np.zeros((n_frames, 3), dtype=np.float64)
    zeros_d = np.zeros((n_dense, 3), dtype=np.float64)
    frame_earth_bl = _blend(
        frame_earth_scene_in, zeros_f, frame_earth_scene_in,
        zeros_f, frame_earth_vel_scene, t_sec,
    )
    frame_kamo_bl = _blend(
        frame_kamo_scene_in, zeros_f, frame_earth_scene_in,
        zeros_f, frame_earth_vel_scene, t_sec,
    )
    frame_sun_bl = _blend(
        frame_sun_scene_in, zeros_f, frame_earth_scene_in,
        zeros_f, frame_earth_vel_scene, t_sec,
    )
    dense_earth_bl = _blend(
        dense_earth_scene_in, zeros_d, dense_earth_scene_in,
        zeros_d, dense_earth_vel_scene, dense_t_sec,
    )
    dense_kamo_bl = _blend(
        dense_kamo_scene_in, zeros_d, dense_earth_scene_in,
        zeros_d, dense_earth_vel_scene, dense_t_sec,
    )
    frame_blend = np.asarray(frame_earth_bl["blend"], dtype=np.float64)
    dense_blend = np.asarray(dense_earth_bl["blend"], dtype=np.float64)

    frame_earth_scene = np.asarray(frame_earth_bl["pos_out"], dtype=np.float64)
    frame_kamo_scene = np.asarray(frame_kamo_bl["pos_out"], dtype=np.float64)
    frame_sun_scene = np.asarray(frame_sun_bl["pos_out"], dtype=np.float64)
    dense_earth_scene = np.asarray(dense_earth_bl["pos_out"], dtype=np.float64)
    dense_kamo_scene = np.asarray(dense_kamo_bl["pos_out"], dtype=np.float64)

    # Per-frame HUD values.
    # 1 AU per year in km/s (Earth's orbital speed is about 29.78).
    au_per_year_kms = AU_TO_KM / (DAYS_PER_JULIAN_YR * 86400.0)
    frame_earth_speed_kms = np.linalg.norm(frame_earth_v, axis=1) * au_per_year_kms
    frame_rel = frame_kamo_p - frame_earth_p
    frame_rel_dist_mkm = np.linalg.norm(frame_rel, axis=1) * AU_TO_KM / 1.0e6
    frame_hill_clear = np.linalg.norm(frame_rel, axis=1) * AU_TO_KM / HILL_RADIUS_KM
    frame_sun_dist_mkm = np.linalg.norm(frame_earth_p, axis=1) * AU_TO_KM / 1.0e6
    frame_elapsed_days = (jd_frame - start_jd)
    if capture:
        frame_geo_energy = np.interp(jd_frame, dense_jd, dense_geo_energy)
        frame_bound_days = np.clip(
            np.minimum(jd_frame, capture_end_jd) - capture_start_jd, 0.0, capture_days
        )
    else:
        frame_geo_energy = np.zeros(n_frames, dtype=np.float64)
        frame_bound_days = np.zeros(n_frames, dtype=np.float64)

    # The drawn ellipses themselves (inertial, for the faint rings the
    # template shows only while the frame is still Sun-centred).
    nu_grid = np.linspace(0.0, TWO_PI, 721)
    r_ell_k = display_radius(semi_major, ecc_disp, nu_grid)
    kamo_ellipse = np.stack(
        [
            r_ell_k * np.cos(phi_peri_kamo + nu_grid),
            r_ell_k * np.sin(phi_peri_kamo + nu_grid),
            np.zeros_like(nu_grid),
        ],
        axis=1,
    ) * units_per_phys
    r_ell_e = display_radius(earth_semi_major, earth_ecc_disp, nu_grid)
    earth_ellipse = np.stack(
        [
            r_ell_e * np.cos(phi_peri_earth + nu_grid),
            r_ell_e * np.sin(phi_peri_earth + nu_grid),
            np.zeros_like(nu_grid),
        ],
        axis=1,
    ) * units_per_phys

    # Earth's trail freezes when the frame starts blending: the dense
    # index of the last sample at or before the blend start.
    blend_start_dense_idx = int(np.searchsorted(dense_t_sec, blend_start_sec, side="right") - 1)
    hill_radius_units = float(
        HILL_RADIUS_KM / AU_TO_KM * units_per_phys * hill_exaggeration
    )

    npz_payload.update(
        {
            "kepler_names": np.asarray(["Earth"]),
            "star_scene_xyz": frame_earth_scene,
            "star_radius_units": np.asarray(float(cfg.earth_radius_units), dtype=np.float64),
            "body_names": np.asarray(["Earth", asteroid_name]),
            "body_xyz": np.stack([frame_earth_scene, frame_kamo_scene], axis=1),
            "body_radius_units": np.asarray(
                [float(cfg.earth_radius_units), float(cfg.asteroid_radius_units)],
                dtype=np.float64,
            ),
            "earth_scene_xyz": frame_earth_scene,
            "kamo_scene_xyz": frame_kamo_scene,
            "sun_scene_xyz": frame_sun_scene,
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "earth_radius_units": np.asarray(float(cfg.earth_radius_units), dtype=np.float64),
            "asteroid_radius_units": np.asarray(float(cfg.asteroid_radius_units), dtype=np.float64),
            "dense_t_yr": t_yr[0] + (dense_jd - start_jd) / DAYS_PER_JULIAN_YR,
            "dense_t_sec": dense_t_sec,
            "dense_earth_scene_xyz": dense_earth_scene,
            "dense_kamo_scene_xyz": dense_kamo_scene,
            "dense_sun_scene_xyz": dense_sun_scene_in,
            "dense_jd": dense_jd,
            "dense_blend": dense_blend,
            "frame_blend": frame_blend,
            "earth_ellipse_scene_xyz": earth_ellipse,
            "kamo_ellipse_scene_xyz": kamo_ellipse,
            "blend_start_dense_idx": np.asarray(blend_start_dense_idx, dtype=np.int64),
            "hill_radius_units": np.asarray(hill_radius_units, dtype=np.float64),
            "hill_exaggeration": np.asarray(hill_exaggeration, dtype=np.float64),
            "hill_ring_width_units": np.asarray(float(cfg.hill_ring_width_units), dtype=np.float64),
            "hill_ring_opacity": np.asarray(float(cfg.hill_ring_opacity), dtype=np.float64),
            "trail_taper_units": np.asarray(float(cfg.trail_taper_units), dtype=np.float64),
            "rel_dist_mkm_frame": frame_rel_dist_mkm,
            "hill_clearance_frame": frame_hill_clear,
            "date_text_frame": np.asarray([_date_text(float(jd)) for jd in jd_frame]),
            "sun_dist_mkm_frame": frame_sun_dist_mkm,
            "elapsed_days_frame": frame_elapsed_days,
            "dist_mkm_frame": frame_sun_dist_mkm,
            "speed_kms_frame": frame_earth_speed_kms,
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
            "orbit_period_days": np.asarray(period_days, dtype=np.float64),
            "eccentricity": np.asarray(ecc_measured, dtype=np.float64),
            "eccentricity_display": np.asarray(ecc_disp, dtype=np.float64),
            "semi_major_au": np.asarray(semi_major, dtype=np.float64),
            "earth_semi_major_au": np.asarray(earth_semi_major, dtype=np.float64),
            "earth_eccentricity": np.asarray(earth_ecc, dtype=np.float64),
            "rel_dist_min_mkm": np.asarray(rel_min_mkm, dtype=np.float64),
            "rel_dist_max_mkm": np.asarray(rel_max_mkm, dtype=np.float64),
            "hill_clearance_min": np.asarray(hill_clear_min, dtype=np.float64),
            "hill_clearance_max": np.asarray(hill_clear_max, dtype=np.float64),
            "hill_radius_mkm": np.asarray(HILL_RADIUS_KM / 1.0e6, dtype=np.float64),
            "loop_closure_au": np.asarray(loop_closure_au, dtype=np.float64),
            "loop_closure_mkm": np.asarray(loop_closure_au * AU_TO_KM / 1.0e6, dtype=np.float64),
            "loop_size_au": np.asarray(loop_size_au, dtype=np.float64),
            "loop_close_stamp_t_sec": np.asarray(loop_close_stamp_t, dtype=np.float64),
            "blend_start_sec": np.asarray(blend_start_sec, dtype=np.float64),
            "blend_end_sec": np.asarray(blend_end_sec, dtype=np.float64),
            "perihelion_jd": np.asarray(jd_peri, dtype=np.float64),
            "aphelion_jd": np.asarray(jd_ap, dtype=np.float64),
            "perihelion_au": np.asarray(r_peri, dtype=np.float64),
            "aphelion_au": np.asarray(r_ap, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "variant_capture": np.asarray(1.0 if capture else 0.0, dtype=np.float64),
            "capture_start_jd": np.asarray(capture_start_jd, dtype=np.float64),
            "capture_end_jd": np.asarray(capture_end_jd, dtype=np.float64),
            "capture_days": np.asarray(capture_days, dtype=np.float64),
            "capture_sweep_deg": np.asarray(capture_sweep_deg, dtype=np.float64),
            "capture_rel_min_mkm": np.asarray(capture_rel_min_mkm, dtype=np.float64),
            "capture_rel_max_mkm": np.asarray(capture_rel_max_mkm, dtype=np.float64),
            "capture_start_t_sec": np.asarray(
                stamp_t_sec(float(capture_start_jd - start_jd), days_per_sec)
                if capture else -1.0, dtype=np.float64),
            "capture_end_t_sec": np.asarray(
                stamp_t_sec(float(capture_end_jd - start_jd), days_per_sec)
                if capture else -1.0, dtype=np.float64),
            "geo_energy_frame": frame_geo_energy,
            "bound_days_frame": frame_bound_days,
            "earth_trail_radius_units": np.asarray(
                float(cfg.earth_trail_radius_units or 0.05), dtype=np.float64),
            "asteroid_trail_radius_units": np.asarray(
                float(cfg.asteroid_trail_radius_units or 0.08), dtype=np.float64),
            "ellipse_ring_radius_units": np.asarray(
                float(cfg.ellipse_ring_radius_units or 0.02), dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["kamo_oalewa"] = {
        "asteroid": asteroid_full,
        "start_jd": start_jd,
        "start_date": _date_text(start_jd),
        "span_days": round(float(span_days), 4),
        "span_years": round(float(span_days / DAYS_PER_JULIAN_YR), 6),
        "days_per_sec": round(float(days_per_sec), 4),
        "earth_osculating": {
            "a_au": round(float(earth_osc["a"]), 6),
            "e": round(float(earth_osc["e"]), 6),
            "period_days": round(float(earth_osc["period"]) * DAYS_PER_JULIAN_YR, 4),
        },
        "kamo_osculating_epoch": {
            "a_au": round(float(kamo_osc["a"]), 6),
            "e": round(float(kamo_osc["e"]), 6),
            "period_days": round(float(kamo_osc["period"]) * DAYS_PER_JULIAN_YR, 4),
        },
        "perihelion_passages_jd": [round(float(x), 5) for x in passage_jds],
        "perihelion_passages_dates": [_date_text(jd) for jd in passage_jds],
        "orbit_period_days": round(float(period_days), 4),
        "orbit_period_spread_days": round(float(period_spread_days), 4),
        "published_period_days": published_period,
        "period_agreement_rel": round(
            float(abs(period_days - published_period) / published_period), 8
        ),
        "perihelion": {
            "jd": round(float(jd_peri), 5),
            "date": _date_text(jd_peri),
            "au": round(r_peri, 6),
        },
        "aphelion": {
            "jd": round(float(jd_ap), 5),
            "date": _date_text(jd_ap),
            "au": round(r_ap, 6),
        },
        "semi_major_au": round(semi_major, 6),
        "eccentricity": round(ecc_measured, 6),
        "eccentricity_display": round(ecc_disp, 6),
        "published_eccentricity": published_ecc,
        "earth_semi_major_au": round(earth_semi_major, 6),
        "earth_eccentricity": round(earth_ecc, 6),
        "rel_dist_min_mkm": round(rel_min_mkm, 3),
        "rel_dist_max_mkm": round(rel_max_mkm, 3),
        "hill_clearance_min": round(hill_clear_min, 3),
        "hill_clearance_max": round(hill_clear_max, 3),
        "hill_radius_mkm": round(HILL_RADIUS_KM / 1.0e6, 3),
        "hill_exaggeration": hill_exaggeration,
        "hill_radius_units": round(hill_radius_units, 4),
        "loop_closure_au": round(loop_closure_au, 6),
        "loop_closure_mkm": round(loop_closure_au * AU_TO_KM / 1.0e6, 3),
        "loop_size_au": round(loop_size_au, 6),
        "loop_close_stamp_t_sec": round(float(loop_close_stamp_t), 4),
        "blend_start_sec": blend_start_sec,
        "blend_end_sec": blend_end_sec,
        "integrator": "ias15",
        "integrator_rtol": 1e-12,
        "integrator_steps": int(n_steps),
        "integrator_min_step_yr": round(min_step, 8),
        "integrator_max_step_yr": round(max_step, 8),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "dense_samples": int(n_dense),
        "dense_step_days": DENSE_STEP_DAYS,
        "units_per_au": float(units_per_phys),
        "variant": variant,
        "capture": {
            "start_jd": round(float(capture_start_jd), 5) if capture else None,
            "start_date": _date_text(capture_start_jd) if capture else None,
            "end_jd": round(float(capture_end_jd), 5) if capture else None,
            "end_date": _date_text(capture_end_jd) if capture else None,
            "days": round(float(capture_days), 4) if capture else None,
            "published_days": float(cfg.published_capture_days) if capture and cfg.published_capture_days else None,
            "sweep_deg": round(float(capture_sweep_deg), 3) if capture else None,
            "rel_min_mkm": round(float(capture_rel_min_mkm), 3) if capture else None,
            "rel_max_mkm": round(float(capture_rel_max_mkm), 3) if capture else None,
        },
    }
    summary["credits"].append("Ephemerides: NASA JPL DE421.")
    summary["credits"].append(
        str(cfg.orbit_credit)
        if getattr(cfg, "orbit_credit", None)
        else "Orbit: NASA/JPL Small-Body Database, 469219 Kamo'oalewa (2016 HO3)."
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

    # Frame manifest: the camera holds the Sun at the focus for the
    # first half, then locks to Earth for the co-rotating second half;
    # the clock shows the calendar date.
    anchor_map = {
        "center": np.zeros(3, dtype=np.float64),
        "focus": np.zeros(3, dtype=np.float64),
        "sun": frame_sun_scene,
        "earth": frame_earth_scene,
        "kamo": frame_kamo_scene,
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
        sun_scene_xyz=frame_sun_scene,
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
        frame_meta["clock_text"] = _date_text(float(jd_frame[idx]))
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
