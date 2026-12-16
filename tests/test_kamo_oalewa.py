"""Unit tests for the kamo_oalewa bake's pure helpers (sim_core/kamo_oalewa.py).

The integration fixture runs the film's own three-body setup once per
module: Sun, Earth and 469219 Kamo'oalewa from the SBDB epoch
JD 2460400.5, integrated with the Phase 3 A2 IAS15 integrator at
rtol 1e-12 over three years on a daily grid. Every acceptance number
in these tests is the bake's own claim: the period, the distance
range, the Hill clearance and the loop closure are measured from
that integration, not fitted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim_core.catalogues import JPLEphemeris
from sim_core.constants import (
    AU_TO_KM,
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    PLANET_MASSES_MSUN,
    default_data_dir,
)
from sim_core.frames import blend_inertial_to_corotating
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.kamo_oalewa import (
    EPOCH_JD,
    HILL_RADIUS_KM,
    KAMO_ELEMENTS,
    KAMO_MASS_MSUN,
    PUBLISHED_ECCENTRICITY,
    PUBLISHED_PERIOD_DAYS,
    _parabolic_extremum_jd,
    state_from_sbdb_elements,
    stamp_t_sec,
    synodic_relative_position,
)
from sim_core.seasons import display_radius, ecliptic_rotate
from sim_core.spec_schema import load_spec

# SBDB orbit_id 37: a 1.00094 AU, e 0.10269, period 365.772 days.
# Aphelion 1.10373 AU, perihelion 0.89816 AU.
A_AU = 1.00094
ECC = 0.10269
DAYS_PER_SEC = 36.525
BLEND_START_SEC = 11.0
BLEND_END_SEC = 14.0


@pytest.fixture(scope="module")
def integrated():
    """Three-body Sun-Earth-Kamo'oalewa integration, daily grid, 3 years."""
    jpl = JPLEphemeris(default_data_dir() / "de421.bsp")
    try:
        earth_pos_eq, earth_vel_eq = jpl.state_heliocentric("Earth", jd=EPOCH_JD)
    finally:
        jpl.close()
    earth_pos0 = ecliptic_rotate(earth_pos_eq)
    earth_vel0 = ecliptic_rotate(earth_vel_eq)
    kamo_pos0, kamo_vel0 = state_from_sbdb_elements(KAMO_ELEMENTS, EPOCH_JD)
    pos0 = np.stack([np.zeros(3), earth_pos0, kamo_pos0]).astype(np.float64)
    vel0 = np.stack([np.zeros(3), earth_vel0, kamo_vel0]).astype(np.float64)
    masses = np.array(
        [1.0, float(PLANET_MASSES_MSUN["Earth"]), KAMO_MASS_MSUN], dtype=np.float64
    )
    n_days = int(3.0 * DAYS_PER_JULIAN_YR) + 1
    t_out = np.arange(n_days, dtype=np.float64) / DAYS_PER_JULIAN_YR
    sim = ias15_nbody(
        pos0, vel0, masses, t_out,
        G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14,
    )
    pos_all = np.asarray(sim["pos"], dtype=np.float64)
    vel_all = np.asarray(sim["vel"], dtype=np.float64)
    jd = EPOCH_JD + np.arange(n_days, dtype=np.float64)
    earth_p = pos_all[:, 1, :] - pos_all[:, 0, :]
    earth_v = vel_all[:, 1, :] - vel_all[:, 0, :]
    kamo_p = pos_all[:, 2, :] - pos_all[:, 0, :]
    kamo_v = vel_all[:, 2, :] - vel_all[:, 0, :]
    return {
        "sim": sim,
        "jd": jd,
        "earth_p": earth_p,
        "earth_v": earth_v,
        "kamo_p": kamo_p,
        "kamo_v": kamo_v,
    }


def _synodic_at(fixture: dict, jd: float) -> np.ndarray:
    """Synodic Kamo'oalewa position at jd, linearly interpolated."""
    jds = fixture["jd"]
    k = int(np.searchsorted(jds, jd))
    k = max(1, min(len(jds) - 1, k))
    frac = (jd - jds[k - 1]) / (jds[k] - jds[k - 1])
    ep = fixture["earth_p"][k - 1] + frac * (fixture["earth_p"][k] - fixture["earth_p"][k - 1])
    ev = fixture["earth_v"][k - 1] + frac * (fixture["earth_v"][k] - fixture["earth_v"][k - 1])
    kp = fixture["kamo_p"][k - 1] + frac * (fixture["kamo_p"][k] - fixture["kamo_p"][k - 1])
    return synodic_relative_position(kp, ep, ev)


def test_sbdb_elements_reproduce_published_orbit() -> None:
    pos, vel = state_from_sbdb_elements(KAMO_ELEMENTS, EPOCH_JD)
    els = orbital_elements(pos, vel, G_AU_YR_MSUN)
    assert abs(float(els["a"]) - A_AU) < 0.001
    assert abs(float(els["e"]) - ECC) < 0.001
    period_days = float(els["period"]) * DAYS_PER_JULIAN_YR
    assert abs(period_days - PUBLISHED_PERIOD_DAYS) < 0.5


def test_mean_anomaly_to_true_anomaly_roundtrip() -> None:
    pos, vel = state_from_sbdb_elements(KAMO_ELEMENTS, EPOCH_JD)
    r = float(np.linalg.norm(pos))
    # The state sits at mean anomaly 175.153 deg, just before
    # aphelion: the radius must sit between a and the aphelion.
    assert A_AU < r < A_AU * (1.0 + ECC)
    els = orbital_elements(pos, vel, G_AU_YR_MSUN)
    assert abs(float(els["a"]) - A_AU) < 0.001
    assert abs(float(els["e"]) - ECC) < 0.001


def test_display_radius_matches_published_apsides() -> None:
    peri = float(display_radius(A_AU, ECC, np.array([0.0]))[0])
    aph = float(display_radius(A_AU, ECC, np.array([np.pi]))[0])
    assert abs(peri - 0.89816) < 0.0005
    assert abs(aph - 1.10373) < 0.0005


def test_integrated_period_matches_published(integrated) -> None:
    r_kamo = np.linalg.norm(integrated["kamo_p"], axis=1)
    jds = integrated["jd"]
    passages: list[float] = []
    for i in range(1, len(r_kamo) - 1):
        if r_kamo[i] < r_kamo[i - 1] and r_kamo[i] <= r_kamo[i + 1]:
            passages.append(_parabolic_extremum_jd(jds, r_kamo, i))
    assert len(passages) >= 2
    intervals = np.diff(np.asarray(passages, dtype=np.float64))
    period = float(np.mean(intervals))
    assert abs(period - PUBLISHED_PERIOD_DAYS) < 1.0


def test_integrated_eccentricity_matches_published(integrated) -> None:
    r_kamo = np.linalg.norm(integrated["kamo_p"], axis=1)
    r_peri = float(np.min(r_kamo))
    r_ap = float(np.max(r_kamo))
    ecc = (r_ap - r_peri) / (r_ap + r_peri)
    assert abs(ecc - PUBLISHED_ECCENTRICITY) < 0.005


def test_earth_relative_distance_stays_in_neighbourhood(integrated) -> None:
    rel = integrated["kamo_p"] - integrated["earth_p"]
    dist_mkm = np.linalg.norm(rel, axis=1) * AU_TO_KM / 1.0e6
    assert abs(float(np.min(dist_mkm)) - 16.4) < 1.5
    assert abs(float(np.max(dist_mkm)) - 42.6) < 1.5


def test_hill_clearance_stays_outside_capture_zone(integrated) -> None:
    rel = integrated["kamo_p"] - integrated["earth_p"]
    dist_km = np.linalg.norm(rel, axis=1) * AU_TO_KM
    clearance = dist_km / HILL_RADIUS_KM
    assert float(np.min(clearance)) > 10.0


def test_loop_closes_after_one_earth_year(integrated) -> None:
    jd_lock = EPOCH_JD + BLEND_END_SEC * DAYS_PER_SEC
    jd_close = jd_lock + DAYS_PER_JULIAN_YR
    syn_lock = _synodic_at(integrated, jd_lock)
    syn_close = _synodic_at(integrated, jd_close)
    closure = float(np.linalg.norm(syn_close - syn_lock))
    assert closure < 0.05


def test_integrator_conserves_energy(integrated) -> None:
    sim = integrated["sim"]
    assert float(sim["max_energy_drift"]) < 1e-9
    assert float(sim["max_angmom_drift"]) < 1e-9


def test_blend_reaches_corotating_frame() -> None:
    # Synthetic circular Earth, 1 AU, 1-year period, at 0.1 yr/s.
    t_sec = np.arange(0.0, 30.0 + 1e-9, 1.0)
    t_yr = t_sec * 0.1
    theta = 2.0 * np.pi * t_yr
    earth = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    earth_vel = np.column_stack(
        [-2.0 * np.pi * np.sin(theta), 2.0 * np.pi * np.cos(theta), np.zeros_like(theta)]
    )
    zeros = np.zeros_like(earth)
    out = blend_inertial_to_corotating(
        earth, zeros, earth, zeros, earth_vel, t_sec,
        blend_start_sec=BLEND_START_SEC, blend_end_sec=BLEND_END_SEC,
        origin_mode="secondary",
    )
    blend = np.asarray(out["blend"], dtype=np.float64)
    pos_out = np.asarray(out["pos_out"], dtype=np.float64)
    assert float(blend[0]) == 0.0
    assert float(blend[11]) == 0.0
    assert float(blend[14]) == 1.0
    assert float(blend[30]) == 1.0
    # Once the frame locks, Earth sits at the origin.
    assert float(np.max(np.abs(pos_out[14:]))) < 1e-9


def test_synodic_helper_matches_blend() -> None:
    t_sec = np.arange(0.0, 30.0 + 1e-9, 1.0)
    t_yr = t_sec * 0.1
    theta = 2.0 * np.pi * t_yr
    earth = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    earth_vel = np.column_stack(
        [-2.0 * np.pi * np.sin(theta), 2.0 * np.pi * np.cos(theta), np.zeros_like(theta)]
    )
    # Asteroid on a slightly larger circle, 10 degrees ahead.
    a_theta = theta + np.radians(10.0)
    kamo = 1.05 * np.column_stack([np.cos(a_theta), np.sin(a_theta), np.zeros_like(a_theta)])
    zeros = np.zeros_like(earth)
    out = blend_inertial_to_corotating(
        kamo, zeros, earth, zeros, earth_vel, t_sec,
        blend_start_sec=BLEND_START_SEC, blend_end_sec=BLEND_END_SEC,
        origin_mode="secondary",
    )
    pos_out = np.asarray(out["pos_out"], dtype=np.float64)
    for f_idx in (14, 20, 30):
        expect = synodic_relative_position(
            kamo[f_idx], earth[f_idx], earth_vel[f_idx]
        )
        assert float(np.max(np.abs(pos_out[f_idx] - expect))) < 1e-9


def test_stamp_times() -> None:
    assert abs(stamp_t_sec(DAYS_PER_JULIAN_YR, DAYS_PER_SEC) - 10.0) < 1e-9
    assert abs(stamp_t_sec(BLEND_END_SEC * DAYS_PER_SEC + DAYS_PER_JULIAN_YR, DAYS_PER_SEC) - 24.0) < 1e-9


def test_kamo_spec_validates() -> None:
    spec_path = (
        Path(__file__).resolve().parents[1]
        / "films" / "kamo-oalewa-quasi-satellite" / "spec.yaml"
    )
    assert spec_path.exists(), f"missing film spec at {spec_path}"
    spec = load_spec(spec_path)
    assert spec.template == "kamo_oalewa"
    assert spec.mode == "silent_sim"
    assert abs(spec.duration_sec - 30.0) < 1e-9
    assert str(spec.frame.kind) == "corotating"
    assert float(spec.frame.blend_start_sec) == BLEND_START_SEC
    assert float(spec.frame.blend_end_sec) == BLEND_END_SEC
    assert spec.frame.badge_text == "FRAME: EARTH CO-ROTATING"
    cfg = spec.subjects.kamo_oalewa
    assert cfg is not None
    assert abs(float(cfg.start_jd) - EPOCH_JD) < 1e-9
    assert abs(float(cfg.eccentricity_exaggeration) - 1.0) < 1e-9
    assert abs(float(spec.scale_map.units_per_phys) - 20.0) < 1e-9
