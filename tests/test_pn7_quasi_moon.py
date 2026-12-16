"""Unit tests for the 2025 PN7 quasi-moon film (F2-10, week slate).

2025 PN7 reuses the kamo_oalewa template generalised with per-film
elements from the spec. These tests pin the published JPL Small-Body
Database orbit at epoch JD 2461200.5 and the bake's own measured
claims over the film's three years: distance range, Hill clearance
and loop closure, measured from the three-body integration.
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
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.kamo_oalewa import (
    HILL_RADIUS_KM,
    KAMO_MASS_MSUN,
    _parabolic_extremum_jd,
    state_from_sbdb_elements,
    synodic_relative_position,
)
from sim_core.seasons import ecliptic_rotate
from sim_core.spec_schema import load_spec

EPOCH_JD = 2461200.5
ELEMENTS = {
    "a": 1.00137152,
    "e": 0.10818892,
    "i": 1.97685531,
    "Om": 112.19470879,
    "w": 79.90862988,
    "M": 54.04585502,
}
PUBLISHED_PERIOD_DAYS = 366.0086
DAYS_PER_SEC = 36.525
BLEND_END_SEC = 14.0


@pytest.fixture(scope="module")
def integrated():
    """Three-body Sun-Earth-2025 PN7 integration, daily grid, 3 years."""
    jpl = JPLEphemeris(default_data_dir() / "de421.bsp")
    try:
        earth_pos_eq, earth_vel_eq = jpl.state_heliocentric("Earth", jd=EPOCH_JD)
    finally:
        jpl.close()
    earth_pos0 = ecliptic_rotate(earth_pos_eq)
    earth_vel0 = ecliptic_rotate(earth_vel_eq)
    pn7_pos0, pn7_vel0 = state_from_sbdb_elements(ELEMENTS, EPOCH_JD, EPOCH_JD)
    pos0 = np.stack([np.zeros(3), earth_pos0, pn7_pos0]).astype(np.float64)
    vel0 = np.stack([np.zeros(3), earth_vel0, pn7_vel0]).astype(np.float64)
    masses = np.array(
        [1.0, float(PLANET_MASSES_MSUN["Earth"]), KAMO_MASS_MSUN], dtype=np.float64
    )
    n_days = int(3.0 * DAYS_PER_JULIAN_YR) + 1
    t_out = np.arange(n_days, dtype=np.float64) / DAYS_PER_JULIAN_YR
    sim = ias15_nbody(pos0, vel0, masses, t_out, G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14)
    pos_all = np.asarray(sim["pos"], dtype=np.float64)
    vel_all = np.asarray(sim["vel"], dtype=np.float64)
    return {
        "sim": sim,
        "jd": EPOCH_JD + np.arange(n_days, dtype=np.float64),
        "earth_p": pos_all[:, 1, :] - pos_all[:, 0, :],
        "earth_v": vel_all[:, 1, :] - vel_all[:, 0, :],
        "pn7_p": pos_all[:, 2, :] - pos_all[:, 0, :],
    }


def test_sbdb_elements_reproduce_published_orbit() -> None:
    pos, vel = state_from_sbdb_elements(ELEMENTS, EPOCH_JD, EPOCH_JD)
    els = orbital_elements(pos, vel, G_AU_YR_MSUN)
    assert abs(float(els["a"]) - ELEMENTS["a"]) < 0.001
    assert abs(float(els["e"]) - ELEMENTS["e"]) < 0.001
    period_days = float(els["period"]) * DAYS_PER_JULIAN_YR
    assert abs(period_days - PUBLISHED_PERIOD_DAYS) < 0.5


def test_integrated_passage_period_and_eccentricity(integrated) -> None:
    r = np.linalg.norm(integrated["pn7_p"], axis=1)
    jds = integrated["jd"]
    passages = [
        _parabolic_extremum_jd(jds, r, i)
        for i in range(1, len(r) - 1)
        if r[i] < r[i - 1] and r[i] <= r[i + 1]
    ]
    assert len(passages) >= 2
    period = float(np.mean(np.diff(np.asarray(passages))))
    # Earth's pull shifts the passages in this window: the measured
    # interval runs about 3.6 days under the osculating period.
    assert abs(period - 362.45) < 1.0
    ecc = (float(np.max(r)) - float(np.min(r))) / (float(np.max(r)) + float(np.min(r)))
    assert abs(ecc - ELEMENTS["e"]) < 0.005


def test_earth_relative_distance_and_hill_clearance(integrated) -> None:
    rel = integrated["pn7_p"] - integrated["earth_p"]
    dist_mkm = np.linalg.norm(rel, axis=1) * AU_TO_KM / 1.0e6
    assert abs(float(np.min(dist_mkm)) - 4.5) < 1.0
    assert abs(float(np.max(dist_mkm)) - 59.9) < 2.0
    clearance = np.linalg.norm(rel, axis=1) * AU_TO_KM / HILL_RADIUS_KM
    assert float(np.min(clearance)) > 2.5


def test_loop_closes_after_one_earth_year(integrated) -> None:
    def synodic_at(jd: float) -> np.ndarray:
        jds = integrated["jd"]
        k = int(np.searchsorted(jds, jd))
        k = max(1, min(len(jds) - 1, k))
        frac = (jd - jds[k - 1]) / (jds[k] - jds[k - 1])
        ep = integrated["earth_p"][k - 1] + frac * (integrated["earth_p"][k] - integrated["earth_p"][k - 1])
        ev = integrated["earth_v"][k - 1] + frac * (integrated["earth_v"][k] - integrated["earth_v"][k - 1])
        kp = integrated["pn7_p"][k - 1] + frac * (integrated["pn7_p"][k] - integrated["pn7_p"][k - 1])
        return synodic_relative_position(kp, ep, ev)

    jd_lock = EPOCH_JD + BLEND_END_SEC * DAYS_PER_SEC
    closure = float(np.linalg.norm(synodic_at(jd_lock + DAYS_PER_JULIAN_YR) - synodic_at(jd_lock)))
    assert closure < 0.05


def test_integrator_conserves_energy(integrated) -> None:
    assert float(integrated["sim"]["max_energy_drift"]) < 1e-9
    assert float(integrated["sim"]["max_angmom_drift"]) < 1e-9


def test_pn7_spec_validates() -> None:
    spec_path = (
        Path(__file__).resolve().parents[1]
        / "films" / "2025-pn7-quasi-moon" / "spec.yaml"
    )
    assert spec_path.exists(), f"missing film spec at {spec_path}"
    spec = load_spec(spec_path)
    assert spec.template == "kamo_oalewa"
    assert spec.mode == "silent_sim"
    assert abs(spec.duration_sec - 30.0) < 1e-9
    assert str(spec.frame.kind) == "corotating"
    cfg = spec.subjects.kamo_oalewa
    assert cfg is not None
    assert cfg.asteroid == "2025 PN7"
    assert abs(float(cfg.start_jd) - EPOCH_JD) < 1e-9
    assert cfg.elements is not None
    assert abs(float(cfg.elements["a"]) - ELEMENTS["a"]) < 1e-9
    assert abs(float(cfg.published_period_days) - PUBLISHED_PERIOD_DAYS) < 1e-9
