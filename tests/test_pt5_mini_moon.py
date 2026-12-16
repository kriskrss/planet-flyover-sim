"""Unit tests for the 2024 PT5 mini-moon film (F2-11, week slate).

The capture variant of the kamo_oalewa template. These tests pin the
published claim (negative geocentric energy for 56.6 days, 29 Sep to
25 Nov 2024, de la Fuente Marcos and de la Fuente Marcos, RNAAS 2024)
against this film's own three-body integration from the JPL Horizons
state at 1 Sep 2024, and check the rock never enters Earth's Hill
sphere and never completes a revolution.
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
from sim_core.kamo_oalewa import HILL_RADIUS_KM, KAMO_MASS_MSUN
from sim_core.seasons import ecliptic_rotate
from sim_core.spec_schema import load_spec

START_JD = 2460554.5
STATE_POS_AU = [0.9394073807456506, -0.3693056140368047, 0.01280397463108749]
STATE_VEL_AU_DAY = [0.005916367175343558, 0.01608054795303287, 0.0004735932148271077]
PUBLISHED_CAPTURE_DAYS = 56.6
PUBLISHED_PERIOD_DAYS = 372.02


@pytest.fixture(scope="module")
def integrated():
    """Three-body Sun-Earth-2024 PT5 integration, quarter-day grid, 110 days."""
    jpl = JPLEphemeris(default_data_dir() / "de421.bsp")
    try:
        earth_pos_eq, earth_vel_eq = jpl.state_heliocentric("Earth", jd=START_JD)
    finally:
        jpl.close()
    earth_pos0 = ecliptic_rotate(earth_pos_eq)
    earth_vel0 = ecliptic_rotate(earth_vel_eq)
    pt5_pos0 = np.asarray(STATE_POS_AU, dtype=np.float64)
    pt5_vel0 = np.asarray(STATE_VEL_AU_DAY, dtype=np.float64) * DAYS_PER_JULIAN_YR
    pos0 = np.stack([np.zeros(3), earth_pos0, pt5_pos0]).astype(np.float64)
    vel0 = np.stack([np.zeros(3), earth_vel0, pt5_vel0]).astype(np.float64)
    masses = np.array(
        [1.0, float(PLANET_MASSES_MSUN["Earth"]), KAMO_MASS_MSUN], dtype=np.float64
    )
    n_steps = int(110 * 4) + 1
    t_out = np.arange(n_steps, dtype=np.float64) / (4.0 * DAYS_PER_JULIAN_YR)
    sim = ias15_nbody(pos0, vel0, masses, t_out, G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14)
    pos_all = np.asarray(sim["pos"], dtype=np.float64)
    vel_all = np.asarray(sim["vel"], dtype=np.float64)
    return {
        "sim": sim,
        "jd": START_JD + np.arange(n_steps, dtype=np.float64) / 4.0,
        "earth_p": pos_all[:, 1, :] - pos_all[:, 0, :],
        "earth_v": vel_all[:, 1, :] - vel_all[:, 0, :],
        "pt5_p": pos_all[:, 2, :] - pos_all[:, 0, :],
        "pt5_v": vel_all[:, 2, :] - vel_all[:, 0, :],
    }


def _geocentric_energy(integrated) -> np.ndarray:
    rel_p = integrated["pt5_p"] - integrated["earth_p"]
    rel_v = integrated["pt5_v"] - integrated["earth_v"]
    mu_earth = G_AU_YR_MSUN * float(PLANET_MASSES_MSUN["Earth"])
    return 0.5 * np.sum(rel_v**2, axis=1) - mu_earth / np.linalg.norm(rel_p, axis=1)


def test_horizons_state_reproduces_published_orbit() -> None:
    pos = np.asarray(STATE_POS_AU, dtype=np.float64)
    vel = np.asarray(STATE_VEL_AU_DAY, dtype=np.float64) * DAYS_PER_JULIAN_YR
    els = orbital_elements(pos, vel, G_AU_YR_MSUN)
    assert abs(float(els["a"]) - 1.012305) < 0.002
    assert abs(float(els["e"]) - 0.021477) < 0.002
    period_days = float(els["period"]) * DAYS_PER_JULIAN_YR
    assert abs(period_days - PUBLISHED_PERIOD_DAYS) < 2.0


def test_negative_energy_episode_matches_published_count(integrated) -> None:
    energy = _geocentric_energy(integrated)
    bound = energy < 0.0
    assert bound.any()
    idx = np.flatnonzero(bound)
    days = float(integrated["jd"][idx[-1]] - integrated["jd"][idx[0]])
    # This three-body integration runs about a day later than the
    # published full-ephemeris window at both ends; the length is
    # the headline and matches 56.6 days to well under a day.
    assert abs(days - PUBLISHED_CAPTURE_DAYS) < 2.0
    assert abs(days - 56.8) < 1.0


def test_never_enters_hill_sphere_and_sweeps_far_under_one_revolution(integrated) -> None:
    rel = integrated["pt5_p"] - integrated["earth_p"]
    dist_km = np.linalg.norm(rel, axis=1) * AU_TO_KM
    assert float(np.min(dist_km)) > HILL_RADIUS_KM
    energy = _geocentric_energy(integrated)
    idx = np.flatnonzero(energy < 0.0)
    bound_dist_mkm = dist_km[idx] / 1.0e6
    assert abs(float(np.min(bound_dist_mkm)) - 3.5) < 0.3
    assert abs(float(np.max(bound_dist_mkm)) - 4.0) < 0.3
    a = rel[idx[0]] / np.linalg.norm(rel[idx[0]])
    b = rel[idx[-1]] / np.linalg.norm(rel[idx[-1]])
    sweep_deg = float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))
    assert 15.0 < sweep_deg < 45.0


def test_integrator_conserves_energy(integrated) -> None:
    assert float(integrated["sim"]["max_energy_drift"]) < 1e-9
    assert float(integrated["sim"]["max_angmom_drift"]) < 1e-9


def test_pt5_spec_validates() -> None:
    spec_path = (
        Path(__file__).resolve().parents[1]
        / "films" / "2024-pt5-mini-moon" / "spec.yaml"
    )
    assert spec_path.exists(), f"missing film spec at {spec_path}"
    spec = load_spec(spec_path)
    assert spec.template == "kamo_oalewa"
    assert spec.mode == "silent_sim"
    assert abs(spec.duration_sec - 30.0) < 1e-9
    assert str(spec.frame.kind) == "corotating"
    cfg = spec.subjects.kamo_oalewa
    assert cfg is not None
    assert cfg.asteroid == "2024 PT5"
    assert cfg.variant == "capture"
    assert abs(float(cfg.published_capture_days) - PUBLISHED_CAPTURE_DAYS) < 1e-9
    assert abs(float(cfg.hill_exaggeration) - 1.0) < 1e-9
