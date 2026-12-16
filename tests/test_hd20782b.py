"""HD 20782 b bake tests: published-orbit reproduction, ratios, spec.

The film's truth is an exact Kepler propagation on the Kane et al.
(2016) elements (a = 1.3804 AU, e = 0.956, the Phase 3 A2
acceptance orbit) with the NASA Exoplanet Archive composite period
(597.0643 days) and the host mass Kepler's third law gives for
those two numbers. These tests pin the published numbers, the
apsidal speed and flux ratios, the solver's accuracy at e = 0.956,
and the bake end to end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.hd20782b import (
    PUBLISHED_ECCENTRICITY,
    PUBLISHED_PERIOD_DAYS,
    PUBLISHED_SEMI_MAJOR_AU,
    central_mass_msun,
    flux_relative_earth,
)
from sim_core.kepler_orbit import (
    kepler_stats,
    propagate_kepler,
    solve_kepler_eccentric_anomaly,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "hd-20782b-dives-like-a-comet"


def _dense_two_orbits() -> dict:
    """Dense propagation of the published orbit over two periods."""
    period_yr = PUBLISHED_PERIOD_DAYS / 365.25
    mass = central_mass_msun(PUBLISHED_SEMI_MAJOR_AU, PUBLISHED_PERIOD_DAYS)
    days = np.arange(0.0, 2.0 * PUBLISHED_PERIOD_DAYS + 0.25, 0.25)
    return propagate_kepler(
        semi_major_au=PUBLISHED_SEMI_MAJOR_AU,
        eccentricity=PUBLISHED_ECCENTRICITY,
        period_yr=period_yr,
        central_mass_msun=mass,
        t_yr=days / 365.25,
        start_at_apocenter=True,
    )


def _stats() -> dict:
    period_yr = PUBLISHED_PERIOD_DAYS / 365.25
    mass = central_mass_msun(PUBLISHED_SEMI_MAJOR_AU, PUBLISHED_PERIOD_DAYS)
    return kepler_stats(
        _dense_two_orbits(),
        semi_major_au=PUBLISHED_SEMI_MAJOR_AU,
        eccentricity=PUBLISHED_ECCENTRICITY,
        period_yr=period_yr,
        central_mass_msun=mass,
    )


def test_central_mass_from_kepler_third_law() -> None:
    mass = central_mass_msun(PUBLISHED_SEMI_MAJOR_AU, PUBLISHED_PERIOD_DAYS)
    assert abs(mass - 0.9844) < 0.001
    # Round trip: the period of an orbit with this mass and axis is
    # the published period.
    period_yr = np.sqrt(PUBLISHED_SEMI_MAJOR_AU**3 / mass)
    assert abs(period_yr * 365.25 - PUBLISHED_PERIOD_DAYS) < 0.01


def test_published_orbit_reproduction() -> None:
    stats = _stats()
    period_days = float(stats["period_yr_measured"]) * 365.25
    assert abs(period_days - PUBLISHED_PERIOD_DAYS) < 1.0
    assert abs(float(stats["pericenter_au"]) - 0.0607) < 0.001
    assert abs(float(stats["apocenter_au"]) - 2.7001) < 0.002
    ecc = (stats["apocenter_au"] - stats["pericenter_au"]) / (
        stats["apocenter_au"] + stats["pericenter_au"]
    )
    assert abs(float(ecc) - PUBLISHED_ECCENTRICITY) < 0.001


def test_speed_and_flux_ratios() -> None:
    stats = _stats()
    ratio = float(stats["peak_speed_kms"]) / float(stats["apocenter_speed_kms"])
    analytic = (1.0 + PUBLISHED_ECCENTRICITY) / (1.0 - PUBLISHED_ECCENTRICITY)
    assert abs(ratio - analytic) < 0.1
    assert abs(ratio - 44.45) < 0.1
    flux_ratio = (float(stats["apocenter_au"]) / float(stats["pericenter_au"])) ** 2
    assert abs(flux_ratio - analytic**2) < 20.0
    assert abs(flux_ratio - 1976.2) < 20.0
    assert abs(float(stats["peak_speed_kms"]) - 167.7) < 0.5
    assert abs(float(stats["apocenter_speed_kms"]) - 3.78) < 0.05


def test_flux_endpoints() -> None:
    assert abs(float(flux_relative_earth(np.asarray(0.0607376))) - 271.1) < 3.0
    assert abs(float(flux_relative_earth(np.asarray(2.7000624))) - 0.1372) < 0.002
    assert abs(float(flux_relative_earth(np.asarray(1.0))) - 1.0) < 1e-12


def test_kepler_solver_residual_at_high_eccentricity() -> None:
    # Near pericenter the mean anomaly is small and the solver must
    # still converge to machine precision at e = 0.956.
    for mean_anom in (0.0, 1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 3.0):
        ecc_anom = solve_kepler_eccentric_anomaly(
            np.asarray(mean_anom), PUBLISHED_ECCENTRICITY
        )
        residual = ecc_anom - PUBLISHED_ECCENTRICITY * np.sin(ecc_anom) - mean_anom
        assert abs(float(residual)) < 1e-10


def test_energy_and_angmom_conservation() -> None:
    stats = _stats()
    assert float(stats["energy_drift_max"]) < 1e-9
    assert float(stats["angmom_drift_max"]) < 1e-9


def test_spec_loads_and_declares_the_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "hd20782b"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 20.0
    cfg = spec.subjects.hd20782b
    assert cfg is not None
    assert cfg.semi_major_au == PUBLISHED_SEMI_MAJOR_AU
    assert cfg.eccentricity == PUBLISHED_ECCENTRICITY
    assert cfg.period_days == PUBLISHED_PERIOD_DAYS
    assert [rc.radius_au for rc in cfg.ref_circles] == [0.39, 1.00, 1.52]
    # Two full orbits at one constant rate: the schedule spans the
    # whole film at a single rate.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * 365.25
    assert abs(span_days - 2.0 * PUBLISHED_PERIOD_DAYS) < 0.05


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["hd20782b"]
    assert abs(block["period_days_measured"] - PUBLISHED_PERIOD_DAYS) < 1.0
    assert abs(block["pericenter_au"] - 0.0607) < 0.001
    assert abs(block["apocenter_au"] - 2.7001) < 0.002
    assert abs(block["speed_ratio"] - 44.45) < 0.1
    assert abs(block["flux_ratio"] - 1976.2) < 20.0
    assert block["energy_drift_max"] < 1e-6
    assert block["angmom_drift_max"] < 1e-6
    assert len(block["pericenter_passage_t_sec"]) == 2
    assert abs(block["pericenter_passage_t_sec"][0] - 7.5) < 0.3
    assert abs(block["pericenter_passage_t_sec"][1] - 22.5) < 0.3
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        for key in (
            "star_scene_xyz",
            "dense_star_scene_xyz",
            "ellipse_scene_xyz",
            "dist_au_frame",
            "speed_kms_frame",
            "flux_earth_frame",
            "ref_circle_radii_units",
            "energy_drift_max",
            "angmom_drift_max",
        ):
            assert key in truth.files
        assert truth["star_scene_xyz"].shape == (900, 3)
        # The drawn orbit is true geometry: the farthest drawn point
        # sits at the apocenter distance times the declared scale.
        radii = np.linalg.norm(truth["ellipse_scene_xyz"], axis=1)
        assert abs(float(radii.max()) - 2.7001 * 20.0) < 0.1
