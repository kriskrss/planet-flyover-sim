"""Unit tests for the hypervelocity star state conversion and bake measures."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from sim_core.hypervelocity import (
    format_myr_clock,
    hvs_measures,
    hvs_present_state,
    integrate_hvs_path,
)

# Koposov et al. 2020, Table 1: Gaia DR2 astrometry, the S5
# heliocentric radial velocity, and the paper's heliocentric
# distance under the Galactic Centre origin assumption.
SPEC = SimpleNamespace(
    subjects=SimpleNamespace(
        hvs_star=SimpleNamespace(
            name="S5-HVS1",
            ra_deg=343.715345,
            dec_deg=-51.195607,
            pm_ra_cosdec_mas_yr=35.328,
            pm_dec_mas_yr=0.587,
            radial_velocity_kms=1017.0,
            distance_kpc=8.884,
            distance_note="D_hel,GC, Koposov et al. 2020 Table 1",
        ),
        sun_galactic=SimpleNamespace(r0_kpc=8.178),
    )
)


@lru_cache(maxsize=1)
def _path_and_measures():
    pos0, vel0, _ = hvs_present_state(SPEC)
    path = integrate_hvs_path(pos0, vel0, back_myr=5.2, fwd_myr=8.4)
    return pos0, vel0, path, hvs_measures(path, pos0, vel0)


def test_present_state_matches_the_papers_gc_origin_state() -> None:
    _, _, info = hvs_present_state(SPEC)
    # The paper's Table 1 gives V_GSR,GC = 1717.4 km/s for this
    # distance; the repo frame conversion lands within a few km/s.
    assert 1700.0 < info["speed_kms"] < 1745.0
    assert 8.45 < info["dist_kpc"] < 8.70


def test_kick_measures_match_the_published_story() -> None:
    _, _, _, m = _path_and_measures()
    # Published: ejected 4.8 Myr ago at about 1800 km/s
    # (V_ej,GC = 1798.6 km/s). The bake measures its own pass in
    # the repo potential from the same starting state.
    assert -4.95e6 < m["kick_t_yr"] < -4.65e6
    assert m["kick_dist_pc"] < 60.0
    assert 1760.0 < m["kick_speed_kms"] < 1830.0


def test_the_star_is_unbound_with_a_wide_margin() -> None:
    _, _, _, m = _path_and_measures()
    assert m["specific_energy_kpc2_myr2"] > 0.0
    assert m["speed_now_kms"] > m["escape_speed_now_kms"]
    assert m["margin_kms"] > 1000.0
    assert 520.0 < m["escape_speed_now_kms"] < 565.0
    assert 1500.0 < m["asymptotic_speed_kms"] < 1750.0


def test_forward_path_only_recedes() -> None:
    _, _, path, _ = _path_and_measures()
    t = path["t_yr"]
    dist = np.linalg.norm(path["pos_kpc"], axis=1)
    fwd = t >= 0.0
    assert np.all(np.diff(dist[fwd]) > 0.0)
    # Eight million years on, the star is well past the disc's
    # 15 kpc edge and still moving at hypervelocity speed.
    i8 = int(np.argmin(np.abs(t - 8.0e6)))
    assert 20.0 < dist[i8] < 24.0


def test_integration_conserves_energy_and_lz() -> None:
    _, _, path, _ = _path_and_measures()
    assert path["energy_drift_max"] < 1e-6
    assert path["angmom_drift_max"] < 1e-6


def test_format_myr_clock() -> None:
    assert format_myr_clock(-4808000.0) == "4.81 MILLION YEARS AGO"
    assert format_myr_clock(0.0) == "TODAY"
    assert format_myr_clock(-4999.0) == "TODAY"
    assert format_myr_clock(3200000.0) == "3.20 MILLION YEARS FROM NOW"
