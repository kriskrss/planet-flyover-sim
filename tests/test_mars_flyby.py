"""3I/ATLAS over Mars bake tests: SBDB orbit, published encounters, spec.

The film's truth is a four-body IAS15 integration (Sun, Mars,
Earth, comet) across 122 days centred on the comet's perihelion.
The comet starts from its JPL Small-Body Database orbit 55
elements; Mars and Earth start from their DE421 states. These
tests pin the declared elements, the two-body encounter values
the integration must reproduce, the excess speed from the
elements, and the bake end to end against the published
encounters (Mars 0.19 AU on 3 October 2025; Earth 1.80 AU on
19 December 2025).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.catalogues import JPLEphemeris
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN, KMS_TO_AU_PER_YR, default_data_dir
from sim_core.hyperbolic import propagate_hyperbolic, _rotation_matrix
from sim_core.mars_flyby import comet_state_at_jd
from sim_core.seasons import ecliptic_rotate
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "three-i-atlas-over-mars"

SBDB_ECCENTRICITY = 6.123467394525528
SBDB_PERIHELION_AU = 1.351998619400212
SBDB_SEMI_MAJOR_AU = -0.2638835217034532
SBDB_PERIHELION_JD = 2460977.941795880909


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.mars_flyby is not None
    return spec.subjects.mars_flyby


def test_spec_loads_and_declares_the_sbdb_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "mars_flyby"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 12.0
    cfg = _cfg()
    assert cfg.eccentricity == SBDB_ECCENTRICITY
    assert cfg.perihelion_au == SBDB_PERIHELION_AU
    assert cfg.semi_major_au == SBDB_SEMI_MAJOR_AU
    assert cfg.perihelion_jd == SBDB_PERIHELION_JD
    # One constant clock rate across the whole film, spanning the
    # declared 122-day window.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * DAYS_PER_JULIAN_YR
    assert abs(span_days - 2.0 * cfg.window_half_days) < 0.05


def test_excess_speed_from_elements() -> None:
    v_inf = np.sqrt(G_AU_YR_MSUN / abs(SBDB_SEMI_MAJOR_AU)) / KMS_TO_AU_PER_YR
    assert abs(float(v_inf) - 57.98) < 0.05


def test_comet_state_at_perihelion() -> None:
    cfg = _cfg()
    pos, vel = comet_state_at_jd(cfg, SBDB_PERIHELION_JD)
    r = float(np.linalg.norm(pos))
    speed = float(np.linalg.norm(vel)) / KMS_TO_AU_PER_YR
    assert abs(r - SBDB_PERIHELION_AU) < 0.001
    assert abs(speed - 68.4) < 0.3


def test_two_body_encounters_match_published() -> None:
    """Pure two-body comet against DE421 planets, quarter-day grid.

    This is the independent check the four-body bake must agree
    with: the encounter distances and dates are properties of the
    published orbit and the ephemeris, not of the integrator.
    """
    cfg = _cfg()
    start_jd = SBDB_PERIHELION_JD - cfg.window_half_days
    jds = np.arange(start_jd, SBDB_PERIHELION_JD + cfg.window_half_days + 0.25, 0.25)
    prop = propagate_hyperbolic(
        eccentricity=cfg.eccentricity,
        perihelion_au=cfg.perihelion_au,
        t_days=jds - SBDB_PERIHELION_JD,
    )
    rot = _rotation_matrix(cfg.node_deg, cfg.inclination_deg, cfg.arg_peri_deg)
    comet = prop["pos_au"] @ rot.T
    jpl = JPLEphemeris(default_data_dir() / "de421.bsp")
    try:
        mars = np.empty_like(comet)
        earth = np.empty_like(comet)
        for k, jd in enumerate(jds):
            mp, _ = jpl.state_heliocentric("Mars", jd=float(jd))
            ep, _ = jpl.state_heliocentric("Earth", jd=float(jd))
            mars[k] = ecliptic_rotate(mp)
            earth[k] = ecliptic_rotate(ep)
    finally:
        jpl.close()
    d_mars = np.linalg.norm(comet - mars, axis=1)
    d_earth = np.linalg.norm(comet - earth, axis=1)
    i_m = int(np.argmin(d_mars))
    i_e = int(np.argmin(d_earth))
    assert abs(float(d_mars[i_m]) - 0.19) < 0.01
    assert abs(float(jds[i_m]) - 2460951.5) < 2.0
    assert abs(float(d_earth[i_e]) - 1.80) < 0.05
    assert abs(float(jds[i_e]) - 2461028.5) < 2.0


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["mars_flyby"]
    assert abs(block["mars_min_au"] - 0.19) < 0.01
    assert abs(block["mars_min_jd"] - 2460951.5) < 3.0
    assert abs(block["earth_min_au"] - 1.80) < 0.05
    assert abs(block["earth_min_jd"] - 2461028.5) < 3.0
    assert abs(block["perihelion_au_measured"] - SBDB_PERIHELION_AU) < 0.005
    assert abs(block["excess_speed_kms"] - 57.98) < 0.3
    assert block["mars_min_t_sec"] < block["perihelion_t_sec"] < block["earth_min_t_sec"]
    assert block["energy_drift_max"] < 1e-4
    assert block["angmom_drift_max"] < 1e-4
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        for key in (
            "body_names",
            "body_xyz",
            "body_radius_units",
            "comet_scene_xyz",
            "mars_orbit_scene_xyz",
            "earth_orbit_scene_xyz",
            "dist_sun_au_frame",
            "speed_kms_frame",
            "mars_dist_au_frame",
            "earth_dist_au_frame",
            "date_text_frame",
            "energy_drift_max",
            "angmom_drift_max",
        ):
            assert key in truth.files
        assert truth["body_xyz"].shape == (900, 4, 3)
        # The drawn comet path is true geometry at the declared
        # scale: its closest point sits at the perihelion distance.
        radii = np.linalg.norm(truth["comet_scene_xyz"], axis=1)
        assert abs(float(radii.min()) - SBDB_PERIHELION_AU * 12.0) < 0.1
