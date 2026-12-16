"""Jupiter's Two-Way Moon Cloud bake tests: catalogue counts, direction, spec.

The film's truth is an exact Kepler propagation of all 115 known
moons of Jupiter from the Phase 2 B1 pinned satellite catalogue
(data/jpl_satellites_v1.npz, NASA/JPL mean elements). These tests
pin the catalogue counts and the prograde/retrograde split, the
gravitational parameter the catalogue itself gives, the direction
of every moon against its catalogue flag, the flatness of the
regular moons, the framing guard on Callisto, and the bake end to
end.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.catalogues import SatelliteCatalogue
from sim_core.constants import default_data_dir
from sim_core.jupiter_moon_cloud import (
    CATALOGUE_EPOCH_JD,
    MU_JUPITER_KM3_S2,
    NOMINAL_START_JD,
    propagate_moon,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "jupiters-two-way-moon-cloud"
CATALOGUE = default_data_dir() / "jpl_satellites_v1.npz"


def _catalogue_moons() -> list[dict]:
    return SatelliteCatalogue(CATALOGUE).list_moons(parent="Jupiter")


def test_catalogue_counts() -> None:
    moons = _catalogue_moons()
    regular = [r for r in moons if r["group"] == "regular"]
    irr_pro = [r for r in moons if r["group"] == "irregular_prograde"]
    irr_ret = [r for r in moons if r["group"] == "irregular_retrograde"]
    assert len(regular) == 8
    assert len(irr_pro) == 15
    assert len(irr_ret) == 92
    assert len(moons) == 115
    assert sorted(r["name"] for r in regular) == sorted(
        [
            "Metis",
            "Adrastea",
            "Amalthea",
            "Thebe",
            "Io",
            "Europa",
            "Ganymede",
            "Callisto",
        ]
    )


def test_mu_from_catalogue() -> None:
    moons = _catalogue_moons()
    mu_each = np.array(
        [
            (2.0 * math.pi / r["period_days"]) ** 2 * r["a_km"] ** 3 / 86400.0**2
            for r in moons
        ],
        dtype=np.float64,
    )
    mu_median = float(np.median(mu_each))
    assert abs(mu_median - MU_JUPITER_KM3_S2) / MU_JUPITER_KM3_S2 < 0.01
    assert float(np.max(np.abs(mu_each - mu_median)) / mu_median) < 0.02


def test_positions_match_catalogue() -> None:
    cat = SatelliteCatalogue(CATALOGUE)
    moons = cat.list_moons(parent="Jupiter")
    jd = np.array(
        [CATALOGUE_EPOCH_JD, NOMINAL_START_JD, NOMINAL_START_JD + 7.5], dtype=np.float64
    )
    for rec in moons:
        mine, _ = propagate_moon(rec, jd)
        theirs = cat.propagate_orbit_km(rec["name"], jd, parent="Jupiter")
        assert np.allclose(mine, theirs, atol=0.01), rec["name"]


def test_angular_momentum_signs() -> None:
    moons = _catalogue_moons()
    jd = np.array([NOMINAL_START_JD], dtype=np.float64)
    for rec in moons:
        pos, vel = propagate_moon(rec, jd)
        lz = pos[0, 0] * vel[0, 1] - pos[0, 1] * vel[0, 0]
        assert (lz < 0.0) == bool(rec["retrograde"]), rec["name"]


def test_regular_moons_flat() -> None:
    moons = _catalogue_moons()
    jd = NOMINAL_START_JD + np.linspace(0.0, 7.5, 50)
    worst = 0.0
    for rec in moons:
        if rec["group"] != "regular":
            continue
        pos, _ = propagate_moon(rec, jd)
        worst = max(worst, float(np.max(np.abs(pos[:, 2]) / rec["a_km"])))
    assert worst < 0.02


def test_callisto_start_angle() -> None:
    moons = _catalogue_moons()
    rec = next(r for r in moons if r["name"] == "Callisto")
    pos, _ = propagate_moon(rec, np.array([NOMINAL_START_JD]))
    angle = math.degrees(math.atan2(pos[0, 1], pos[0, 0]))
    assert abs(angle - 90.0) < 25.0


def test_clock_span() -> None:
    spec = load_spec(FILM / "spec.yaml")
    cfg = spec.subjects.jupiter_moon_cloud
    assert cfg is not None
    assert abs(float(cfg.clock_days_per_sec) * spec.duration_sec - 7.5) < 1e-9
    moons = _catalogue_moons()
    io_period = next(r["period_days"] for r in moons if r["name"] == "Io")
    assert abs(7.5 / io_period - 4.24) < 0.05


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    jm = summary["jupiter_moon_cloud"]
    assert jm["count_regular"] == 8
    assert jm["count_irregular_prograde"] == 15
    assert jm["count_irregular_retrograde"] == 92
    assert jm["count_total"] == 115
    assert jm["count_prograde"] == 23
    assert jm["count_outer"] == 107
    assert jm["farthest_moon"] == "Kore"
    assert abs(jm["farthest_moon_a_mkm"] - 24.20) < 0.05
    assert abs(jm["pull_back_ratio"] - 15.0) < 0.1
    assert abs(jm["field_radius_start_mkm"] - 1.87) < 0.05
    assert abs(jm["field_radius_end_mkm"] - 27.96) < 0.05
    assert summary["energy_drift_max"] < 1e-6
    assert summary["angmom_drift_max"] < 1e-6
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["moon_scene_xyz"].shape == (900, 115, 3)
        assert truth["moon_trail_scene_xyz"].shape == (115, 361, 3)
        assert truth["moon_presence_frame"].shape == (900, 115)
        assert truth["jupiter_presence_frame"].shape == (900,)
        # Jupiter is featured only while close; the moonlets drop out
        # first, the Galileans last.
        assert bool(truth["jupiter_presence_frame"][0])
        assert not bool(truth["jupiter_presence_frame"][-1])
        metis = list(truth["moon_names"]).index("Metis")
        callisto = list(truth["moon_names"]).index("Callisto")
        assert int(np.sum(truth["moon_presence_frame"][:, metis])) < int(
            np.sum(truth["moon_presence_frame"][:, callisto])
        )
