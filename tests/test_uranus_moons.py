"""Uranus's 29th Moon bake tests: catalogue split, direction, reveal, spec.

The film's truth is an exact Kepler propagation of Uranus's 19
regular moons as of 2 February 2025 from the Phase 2 B1 pinned
satellite catalogue (data/jpl_satellites_v1.npz, NASA/JPL mean
elements), split by announcement date into the 28 confirmed
before that day and the one found that day, S/2025 U1, with the
10 irregular moons counted and not drawn. These tests pin the
split, the gravitational parameter the catalogue itself gives,
the direction of every moon against its catalogue flag, the
flatness of the regular moons, the reveal schedule and counter
endpoints, and the bake end to end.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.catalogues import SatelliteCatalogue
from sim_core.constants import default_data_dir
from sim_core.spec_schema import load_spec
from sim_core.uranus_moons import (
    CATALOGUE_EPOCH_JD,
    COUNT_AFTER,
    COUNT_BEFORE,
    COUNT_NEW,
    LARGE_MOONS,
    MU_URANUS_KM3_S2,
    NEW_2025_NAMES,
    NOMINAL_START_JD,
    propagate_moon,
)

FILM = Path(__file__).resolve().parents[1] / "films" / "uranus-29th-moon"
CATALOGUE = default_data_dir() / "jpl_satellites_v1.npz"


def _catalogue_moons() -> list[dict]:
    return SatelliteCatalogue(CATALOGUE).list_moons(parent="Uranus")


def test_catalogue_split() -> None:
    moons = _catalogue_moons()
    assert len(moons) == COUNT_AFTER
    assert len(NEW_2025_NAMES) == COUNT_NEW
    names = {str(r["name"]) for r in moons}
    assert NEW_2025_NAMES <= names
    pre = [r for r in moons if str(r["name"]) not in NEW_2025_NAMES]
    assert len(pre) == COUNT_BEFORE
    regular = [r for r in moons if r["group"] == "regular"]
    irregular = [r for r in moons if r["group"] != "regular"]
    assert len(regular) == 19
    assert len(irregular) == 10
    assert len([r for r in irregular if not bool(r["retrograde"])]) == 1  # Margaret
    assert len([r for r in irregular if bool(r["retrograde"])]) == 9
    # The 14 inner small moons: regular moons inward of Miranda.
    inner_small = [
        r for r in regular if float(r["a_km"]) < 129846.0 and str(r["name"]) not in LARGE_MOONS
    ]
    assert len(inner_small) == 14
    assert "S2025_U_1" in {str(r["name"]) for r in inner_small}
    assert len(LARGE_MOONS) == 5
    assert LARGE_MOONS <= {str(r["name"]) for r in regular}


def test_new_moon_neighbours() -> None:
    moons = {str(r["name"]): r for r in _catalogue_moons()}
    new_a = float(moons["S2025_U_1"]["a_km"])
    assert abs(new_a - 57844.0) < 1.0
    assert float(moons["Ophelia"]["a_km"]) < new_a < float(moons["Bianca"]["a_km"])
    assert abs(float(moons["Ophelia"]["a_km"]) - 53765.0) < 1.0
    assert abs(float(moons["Bianca"]["a_km"]) - 59170.0) < 1.0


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
    assert abs(mu_median - MU_URANUS_KM3_S2) / MU_URANUS_KM3_S2 < 0.01
    assert float(np.max(np.abs(mu_each - mu_median)) / mu_median) < 0.02


def test_positions_match_catalogue() -> None:
    cat = SatelliteCatalogue(CATALOGUE)
    moons = cat.list_moons(parent="Uranus")
    jd = np.array(
        [CATALOGUE_EPOCH_JD, NOMINAL_START_JD, NOMINAL_START_JD + 1.0], dtype=np.float64
    )
    for rec in moons:
        mine, _ = propagate_moon(rec, jd)
        theirs = cat.propagate_orbit_km(rec["name"], jd, parent="Uranus")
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
    jd = NOMINAL_START_JD + np.linspace(0.0, 1.0, 50)
    worst = 0.0
    for rec in moons:
        if rec["group"] != "regular":
            continue
        pos, _ = propagate_moon(rec, jd)
        worst = max(worst, float(np.max(np.abs(pos[:, 2]) / rec["a_km"])))
    assert worst < 0.08  # Miranda is inclined 4.4 degrees: sin(4.4) = 0.077


def test_reveal_schedule_and_counter() -> None:
    spec = load_spec(FILM / "spec.yaml")
    cfg = spec.subjects.uranus_moons
    assert cfg is not None
    assert abs(float(cfg.clock_days_per_sec) * spec.duration_sec - 1.0) < 1e-6  # same bar as the bake


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    um = summary["uranus_moons"]
    assert um["count_pre2025"] == COUNT_BEFORE
    assert um["count_new2025"] == COUNT_NEW
    assert um["count_regular"] == 19
    assert um["count_irregular"] == 10
    assert um["count_inner_small"] == 14
    assert um["count_total"] == COUNT_AFTER
    assert um["farthest_moon"] == "Oberon"
    assert abs(um["farthest_moon_a_mkm"] - 0.584) < 0.01
    assert abs(um["pull_back_ratio"] - 0.70 / 0.30) < 0.05
    assert abs(um["field_radius_start_mkm"] - 0.30) < 0.02
    assert abs(um["field_radius_end_mkm"] - 0.70) < 0.02
    assert abs(um["new_moon_a_km"] - 57844.0) < 1.0
    assert summary["energy_drift_max"] < 1e-6
    assert summary["angmom_drift_max"] < 1e-6
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["moon_scene_xyz"].shape == (900, 19, 3)
        assert truth["moon_trail_scene_xyz"].shape == (19, 361, 3)
        assert truth["moon_presence_frame"].shape == (900, 19)
        assert truth["uranus_presence_frame"].shape == (900,)
        assert truth["count_frame"].shape == (900,)
        assert truth["count_new_frame"].shape == (900,)
        # Counter endpoints and monotonicity.
        assert int(truth["count_frame"][0]) == COUNT_BEFORE
        assert int(truth["count_frame"][-1]) == COUNT_AFTER
        assert bool(np.all(np.diff(truth["count_frame"].astype(np.int64)) >= 0))
        assert int(truth["count_new_frame"][0]) == 0
        assert int(truth["count_new_frame"][-1]) == COUNT_NEW
        # S/2025 U1 reveals at 10 seconds (frame 300).
        reveal = truth["moon_reveal_frame"]
        is_new = truth["moon_is_new"]
        assert int(np.sum(is_new)) == COUNT_NEW
        assert int(reveal[is_new][0]) == 300
        assert bool(np.all(reveal[~is_new] == -1))
        # Uranus is featured on every frame; Miranda drops out never.
        assert bool(np.all(truth["uranus_presence_frame"]))
        names = [str(n) for n in truth["moon_names"]]
        miranda = names.index("Miranda")
        assert int(np.sum(truth["moon_presence_frame"][:, miranda])) == 900
        # Titania's and Oberon's orbits start outside the opening
        # field and swim into view as the camera pulls back.
        titania = names.index("Titania")
        oberon = names.index("Oberon")
        assert not bool(truth["moon_presence_frame"][0, titania])
        assert bool(truth["moon_presence_frame"][-1, titania])
        assert not bool(truth["moon_presence_frame"][0, oberon])
        assert bool(truth["moon_presence_frame"][-1, oberon])
        assert int(np.sum(truth["moon_presence_frame"][:, titania])) > int(
            np.sum(truth["moon_presence_frame"][:, oberon])
        )
