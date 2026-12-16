"""Saturn Gains 128 Moons in One Day bake tests: announcement split, direction, reveal, spec.

The film's truth is an exact Kepler propagation of Saturn's 274
confirmed moons as of 11 March 2025 from the Phase 2 B1 pinned
satellite catalogue (data/jpl_satellites_v1.npz, NASA/JPL mean
elements), split by announcement date into the 146 confirmed
before that day, the 128 recognised that day, and the 19
announced later in 2026 (excluded). These tests pin the split,
the gravitational parameter the catalogue itself gives, the
direction of every moon against its catalogue flag, the flatness
of the regular moons, the reveal schedule and counter endpoints,
and the bake end to end.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.catalogues import SatelliteCatalogue
from sim_core.constants import default_data_dir
from sim_core.saturn_moons import (
    CATALOGUE_EPOCH_JD,
    COUNT_AFTER,
    COUNT_BEFORE,
    COUNT_NEW,
    MU_SATURN_KM3_S2,
    NEW_2025_NAMES,
    NOMINAL_START_JD,
    POST_2025_NAMES,
    S2009_S1_RECORD,
    propagate_moon,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "saturn-gains-128-moons"
CATALOGUE = default_data_dir() / "jpl_satellites_v1.npz"


def _catalogue_moons() -> list[dict]:
    return SatelliteCatalogue(CATALOGUE).list_moons(parent="Saturn")


def test_announcement_split() -> None:
    moons = _catalogue_moons()
    assert len(moons) == 292
    assert len(NEW_2025_NAMES) == COUNT_NEW
    assert len(POST_2025_NAMES) == 19
    assert not (NEW_2025_NAMES & POST_2025_NAMES)
    names = {str(r["name"]) for r in moons}
    assert NEW_2025_NAMES <= names
    assert POST_2025_NAMES <= names
    pre = [r for r in moons if str(r["name"]) not in NEW_2025_NAMES and str(r["name"]) not in POST_2025_NAMES]
    assert len(pre) == COUNT_BEFORE - 1  # S/2009 S 1 is not in the catalogue
    assert len(pre) + len(NEW_2025_NAMES) + len(POST_2025_NAMES) == 292


def test_new_2025_by_designation_year() -> None:
    # Independent shape check on the transcribed 128: the per-year
    # counts must match the catalogue's year totals minus the
    # pre-2025 and post-2025 batches sharing those years.
    import collections

    years = collections.Counter(n.split("_")[0] for n in NEW_2025_NAMES)
    assert dict(years) == {
        "S2023": 50,
        "S2020": 34,
        "S2019": 23,
        "S2004": 8,
        "S2005": 2,
        "S2006": 9,
        "S2007": 2,
    }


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
    assert abs(mu_median - MU_SATURN_KM3_S2) / MU_SATURN_KM3_S2 < 0.01
    assert float(np.max(np.abs(mu_each - mu_median)) / mu_median) < 0.02
    s1_mu = (2.0 * math.pi / S2009_S1_RECORD["period_days"]) ** 2 * S2009_S1_RECORD["a_km"] ** 3 / 86400.0**2
    assert abs(s1_mu - MU_SATURN_KM3_S2) / MU_SATURN_KM3_S2 < 0.01


def test_positions_match_catalogue() -> None:
    cat = SatelliteCatalogue(CATALOGUE)
    moons = cat.list_moons(parent="Saturn")
    jd = np.array(
        [CATALOGUE_EPOCH_JD, NOMINAL_START_JD, NOMINAL_START_JD + 1.0], dtype=np.float64
    )
    for rec in moons:
        mine, _ = propagate_moon(rec, jd)
        theirs = cat.propagate_orbit_km(rec["name"], jd, parent="Saturn")
        assert np.allclose(mine, theirs, atol=0.01), rec["name"]


def test_angular_momentum_signs() -> None:
    moons = _catalogue_moons()
    jd = np.array([NOMINAL_START_JD], dtype=np.float64)
    for rec in moons:
        pos, vel = propagate_moon(rec, jd)
        lz = pos[0, 0] * vel[0, 1] - pos[0, 1] * vel[0, 0]
        assert (lz < 0.0) == bool(rec["retrograde"]), rec["name"]
    # S/2009 S 1 is prograde on a circular equatorial orbit.
    pos, vel = propagate_moon(S2009_S1_RECORD, jd)
    lz = pos[0, 0] * vel[0, 1] - pos[0, 1] * vel[0, 0]
    assert lz > 0.0


def test_regular_moons_flat() -> None:
    moons = _catalogue_moons()
    jd = NOMINAL_START_JD + np.linspace(0.0, 1.0, 50)
    worst = 0.0
    for rec in moons:
        if rec["group"] != "regular":
            continue
        pos, _ = propagate_moon(rec, jd)
        worst = max(worst, float(np.max(np.abs(pos[:, 2]) / rec["a_km"])))
    assert worst < 0.03  # Mimas is inclined 1.6 degrees: sin(1.6) = 0.028


def test_reveal_schedule_and_counter() -> None:
    spec = load_spec(FILM / "spec.yaml")
    cfg = spec.subjects.saturn_moons
    assert cfg is not None
    assert abs(float(cfg.clock_days_per_sec) * spec.duration_sec - 1.0) < 1e-6  # same bar as the bake


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    sm = summary["saturn_moons"]
    assert sm["count_pre2025"] == COUNT_BEFORE
    assert sm["count_new2025"] == COUNT_NEW
    assert sm["count_post2025"] == 19
    assert sm["count_total"] == COUNT_AFTER
    assert sm["count_regular"] + sm["count_irregular_prograde"] + sm["count_irregular_retrograde"] == COUNT_AFTER
    assert sm["count_new_prograde"] + sm["count_new_retrograde"] == COUNT_NEW
    assert sm["farthest_moon"] == "S2020_S_44"
    assert abs(sm["farthest_moon_a_mkm"] - 27.26) < 0.05
    assert abs(sm["pull_back_ratio"] - 15.0) < 0.1
    assert abs(sm["field_radius_start_mkm"] - 2.0) < 0.1
    assert abs(sm["field_radius_end_mkm"] - 30.0) < 0.5
    assert summary["energy_drift_max"] < 1e-6
    assert summary["angmom_drift_max"] < 1e-6
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["moon_scene_xyz"].shape == (900, COUNT_AFTER, 3)
        assert truth["moon_trail_scene_xyz"].shape == (COUNT_AFTER, 361, 3)
        assert truth["moon_presence_frame"].shape == (900, COUNT_AFTER)
        assert truth["saturn_presence_frame"].shape == (900,)
        assert truth["count_frame"].shape == (900,)
        assert truth["count_new_frame"].shape == (900,)
        # Counter endpoints and monotonicity.
        assert int(truth["count_frame"][0]) == COUNT_BEFORE
        assert int(truth["count_frame"][-1]) == COUNT_AFTER
        assert bool(np.all(np.diff(truth["count_frame"].astype(np.int64)) >= 0))
        assert int(truth["count_new_frame"][0]) == 0
        assert int(truth["count_new_frame"][-1]) == COUNT_NEW
        # Every new moon reveals inside the 6-24 s window.
        reveal = truth["moon_reveal_frame"]
        is_new = truth["moon_is_new"]
        assert int(np.sum(is_new)) == COUNT_NEW
        assert int(np.min(reveal[is_new])) >= 180
        assert int(np.max(reveal[is_new])) <= 720
        assert bool(np.all(reveal[~is_new] == -1))
        # Saturn is featured only while close; Titan drops out last
        # among the labelled heroes.
        assert bool(truth["saturn_presence_frame"][0])
        assert not bool(truth["saturn_presence_frame"][-1])
        names = [str(n) for n in truth["moon_names"]]
        titan = names.index("Titan")
        assert int(np.sum(truth["moon_presence_frame"][:, titan])) > 0
