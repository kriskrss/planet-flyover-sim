"""Rig v6 Phase 4 part A: pulsar perturber, ATNF pin, escape truth.

Headless and pure: no film, HUD, or Blender. The proof film
(pulsar-flyby-ejects-uranus), sparkline threshold line, and Card 1
placement are later parts; this file pins the truth they will read:
ATNF version/count with the dispersion-measure distance caveat, a
declarative hypothetical perturber integrated inside nbody_group,
the live/cumulative escape counters, and the eccentricity series
with its escape threshold at e = 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sim_core import pulsar_perturber as pp
from sim_core.constants import (
    G_AU_YR_MSUN,
    KMS_TO_AU_PER_YR,
    PLANET_MASSES_MSUN,
)

REPO = Path(__file__).resolve().parents[1]
CARD1 = "Hypothetical pulsar flyby ejects Uranus"


def _decl(**overrides) -> pp.PerturberDeclaration:
    cfg = {
        "name": "Pulsar",
        "mass_msun": 1.4,
        "pos_au": (21.2, -60.0, 0.0),
        "vel_au_yr": (0.0, 50.0 * KMS_TO_AU_PER_YR, 0.0),
        "card1_text": CARD1,
        "tracked_bodies": ("Uranus",),
    }
    cfg.update(overrides)
    return pp.PerturberDeclaration(**cfg)


def _uranus_system():
    a = 19.2
    masses = [1.0, PLANET_MASSES_MSUN["Uranus"]]
    # mu includes the body mass, as escape_truth defines it.
    v_circ = math.sqrt(G_AU_YR_MSUN * (1.0 + masses[1]) / a)
    names = ["Sun", "Uranus"]
    pos = np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0]])
    vel = np.array([[0.0, 0.0, 0.0], [0.0, v_circ, 0.0]])
    return names, masses, pos, vel


# ---------------------------------------------------------------- ATNF pin

def test_atnf_record_pinned_version_count_and_caveat() -> None:
    record = pp.load_atnf_record()
    assert record["version"] == "2.9.0"
    assert record["pulsar_count"] == 4503
    assert "Manchester" in record["citation"]
    caveat = record["distance"]["caveat"]
    # Distances are model estimates, never bare measurements.
    for term in ("dispersion", "YMW16", "parallax", "not measured"):
        assert term.lower() in caveat.lower(), term
    assert record["hypothetical_flyby"]["is_catalogue_object"] is False
    summary = pp.atnf_truth_summary()
    assert summary["atnf_catalogue_version"] == "2.9.0"
    assert summary["atnf_pulsar_count"] == 4503
    assert summary["atnf_distance_caveat"] == caveat


def test_atnf_record_checksum_pinned() -> None:
    pinned = (REPO / "data" / "checksums.sha256").read_text()
    digest = hashlib.sha256(
        (REPO / "data" / "atnf_pulsar_pinned.json").read_bytes()
    ).hexdigest()
    assert f"{digest}  atnf_pulsar_pinned.json" in pinned


def test_atnf_record_fails_closed_without_caveat(tmp_path) -> None:
    record = pp.load_atnf_record()
    for mutate in (
        lambda r: r["distance"].update(caveat="Distances are known."),
        lambda r: r.update(version="latest"),
        lambda r: r.update(pulsar_count=0),
        lambda r: r["hypothetical_flyby"].update(
            is_catalogue_object=True),
    ):
        broken = json.loads(json.dumps(record))
        mutate(broken)
        path = tmp_path / "atnf.json"
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError):
            pp.load_atnf_record(path)


# -------------------------------------------------------- declaration guards

def test_perturber_declaration_guards() -> None:
    decl = _decl()
    assert decl.hypothetical is True
    assert decl.card1_text == CARD1
    with pytest.raises(ValueError, match="hypothetical must be true"):
        _decl(hypothetical=False)
    with pytest.raises(ValueError, match="Hypothetical"):
        _decl(card1_text="A pulsar flyby ejects Uranus")
    with pytest.raises(ValueError, match="neutron-star"):
        _decl(mass_msun=5.0)
    with pytest.raises(ValueError, match="non-zero"):
        _decl(pos_au=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="unique"):
        _decl(tracked_bodies=("Uranus", "uranus"))
    with pytest.raises(ValueError, match="Sun"):
        _decl(tracked_bodies=("Sun",))


def test_nbody_group_schema_perturber_default_and_guards() -> None:
    from sim_core.spec_schema import NBodyGroupActorSpec

    plain = NBodyGroupActorSpec(kind="nbody_group", id="nb",
                                bodies=["Sun", "Uranus"])
    assert plain.perturber is None  # existing specs integrate unchanged

    good = NBodyGroupActorSpec(
        kind="nbody_group", id="nb", bodies=["Sun", "Uranus"],
        perturber={
            "mass_msun": 1.4,
            "pos_au": [21.2, -60.0, 0.0],
            "vel_au_yr": [0.0, 50.0 * KMS_TO_AU_PER_YR, 0.0],
            "card1_text": CARD1,
            "tracked_bodies": ["Uranus"],
        })
    assert good.perturber is not None
    assert good.perturber.hypothetical is True
    assert good.perturber.name == "Pulsar"

    base = good.perturber.model_dump()
    for bad in ({"hypothetical": False},
                {"card1_text": "Pulsar ejects Uranus"},
                {"mass_msun": 0.1},
                {"tracked_bodies": []},
                {"pos_au": [0.0, 0.0, 0.0]}):
        cfg = {**base, **bad}
        with pytest.raises(ValidationError):
            NBodyGroupActorSpec(kind="nbody_group", id="nb",
                                bodies=["Sun", "Uranus"], perturber=cfg)


# ------------------------------------------------------------- escape truth

def test_escape_truth_circular_bound_hyperbolic_unbound() -> None:
    v_circ = math.sqrt(G_AU_YR_MSUN * (1.0 + 1e-6) / 1.0)
    # One body, three frames: circular, hyperbolic, near-parabolic.
    factors = [1.0, 1.8, math.sqrt(2.0)]
    pos = np.zeros((3, 2, 3))
    vel = np.zeros((3, 2, 3))
    pos[:, 1, 0] = 1.0
    vel[:, 1, 1] = [f * v_circ for f in factors]
    truth = pp.escape_truth(pos, vel, [1.0, 1e-6], ["Sun", "Test"],
                            tracked_indices=[1])
    ecc = truth["eccentricity"][:, 0]
    assert ecc[0] == pytest.approx(0.0, abs=1e-9)
    assert ecc[1] > pp.ESCAPE_ECCENTRICITY_THRESHOLD
    assert ecc[2] == pytest.approx(1.0, abs=1e-9)
    assert truth["escaped"][:, 0].tolist() == [False, True, True]
    assert truth["escape_count_live"].tolist() == [0, 1, 1]
    # e >= 1 and energy >= 0 are the same boundary.
    assert ((ecc >= 1.0) == (truth["specific_energy"][:, 0] >= 0.0)).all()


def test_escape_counter_live_vs_cumulative_on_recapture() -> None:
    v_circ = math.sqrt(G_AU_YR_MSUN / 1.0)
    pos = np.zeros((3, 2, 3))
    vel = np.zeros((3, 2, 3))
    pos[:, 1, 0] = 1.0
    vel[:, 1, 1] = [0.9 * v_circ, 1.5 * v_circ, 0.9 * v_circ]
    truth = pp.escape_truth(pos, vel, [1.0, 1e-6], ["Sun", "Test"],
                            tracked_indices=[1])
    # Live counter follows the current state; cumulative latches.
    assert truth["escape_count_live"].tolist() == [0, 1, 0]
    assert truth["escape_count_cumulative"].tolist() == [0, 1, 1]
    assert truth["first_escape_frame"] == {"Test": 1}
    assert truth["summary"]["escaped_final"] == []
    assert truth["summary"]["ever_escaped"] == ["Test"]


def test_escape_truth_rejects_bad_states() -> None:
    pos = np.zeros((2, 2, 3))
    vel = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="coincides"):
        pp.escape_truth(pos, vel, [1.0, 1e-6], ["Sun", "Test"],
                        tracked_indices=[1])
    pos[:, 1, 0] = 1.0
    with pytest.raises(ValueError, match="exclude"):
        pp.escape_truth(pos, vel, [1.0, 1e-6], ["Sun", "Test"],
                        tracked_indices=[0])


# ------------------------------------------------------ small-N integration

def test_simulate_perturber_ejects_uranus() -> None:
    names, masses, pos, vel = _uranus_system()
    out = pp.simulate_perturber(
        names, masses, pos, vel, _decl(), np.linspace(0.0, 12.0, 241),
        method="dop853")
    assert out["names"] == ["Sun", "Uranus", "Pulsar"]
    assert out["max_energy_drift"] < 1e-9
    esc = out["escape"]
    ecc = esc["eccentricity"][:, 0]
    assert ecc[0] == pytest.approx(0.0, abs=1e-6)
    assert ecc.max() > pp.ESCAPE_ECCENTRICITY_THRESHOLD
    assert esc["escape_count_live"][0] == 0
    assert esc["escape_count_cumulative"][-1] == 1
    assert esc["escape_count_live"][-1] == 1
    first = esc["first_escape_frame"]["Uranus"]
    assert 0 < first < len(ecc)
    # Counter moves exactly when the series crosses the threshold.
    assert ecc[first] >= 1.0 and ecc[first - 1] < 1.0
    assert esc["escape_count_cumulative"][first] == 1
    assert esc["escape_count_cumulative"][first - 1] == 0
    assert out["summary"]["ever_escaped"] == ["Uranus"]


def test_simulate_perturber_wide_passage_ejects_nothing() -> None:
    # Control: same declaration shape, wider and slower passage.
    # The counter stays at zero because the states say so.
    names, masses, pos, vel = _uranus_system()
    decl = _decl(pos_au=(29.2, -60.0, 0.0),
                 vel_au_yr=(0.0, 30.0 * KMS_TO_AU_PER_YR, 0.0))
    out = pp.simulate_perturber(
        names, masses, pos, vel, decl, np.linspace(0.0, 12.0, 241),
        method="dop853")
    assert out["escape"]["eccentricity"][:, 0].max() < 1.0
    assert out["escape"]["escape_count_live"].max() == 0
    assert out["summary"]["escape_count_cumulative_final"] == 0
    assert out["summary"]["first_escape_frame"] == {"Uranus": -1}


def test_simulate_perturber_unknown_tracked_body_fails() -> None:
    names, masses, pos, vel = _uranus_system()
    with pytest.raises(ValueError, match="not in"):
        pp.simulate_perturber(
            names, masses, pos, vel, _decl(tracked_bodies=("Neptune",)),
            np.linspace(0.0, 1.0, 5))


# ------------------------------------------------------------ bake wiring

def test_nbody_group_bake_records_escape_truth(tmp_path) -> None:
    import yaml

    from sim_core.bake import bake_film

    spec_dict = {
        "schema_version": 2,
        "slug": "test-phase4-pulsar",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 2.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 6.0,
                 "label": "ORBIT CLOCK"},
                {"t_sec": 2.0, "rate_yr_per_sec": 6.0,
                 "label": "ORBIT CLOCK"},
            ],
        },
        "actors": [{
            "id": "nb",
            "kind": "nbody_group",
            "bodies": ["Sun", "Uranus"],
            "kernel": "de440s",
            "method": "dop853",
            "perturber": {
                "name": "Pulsar",
                "mass_msun": 1.4,
                "pos_au": [21.2, -60.0, 0.0],
                "vel_au_yr": [0.0, 50.0 * KMS_TO_AU_PER_YR, 0.0],
                "hypothetical": True,
                "card1_text": CARD1,
                "tracked_bodies": ["Uranus"],
            },
        }],
        "scale_map": {"scheme": "solar_system_log_v1",
                      "inner_scale": 4.0, "log_base": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0,
                 "azim_deg": -90.0, "target": "Sun"},
                {"t_sec": 2.0, "dist": 12.0, "elev_deg": 45.0,
                 "azim_deg": -90.0, "target": "Sun"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
        "packaging": {"hypothetical": True,
                      "hypothetical_basis": "invented flyby, typical pulsar mass"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = bake_film(spec_path, out_dir)

    assert summary["nbody_nb_perturber_hypothetical"] is True
    assert summary["nbody_nb_perturber_card1_text"] == CARD1
    assert summary["nbody_nb_eccentricity_escape_threshold"] == 1.0
    assert summary["atnf_catalogue_version"] == "2.9.0"
    assert summary["atnf_pulsar_count"] == 4503
    assert "YMW16" in summary["atnf_distance_caveat"]
    assert any("ATNF Pulsar Catalogue v2.9.0" in c
               for c in summary["credits"])

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        names = [str(n) for n in tr["actor_nb_names"]]
        assert names == ["Sun", "Uranus", "Pulsar"]
        ecc = tr["actor_nb_eccentricity"]
        assert ecc.shape == (48, 1)
        # 1D per-body series is the later sparkline truth_key target.
        assert np.array_equal(tr["actor_nb_eccentricity_uranus"], ecc[:, 0])
        assert float(tr["actor_nb_eccentricity_escape_threshold"]) == 1.0
        escaped = tr["actor_nb_escaped"]
        live = tr["actor_nb_escape_count_live"]
        cumulative = tr["actor_nb_escape_count_cumulative"]
        # Counters are recomputed from the escaped states, not authored.
        assert np.array_equal(live, escaped.sum(axis=1))
        assert np.array_equal(
            cumulative, np.maximum.accumulate(escaped, axis=0).sum(axis=1))
        assert np.all(np.diff(cumulative) >= 0)
        assert ((ecc >= 1.0) == escaped).all()
    assert summary["nbody_nb_escape_count_live_final"] == int(live[-1])
    assert summary["nbody_nb_escape_count_cumulative_final"] == \
        int(cumulative[-1])
    assert summary["nbody_nb_eccentricity_uranus_initial"] == \
        pytest.approx(float(ecc[0, 0]))

    pkg = json.loads((out_dir / "scene_package.json").read_text())
    perturber = pkg["actors"][0]["perturber"]
    assert perturber["hypothetical"] is True
    assert perturber["card1_text"] == CARD1
    assert perturber["tracked_bodies"] == ["Uranus"]
    assert perturber["eccentricity_keys"] == {
        "Uranus": "actor_nb_eccentricity_uranus"}
    assert perturber["escape_count_live_key"] == \
        "actor_nb_escape_count_live"
