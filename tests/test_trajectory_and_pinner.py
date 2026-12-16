"""Phase 5 F5.1: universal conic solver, pinned tables, pinner CLI."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sim_core.trajectory import (
    MU_SUN_AU_YR,
    conic_state,
    interpolate_state,
    load_pinned_trajectory,
    parabolic_state,
    solve_universal_kepler,
    specific_energy,
    vis_viva_residual,
    write_pinned_trajectory,
)

REPO = Path(__file__).resolve().parent.parent


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pin_object = _load_tool("pin_object")


def test_elliptical_kepler_equation():
    M = np.linspace(-20, 20, 41)
    E = solve_universal_kepler(M, 0.6)
    assert np.allclose(E - 0.6 * np.sin(E), np.mod(M, 2 * math.pi), atol=1e-12)


def test_hyperbolic_kepler_equation():
    M = np.linspace(-5, 5, 21)
    H = solve_universal_kepler(M, 1.2)
    assert np.allclose(1.2 * np.sinh(H) - H, M, atol=1e-12)


def test_barker_equation():
    M = np.linspace(-10, 10, 21)
    D = solve_universal_kepler(M, 1.0)
    assert np.allclose(D + D**3 / 3.0, M, atol=1e-12)
    assert solve_universal_kepler(0.0, 1.0) == pytest.approx(0.0)


def test_elliptical_state_vis_viva_and_perihelion():
    pos, vel = conic_state(1.0, 0.0167, 0.0, 0.0, 0.0, 0.0)
    assert np.linalg.norm(pos) == pytest.approx(1.0 - 0.0167)
    assert vis_viva_residual(pos, vel, 1.0) < 1e-12
    assert specific_energy(pos, vel) == pytest.approx(-MU_SUN_AU_YR / 2.0)


def test_hyperbolic_state_signed_a():
    # e = 1.2, q = 0.25 AU gives a = q / (1 - e) = -1.25 AU.
    pos, vel = conic_state(-1.25, 1.2, 10.0, 40.0, 60.0, 0.0)
    assert np.linalg.norm(pos) == pytest.approx(0.25)
    assert vis_viva_residual(pos, vel, -1.25) < 1e-12
    assert specific_energy(pos, vel) > 0.0
    pos2, vel2 = conic_state(-1.25, 1.2, 10.0, 40.0, 60.0, np.array([-1.0, 0.0, 1.0]))
    assert pos2.shape == (3, 3)
    for p, v in zip(pos2, vel2):
        assert vis_viva_residual(p, v, -1.25) < 1e-12


def test_conic_state_rejects_bad_signs_and_parabolic():
    with pytest.raises(ValueError):
        conic_state(1.25, 1.2, 0, 0, 0, 0.0)
    with pytest.raises(ValueError):
        conic_state(-1.0, 0.5, 0, 0, 0, 0.0)
    with pytest.raises(ValueError):
        conic_state(1.0, 1.0, 0, 0, 0, 0.0)


def test_parabolic_state_perihelion_speed():
    q = 0.5
    pos, vel = parabolic_state(q, 0.0, 0.0, 0.0, 0.0)
    assert np.linalg.norm(pos) == pytest.approx(q)
    assert np.linalg.norm(vel) == pytest.approx(math.sqrt(2 * MU_SUN_AU_YR / q))
    assert specific_energy(pos, vel) == pytest.approx(0.0, abs=1e-9)
    pos_later, _ = parabolic_state(q, 0.0, 0.0, 0.0, 0.25)
    assert np.linalg.norm(pos_later) > q


def _rows():
    # Constant velocity motion: Hermite interpolation is exact.
    return [
        {"jd_tdb": 2460000.5, "pos_km": [0.0, 0.0, 0.0], "vel_kms": [10.0, 0.0, 0.0]},
        {"jd_tdb": 2460001.5, "pos_km": [864000.0, 0.0, 0.0], "vel_kms": [10.0, 0.0, 0.0]},
        {"jd_tdb": 2460002.5, "pos_km": [1728000.0, 0.0, 0.0], "vel_kms": [10.0, 0.0, 0.0]},
    ]


def test_pinned_table_roundtrip_and_interpolate(tmp_path):
    path = write_pinned_trajectory(
        tmp_path / "probe.json", {"name": "Test Probe", "source": "unit test"}, _rows()
    )
    table = load_pinned_trajectory(path)
    assert table["meta"]["name"] == "Test Probe"
    pos, vel = interpolate_state(table, 2460001.0)
    assert pos[0] == pytest.approx(432000.0)
    assert vel[0] == pytest.approx(10.0)
    pos_node, _ = interpolate_state(table, 2460001.5)
    assert pos_node[0] == pytest.approx(864000.0)
    with pytest.raises(ValueError):
        interpolate_state(table, 2460010.5)


def test_pinned_table_rejects_unsorted_rows(tmp_path):
    rows = _rows()[::-1]
    with pytest.raises(ValueError):
        write_pinned_trajectory(tmp_path / "x.json", {}, rows)


def test_paper_record_validation(tmp_path):
    good = tmp_path / "rec.json"
    good.write_text(json.dumps({"name": "2026 XY1", "citation": "MPEC 2026",
                                "elements": {"e": 1.1}}))
    record = pin_object.load_paper_record(good)
    assert record["source"] == "MPEC 2026"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "No Source", "elements": {}}))
    with pytest.raises(ValueError):
        pin_object.load_paper_record(bad)


def test_pin_record_idempotent_checksum_and_source(tmp_path):
    out_dir = tmp_path / "pinned"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    record = {"name": "2026 XY1", "designation": "2026 XY1",
              "source": "unit test", "elements": {"e": 1.1}}
    first = pin_object.pin_record(record, out_dir, data_dir=data_dir)
    pin_object.pin_record(record, out_dir, data_dir=data_dir)
    checksums = (data_dir / "checksums.sha256").read_text().splitlines()
    assert len(checksums) == 1
    assert checksums[0].endswith(f"  {first.name}")
    sources = (data_dir / "SOURCES.md").read_text()
    assert sources.count(first.name) == 1
    assert json.loads(first.read_text())["name"] == "2026 XY1"


def test_pin_network_failure_writes_nothing(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no network in tests")

    monkeypatch.setattr(pin_object.urllib.request, "urlopen", boom)
    out_dir = tmp_path / "pinned"
    rc = pin_object.main(["--sbdb", "2026 XY1", "--out-dir", str(out_dir)])
    assert rc == 2
    assert not out_dir.exists() or not list(out_dir.iterdir())


def test_slugify():
    assert pin_object.slugify("2024 YR4") == "2024-yr4"
    assert pin_object.slugify("1P/Halley") == "1p-halley"
