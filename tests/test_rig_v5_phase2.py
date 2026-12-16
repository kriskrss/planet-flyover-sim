"""Rig v5 Phase 2: close the v3 truth and preview debt."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def test_catalogue_consistency_gate_passes_and_catches_corruption():
    from tools.check_catalogue_consistency import check

    cosmic = json.loads((REPO / "data/cosmic_structures_pinned.json").read_text())
    ladders = json.loads((REPO / "data/scale_ladders_pinned.json").read_text())
    assert check(cosmic, ladders) == []
    bad = json.loads(json.dumps(ladders))
    for r in bad["galaxies"]:
        if r["name"] == "M87":
            r["diameter_ly"] = 999999.0
    assert check(cosmic, bad)


def test_catalogue_single_values():
    cosmic = json.loads((REPO / "data/cosmic_structures_pinned.json").read_text())
    ladders = json.loads((REPO / "data/scale_ladders_pinned.json").read_text())
    local = {r["name"]: r for r in cosmic["local_group"]}
    gal = {r["name"]: r for r in ladders["galaxies"]}
    assert local["SMC"]["diameter_ly"] == gal["Small Magellanic Cloud"]["diameter_ly"] == 18900.0
    assert local["Fornax"]["diameter_ly"] == gal["Fornax dwarf spheroidal"]["diameter_ly"] == 4600.0
    assert local["M87"]["diameter_ly"] == gal["M87"]["diameter_ly"] == 132000.0
    rng = cosmic["structures"]["heliosphere"]["termination_shock_au"]
    assert rng["min"] <= 83.7 <= rng["max"]


def test_stale_preview_guard(tmp_path: Path):
    from hud_overlay.composite import preview_stale_reason

    out = tmp_path / "out"
    prev = out / "preview_3d"
    prev.mkdir(parents=True)
    truth = out / "truth_frames.npz"
    truth.write_bytes(b"bake-one")
    (prev / "frame_0000.png").write_bytes(b"png")
    # No stamp, frames newer than truth: fresh.
    assert preview_stale_reason(out, truth) is None
    # Stamp for another bake: stale.
    import hashlib

    (prev / "bake_hash.json").write_text(json.dumps({
        "truth_frames_sha256": hashlib.sha256(b"other").hexdigest(),
        "num_frames": 10, "preview_frames": 1}))
    assert "hash changed" in (preview_stale_reason(out, truth) or "")
    # Stamp for this bake: fresh again.
    (prev / "bake_hash.json").write_text(json.dumps({
        "truth_frames_sha256": hashlib.sha256(b"bake-one").hexdigest(),
        "num_frames": 10, "preview_frames": 1}))
    assert preview_stale_reason(out, truth) is None


def test_b2_measures_label_and_pin_boxes():
    from hud_overlay.five_cards import label_and_pin_boxes

    frame = {"anchors": {
        "Earth": {"u": 0.5, "v": 0.5, "z_cam": 1.0, "in_frame": True, "r_px": 40.0},
        "Mars": {"u": 0.3, "v": 0.4, "z_cam": 1.0, "in_frame": True, "r_px": 20.0},
    }}
    boxes = label_and_pin_boxes(frame, home_pin={"enabled": True, "target": "earth"})
    kinds = {b[4] for b in boxes}
    assert "pin" in kinds and "label" in kinds
    for (x0, y0, x1, y1, kind, label) in boxes:
        assert 64 <= x0 and y0 >= 180 - 1 and y1 <= 1540 + 1


def test_radii_single_source():
    from sim_core.scale_maps import scale_journey_radii

    runner = Path(REPO / "blender_kit/scene_runner.py").read_text()
    bake = Path(REPO / "sim_core/composable_bake.py").read_text()
    assert "scale_journey_radii" in bake
    assert 'actor.get("radii"' in runner
    radii = scale_journey_radii([220.0, 4600.0, 100000.0])
    assert radii[0] == pytest.approx(1.5) and radii[-1] == pytest.approx(11.0)


def test_inner_scale_has_readers():
    from sim_core.scale_maps import solar_system_log_v1

    pos = np.array([[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    a = solar_system_log_v1(pos, inner_scale=3.0)
    b = solar_system_log_v1(pos, inner_scale=4.0)
    assert not np.allclose(a["scene_xyz"], b["scene_xyz"])
    spec_src = (REPO / "sim_core/spec_schema.py").read_text()
    assert "inner_scale is read, not dead" in spec_src


def test_range_midpoint_hard_fail():
    from verify.verify_claims import check_packaging

    truth = {"ts": {"min": 83.7, "max": 94.0}}
    mid = (83.7 + 94.0) / 2.0
    pack = {"title": "A Fine Title For Testing Claims",
            "claims": [{"label": "shock about here", "truth_key": "ts",
                        "expected": mid, "text": "about the shock"}]}
    errors, _ = check_packaging(pack, truth)
    assert any("exact midpoint" in e for e in errors)
    pack["claims"][0]["text"] = "range midpoint about here"
    errors2, _ = check_packaging(pack, truth)
    assert not any("exact midpoint" in e for e in errors2)


def test_horizons_vector_parser_roundtrip(tmp_path: Path):
    from sim_core.trajectory import interpolate_state, load_pinned_trajectory, write_pinned_trajectory
    from tools.pin_object import parse_horizons_vectors

    text = ("header\n$$SOE\n"
            "2460000.5, A.D. 2023-Jan-01 00:00:00.0000, 1.0e8, 2.0e7, 3.0e6, 10.0, 20.0, 30.0, 0.1, 1.0, 1.0\n"
            "2460001.5, A.D. 2023-Jan-02 00:00:00.0000, 1.1e8, 2.1e7, 3.1e6, 11.0, 21.0, 31.0, 0.1, 1.0, 1.0\n"
            "$$EOE\n")
    rows = parse_horizons_vectors(text)
    assert len(rows) == 2 and rows[0]["pos_km"] == [1.0e8, 2.0e7, 3.0e6]
    out = write_pinned_trajectory(tmp_path / "vec.json", {"source": "test"}, rows)
    table = load_pinned_trajectory(out)
    pos, vel = interpolate_state(table, 2460000.5)
    assert np.allclose(pos, rows[0]["pos_km"]) and np.allclose(vel, rows[0]["vel_kms"])
