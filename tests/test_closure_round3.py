"""Closure round 3: Spark narrow blockers.

Summary-path wiring, analytics cohort n, Kerr signed spin, phrase
caption HUD box, Euclidean B2 slew, card notes, phantom fields,
hook sparse-anchor interpolation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_analytics_e2_cohort_not_inflated() -> None:
    from tools.analytics_loop import verdicts

    rows = [{"is_news_peg": True, "outlier_multiple": 4.0}]
    got = verdicts(rows)["E2"]
    assert got["n"] == 1
    assert got["status"] == "INSUFFICIENT"


def test_kerr_negative_spin_prograde_magnitude() -> None:
    from sim_core import kerr

    assert kerr.isco_rg(-0.6) == pytest.approx(kerr.isco_rg(0.6))
    assert kerr.isco_rg(-0.6, prograde=False) == pytest.approx(
        kerr.isco_rg(0.6, prograde=False))
    assert kerr.photon_orbit_rg(-0.6) == pytest.approx(
        kerr.photon_orbit_rg(0.6))
    assert kerr.critical_impact_rg(-0.6) == pytest.approx(
        -kerr.critical_impact_rg(0.6))
    assert kerr.critical_impact_rg(-0.6, prograde=False) == \
        pytest.approx(-kerr.critical_impact_rg(0.6, prograde=False))


def test_score_gen_summary_path_wins(tmp_path) -> None:
    from audio_kit.score_gen import _read_truth_events

    spec = tmp_path / "spec.yaml"
    spec.write_text("slug: x\n")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "truth_summary.json").write_text(
        json.dumps({"events": [9.0]}))
    variant = tmp_path / "out" / "30s"
    variant.mkdir()
    (variant / "truth_summary.json").write_text(
        json.dumps({"events": [{"t_sec": 1.5}]}))
    assert _read_truth_events(
        spec, variant / "truth_summary.json") == [1.5]
    assert _read_truth_events(spec, None, variant) == [1.5]
    with pytest.raises(FileNotFoundError):
        _read_truth_events(spec, tmp_path / "missing.json")


def test_phrase_caption_canonical_box() -> None:
    from hud_overlay.hud_boxes import (
        phrase_caption_box, resolve_frame_hud_boxes)
    from sim_core.spec_schema import load_spec

    box = phrase_caption_box()
    assert box is not None
    assert box[0] >= 64 and box[1] >= 180 and box[2] <= 1016
    spec = load_spec(
        REPO / "films/jupiter-moons-laplace-resonance/spec.yaml")
    boxes = resolve_frame_hud_boxes(spec, phrase_active=True)
    assert "phrase_caption" in boxes


def test_card_notes_drawn_and_boxed() -> None:
    from hud_overlay.five_cards import card_box, render_card_image

    card = {"preset": "reference_end_card", "header": "Ref",
            "rows": [{"label": "A", "value": "1"}],
            "notes": ["A note that must not vanish."],
            "takeaway": "Done"}
    plain = dict(card, notes=[])
    assert card_box(card, {})[3] - card_box(card, {})[1] > \
        card_box(plain, {})[3] - card_box(plain, {})[1] + 30
    img = render_card_image(card, {})
    assert img.getbbox() is not None


def test_phantom_look_fields_rejected() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(Exception):
        LookSpec(phase6_builder="morphology.build_black_hole")
    with pytest.raises(Exception):
        LookSpec(phase6_field_width_end_rs=5.6)


def test_hook_sparse_anchor_interpolates_first_second(tmp_path) -> None:
    from tools.hook_report import build_hook_report
    spec_path = REPO / "films/jupiter-moons-laplace-resonance/spec.yaml"
    anchors = {"width": 1080, "height": 1920, "frames": [
        {"t_sec": 0.0, "anchors": {"Io": {
            "u": 500.0, "v": 900.0, "r_px": 40.0, "z_cam": 1.0,
            "in_frame": True}}},
        {"t_sec": 15.0, "anchors": {"Io": {
            "u": 650.0, "v": 900.0, "r_px": 40.0, "z_cam": 1.0,
            "in_frame": True}}},
    ]}
    (tmp_path / "screen_anchors.json").write_text(json.dumps(anchors))
    report = build_hook_report(spec_path, tmp_path)
    # 150 px over 15 s interpolates to 10 px in the first second,
    # not a 15-second average reported as first-second motion.
    motion = report["frame0"]["first_second_motion_px_per_sec"]
    assert motion is not None
    assert float(motion) == pytest.approx(10.0, abs=1.0)
