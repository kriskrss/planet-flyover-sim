"""Regression tests for Rig v3 review findings 4-9 and 11 (interim)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from PIL import Image

from blender_kit.curve_math import fov_image_path, validate_fov_frame
from hud_overlay.five_cards import card_box, validate_card_truth
from tools.build_variant import retime_spec
from tools.run_slate_variants import plan_slate, run_slate
from verify.verify_claims import main as claims_main
from verify.verify_hook_and_loop import check_hook

REPO = Path(__file__).resolve().parent.parent

FRAME0 = {
    "hero_px": 120,
    "trails": True,
    "trail_span_frac": 0.3,
    "card1_alpha": 1.0,
    "first_second_motion_px_per_sec": 40.0,
}


def test_hook_counter_optional_unless_declared():
    assert check_hook(dict(FRAME0)) == []
    assert check_hook({**FRAME0, "counter_text": "  "}) != []
    assert check_hook({**FRAME0, "counter_text": "24.0 hours"}) == []


def test_card_box_caps_wide_card_and_shrinks_font_to_fit():
    # a8afd87 capped the pill at the 890 safe right edge and shrank
    # the font, but the 0.5 font_scale floor left this card's value
    # drawn from x=0 while card_box reported 64..890: Gate B2
    # measured a box the render did not draw. The shrink now has
    # no floor, so the drawn text truly fits the capped pill.
    from hud_overlay.five_cards import _card_layout, render_card_image

    card = {
        "preset": "reference_end_card",
        "header": "REF",
        "rows": [{"label": "Distance", "value": "X" * 80}],
        "takeaway": "",
    }
    x0, y0, x1, y1 = card_box(card, {})
    # Reported box ends at the 890 safe edge, pill outline ink
    # included (the cap reserves that 1px).
    assert (x0, x1) == (64.0, 890.0)
    lay = _card_layout(card, {})
    assert lay["font_scale"] < 0.5  # shrunk past the old floor
    # Drawn ink stays inside the reported box, no slack: getbbox
    # right/bottom are exclusive, the box carries the outline px.
    ink = render_card_image(card, {}).getchannel("A").getbbox()
    assert ink[0] >= x0 and ink[2] <= x1, ink
    assert ink[1] >= y0 and ink[3] <= y1, ink


def test_card_box_reports_drawn_overflow_past_font_minimum():
    # A card too wide to shrink into the pill (10px font minimum)
    # reports its true drawn extent, so Gate B2's safe-zone check
    # can still fail it instead of passing a clamped box.
    card = {
        "preset": "reference_end_card",
        "header": "REF",
        "rows": [{"label": "Distance", "value": "X" * 400}],
        "takeaway": "",
    }
    x0, _y0, x1, _y1 = card_box(card, {})
    assert x1 == 890.0  # pill still capped, outline included
    assert x0 < 64.0  # value ink spills left of the pill
    assert x1 - x0 > 890.0 - 64.0


def test_card_box_contains_ink_for_wide_hook_and_beat_cards():
    # Same ink-inside-box contract on the other two presets: a
    # wide hook shrinks to the 1016 upper edge, a wide beat card
    # reports its drawn span past the pill instead of hiding it.
    from hud_overlay.five_cards import render_card_image

    for card in (
        {"preset": "hook_payoff_card", "headline": ["W" * 60],
         "counter_label": "L" * 80, "counter_value": 123456789},
        {"preset": "beat_card", "header": "H" * 120,
         "rows": [{"label": "L" * 60, "value": "V" * 60}]},
    ):
        x0, y0, x1, y1 = card_box(card, {})
        ink = render_card_image(card, {}).getchannel("A").getbbox()
        assert ink[0] >= x0 and ink[2] <= x1, (card["preset"], ink, x0, x1)
        assert ink[1] >= y0 and ink[3] <= y1, (card["preset"], ink, y0, y1)


def test_validate_card_truth_raises_on_missing_key():
    cards = [{"id": "c1", "counter_key": "nope", "rows": [{"label": "D", "truth_key": "gone"}]}]
    with pytest.raises(ValueError, match="unresolved"):
        validate_card_truth(cards, {"other": 1})
    validate_card_truth(cards, {"nope": 1, "gone": 2})


def test_claims_gate_fails_empty_claims_on_v3(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "schema_version: 3\npackaging:\n  title: A Signal Now Takes a Day to Reach Voyager\n  claims: []\n"
    )
    truth = tmp_path / "truth.json"
    truth.write_text("{}")
    assert claims_main([str(spec), str(truth)]) == 1


def test_fov_image_path_canonical_and_alias():
    base = {"agency": "NASA", "instrument": "JWST", "credit": "NASA", "fov_deg": 0.013}
    assert validate_fov_frame({**base, "image_path": "a.png"})
    assert fov_image_path({**base, "image": "b.png"}) == "b.png"
    with pytest.raises(ValueError, match="image_path"):
        validate_fov_frame(base)


def test_retime_spec_scales_times_and_keeps_u():
    spec = {
        "duration_sec": 45.0,
        "camera": {"keyframes": [{"t_sec": 0.0}, {"t_sec": 45.0}]},
        "timeline": {"clock_schedule": [{"t_sec": 45.0}]},
        "epoch": {"clock_schedule": [{"t_sec": 45.0}]},
        "hud": {"format": "five_cards_v1", "min_card_gap_sec": 1.8, "cards": [
            {"id": "c1", "u_start": 0.0, "u_end": 0.16},
            {"id": "c2", "u_start": 0.21, "u_end": 0.36},
            {"id": "c3", "u_start": 0.41, "u_end": 0.56},
            {"id": "c4", "u_start": 0.61, "u_end": 0.76},
            {"id": "c5", "u_start": 0.82, "u_end": 0.98},
        ]},
    }
    out = retime_spec(spec, 30.0)
    assert out["duration_sec"] == 30.0
    assert out["camera"]["keyframes"][-1]["t_sec"] == 30.0
    assert out["epoch"]["clock_schedule"][-1]["t_sec"] == 30.0
    gaps = [
        (out["hud"]["cards"][i + 1]["u_start"] - out["hud"]["cards"][i]["u_end"]) * 30.0
        for i in range(4)
    ]
    assert all(g >= 1.8 - 1e-9 for g in gaps)


def test_slate_telemetry_failure_fails_film(tmp_path):
    plan = plan_slate([{"slug": "dart-dimorphos-loop-v3", "variants": [30, 45]}], jobs=1)
    for dur in (30, 45):
        master = (tmp_path / "films/dart-dimorphos-loop-v3/out"
                  / f"{dur}s/master.mp4")
        master.parent.mkdir(parents=True, exist_ok=True)
        master.write_bytes(b"fake-master")

    def boom(row):
        raise RuntimeError("ledger down")

    report = run_slate(
        plan,
        runner=lambda command, cwd=None: argparse.Namespace(returncode=0),
        telemetry=boom,
        repo_root=tmp_path,
    )
    assert report["ok"] is False
    assert report["films"][0]["status"] == "failed"
    assert "ledger down" in report["films"][0]["telemetry"]


def test_slate_telemetry_per_variant_duration(tmp_path):
    plan = plan_slate([{"slug": "dart-dimorphos-loop-v3", "variants": [30, 45]}], jobs=1)
    # Passing variants need masters on disk; a missing master fails
    # the film instead of logging a null sha.
    for dur in (30, 45):
        master = (tmp_path / "films/dart-dimorphos-loop-v3/out"
                  / f"{dur}s/master.mp4")
        master.parent.mkdir(parents=True, exist_ok=True)
        master.write_bytes(b"fake-master")
    rows = []
    report = run_slate(
        plan,
        runner=lambda command, cwd=None: argparse.Namespace(returncode=0),
        telemetry=lambda row: rows.append(row) or "ok",
        repo_root=tmp_path,
    )
    assert report["ok"] is True
    assert [r["duration_sec"] for r in rows] == [30.0, 45.0]
    assert all(r["master_sha256"] for r in rows)


def test_composite_frame_count_mismatch_raises(tmp_path):
    from hud_overlay.composite import _composite_five_cards
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/voyager-light-day-v3/spec.yaml")
    frames = tmp_path / "frames_3d"
    frames.mkdir()
    for i in range(2):
        Image.new("RGB", (64, 64)).save(frames / f"frame_{i:04d}.png")
    (tmp_path / "truth_summary.json").write_text(json.dumps({"voyager_1_dist_au": 173.14}))
    import numpy as np
    np.savez(tmp_path / "truth_frames.npz",
             actor_main_dist_au=np.full((2, 3), 173.14))
    args = argparse.Namespace(out=tmp_path, preview=False, audio=None, force=False)
    with pytest.raises(ValueError, match="frame count mismatch"):
        _composite_five_cards(args, spec)


def test_visibility_checks_v3_frames(tmp_path):
    from sim_core.bake import bake_film
    from verify.verify_visibility import verify_visibility

    spec_path = REPO / "films/dart-dimorphos-loop-v3/spec.yaml"
    bake_film(spec_path, tmp_path)
    res = verify_visibility(tmp_path, spec_path)
    assert res.metrics["frames_checked"] > 0
    assert res.passed, res.errors[:3]
