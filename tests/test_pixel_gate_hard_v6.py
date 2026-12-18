"""Gate C2 hard ceiling (Spark BLOCKED finding 1, Dec 16 2026).

A provisional 0.60 hard ceiling passed a 0.55 staircase. The
ceiling is 0.02 hard, caller-stricter values are enforced, and
unmeasurable contrast/banding is an error, never a silent pass.
Calibration: staircase decoded 0.78..0.81, TPDF-dithered dark
glow decoded 0.000..0.002 at crf 16 aq (see verify_pixel_gate).
"""
from __future__ import annotations

from pathlib import Path

from verify.verify_pixel_gate import (
    HARD_BANDING, MAX_BANDING, _apply_pixel_depth)


def _run(depth, cards=None, max_banding=None):
    metrics = {"depth": depth}
    errors, warnings = [], []
    # _apply_pixel_depth recomputes depth via pixel_depth_metrics;
    # monkeypatch by calling the inner logic through a stub path is
    # overkill: instead patch module function temporarily.
    import verify.verify_pixel_gate as gate

    orig = gate.pixel_depth_metrics
    gate.pixel_depth_metrics = lambda *a, **k: depth
    try:
        _apply_pixel_depth(Path("x.mp4"), 45.0, [], metrics, errors,
                           warnings, None, None, max_banding, None,
                           cards=cards)
    finally:
        gate.pixel_depth_metrics = orig
    return errors, warnings


def _depth(banding, frames=None, contrast_rows=None):
    return {"contrast": 9.0, "banding": banding, "ssim": None,
            "card_contrast": contrast_rows or [],
            "banding_frames": frames if frames is not None else
            [{"card": 1, "at_sec": 1.0, "score": banding,
              "tiles": 10, "dark_px": 1000}],
            "contrast_source": "card_boxes_wcag"}


def test_hard_ceiling_is_approved_value():
    assert HARD_BANDING == MAX_BANDING == 0.02


def test_staircase_score_fails_hard():
    errors, _ = _run(_depth(0.55),
                     cards=[{"id": "c1"}],
                     )
    assert any("banding" in e and "ceiling" in e for e in errors)


def test_dithered_score_passes():
    rows = [{"card": 1, "at_sec": 1.0, "contrast": 9.0}]
    errors, _ = _run(_depth(0.002, contrast_rows=rows),
                     cards=[{"id": "c1"}])
    assert not [e for e in errors if "banding" in e]


def test_caller_stricter_ceiling_enforced():
    rows = [{"card": 1, "at_sec": 1.0, "contrast": 9.0}]
    errors, _ = _run(_depth(0.01, contrast_rows=rows),
                     cards=[{"id": "c1"}], max_banding=0.005)
    assert any("banding" in e for e in errors)


def test_unmeasurable_banding_no_frames_is_error():
    rows = [{"card": 1, "at_sec": 1.0, "contrast": 9.0}]
    errors, _ = _run(_depth(None, frames=[], contrast_rows=rows),
                     cards=[{"id": "c1"}])
    assert any("banding unmeasurable" in e for e in errors)


def test_flat_field_banding_warns_named_not_silent():
    rows = [{"card": 1, "at_sec": 1.0, "contrast": 9.0}]
    frames = [{"card": 1, "at_sec": 1.0, "score": None,
               "tiles": 0, "dark_px": 0}]
    errors, warnings = _run(_depth(None, frames=frames,
                                   contrast_rows=rows),
                            cards=[{"id": "c1"}])
    assert not [e for e in errors if "banding" in e]
    assert any("not scored" in w for w in warnings)


def test_no_decoded_card_frames_contrast_is_error():
    errors, _ = _run(_depth(0.0, contrast_rows=[]),
                     cards=[{"id": "c1"}])
    assert any("contrast unmeasurable" in e for e in errors)


def test_preview_stamp_must_match_spec_for_ssim(tmp_path):
    """Older-cut preview must not feed SSIM (Voyager 0.7137)."""
    import json

    from PIL import Image

    from hud_overlay.composite import write_preview_stamp
    from verify.verify_pixel_gate import resolve_preview_frame

    spec = tmp_path / "spec.yaml"
    spec.write_text("slug: x\n", encoding="utf-8")
    out = tmp_path / "out"
    comp = out / "preview_comp"
    comp.mkdir(parents=True)
    Image.new("RGB", (108, 192)).save(comp / "frame_0675.png")

    # No stamp: stale error, no SSIM input.
    path, reason = resolve_preview_frame(out, spec, 45.0, 30)
    assert path is None and "no stamp" in reason

    # Stamp for this spec: resolves the mid frame.
    write_preview_stamp(out, spec, None, "build")
    path, reason = resolve_preview_frame(out, spec, 45.0, 30)
    assert reason is None and path.name == "frame_0675.png"

    # Spec changes after preview: stale again.
    spec.write_text("slug: y\n", encoding="utf-8")
    path, reason = resolve_preview_frame(out, spec, 45.0, 30)
    assert path is None and "older cut" in reason

    # Explicit stale flag wins.
    report = json.loads((comp / "preview_report.json").read_text())
    report["stale"] = True
    report["reason"] = "bake hash changed"
    (comp / "preview_report.json").write_text(json.dumps(report))
    path, reason = resolve_preview_frame(out, spec, 45.0, 30)
    assert path is None and "bake hash" in reason


def test_counter_card_box_excludes_pill_from_banding(tmp_path):
    """Counter truth missing from summary must not truncate card box.

    The placeholder lives in five_cards.resolved_card_box, the
    single source pixel depth, visual craft, B2 and composite
    all read; pixel_depth_metrics must route through it with the
    sparkline declaration.
    """
    from hud_overlay.five_cards import card_box, resolved_card_box
    from verify.verify_pixel_gate import pixel_depth_metrics
    import inspect
    src = inspect.getsource(pixel_depth_metrics)
    assert "resolved_card_box" in src and "sparkline=sparkline" in src
    card = {"id": "c1", "preset": "hook_payoff_card",
            "headline": ["Hero does a thing"],
            "counter_key": "live_counter", "counter_label": "COUNT",
            "counter_fmt": "{:.0f}"}
    grown = resolved_card_box(card, {})
    plain = card_box(card, {})
    assert grown[3] - grown[1] > plain[3] - plain[1]
