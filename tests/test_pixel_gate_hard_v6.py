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
