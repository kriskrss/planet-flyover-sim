"""Closure round 8: Spark blockers at e1c159a.

Gates excluded static HUD boxes at every sampled time: the
Lissajous panel before its fade-in, and a phrase band that is
not the per-frame drawn pill. Exclusion is now drawn-at-time.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JUPITER = REPO / "films/jupiter-moons-laplace-resonance/spec.yaml"


def _jupiter():
    from sim_core.spec_schema import load_spec

    return load_spec(JUPITER)


def test_lissajous_excluded_only_when_drawn() -> None:
    from hud_overlay.hud_boxes import (
        drawn_hud_boxes_at, lissajous_alpha_at)

    spec = _jupiter()  # fade 25-32 s, draw threshold alpha 0.01
    assert lissajous_alpha_at(spec, 0.0) == 0.0
    assert lissajous_alpha_at(spec, 22.5) == 0.0
    assert lissajous_alpha_at(spec, 32.0) == 1.0
    for t in (0.0, 22.5):
        assert "lissajous" not in drawn_hud_boxes_at(spec, t), t
    drawn = drawn_hud_boxes_at(spec, 36.0)
    assert drawn["lissajous"] == (550.0, 423.0, 890.0, 1067.0)


def test_visual_craft_exclude_follows_drawn_timing() -> None:
    from verify.verify_visual_craft import _hud_exclude_boxes

    per_time, _ = _hud_exclude_boxes(
        JUPITER, (1080, 1920), times=[0.0, 22.5, 36.0])
    panel = (550.0, 423.0, 890.0, 1067.0)
    assert panel not in per_time[0]
    assert panel not in per_time[1]
    assert panel in per_time[2]


def test_phrase_exclusion_is_drawn_pill_not_static_band() -> None:
    from hud_overlay.hud_boxes import (
        drawn_hud_boxes_at, resolve_frame_hud_boxes)

    spec = _jupiter()
    phrases = [{"start_sec": 0.0, "end_sec": 45.0, "text": "x"}]
    static = resolve_frame_hud_boxes(spec, phrase_active=True)
    # Card 2 active around t=12.8: drawn pill dodges the card,
    # static band does not. Exclusion must equal the drawn pill.
    drawn = drawn_hud_boxes_at(spec, 12.8, phrases=phrases)
    assert "phrase_caption" in drawn
    assert drawn["phrase_caption"] != static["phrase_caption"]
    assert drawn["phrase_caption"][1] < static["phrase_caption"][1]
    # No active phrase: no exclusion at all.
    assert "phrase_caption" not in drawn_hud_boxes_at(
        spec, 12.8, phrases=[{"start_sec": 40.0, "end_sec": 44.0,
                              "text": "x"}])
    assert "phrase_caption" not in drawn_hud_boxes_at(spec, 12.8)
    # Static resolver no longer invents a phrase box for
    # narrated mode without an active phrase.
    assert "phrase_caption" not in resolve_frame_hud_boxes(spec)
