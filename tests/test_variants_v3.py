"""Phase 2 tests: one-bake variant compiler logic."""

import copy

import pytest

from sim_core.variants import (
    plan_variant_renders,
    retime_cards,
    stride_indices,
    variant_package,
)

FIVE_CARDS = [
    {"id": "c1_hook", "preset": "hook_payoff_card", "u_start": 0.00, "u_end": 0.16,
     "headline": ["Earth rides inside four giant bubbles", "you never feel."]},
    {"id": "c2", "preset": "beat_card", "u_start": 0.20, "u_end": 0.35,
     "header": "1. THE HELIOSPHERE"},
    {"id": "c3", "preset": "beat_card", "u_start": 0.40, "u_end": 0.56,
     "header": "2. RADCLIFFE WAVE"},
    {"id": "c4", "preset": "beat_card", "u_start": 0.62, "u_end": 0.78,
     "header": "3. THE FERMI BUBBLES"},
    {"id": "c5_ref", "preset": "reference_end_card", "u_start": 0.82, "u_end": 0.98,
     "header": "YOUR COSMIC ADDRESS",
     "rows": [{"label": "Heliopause", "value": "121 AU"}],
     "takeaway": "COSMIC ADDRESS EPISODE 1"},
]

SPEC = {
    "slug": "our-cosmic-address-fermi-bubbles",
    "packaging": {"title": "50,000-Light-Year Bubbles Above Our Galaxy",
                  "topic_class": "superlative_scale", "is_news_peg": False},
    "hook_opening": {"mode": "payoff_frame_zero"},
    "loop": {"seamless": True},
    "hud": {"format": "five_cards_v1", "min_card_gap_sec": 1.5, "cards": FIVE_CARDS},
}


def test_retime_cards_ideal_times_at_60s():
    timed = retime_cards(FIVE_CARDS, 60.0)
    assert timed[0]["t_start"] == 0.0
    assert timed[0]["t_end"] == pytest.approx(9.6)
    assert timed[-1]["t_end"] == pytest.approx(58.8)
    for prev, nxt in zip(timed, timed[1:]):
        assert nxt["t_start"] - prev["t_end"] >= 1.5


def test_retime_cards_30s_keeps_min_hold_and_gap():
    timed = retime_cards(FIVE_CARDS, 30.0, min_hold_sec=2.0, min_gap_sec=1.5)
    for card in timed:
        assert card["hold_sec"] >= 2.0 - 1e-9
        assert 0.0 <= card["t_start"] < card["t_end"] <= 30.0
    for prev, nxt in zip(timed, timed[1:]):
        assert nxt["t_start"] - prev["t_end"] >= 1.5 - 1e-9


def test_retime_cards_short_hold_extends_into_gap():
    cards = [
        {"id": "a", "u_start": 0.0, "u_end": 0.02},
        {"id": "b", "u_start": 0.5, "u_end": 0.9},
    ]
    timed = retime_cards(cards, 30.0, min_hold_sec=2.0, min_gap_sec=1.5)
    assert timed[0]["hold_sec"] == pytest.approx(2.0)
    assert timed[1]["t_start"] == pytest.approx(15.0)


def test_retime_cards_tight_gap_shrinks_before_shifting_later_cards():
    cards = [
        {"id": "a", "u_start": 0.0, "u_end": 0.48},
        {"id": "b", "u_start": 0.50, "u_end": 0.98},
    ]
    timed = retime_cards(cards, 30.0, min_hold_sec=2.0, min_gap_sec=1.5)
    assert timed[1]["t_start"] - timed[0]["t_end"] == pytest.approx(1.5)
    assert timed[1]["t_end"] <= 30.0


def test_retime_cards_impossible_raises():
    with pytest.raises(ValueError):
        retime_cards(FIVE_CARDS, 10.0, min_hold_sec=2.0, min_gap_sec=1.5)


def test_retime_cards_rejects_overlap_and_bad_u():
    with pytest.raises(ValueError):
        retime_cards([{"u_start": 0.0, "u_end": 0.5},
                      {"u_start": 0.4, "u_end": 0.9}], 30.0)
    with pytest.raises(ValueError):
        retime_cards([{"u_start": 0.0, "u_end": 1.1}], 30.0)


def test_retime_cards_does_not_mutate_input():
    cards = copy.deepcopy(FIVE_CARDS)
    retime_cards(cards, 45.0)
    assert "t_start" not in cards[0]


def test_variant_package_fields_and_cues():
    pkg = variant_package(SPEC, 45.0)
    assert pkg["duration_sec"] == 45.0
    assert pkg["variant_id"] == "our-cosmic-address-fermi-bubbles-45s"
    assert len(pkg["cards_timed"]) == 5
    cues = pkg["edit_cues"]
    assert cues["t_hook_frame0"] == 0.0
    assert cues["t_loop_seam"] == 45.0
    assert cues["t_peak_swell"] == pkg["cards_timed"][-1]["t_start"]
    assert [c["id"] for c in cues["cards"]] == [c["id"] for c in FIVE_CARDS]
    tel = pkg["telemetry"]
    assert tel["hook_mode"] == "payoff_frame_zero"
    assert tel["title_chars"] == len(SPEC["packaging"]["title"])
    assert tel["topic_class"] == "superlative_scale"
    assert tel["loop_seamless"] is True
    assert tel["is_news_peg"] is False
    assert len(tel["card_word_counts"]) == 5
    assert tel["card_word_counts"][0] == 9


def test_variant_package_peak_swell_u_and_no_mutation():
    spec = copy.deepcopy(SPEC)
    spec["score"] = {"swell": {"peak_u": 0.64}}
    pkg = variant_package(spec, 60.0)
    assert pkg["edit_cues"]["t_peak_swell"] == pytest.approx(38.4)
    assert "t_start" not in spec["hud"]["cards"][0]


def test_stride_indices_60_to_30():
    idx = stride_indices(1800, 2)
    assert len(idx) == 900
    assert idx[:3] == [0, 2, 4]
    assert idx[-1] == 1798
    with pytest.raises(ValueError):
        stride_indices(0)
    with pytest.raises(ValueError):
        stride_indices(100, 1.5)


def test_plan_variant_renders_30_45_60():
    plan = plan_variant_renders([60, 30, 45], fps=30)
    by_dur = {e["duration_sec"]: e for e in plan["durations"]}
    assert by_dur[30.0]["method"] == "stride_2x"
    assert by_dur[30.0]["stride_from_sec"] == 60.0
    assert by_dur[45.0]["method"] == "native"
    assert by_dur[60.0]["method"] == "native"
    assert plan["total_native_frames"] == 1350 + 1800
    assert plan["total_output_frames"] == 900 + 1350 + 1800
    assert plan["cost_ratio_vs_longest"] == pytest.approx(1.75)


def test_plan_variant_renders_60_plus_30_costs_about_one_render():
    plan = plan_variant_renders([30, 60], fps=30)
    assert plan["native_durations"] == [60.0]
    assert plan["strided_durations"] == [30.0]
    assert plan["cost_ratio_vs_longest"] == pytest.approx(1.0)


def test_plan_variant_renders_rejects_bad_input():
    with pytest.raises(ValueError):
        plan_variant_renders([])
    with pytest.raises(ValueError):
        plan_variant_renders([30], fps=0)
