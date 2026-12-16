"""Rig v3 F1.1: five sparse timed cards."""

from hud_overlay.five_cards import (
    active_card,
    card_alpha,
    card_word_count,
    counter_text,
    render_card_image,
    validate_cards,
)


def good_cards():
    return [
        {
            "id": "c1_hook",
            "preset": "hook_payoff_card",
            "u_start": 0.0,
            "u_end": 0.16,
            "headline": ["A radio signal now takes", "24 hours to reach Voyager 1"],
            "counter_key": "light_time_hours",
            "counter_fmt": "{:.1f}",
            "counter_unit": "hours",
            "counter_label": "One way light time",
        },
        {
            "id": "c2",
            "preset": "beat_card",
            "u_start": 0.22,
            "u_end": 0.36,
            "header": "1. THE MOON",
            "rows": [{"label": "Signal time", "value": "1.3 s"}],
        },
        {
            "id": "c3",
            "preset": "beat_card",
            "u_start": 0.42,
            "u_end": 0.56,
            "header": "2. THE SUN",
            "rows": [{"label": "Signal time", "value": "8.3 min"}],
        },
        {
            "id": "c4",
            "preset": "beat_card",
            "u_start": 0.62,
            "u_end": 0.76,
            "header": "3. NEPTUNE",
            "rows": [{"label": "Signal time", "value": "4.1 hr"}],
        },
        {
            "id": "c5_ref",
            "preset": "reference_end_card",
            "u_start": 0.82,
            "u_end": 0.98,
            "header": "VOYAGER 1 TODAY",
            "rows": [
                {"label": "Distance", "truth_key": "distance_bkm", "fmt": "{:.2f}", "unit": "B km"},
                {"label": "One way light", "value": "24 hours"},
                {"label": "Speed", "value": "about 17 km/s"},
            ],
            "takeaway": "PLANET PROBES",
        },
    ]


def test_good_cards_pass():
    assert validate_cards(good_cards(), 45.0, min_gap_sec=1.5) == []


def test_exactly_five_cards():
    errors = validate_cards(good_cards()[:4], 45.0)
    assert len(errors) == 1 and "exactly 5" in errors[0]


def test_preset_order_enforced():
    cards = good_cards()
    cards[1]["preset"] = "reference_end_card"
    errors = validate_cards(cards, 45.0)
    assert any("beat_card" in e for e in errors)


def test_card_one_must_start_at_zero():
    cards = good_cards()
    cards[0]["u_start"] = 0.02
    errors = validate_cards(cards, 45.0)
    assert any("frame 0" in e for e in errors)


def test_beat_card_word_limit():
    cards = good_cards()
    cards[1]["header"] = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    assert card_word_count(cards[1]) > 14
    errors = validate_cards(cards, 45.0)
    assert any("words" in e for e in errors)


def test_reference_row_limit():
    cards = good_cards()
    cards[4]["rows"].append({"label": "Extra", "value": "1"})
    errors = validate_cards(cards, 45.0)
    assert any("rows" in e for e in errors)


def test_breathing_gap_enforced():
    cards = good_cards()
    cards[1]["u_start"] = 0.17  # 0.45s gap at 45s duration
    errors = validate_cards(cards, 45.0, min_gap_sec=1.5)
    assert any("breathing gap" in e for e in errors)


def test_overlap_rejected():
    cards = good_cards()
    cards[2]["u_start"] = 0.30
    errors = validate_cards(cards, 45.0)
    assert any("overlaps" in e for e in errors)


def test_card_one_alpha_one_at_frame_zero():
    cards = good_cards()
    assert card_alpha(cards[0], 0.0, 45.0) == 1.0
    assert card_alpha(cards[0], 3.0, 45.0) == 1.0
    assert card_alpha(cards[1], 0.0, 45.0) == 0.0


def test_alpha_fades_and_gap_is_empty():
    cards = good_cards()
    beat_start = cards[1]["u_start"] * 45.0
    assert 0.0 < card_alpha(cards[1], beat_start + 0.1, 45.0) < 1.0
    assert card_alpha(cards[1], beat_start + 2.0, 45.0) == 1.0
    gap_t = (cards[0]["u_end"] + cards[1]["u_start"]) / 2 * 45.0
    assert active_card(cards, gap_t, 45.0) is None
    assert active_card(cards, 0.0, 45.0)["id"] == "c1_hook"


def test_counter_text_from_truth():
    cards = good_cards()
    assert counter_text(cards[0], {"light_time_hours": 24.0}) == "24.0 hours"
    card = {"counter_key": "span", "counter_unit_key": "span_unit"}
    assert counter_text(card, {"span": 50000, "span_unit": "ly"}) == "50,000 ly"
    ranged = {"counter_key": "mass", "counter_unit": "billion Suns"}
    text = counter_text(ranged, {"mass": {"min": 40, "max": 66}})
    assert text == "about 40 to 66 billion Suns"


def test_render_each_preset():
    truth = {"light_time_hours": 24.0, "distance_bkm": 25.9}
    for card in good_cards():
        image = render_card_image(card, truth)
        assert image.mode == "RGBA"
        assert image.size == (1080, 1920)
        assert image.getchannel("A").getextrema()[1] > 0


def test_render_small_size():
    image = render_card_image(good_cards()[0], {"light_time_hours": 1.3}, size=(540, 960))
    assert image.size == (540, 960)
