"""All numbers here are made up."""
import csv
import random

import pytest

from tools import results_report as rr


def sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rr.COLUMNS)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"platform": "instagram", "film": f"F{i}", "kind": "simulation", "hours_since_post": 72, "views": 100, **r})
    return path


def made(tmp_path, rows):
    data, wrong = rr.read(sheet(tmp_path / "r.csv", rows))
    return rr.report(data, wrong), wrong


def test_numbers_as_people_write_them():
    assert [rr.number(x) for x in ("1,234", "1.2K", "45%", "2m", "0")] == [1234, 1200, 45, 2e6, 0]
    assert rr.number("not available") is None and rr.number("") is None
    with pytest.raises(ValueError):
        rr.number("about 300")


def test_clear_winner_needs_three_on_each_side(tmp_path):
    two = [{"kind": "flyover", "views": 50}] * 2 + [{"views": 900}] * 5
    assert "Nothing for certain" in made(tmp_path, two)[0]
    text, _ = made(tmp_path, [{"kind": "flyover", "views": 50 + i} for i in range(5)] + [{"views": 900 + i} for i in range(5)])
    assert "simulation: **Clearly better**" in text and "| flyover | 5 | 52 |" in text and text.count("- Kind,") == 1


def test_small_gap_is_not_a_win(tmp_path):
    rows = [{"kind": "flyover", "views": 100 + i} for i in range(5)] + [{"views": 110 + i} for i in range(5)]
    assert "Nothing for certain" in made(tmp_path, rows)[0]


def test_luck_rarely_looks_like_a_winner():
    rng, wins = random.Random(3), 0
    for _ in range(300):
        rows = [{"views": rng.lognormvariate(7, 1), "kind": k, "reel": i, "shares": None, "follows": None,
                 "avg_watch_s": None, "length_s": None} for i, k in enumerate("aaabbbcccddd")]
        wins += any(g.get("won") for g in rr.compare(rows, lambda r: r["kind"]))
    assert wins / 300 < 0.11


def test_only_the_same_age_is_compared(tmp_path):
    rows = [{"film": "A", "hours_since_post": h, "views": v} for h, v in ((25, 10), (71, 20), (80, 30), (170, 40), (400, 50))]
    data, _ = rr.read(sheet(tmp_path / "r.csv", rows))
    assert [[r["views"] for r in rr.at_age(data, a)] for a in rr.AGES] == [[10], [20], [40]]


def test_platforms_stay_apart(tmp_path):
    text, _ = made(tmp_path, [{"views": 5000}, {"platform": "YouTube", "views": 7}])
    assert "## Instagram" in text and "## Youtube" in text and "5,007" not in text


def test_same_reels_in_two_groups_get_a_warning(tmp_path):
    rows = [{"kind": "flyover", "length_s": 10, "views": 50 + i} for i in range(5)] + [{"length_s": 34, "views": 900 + i} for i in range(5)]
    assert "can't tell which one" in made(tmp_path, rows)[0]


def test_bad_rows_are_reported_not_guessed(tmp_path):
    rows = [{"views": "lots"}, {"skip_rate_pct": 140}, {"kind": "sim"},
            {"film": "B", "hours_since_post": 24, "views": 500}, {"film": "B", "views": 400}, {"film": "B", "views": 400},
            {"posted_at": "2026-12-26 20:00", "checked_at": "2026-12-27 21:00", "hours_since_post": 72}]
    text, wrong = made(tmp_path, rows)
    for part in ("not a number", "over 100", 'kind is "sim"', "views go down", "in the file twice", "the two dates say 25"):
        assert any(part in w for w in wrong), part
    assert "For Muse to look at" in text


def test_a_comma_without_quotes_is_caught(tmp_path):
    p = sheet(tmp_path / "r.csv", [{}])
    p.write_text(p.read_text().rstrip() + ",extra\n")
    data, wrong = rr.read(p)
    assert data == [] and "too many cells" in wrong[0]


def test_missed_check_is_named(tmp_path):
    assert "no 24 hours check" in made(tmp_path, [{"film": "A", "hours_since_post": 170}])[0]


def test_empty_sheet(tmp_path):
    assert "No numbers yet" in made(tmp_path, [])[0]
