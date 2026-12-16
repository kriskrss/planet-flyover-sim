"""Rig v4 Phases 7-8: analytics loop, covers, compilation, localize,
phrase captions."""
import json

import pytest
from PIL import Image

from hud_overlay.localize import (locale_variants, localize_cards,
                                  shaping_required)
from hud_overlay.phrase_captions import (load_phrases, place_caption,
                                         to_srt, validate_mode)
from tools.analytics_loop import join, outlier_multiples, verdicts
from tools.build_compilation import build, plan_compilation
from tools.export_covers import SAFE_Y, export_covers


def _ledger():
    rows = []
    for i, (slug, dur, peg) in enumerate([
            ("a", 45, True), ("b", 45, True), ("c", 60, True),
            ("d", 30, False), ("e", 30, False), ("f", 45, True)]):
        rows.append({"slug": slug, "variant_id": f"{dur}s",
                     "duration_sec": dur, "title": slug.upper(),
                     "is_news_peg": peg})
    return rows


def _metrics():
    # Same age (24h) cohort: views/day = views. Median = 1750.
    views = {"a": 9000, "b": 7000, "c": 1000, "d": 500, "e": 800, "f": 2500}
    return [{"slug": s, "views": v, "age_hours": 24,
             "stayed_to_watch_pct": 70, "skip_rate_pct": 40,
             "saves": v * 0.01, "subs": v * 0.004}
            for s, v in views.items()]


def test_analytics_join_multiples_verdicts():
    joined = outlier_multiples(join(_ledger(), _metrics()))
    assert len(joined) == 6
    by_slug = {r["slug"]: r for r in joined}
    assert by_slug["a"]["outlier_multiple"] == pytest.approx(9000 / 1750)
    assert by_slug["d"]["age_bucket"] == "24h"
    v = verdicts(joined)
    assert v["E1"]["status"] == "PASS"          # 70 > 65
    assert v["E2"]["status"] == "PASS"          # a, b pegs >= 3x
    assert v["E3"]["status"] == "PASS"          # 45s+ median beats 30s
    assert v["E4"]["status"] == "PASS"          # skip 40 < 45
    assert v["E5"]["status"] == "PASS"          # 10 saves/1K
    assert v["E6"]["status"] == "PASS"          # 4 subs/1K


def test_analytics_insufficient_cohort():
    joined = outlier_multiples(join(_ledger()[:2], _metrics()[:2]))
    assert verdicts(joined)["E1"]["status"] == "INSUFFICIENT"


def test_export_covers_safe_zone(tmp_path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (1080, 1920), (20, 30, 60)).save(frame)
    paths = export_covers(frame, "A signal now takes a day", tmp_path / "out")
    v = Image.open(paths["cover_9x16"])
    h = Image.open(paths["cover_16x9"])
    assert v.size == (1080, 1920) and h.size == (1920, 1080)
    # Claim pill pixels (near-black) only inside the grid-safe band.
    px = v.load()
    pill_rows = [y for y in range(1920)
                 if px[540, y][0] < 15 and px[540, y][1] < 15]
    assert pill_rows and min(pill_rows) >= SAFE_Y[0]
    assert max(pill_rows) <= SAFE_Y[1]


def test_compilation_plan_and_dry_run(tmp_path):
    eps = [{"slug": s, "master": f"{s}.mp4", "duration_sec": 45}
           for s in ("one", "two", "three")]
    plan = plan_compilation(eps)
    assert plan["total_sec"] == pytest.approx(45 * 3 + 2.4)
    assert len(plan["climax_timestamps_sec"]) == 3
    result = build(eps, tmp_path / "master.mp4")  # dry-run default
    assert result["executed"] is False
    assert not (tmp_path / "master.mp4").exists()
    with pytest.raises(ValueError):
        plan_compilation(eps[:2])
    with pytest.raises(ValueError):
        plan_compilation([dict(e, duration_sec=10) for e in eps])


CARDS = [{"id": "c1", "header": "VOYAGER 1",
          "headline": ["A signal takes 24 hours"],
          "rows": [{"label": "Distance", "value": "173.14 AU"}],
          "takeaway": "Still calling home"}]


def test_localize_parity_and_shaping():
    hi = {"c1": {"header": "वॉयेजर 1",
                 "headline": "संकेत को 24 घंटे लगते हैं",
                 "row:Distance": "दूरी"}}
    cards = localize_cards(CARDS, "hi", hi)
    assert cards[0]["rows"][0]["value"] == "173.14 AU"
    assert cards[0]["rows"][0]["label"] == "दूरी"
    assert "takeaway" in cards[0]["untranslated_fields"]
    assert shaping_required("ब्रह्मांड") is True
    with pytest.raises(ValueError):  # number changed in translation
        localize_cards(CARDS, "te",
                       {"c1": {"headline": "సంకేతం 25 గంటలు"}})
    variants = locale_variants({"hud": {"cards": CARDS}}, {"hi": hi})
    assert set(variants) == {"hi", "te"}


def test_phrase_captions(tmp_path):
    with pytest.raises(ValueError):
        validate_mode("silent_sim")
    validate_mode("narrated_sim")
    sidecar = tmp_path / "phrases.json"
    sidecar.write_text(json.dumps(
        [{"start_sec": 1.0, "end_sec": 3.5, "text": "Voyager is far away"}]))
    phrases = load_phrases(sidecar)
    assert "00:00:01,000 --> 00:00:03,500" in to_srt(phrases)
    # No cards: reserved band. Card over band: caption shifts above it.
    assert place_caption([])[3] == 1460
    shifted = place_caption([(64, 1300, 944, 1500)])
    assert shifted is not None and shifted[3] <= 1300
    # Card wall to the safe top: no slot, phrase dropped.
    assert place_caption([(64, 180, 944, 1540)]) is None
    long_sidecar = tmp_path / "long.json"
    long_sidecar.write_text(json.dumps(
        [{"start_sec": 0, "end_sec": 1, "text": "x" * 43}]))
    with pytest.raises(ValueError):
        load_phrases(long_sidecar)
