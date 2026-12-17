"""Rig v6 Phase 5 part C: analytics-nominated legacy re-cuts (D10).

Two proof re-cuts only, no bulk migration. The nomination engine in
tools/analytics_loop.py ranks measured same-age cohorts and returns
INSUFFICIENT instead of padding; tools/recut_nominations.py joins a
metrics pull onto legacy candidates. The two proof specs are the
films that engine nominates on the Dec 10, 2026 Instagram pull
(halley-turns-around 1.50x, same-stars-every-night 1.48x, mature 7d
cohort n=24); that pull lives outside this repo, so these tests pin
the documented basis in SCRIPT.md and exercise the engine on
synthetic rows with the same shape. No render is claimed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
RECUTS = {
    "halley-turns-around-recut-v6": "halley-turns-around",
    "same-stars-every-night-recut-v6": "same-stars-every-night",
}


def _raw(slug: str) -> dict:
    return yaml.safe_load(
        (REPO / f"films/{slug}/spec.yaml").read_text(encoding="utf-8"))


def _script(slug: str) -> str:
    return (REPO / f"films/{slug}/SCRIPT.md").read_text(encoding="utf-8")


def _joined(rows: list[tuple[str, float, float]]) -> list[dict]:
    """(slug, views, age_days) rows through the real join + multiples."""
    from tools.analytics_loop import join, outlier_multiples

    ledger = [{"slug": s, "variant_id": "30s", "duration_sec": 30}
              for s, _, _ in rows]
    metrics = [{"slug": s, "views": v, "age": d} for s, v, d in rows]
    return outlier_multiples(join(ledger, metrics))


# ---------------------------------------------------------- nomination

def test_join_reads_age_in_days_from_classified_pulls() -> None:
    joined = _joined([("a", 1000, 5)])
    assert joined[0]["age_hours"] == 120.0
    assert joined[0]["views_per_day"] == pytest.approx(200.0)
    assert joined[0]["age_bucket"] == "7d"


def test_nominations_rank_mature_cohort_and_cap_at_two() -> None:
    from tools.analytics_loop import recut_nominations

    # 7d cohort views/day: 400, 380, 200, 100, 50 -> median 200.
    joined = _joined([
        ("top", 2000, 5), ("second", 1900, 5), ("median", 1000, 5),
        ("low", 500, 5), ("lower", 250, 5),
        # A 24h launch spike with the best multiple of all: launch
        # buckets cannot nominate a classic re-cut.
        ("spike", 5000, 1), ("spike-peer-a", 100, 1),
        ("spike-peer-b", 100, 1),
    ])
    result = recut_nominations(joined)
    assert result["status"] == "NOMINATED"
    assert [n["slug"] for n in result["nominations"]] == ["top", "second"]
    assert result["nominations"][0]["outlier_multiple"] == pytest.approx(2.0)
    assert result["nominations"][0]["cohort_n"] == 5
    assert "2.00x" in result["nominations"][0]["basis"]
    # The D10 cap is a hard error, not a bigger slate.
    with pytest.raises(ValueError, match="no bulk"):
        recut_nominations(joined, limit=3)
    with pytest.raises(ValueError, match="no bulk"):
        recut_nominations(joined, limit=0)


def test_nominations_insufficient_never_padded() -> None:
    from tools.analytics_loop import recut_nominations

    # Cohort under MIN_COHORT: nobody is nominated, however big.
    small = _joined([("a", 9000, 5), ("b", 100, 5)])
    result = recut_nominations(small)
    assert result["status"] == "INSUFFICIENT"
    assert result["nominations"] == []

    # One eligible film: the other above-median rows are already
    # re-cuts. One slot filled, status INSUFFICIENT, and no
    # below-median padding to reach two.
    # views/day 400, 300, 290, 100, 90 -> median 290.
    joined = _joined([
        ("a", 2000, 5), ("x-recut-v6", 1500, 5),
        ("y-recut-v6", 1450, 5), ("b", 500, 5), ("c", 450, 5)])
    result = recut_nominations(joined)
    assert result["status"] == "INSUFFICIENT"
    assert [n["slug"] for n in result["nominations"]] == ["a"]
    assert "not padded" in result["reason"]

    # No rows at all.
    result = recut_nominations([])
    assert result["status"] == "INSUFFICIENT"
    assert result["nominations"] == []


def test_nominations_dedupe_variants_and_skip_recuts() -> None:
    from tools.analytics_loop import join, outlier_multiples, recut_nominations

    ledger = [{"slug": s, "variant_id": v, "duration_sec": 30}
              for s, v in [("a", "30s"), ("a", "45s"),
                           ("a-recut-v6", "30s"), ("b", "30s"),
                           ("c", "30s"), ("d", "30s")]]
    metrics = [{"slug": s, "variant_id": v, "views": views, "age": 5}
               for s, v, views in [("a", "30s", 500), ("a", "45s", 2000),
                                   ("a-recut-v6", "30s", 9000),
                                   ("b", "30s", 1500), ("c", "30s", 500),
                                   ("d", "30s", 250)]]
    result = recut_nominations(outlier_multiples(join(ledger, metrics)))
    slugs = [n["slug"] for n in result["nominations"]]
    assert slugs == ["a", "b"]  # best variant of a, recut slug excluded
    assert result["nominations"][0]["variant_id"] == "45s"


def test_analytics_report_carries_recut_section() -> None:
    from tools.analytics_loop import recut_nominations, report_markdown, verdicts

    joined = _joined([("a", 2000, 5), ("b", 1900, 5), ("c", 500, 5),
                      ("d", 250, 5), ("e", 100, 5)])
    text = report_markdown(joined, verdicts(joined),
                           recut=recut_nominations(joined))
    assert "Re-cut nominations" in text
    assert "NOMINATED" in text
    # Without the argument the old report shape is unchanged.
    assert "Re-cut nominations" not in report_markdown(joined, verdicts(joined))


# ------------------------------------------------------------- helper

def _film(root: Path, slug: str, extra: str = "") -> None:
    d = root / slug
    d.mkdir(parents=True)
    (d / "spec.yaml").write_text(
        f"slug: {slug}\nduration_sec: 30.0\n{extra}", encoding="utf-8")


def test_helper_candidates_are_legacy_only(tmp_path: Path) -> None:
    from tools.recut_nominations import candidate_rows_from_films

    _film(tmp_path, "legacy-one")
    _film(tmp_path, "already-shot",
          "camera:\n  rig: continuous_orbit\n  shot:\n"
          "    preset: home_anchor_horizon_widening\n    hero: Sun\n")
    _film(tmp_path, "already-contract",
          "packaging:\n  script_contract: v6\n")
    _film(tmp_path, "legacy-one-recut-v6")
    rows = candidate_rows_from_films(tmp_path)
    assert [r["slug"] for r in rows] == ["legacy-one"]


def test_helper_insufficient_without_metrics(tmp_path: Path) -> None:
    from tools.recut_nominations import main, nominate

    result = nominate(None, ledger_path=tmp_path / "nope.jsonl",
                      films_dir=tmp_path)
    assert result["status"] == "INSUFFICIENT"
    assert result["nominations"] == []
    assert "analytics-only" in result["reason"]
    # Missing file is the same verdict, exit 0; over-cap is exit 2.
    assert main(["--metrics", str(tmp_path / "missing.json"),
                 "--ledger", str(tmp_path / "nope.jsonl"),
                 "--films-dir", str(tmp_path)]) == 0
    assert main(["--limit", "3"]) == 2


def test_helper_nominates_from_metrics_pull(tmp_path: Path) -> None:
    from tools.recut_nominations import main, nominate

    films = tmp_path / "films"
    for slug in ("a", "b", "c", "d", "e"):
        _film(films, slug)
    metrics = tmp_path / "ig.json"
    metrics.write_text(json.dumps([
        {"slug": s, "views": v, "age": 5, "likes": 1}
        for s, v in [("a", 2000), ("b", 1900), ("c", 500),
                     ("d", 250), ("e", 100)]]), encoding="utf-8")
    result = nominate(metrics, ledger_path=tmp_path / "nope.jsonl",
                      films_dir=films)
    assert result["status"] == "NOMINATED"
    assert [n["slug"] for n in result["nominations"]] == ["a", "b"]
    assert "no ledger" in result["source"]
    out = tmp_path / "slate.json"
    assert main(["--metrics", str(metrics),
                 "--ledger", str(tmp_path / "nope.jsonl"),
                 "--films-dir", str(films),
                 "--format", "json", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "NOMINATED"


# --------------------------------------------------------- proof specs

def test_exactly_two_recut_proofs_no_bulk() -> None:
    recuts = sorted(p.parent.name for p in
                    (REPO / "films").glob("*-recut-v6/spec.yaml"))
    assert recuts == sorted(RECUTS)


@pytest.mark.parametrize("slug,classic", sorted(RECUTS.items()))
def test_recut_spec_loads_shot_and_contract_clean(slug, classic) -> None:
    from sim_core.spec_schema import load_spec
    from verify.verify_claims import check_script_contract
    from verify.verify_visibility import check_shot_spec

    spec = load_spec(REPO / f"films/{slug}/spec.yaml")
    assert spec.slug == slug
    assert spec.camera.shot is not None
    assert spec.camera.raw_keyframe_waiver_reason is None
    assert spec.camera.shot.foreground_element
    assert spec.packaging.script_contract == "v6"
    assert spec.hud.format == "five_cards_v1"
    assert len(spec.hud.cards) == 5
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    # Metric is max/min distance; the periapsis dwell dip makes it
    # larger than the declared end/start zoom ratio.
    assert metrics["shot_zoom_ratio"] >= spec.camera.shot.zoom_ratio
    errors, warnings = check_script_contract(
        spec.model_dump(), _script(slug))
    assert errors == [] and warnings == []

    # The classic film is untouched and still legacy; the re-cut
    # keeps its subjects, epoch, scale map and duration.
    old, new = _raw(classic), _raw(slug)
    assert not (old.get("camera") or {}).get("shot")
    assert not (old.get("packaging") or {}).get("script_contract")
    for block in ("subjects", "epoch", "duration_sec",
                  "template", "score"):
        assert new[block] == old[block], block
    # Scale map stays classic except trail display thickness,
    # widened in the Dec 17, 2026 occupancy reframe.
    new_scale = {k: v for k, v in new["scale_map"].items()
                 if k != "trail_thickness_units"}
    old_scale = {k: v for k, v in old["scale_map"].items()
                 if k != "trail_thickness_units"}
    assert new_scale == old_scale


def test_halley_recut_numbers() -> None:
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/halley-turns-around-recut-v6/spec.yaml")
    assert spec.camera.shot.preset == "periapsis_skim_to_system_reveal"
    # 24x log-cruise pullback from the reframed focus close-up
    # (Dec 17, 2026 Mac occupancy fix); preset unchanged.
    assert spec.camera.shot.zoom_ratio == pytest.approx(20.0)
    assert spec.packaging.hero_object == "Halley"
    assert spec.packaging.hero_number == 2061
    headline = " ".join(spec.hud.cards[0].headline)
    assert headline == "Halley returns to the Sun in 2061"
    dists = [k.dist for k in spec.camera.keyframes]
    assert dists[-1] == pytest.approx(59.0, abs=2.0)  # ellipse reveal
    script = _script("halley-turns-around-recut-v6")
    assert "1.50x" in script and "427.0 views/day" in script
    assert "INSUFFICIENT" in script  # no-ledger honesty, stated
    assert "79,241,133.6 times faster" in script


def test_same_stars_recut_numbers() -> None:
    from sim_core.spec_schema import load_spec

    spec = load_spec(
        REPO / "films/same-stars-every-night-recut-v6/spec.yaml")
    assert spec.camera.shot.preset == "home_anchor_horizon_widening"
    # 24x pullback from the reframed star-cluster close-up
    # (Dec 17, 2026 preview occupancy 0.32 percent at 18 units).
    assert spec.camera.shot.zoom_ratio == pytest.approx(16.0)
    assert spec.packaging.hero_object == "Sun"
    assert spec.packaging.hero_number == pytest.approx(6.8)
    headline = " ".join(spec.hud.cards[0].headline)
    assert headline == "Sun carries stars for 6.8 million years"
    dists = [k.dist for k in spec.camera.keyframes]
    assert dists[0] == pytest.approx(2.7, abs=0.5)    # cluster close-up
    assert dists[-1] == pytest.approx(44.0, abs=3.0)  # neighbourhood wide
    script = _script("same-stars-every-night-recut-v6")
    assert "1.48x" in script and "421.2 views/day" in script
    assert "3,370 views" in script
    assert "INSUFFICIENT" in script
    assert "39,447,000,000,000 times" in script
    assert "peak" in script.lower()  # ramped clock, factor is peak
