"""Phase 5 F5.3: series bases, deep merge, news-peg scaffolder."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from sim_core.series_merge import deep_merge, load_series_base, resolve_extends

REPO = Path(__file__).resolve().parent.parent
FRANCHISES = ["cosmic_address", "scale_journey", "planet_probes", "space_this_week"]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


new_peg = _load_tool("new_peg")


@pytest.mark.parametrize("franchise", FRANCHISES)
def test_series_base_loads_with_five_card_timing(franchise):
    base = load_series_base(REPO / "series" / f"{franchise}.yaml")
    assert base["series_id"] == franchise
    assert base["schema_version"] == 3
    hud = base["hud"]
    assert hud["format"] == "five_cards_v1"
    timing = hud["card_timing"]
    assert len(timing) == 5
    assert timing[0]["u_start"] == 0.0
    for prev, nxt in zip(timing, timing[1:]):
        assert prev["u_end"] < nxt["u_start"]  # breathing gap between cards
    assert timing[-1]["u_end"] <= 1.0
    assert "card5_footer_pattern" in hud
    assert base["packaging"]["topic_class"]


def test_deep_merge_nested_override_and_list_replace():
    base = {"hud": {"format": "five_cards_v1", "cards": [1, 2], "gap": 1.8},
            "duration_sec": 45.0}
    override = {"hud": {"cards": [9]}, "slug": "x"}
    merged = deep_merge(base, override)
    assert merged["hud"]["format"] == "five_cards_v1"
    assert merged["hud"]["gap"] == 1.8
    assert merged["hud"]["cards"] == [9]  # lists replace whole
    assert merged["duration_sec"] == 45.0
    assert base["hud"]["cards"] == [1, 2]  # inputs not mutated


def test_deep_merge_none_deletes_key():
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": None}})
    assert merged == {"a": {"c": 2}}


def test_resolve_extends_merges_franchise_base():
    spec = {"extends": "series/planet_probes.yaml", "slug": "probes-mercury",
            "duration_sec": 45.0, "hud": {"cards": []}}
    merged = resolve_extends(spec, REPO)
    assert merged["series_id"] == "planet_probes"
    assert merged["hud"]["format"] == "five_cards_v1"
    assert merged["hud"]["cards"] == []
    assert merged["extends"] == "series/planet_probes.yaml"
    assert resolve_extends({"slug": "plain"}, REPO) == {"slug": "plain"}


def _tmp_repo(tmp_path):
    series_dir = tmp_path / "series"
    series_dir.mkdir()
    for franchise in FRANCHISES:
        (series_dir / f"{franchise}.yaml").write_text(
            (REPO / "series" / f"{franchise}.yaml").read_text()
        )
    return tmp_path


def test_new_peg_scaffold_offline(tmp_path):
    repo = _tmp_repo(tmp_path)
    film_dir = new_peg.scaffold(
        "space_this_week", "2026-xy1-flyby", "A New Asteroid Threads Past the Moon",
        repo_root=repo,
    )
    spec = yaml.safe_load((film_dir / "spec.yaml").read_text())
    assert spec["schema_version"] == 3
    assert spec["extends"] == "series/space_this_week.yaml"
    assert spec["slug"] == "2026-xy1-flyby"
    assert len(spec["hud"]["cards"]) == 5
    assert spec["hud"]["cards"][0]["preset"] == "hook_payoff_card"
    assert spec["hud"]["cards"][-1]["preset"] == "reference_end_card"
    script = (film_dir / "SCRIPT.md").read_text()
    assert "Disclosures" in script
    # Scaffolded spec resolves against its franchise base.
    merged = resolve_extends(spec, repo)
    assert merged["packaging"]["is_news_peg"] is True
    assert merged["packaging"]["title"].startswith("A New Asteroid")


def test_new_peg_refuses_overwrite_and_bad_input(tmp_path):
    repo = _tmp_repo(tmp_path)
    new_peg.scaffold("planet_probes", "probes-venus", "Venus", repo_root=repo)
    with pytest.raises(ValueError):
        new_peg.scaffold("planet_probes", "probes-venus", "Venus Again", repo_root=repo)
    with pytest.raises(ValueError):
        new_peg.scaffold("no_such_series", "x-film", "X", repo_root=repo)
    with pytest.raises(ValueError):
        new_peg.scaffold("planet_probes", "Bad Slug!", "X", repo_root=repo)
