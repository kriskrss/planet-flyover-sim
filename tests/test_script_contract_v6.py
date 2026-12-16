"""Rig v6 Phase 1: Gate A2 script contract, opt-in hard fail."""
from __future__ import annotations

import copy
import glob
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _spec(card1="Voyager 1 signal takes 24 hours", **packaging):
    cards = [
        {"id": "c1", "preset": "hook_payoff_card", "u_start": 0.0,
         "u_end": 0.16, "headline": [card1]},
        {"id": "c2", "preset": "beat_card", "u_start": 0.21,
         "u_end": 0.36, "header": "THE MOON"},
        {"id": "c3", "preset": "beat_card", "u_start": 0.41,
         "u_end": 0.56, "header": "THE SUN"},
        {"id": "c4", "preset": "beat_card", "u_start": 0.61,
         "u_end": 0.76, "header": "NEPTUNE"},
        {"id": "c5", "preset": "reference_end_card", "u_start": 0.82,
         "u_end": 0.98, "header": "ONE LIGHT-DAY",
         "rows": [{"label": "One-way light", "value": "24 hours"}]},
    ]
    base = {"title": "A Signal Now Takes a Day to Reach Voyager",
            "claims": []}
    base.update(packaging)
    return {"schema_version": 3, "slug": "test-film",
            "hud": {"format": "five_cards_v1", "cards": cards},
            "packaging": base,
            "actors": [{"id": "main", "kind": "kepler_bodies",
                        "bodies": [{"name": "Voyager 1"}]}]}


OPTED = dict(script_contract="v6", hero_object="Voyager 1",
             hero_number=24,
             time_compression={"factor": 1578000})
SCRIPT = "Time runs about 1,578,000 times faster than real time."


def test_opted_in_clean_spec_passes():
    from verify.verify_claims import check_script_contract

    errors, warnings = check_script_contract(_spec(**OPTED), SCRIPT)
    assert errors == [] and warnings == []


def test_opted_in_violations_hard_fail():
    from verify.verify_claims import check_script_contract

    cases = [
        ("Did you know Voyager 1 is far away from us now?", "Did you know"),
        ("Can Voyager 1 still hear us after 24 hours?", "question"),
        ("A radio signal at light speed now takes 24 hours to reach Voyager 1",
         "under 8"),
        ("The signal takes 24 hours to cross 173 AU", "hero object"),
        ("Voyager 1 signal crosses deep space today", "exactly one"),
    ]
    for headline, needle in cases:
        errors, _ = check_script_contract(_spec(headline, **OPTED), SCRIPT)
        assert any(needle in e for e in errors), (headline, errors)


def test_opted_in_missing_declarations_fail():
    from verify.verify_claims import check_script_contract

    errors, _ = check_script_contract(
        _spec(script_contract="v6"), SCRIPT)
    joined = " ".join(errors)
    assert "hero_object" in joined
    assert "hero_number" in joined
    assert "time_compression.factor" in joined


def test_hero_number_must_land_on_card1_or_5_and_comparison_two():
    from verify.verify_claims import check_script_contract

    bad = dict(OPTED, hero_number=999)
    errors, _ = check_script_contract(_spec(**bad), SCRIPT)
    assert any("neither Card 1 nor Card 5" in e for e in errors)

    comparison = dict(OPTED, comparison=True, hero_number=[24])
    errors, _ = check_script_contract(_spec(**comparison), SCRIPT)
    assert any("declares 1" in e for e in errors)


def test_time_compression_must_be_disclosed_in_script():
    from verify.verify_claims import check_script_contract

    errors, _ = check_script_contract(
        _spec(**OPTED), "Display scaling is compressed for visibility.")
    assert any("does not disclose" in e for e in errors)
    errors, _ = check_script_contract(_spec(**OPTED), None)
    assert any("SCRIPT.md not available" in e for e in errors)
    # Real-time films declare factor 1 and need no disclosure line.
    realtime = dict(OPTED, time_compression={"factor": 1})
    errors, _ = check_script_contract(_spec(**realtime), "")
    assert errors == []


def test_existing_five_card_specs_warn_only_never_fail():
    """Migration rule: all 14 current v3 five-card specs stay green."""
    from verify.verify_claims import check_script_contract

    checked = 0
    for spec_path in sorted(glob.glob(str(REPO / "films/*/spec.yaml"))):
        spec = yaml.safe_load(Path(spec_path).read_text()) or {}
        if (spec.get("hud") or {}).get("format") != "five_cards_v1":
            continue
        checked += 1
        script = Path(spec_path).parent / "SCRIPT.md"
        errors, warnings = check_script_contract(
            spec, script.read_text() if script.exists() else None)
        assert errors == [], (spec_path, errors)
        assert all("warn-only" in w for w in warnings)
    assert checked == 14


def test_legacy_spec_skips_contract():
    from verify.verify_claims import check_script_contract

    assert check_script_contract({"hud": {"format": "legacy"}}, None) == ([], [])


def test_title_band_still_warns_and_hard_fails_over_55():
    from verify.verify_claims import check_packaging

    _, warnings = check_packaging({"title": "Short title", "claims": []}, {})
    assert any("31 to 45" in w for w in warnings)
    errors, _ = check_packaging({"title": "x" * 56, "claims": []}, {})
    assert any("hard limit" in e for e in errors)
    errors, warnings = check_packaging(
        {"title": "A Signal Now Takes a Day to Reach Voyager",
         "claims": []}, {})
    assert errors == [] and warnings == []
