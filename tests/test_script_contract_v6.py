"""Rig v6 Phase 1: Gate A2 script contract.

Hard fail on opt-in (packaging.script_contract: v6) and on any
schema-v3 five-card film carrying camera.shot; legacy raw
five-card films without a shot stay warn-only migration debt.
"""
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


PROOF_SPECS = {
    "films/probes-saturn-cassini/spec.yaml": {
        "hero_object": "Cassini", "hero_number": 3,
        "factor": 63115.2,
        "headline": "Cassini flew 3 mission segments at Saturn",
        "foreground_element": "Saturn ring plane edge",
    },
    "films/voyager-light-day-v3/spec.yaml": {
        "hero_object": "Voyager 1", "hero_number": 24,
        "factor": 1577880,
        "headline": "Voyager 1 is 24 light-hours away",
        "foreground_element": "Earth trail ring",
    },
}


def test_both_proof_specs_pass_contract_hard():
    """Both v6 proof films opt in and pass with no errors/warnings."""
    from verify.verify_claims import check_script_contract

    for rel, want in PROOF_SPECS.items():
        spec_path = REPO / rel
        spec = yaml.safe_load(spec_path.read_text()) or {}
        packaging = spec.get("packaging") or {}
        assert packaging.get("script_contract") == "v6", rel
        assert packaging.get("hero_object") == want["hero_object"], rel
        assert packaging.get("hero_number") == want["hero_number"], rel
        compression = packaging.get("time_compression") or {}
        assert compression.get("factor") == want["factor"], rel
        assert "times faster" in str(compression.get("disclosure")), rel
        shot = (spec.get("camera") or {}).get("shot") or {}
        assert shot.get("foreground_element") == \
            want["foreground_element"], rel
        headline = spec["hud"]["cards"][0]["headline"]
        assert isinstance(headline, list), rel
        assert " ".join(headline) == want["headline"], rel
        assert len(want["headline"].split()) < 8, rel
        script_text = (spec_path.parent / "SCRIPT.md").read_text()
        assert "times faster" in script_text, rel
        errors, warnings = check_script_contract(spec, script_text)
        assert errors == [] and warnings == [], (rel, errors, warnings)


def test_shot_film_without_opt_in_hard_fails():
    """camera.shot on a v3 five-card film: no opt-in escape."""
    from verify.verify_claims import check_script_contract

    # Clean Card 1 shape but no hero/factor declarations at all.
    spec = _spec()
    spec["camera"] = {"shot": {"preset": "home_anchor_horizon_widening"}}
    assert "script_contract" not in spec["packaging"]
    errors, warnings = check_script_contract(spec, SCRIPT)
    assert warnings == []
    joined = " ".join(errors)
    assert "hero_object" in joined
    assert "hero_number" in joined
    assert "time_compression.factor" in joined

    # A violating Card 1 on a shot film is an error, not a warning.
    spec = _spec(
        "A radio signal at light speed now takes 24 hours "
        "to reach Voyager 1")
    spec["camera"] = {"shot": {"preset": "periapsis_skim_to_system_reveal"}}
    errors, warnings = check_script_contract(spec, SCRIPT)
    assert warnings == []
    assert any("under 8" in e for e in errors), errors


def test_legacy_raw_five_card_warns_only():
    """No camera.shot and no opt-in: warn-only migration debt."""
    from verify.verify_claims import check_script_contract

    spec = _spec(
        "A radio signal at light speed now takes 24 hours "
        "to reach Voyager 1")
    assert "camera" not in spec
    assert "script_contract" not in spec["packaging"]
    errors, warnings = check_script_contract(spec, SCRIPT)
    assert errors == []
    assert warnings and all("warn-only" in w for w in warnings)
    assert any("under 8" in w for w in warnings)


def test_existing_five_card_specs_stay_green():
    """All 14 v3 five-card specs pass; only legacy raw ones warn."""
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
