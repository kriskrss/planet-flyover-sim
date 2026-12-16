"""Rig v3 F1.3: Gate A2 claims, edit cues, telemetry ledger."""

import json

from audio_kit.edit_cues import build_edit_cues, write_edit_cues
from tools.ledger import append_ledger, telemetry_manifest
from verify.verify_claims import check_packaging, main as claims_main
from tests.test_five_cards_v3 import good_cards


def spec():
    return {
        "slug": "voyager-light-day-v3",
        "duration_sec": 45.0,
        "fps": 30,
        "series_id": "planet_probes",
        "hook_opening": {"mode": "payoff_frame_zero"},
        "loop": {"seamless": True},
        "packaging": {
            "title": "A Radio Signal Takes 24 Hours to Voyager 1",
            "topic_class": "superlative_scale",
            "is_news_peg": False,
            "claims": [
                {"label": "One way light time", "truth_key": "light_time_hours", "expected": 24.0, "tol": 0.1}
            ],
        },
        "hud": {"format": "five_cards_v1", "cards": good_cards()},
    }


def test_claims_pass_clean():
    errors, warnings = check_packaging(spec()["packaging"], {"light_time_hours": 24.02})
    assert errors == []
    assert warnings == []


def test_title_too_long_hard_fails():
    packaging = {"title": "x" * 56, "claims": []}
    errors, _ = check_packaging(packaging, {})
    assert any("hard limit" in e for e in errors)


def test_title_colon_hard_fails():
    packaging = {"title": "Voyager 1: A Full Day Away Now", "claims": []}
    errors, _ = check_packaging(packaging, {})
    assert any("colon" in e for e in errors)


def test_title_outside_band_warns_only():
    errors, warnings = check_packaging({"title": "This Is Not a Void", "claims": []}, {})
    assert errors == []
    assert len(warnings) == 1


def test_claim_mismatch_hard_fails():
    packaging = {
        "title": "A Radio Signal Takes 24 Hours to Voyager 1",
        "claims": [{"label": "Light time", "truth_key": "light_time_hours", "expected": 24.0, "tol": 0.1}],
    }
    errors, _ = check_packaging(packaging, {"light_time_hours": 19.0})
    assert any("truth_summary says 19" in e for e in errors)


def test_claim_missing_truth_key_hard_fails():
    packaging = {
        "title": "A Radio Signal Takes 24 Hours to Voyager 1",
        "claims": [{"label": "Light time", "truth_key": "nope", "expected": 24.0, "tol": 0.1}],
    }
    errors, _ = check_packaging(packaging, {})
    assert any("missing" in e for e in errors)


def test_range_truth_needs_range_wording():
    truth = {"ton618_mass": {"min": 40e9, "max": 66e9}}
    plain = {
        "title": "TON 618 Weighs 66 Billion Suns or More",
        "claims": [{"label": "TON 618 mass 66 billion Suns", "truth_key": "ton618_mass", "expected": 66e9, "tol": 1e9}],
    }
    errors, _ = check_packaging(plain, truth)
    assert any("range wording" in e for e in errors)

    ranged = {
        "title": "TON 618 Weighs About 40 to 66 Billion Suns",
        "claims": [
            {"label": "TON 618 mass about 40 to 66 billion Suns", "truth_key": "ton618_mass", "expected": 50e9, "tol": 1e9}
        ],
    }
    errors, _ = check_packaging(ranged, truth)
    assert errors == []


def test_range_expected_outside_bounds_fails():
    truth = {"mass": {"min": 40, "max": 66}}
    packaging = {
        "title": "A Black Hole of About 40 to 66 Billion Suns",
        "claims": [{"label": "mass about 40 to 66", "truth_key": "mass", "expected": 90, "tol": 1}],
    }
    errors, _ = check_packaging(packaging, truth)
    assert any("outside the truth range" in e for e in errors)


def test_claims_cli(tmp_path):
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "slug: demo\npackaging:\n  title: A Radio Signal Takes 24 Hours to Voyager 1\n"
        "  claims:\n    - {label: Light time, truth_key: light_time_hours, expected: 24.0, tol: 0.1}\n",
        encoding="utf-8",
    )
    truth_path = tmp_path / "truth_summary.json"
    truth_path.write_text(json.dumps({"light_time_hours": 24.0}), encoding="utf-8")
    assert claims_main([str(spec_path), str(truth_path)]) == 0
    truth_path.write_text(json.dumps({"light_time_hours": 10.0}), encoding="utf-8")
    assert claims_main([str(spec_path), str(truth_path)]) == 1


def test_edit_cues_shape_and_defaults():
    cues = build_edit_cues(spec(), 45.0, fps=30)
    assert cues["t_hook_frame0"] == 0.0
    assert len(cues["cards"]) == 5
    assert cues["cards"][0]["frame_start"] == 0
    assert cues["cards"][4]["t_start"] == round(0.82 * 45.0, 3)
    # Peak swell defaults to Card 5 start.
    assert cues["t_peak_swell"] == cues["cards"][4]["t_start"]
    assert cues["t_loop_seam"] == 45.0
    assert cues["frame_loop_seam"] == 1350
    assert cues["loop_seamless"] is True


def test_edit_cues_peak_override_and_write(tmp_path):
    cues = build_edit_cues(spec(), 45.0, peak_swell_sec=35.8)
    assert cues["t_peak_swell"] == 35.8
    paths = write_edit_cues(tmp_path / "out", cues)
    loaded = json.loads(open(paths["json"], encoding="utf-8").read())
    assert loaded["t_peak_swell"] == 35.8
    sheet = open(paths["markdown"], encoding="utf-8").read()
    assert "Peak swell" in sheet and "c5_ref" in sheet


def test_telemetry_manifest_fields():
    manifest = telemetry_manifest(spec(), "30s", master_sha256="abc123")
    assert manifest["slug"] == "voyager-light-day-v3"
    assert manifest["variant_id"] == "30s"
    assert manifest["duration_sec"] == 30.0
    assert manifest["hook_mode"] == "payoff_frame_zero"
    assert len(manifest["card_word_counts"]) == 5
    assert manifest["title_chars"] == len(manifest["title"])
    assert manifest["topic_class"] == "superlative_scale"
    assert manifest["series_id"] == "planet_probes"
    assert manifest["is_news_peg"] is False
    assert manifest["peg_lag_hours"] is None
    assert manifest["loop_seamless"] is True
    assert manifest["master_sha256"] == "abc123"


def test_append_ledger_jsonl(tmp_path):
    path = tmp_path / "nested" / "experiment_ledger.jsonl"
    append_ledger(path, {"slug": "a", "variant_id": "45s"})
    append_ledger(path, {"slug": "b", "variant_id": "30s"})
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["slug"] for row in rows] == ["a", "b"]
