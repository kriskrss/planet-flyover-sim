"""Rig v5 Phase 5: composable-first growth."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_data_only_archetypes_bake_and_claim(tmp_path: Path):
    from sim_core.bake import bake_film
    from verify.verify_claims import check_packaging

    import yaml

    # Ladder archetype: pinned table plus spec, no new code.
    bake_film(REPO / "films/ladder-stars-data-only/spec.yaml", tmp_path / "ladder")
    spec = yaml.safe_load(
        (REPO / "films/ladder-stars-data-only/spec.yaml").read_text())
    summary = json.loads((tmp_path / "ladder/truth_summary.json").read_text())
    assert check_packaging(spec["packaging"], summary)[0] == []

    # Peg archetype: pinned JD table committed in the repo at
    # data/pinned_tables/peg-visitor.json. No test fabrication: a
    # fresh clone must bake this proof from git alone (Rig v5 review).
    assert (REPO / "data/pinned_tables/peg-visitor.json").exists()
    bake_film(REPO / "films/peg-visitor-data-only/spec.yaml",
              tmp_path / "peg")
    spec2 = yaml.safe_load(
        (REPO / "films/peg-visitor-data-only/spec.yaml").read_text())
    summary2 = json.loads((tmp_path / "peg/truth_summary.json").read_text())
    assert check_packaging(spec2["packaging"], summary2)[0] == []


def test_migrate_fails_loud_without_claims():
    from tools.migrate_to_v3 import migrate

    with pytest.raises(ValueError, match="no packaging claims"):
        migrate({"slug": "old-film", "schema_version": 2})
    out = migrate({"slug": "old-film", "schema_version": 2,
                   "packaging": {"title": "A Title With Claims",
                                 "claims": [{"label": "x", "truth_key": "y",
                                             "expected": 1.0}]}})
    assert out["schema_version"] == 3
