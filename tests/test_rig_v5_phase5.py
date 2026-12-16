"""Rig v5 Phase 5: composable-first growth."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Bespoke baseline at Rig v5 Phase 5 landing (Dec 15, 2026). Adding a
# per-film module past this needs a written BESPOKE-REASON escape.
BESPOKE_SIM_CORE_BASELINE = 51
BESPOKE_TEMPLATE_BASELINE = 44


def test_coverage_list_matches_bake():
    from sim_core.coverage import COVERAGE

    bake = (REPO / "sim_core/composable_bake.py").read_text()
    runner = (REPO / "blender_kit/scene_runner.py").read_text()
    for kind in COVERAGE:
        assert f'"{kind}"' in bake or f"'{kind}'" in bake, kind
    # Every bake actor kind is listed (no silent new actors).
    import re

    baked = set(re.findall(r'actor\.kind == "([a-z_0-9]+)"', bake))
    assert baked <= set(COVERAGE), baked - set(COVERAGE)


def test_bespoke_budget_with_escape():
    from sim_core.coverage import bespoke_modules

    mods = bespoke_modules(REPO / "sim_core")
    assert len(mods) <= BESPOKE_SIM_CORE_BASELINE or all(
        "BESPOKE-REASON:" in (REPO / "sim_core" / f"{m}.py").read_text()
        for m in mods[BESPOKE_SIM_CORE_BASELINE:])
    templates = [p for p in (REPO / "blender_kit/templates").glob("*.py")
                 if p.name != "__init__.py"]
    assert len(templates) <= BESPOKE_TEMPLATE_BASELINE or all(
        "BESPOKE-REASON:" in p.read_text()
        for p in templates[BESPOKE_TEMPLATE_BASELINE:])


def test_data_only_archetypes_bake_and_claim(tmp_path: Path):
    from sim_core.bake import bake_film
    from sim_core.trajectory import conic_state, write_pinned_trajectory
    from sim_core.constants import AU_TO_KM
    from verify.verify_claims import check_packaging

    import yaml

    # Ladder archetype: pinned table plus spec, no new code.
    bake_film(REPO / "films/ladder-stars-data-only/spec.yaml", tmp_path / "ladder")
    spec = yaml.safe_load(
        (REPO / "films/ladder-stars-data-only/spec.yaml").read_text())
    summary = json.loads((tmp_path / "ladder/truth_summary.json").read_text())
    assert check_packaging(spec["packaging"], summary)[0] == []

    # Peg archetype: pinned JD table (conic rows, Horizons format).
    rows = []
    conv = AU_TO_KM / (365.25 * 86400.0)
    for k in range(0, 381, 5):
        pos, vel = conic_state(-0.9, 1.35, 12.0, 40.0, 15.0,
                               -1.2 + (k / 380.0) * 2.4)
        rows.append({"jd_tdb": 2459940.5 + k,
                     "pos_km": [float(v * AU_TO_KM) for v in pos],
                     "vel_kms": [float(v * conv) for v in vel]})
    table_dir = tmp_path / "data/horizons_pinned"
    write_pinned_trajectory(table_dir / "peg-visitor.json",
                            {"source": "test conic table"}, rows)
    bake_film(REPO / "films/peg-visitor-data-only/spec.yaml",
              tmp_path / "peg", data_dir=tmp_path / "data")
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
