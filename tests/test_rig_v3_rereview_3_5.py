"""Re-review items 3-5: B3 gated on build/verify, scale-journey
honesty, and silent-pass paths (unknown rungs, pinned defaults,
slate missing master / duplicate variants / null base duration).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pytest

from sim_core.scale_maps import (
    SCALE_JOURNEY_DISCLOSURE,
    apply_scale_map,
    scale_journey_radii,
)
from tools.run_slate_variants import plan_slate, run_slate

REPO = Path(__file__).resolve().parent.parent


# Item 3: make build and verify run the B3 hook gate.

def test_makefile_build_and_verify_run_verify_hook():
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    for target in ("build", "verify"):
        block = makefile.split(f"\n{target}:", 1)[1].split("\n\n", 1)[0]
        # Publish-gate binding: build/verify run tools.gate_results,
        # which executes verify_hook_and_loop as a named check.
        assert "tools.gate_results" in block, \
            f"make {target} must gate on B3 via gate_results"
    # Legacy films still skip clean inside verify-hook itself.
    hook_block = makefile.split("\nverify-hook:", 1)[1].split("\n\n", 1)[0]
    assert "Gate B3 skip" in hook_block


# Item 4: log-compressed radii, true ratios in readouts only.

def test_scale_journey_disclosure_is_log_compressed():
    assert "log-compressed" in SCALE_JOURNEY_DISCLOSURE
    assert "true sizes and ratios" in SCALE_JOURNEY_DISCLOSURE
    meta = apply_scale_map(
        "scale_journey_v1", pos=np.zeros((1, 3)))["metadata"]
    assert meta["disclosure"] == SCALE_JOURNEY_DISCLOSURE
    assert "true relative size" not in meta["disclosure"]


def test_scale_journey_radii_match_runner_formula():
    # Galaxy-like sizes spanning the real 18,750x ratio.
    sizes = np.array([160.0, 220.0, 7000.0, 100000.0, 3_000_000.0])
    radii = scale_journey_radii(sizes)
    log_sizes = np.log10(sizes)
    frac = (log_sizes - log_sizes.min()) / (log_sizes.max() - log_sizes.min())
    # The Blender runner's per-rung formula, pinned to the map helper.
    assert radii == pytest.approx(1.5 + 9.5 * frac)
    assert radii[0] == pytest.approx(1.5)
    assert radii[-1] == pytest.approx(11.0)
    # Drawn ratio is the band ratio, nowhere near the true 18,750x.
    assert radii[-1] / radii[0] == pytest.approx(11.0 / 1.5)
    runner = (REPO / "blender_kit" / "scene_runner.py").read_text(
        encoding="utf-8")
    # Rig v5 single source: the bake ships scale_journey_radii output
    # in the actor record; the runner reads it, no inline size formula.
    assert 'actor.get("radii"' in runner
    bake = (REPO / "sim_core" / "composable_bake.py").read_text(encoding="utf-8")
    assert "scale_journey_radii" in bake


def test_scale_journey_radii_reject_bad_sizes():
    with pytest.raises(ValueError):
        scale_journey_radii([])
    with pytest.raises(ValueError):
        scale_journey_radii([1.0, 0.0])
    with pytest.raises(ValueError):
        scale_journey_radii([1.0, math.inf])


# Item 5a: unknown / duplicate rungs raise in the bake.

def _bake_spec(tmp_path, actors, slug="rereview-probe"):
    import yaml

    from sim_core.bake import bake_film

    base = yaml.safe_load(
        (REPO / "films/galaxy-sizes-segue2-to-ic1101/spec.yaml").read_text())
    base["slug"] = slug
    base["actors"] = actors
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return bake_film(spec_path, tmp_path / "out")


def test_unknown_rung_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown galaxies rung"):
        _bake_spec(tmp_path, [{
            "id": "ladder", "kind": "scale_journey", "ladder": "galaxies",
            "rungs": ["Milky Way", "No Such Galaxy"],
        }])


def test_duplicate_rung_raises(tmp_path):
    with pytest.raises(ValueError, match="duplicate rung"):
        _bake_spec(tmp_path, [{
            "id": "ladder", "kind": "scale_journey", "ladder": "galaxies",
            "rungs": ["Milky Way", "Milky Way"],
        }])


def test_scale_journey_summary_carries_disclosure(tmp_path):
    summary = _bake_spec(tmp_path, [{
        "id": "ladder", "kind": "scale_journey", "ladder": "galaxies",
    }])
    texts = [d["text"] for d in summary.get("disclosures", [])]
    assert SCALE_JOURNEY_DISCLOSURE in texts
    assert summary["galaxies_size_ratio"] == pytest.approx(3375.0)


# Item 5b: pinned cosmic defaults require the catalogue keys.

def test_missing_pinned_key_raises(monkeypatch, tmp_path):
    import sim_core.cosmic_structures as cosmic

    pinned = cosmic.load_cosmic_structures()
    broken = {**pinned, "structures": {
        k: dict(v) for k, v in pinned["structures"].items()}}
    del broken["structures"]["fermi_bubbles"]["lobe_height_ly"]
    monkeypatch.setattr(cosmic, "load_cosmic_structures", lambda: broken)
    with pytest.raises(
            ValueError, match=r"pinned cosmic data missing "
                              r"structures\.fermi_bubbles\.lobe_height_ly"):
        _bake_spec(tmp_path, [{
            "id": "galactic", "kind": "cosmic_structure",
            "structure": "galactic_structure", "scene_radius": 5.0,
        }], slug="rereview-cosmic")


def test_missing_heliopause_key_raises(monkeypatch, tmp_path):
    import sim_core.cosmic_structures as cosmic

    pinned = cosmic.load_cosmic_structures()
    broken = {**pinned, "structures": {
        k: dict(v) for k, v in pinned["structures"].items()}}
    del broken["structures"]["heliosphere"]["heliopause_au"]
    monkeypatch.setattr(cosmic, "load_cosmic_structures", lambda: broken)
    with pytest.raises(ValueError, match="heliosphere.heliopause_au"):
        _bake_spec(tmp_path, [{
            "id": "helio", "kind": "cosmic_structure",
            "structure": "heliosphere_shell", "scene_radius": 0.5,
        }], slug="rereview-helio")


# Item 5c: slate duplicate variants / missing master / null duration.

def test_slate_duplicate_variants_raise():
    with pytest.raises(ValueError, match="duplicate variants"):
        plan_slate([{"slug": "film-a", "variants": [30, 30]}])
    with pytest.raises(ValueError, match="repeats"):
        plan_slate([
            {"slug": "film-a", "variants": [30]},
            {"slug": "film-a", "variants": [30]},
        ])
    with pytest.raises(ValueError, match="bad variant"):
        plan_slate([{"slug": "film-a", "variants": [None]}])
    with pytest.raises(ValueError, match="bad variant"):
        plan_slate([{"slug": "film-a", "variants": [float("nan")]}])


def _fake_repo(tmp_path, slug, variants, duration=45):
    film = tmp_path / "films" / slug
    (film / "out").mkdir(parents=True)
    (film / "spec.yaml").write_text(
        f"slug: {slug}\nduration_sec: {duration}\n", encoding="utf-8")
    for dur in variants or [None]:
        master = film / "out" / (
            f"{int(dur)}s/master.mp4" if dur else "master.mp4")
        master.parent.mkdir(parents=True, exist_ok=True)
        master.write_bytes(b"fake-master")
    return tmp_path


def _ok_runner(command, cwd=None):
    return argparse.Namespace(returncode=0)


def test_slate_missing_master_fails_film(tmp_path):
    plan = plan_slate([{"slug": "film-a", "variants": [30]}])
    rows = []
    report = run_slate(
        plan, runner=_ok_runner, repo_root=tmp_path,
        telemetry=lambda row: rows.append(row) or "ok")
    assert report["ok"] is False
    assert report["films"][0]["status"] == "failed"
    assert "master missing" in report["films"][0]["telemetry"]
    assert rows == []  # no null-sha row reaches the ledger


def test_slate_base_duration_from_spec_not_null(tmp_path):
    _fake_repo(tmp_path, "film-a", [], duration=52)
    plan = plan_slate([{"slug": "film-a"}])
    rows = []
    report = run_slate(
        plan, runner=_ok_runner, repo_root=tmp_path,
        telemetry=lambda row: rows.append(row) or "ok")
    assert report["ok"] is True
    assert rows[0]["duration_sec"] == 52.0
    assert rows[0]["master_sha256"]


def test_slate_unknown_base_duration_fails_film(tmp_path):
    film = tmp_path / "films" / "film-a" / "out"
    film.mkdir(parents=True)
    (film / "master.mp4").write_bytes(b"fake-master")
    plan = plan_slate([{"slug": "film-a"}])
    rows = []
    report = run_slate(
        plan, runner=_ok_runner, repo_root=tmp_path,
        telemetry=lambda row: rows.append(row) or "ok")
    assert report["ok"] is False
    assert report["films"][0]["status"] == "failed"
    assert rows == []
