"""Publish-gate binding: forged and stale records must not approve.

Regression for the Dec 18, 2026 defect: compile_pack accepted any
seven truthy gate values under any names plus any hybrid report
claiming verification.passed, and nothing in the pipeline wrote
gate_results.json. Now tools.gate_results is the writer (run by
make build/verify), gates are named, and both records bind to the
sha256 of the current spec.yaml and out/master.mp4.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import tools.gate_results as gr
from tools.gate_record import compile_pack

REPO = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _film(tmp_path: Path, *, hybrid: bool = False) -> Path:
    film = tmp_path / "film"
    (film / "out").mkdir(parents=True)
    spec = "slug: bound-film\nduration_sec: 45\n"
    if hybrid:
        spec += ("hybrid:\n  enabled: true\n"
                 "  transport: hybrid_overlay\n")
    (film / "spec.yaml").write_text(spec)
    (film / "out" / "master.mp4").write_bytes(b"master-v1")
    return film


def _bound_gates(film: Path) -> dict:
    gates = {}
    for gate, checks in gr.GATES.items():
        gates[gate] = {"passed": True, "checks": {}}
        for check, module in checks.items():
            if check in gr.CONDITIONAL_CHECKS:
                gates[gate]["checks"][check] = {
                    "status": "not_applicable",
                    "reason": "not applicable to this spec",
                    "returncode": None, "commands": [],
                    "output_tail": []}
            else:
                gates[gate]["checks"][check] = {
                    "status": "passed", "returncode": 0,
                    "commands": [["python", "-m", module]],
                    "output_tail": []}
    return {
        "schema": gr.SCHEMA, "writer": gr.WRITER,
        "slug": "bound-film",
        "spec_sha256": _sha(film / "spec.yaml"),
        "master_sha256": _sha(film / "out" / "master.mp4"),
        "binding_stable_during_run": True,
        "passed": True, "gates": gates,
    }


def _bound_hybrid(film: Path) -> dict:
    return {
        "schema": gr.HYBRID_OVERLAY_SCHEMA, "slug": "bound-film",
        "generation_route": "hybrid_overlay",
        "instagram_ai_label": True,
        "tpad_used": False, "cloned_frames": 0, "aspect_drift_pct": 0.0,
        "spec_sha256": _sha(film / "spec.yaml"),
        "master_sha256": _sha(film / "out" / "master.mp4"),
        "passed": True,
        "motion_gate_base": {"passed": True},
        "motion_gate_master": {"passed": True},
    }


def _write(film: Path, name: str, payload: dict) -> None:
    (film / "out" / name).write_text(json.dumps(payload))


def test_bound_record_approves(tmp_path):
    film = _film(tmp_path)
    _write(film, "gate_results.json", _bound_gates(film))
    pack = compile_pack(film)
    assert pack["publish_approved"] is True
    assert pack["publish_blockers"] == []


def test_forged_arbitrary_gates_fail(tmp_path):
    # The exact pre-fix forge: g0..g6 plus a one-byte master.
    film = _film(tmp_path, hybrid=True)
    (film / "out" / "master.mp4").write_bytes(b"x")
    _write(film, "hybrid_overlay_report.json",
           {"passed": True})
    _write(film, "gate_results.json",
           {"gates": {f"g{i}": True for i in range(7)}})
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert pack["hybrid_verified"] is False
    assert any("gate names" in b for b in pack["publish_blockers"])


def test_stale_master_and_spec_fail(tmp_path):
    film = _film(tmp_path)
    _write(film, "gate_results.json", _bound_gates(film))
    assert compile_pack(film)["publish_approved"] is True
    (film / "out" / "master.mp4").write_bytes(b"master-v2-rebuilt")
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert any("master_sha256" in b for b in pack["publish_blockers"])
    _write(film, "gate_results.json", _bound_gates(film))
    (film / "spec.yaml").write_text(
        (film / "spec.yaml").read_text() + "# edited\n")
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert any("spec_sha256" in b for b in pack["publish_blockers"])


def test_copied_record_from_other_film_fails(tmp_path):
    film = _film(tmp_path)
    record = _bound_gates(film)
    record["slug"] = "another-film"
    _write(film, "gate_results.json", record)
    assert compile_pack(film)["publish_approved"] is False


def test_extra_gate_and_failed_check_fail(tmp_path):
    film = _film(tmp_path)
    record = _bound_gates(film)
    record["gates"]["bonus"] = {"passed": True, "checks": {}}
    _write(film, "gate_results.json", record)
    assert compile_pack(film)["publish_approved"] is False
    record = _bound_gates(film)
    check = record["gates"]["film_cd"]["checks"]["verify_film"]
    check["status"] = "failed"
    check["returncode"] = 1
    record["gates"]["film_cd"]["passed"] = False
    record["passed"] = False
    _write(film, "gate_results.json", record)
    assert compile_pack(film)["publish_approved"] is False


def test_conditional_check_cannot_skip_applicable_gate(tmp_path):
    film = _film(tmp_path)
    (film / "spec.yaml").write_text(
        "slug: bound-film\nschema_version: 3\nduration_sec: 45\n")
    record = _bound_gates(film)  # claims + hook recorded NA
    _write(film, "gate_results.json", record)
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert any("verify_claims" in b for b in pack["publish_blockers"])


def test_hybrid_report_must_be_bound(tmp_path):
    film = _film(tmp_path, hybrid=True)
    _write(film, "gate_results.json", _bound_gates(film))
    _write(film, "hybrid_overlay_report.json",
           {"passed": True})
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert pack["hybrid_verified"] is False
    _write(film, "hybrid_overlay_report.json", _bound_hybrid(film))
    pack = compile_pack(film)
    assert pack["publish_approved"] is True
    assert pack["hybrid_verified"] is True
    # Rebuild the master: both records go stale together.
    (film / "out" / "master.mp4").write_bytes(b"master-v2")
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert pack["hybrid_verified"] is False


def test_writer_runs_checks_and_binds_hashes(tmp_path, monkeypatch):
    film = _film(tmp_path)
    calls = []

    def fake_run(command, cwd, repo_root):
        calls.append(command)
        return {"command": command, "returncode": 0,
                "output_tail": ["ok"]}

    monkeypatch.setattr(gr, "_run", fake_run)
    record = gr.write_gate_results(film)
    assert record["passed"] is True
    assert set(record["gates"]) == set(gr.REQUIRED_GATES)
    assert record["spec_sha256"] == _sha(film / "spec.yaml")
    assert record["master_sha256"] == _sha(film / "out" / "master.mp4")
    modules = {c[2] for c in calls}
    assert {"verify.verify_spec", "verify.verify_truth",
            "verify.verify_visibility", "verify.verify_hud_bounds",
            "verify.verify_film", "verify.verify_pixel_gate",
            "verify.verify_visual_craft"} <= modules
    assert compile_pack(film)["publish_approved"] is True


def test_writer_failure_replaces_passing_record(tmp_path, monkeypatch):
    film = _film(tmp_path)
    _write(film, "gate_results.json", _bound_gates(film))
    assert compile_pack(film)["publish_approved"] is True

    def failing_run(command, cwd, repo_root):
        rc = 1 if command[2] == "verify.verify_pixel_gate" else 0
        return {"command": command, "returncode": rc,
                "output_tail": ["banding fail"]}

    monkeypatch.setattr(gr, "_run", failing_run)
    record = gr.write_gate_results(film)
    assert record["passed"] is False
    assert record["gates"]["film_cd"]["passed"] is False
    assert compile_pack(film)["publish_approved"] is False


def test_makefile_pipeline_runs_writer():
    makefile = (REPO / "Makefile").read_text()
    for target in ("build:", "verify:"):
        body = makefile.split(f"\n{target}", 1)[1].split("\n\n", 1)[0]
        assert "tools.gate_results" in body, target
        assert "tools.gate_record" in body, target


def test_v7_proof_specs_rig_only_no_hybrid_claim():
    # Dec 19, 2026 batch: TON/four/cosmic masters are rig-only cuts
    # with no generation restyle run, so their specs declare hybrid
    # disabled instead of claiming a hybrid route with no bound
    # report. The pack route must read rig_only, AI label off.
    import yaml

    for slug in ("ton618-kerr-strands-and-subrings",
                 "four-moon-systems-polish-proof",
                 "cosmic-address-polish-proof"):
        raw = yaml.safe_load(
            (REPO / "films" / slug / "spec.yaml").read_text())
        assert raw["hybrid"]["enabled"] is False, slug
    # Four-moon framing waiver is gone: the pullback-hold preset
    # fits the stack in the open window (Gate B0 checks it).
    raw = yaml.safe_load(
        (REPO / "films/four-moon-systems-polish-proof/spec.yaml")
        .read_text())
    shot = raw["camera"]["shot"]
    assert shot["preset"] == "group_stack_pullback_orbit"
    assert "group_framing_waiver_reason" not in shot
