"""Rig v5 Phase 4: throughput for the daily slate."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class _Result:
    def __init__(self, rc: int):
        self.returncode = rc


def _root(tmp_path: Path, slugs, ready: bool) -> Path:
    for slug in slugs:
        d = tmp_path / "films" / slug
        (d / "out").mkdir(parents=True)
        (d / "spec.yaml").write_text(
            f"slug: {slug}\nduration_sec: 45\npackaging:\n  title: A Test Title For {slug}\n",
            encoding="utf-8")
        (d / "out" / "master.mp4").write_bytes(b"fake-master")
        (d / "out" / "truth_summary.json").write_text(json.dumps({
            "slug": slug,
            "variant_render_plan": {
                "durations": [
                    {"duration_sec": 60.0, "method": "native"},
                    {"duration_sec": 30.0, "method": "stride_2x",
                     "stride_from_sec": 60.0}],
                "total_native_frames": 1800, "total_output_frames": 2700}}))
        if ready:
            for name in ("hook_report.json", "edit_cues.json",
                         "telemetry_manifest.json", "ig.mp4"):
                (d / "out" / name).write_text("{}", encoding="utf-8")
    return tmp_path


def test_slate_isolation_report_and_readiness(tmp_path: Path):
    from tools.run_slate_variants import plan_slate, run_slate

    slugs = ["film-good", "film-bad", "film-late"]
    root = _root(tmp_path, slugs, ready=False)

    def runner(command, cwd=None):
        joined = " ".join(command)
        return _Result(2 if "film-bad" in joined and "build" in joined else 0)

    plan = plan_slate([{"slug": s, "variants": []} for s in slugs], jobs=1)
    report = run_slate(plan, runner=runner, telemetry=lambda row: "stub",
                       repo_root=root)
    by_slug = {f["slug"]: f for f in report["films"]}
    assert by_slug["film-bad"]["status"] == "failed"
    assert by_slug["film-good"]["status"] == "passed"
    assert by_slug["film-late"]["status"] == "passed"
    good = by_slug["film-good"]
    assert good["masters"][0]["bytes"] == len(b"fake-master")
    assert good["gate_results"]["build"] == "passed"
    # No complete gate record: passed but not ready, listed plainly.
    assert good["ready"] is False
    assert "film-good" in report["not_ready"]
    assert good["variant_reuse"]["strided_durations"] == [30.0]


def test_gate_record_complete_marks_ready(tmp_path: Path):
    from tools.run_slate_variants import plan_slate, run_slate

    root = _root(tmp_path, ["film-ready"], ready=True)
    plan = plan_slate([{"slug": "film-ready", "variants": []}], jobs=1)
    report = run_slate(plan, runner=lambda c, cwd=None: _Result(0),
                       telemetry=lambda row: "stub", repo_root=root)
    film = report["films"][0]
    assert film["ready"] is True
    assert report["not_ready"] == []


def test_slate_analytics_row_counts(tmp_path: Path):
    from tools.run_slate_variants import plan_slate, run_slate

    root = _root(tmp_path, ["film-good"], ready=True)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps(
        {"slug": "film-good", "variant_id": "film-good"}) + "\n")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(
        [{"slug": "film-good", "views": 100, "age_hours": 24}] ))
    plan = plan_slate([{"slug": "film-good", "variants": []}], jobs=1)
    report = run_slate(plan, runner=lambda c, cwd=None: _Result(0),
                       telemetry=lambda row: "stub", repo_root=root,
                       ledger_path=ledger, metrics_path=metrics)
    assert report["analytics"]["joined_rows"] == 1
    assert report["analytics"]["verdicts"]["E1"]["status"] == "INSUFFICIENT"
