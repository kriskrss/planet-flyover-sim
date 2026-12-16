"""Rig v3 Phase 7 tests: slate variant runner planning and failure policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.run_slate_variants import load_slate, plan_slate, run_slate

SLATE = [
    {"slug": "voyager-light-day-v3", "variants": [30, 45, 60]},
    {"slug": "dart-dimorphos-loop-v3", "variants": [45]},
    {"slug": "plain-film"},
]


def test_plan_slate_ordering_and_commands() -> None:
    plan = plan_slate(SLATE, jobs=3)
    assert [f["slug"] for f in plan] == [
        "voyager-light-day-v3",
        "dart-dimorphos-loop-v3",
        "plain-film",
    ]
    first = plan[0]["steps"]
    # verify-spec and bake once, then build+verify per variant in order.
    assert [(s["target"], s["variant"]) for s in first] == [
        ("verify-spec", None),
        ("bake", None),
        ("build", 30.0),
        ("verify", 30.0),
        ("build", 45.0),
        ("verify", 45.0),
        ("build", 60.0),
        ("verify", 60.0),
    ]
    assert first[0]["command"] == [
        "make",
        "verify-spec",
        "SLUG=voyager-light-day-v3",
    ]
    assert first[2]["command"] == [
        "make",
        "build",
        "SLUG=voyager-light-day-v3",
        "JOBS=3",
        "VARIANT=30",
    ]
    # A film with no variants builds and verifies once, no VARIANT flag.
    plain = plan[2]["steps"]
    assert [(s["target"], s["variant"]) for s in plain] == [
        ("verify-spec", None),
        ("bake", None),
        ("build", None),
        ("verify", None),
    ]
    assert all("VARIANT=" not in " ".join(s["command"]) for s in plain)


def test_plan_slate_jobs_and_validation() -> None:
    plan = plan_slate([{"slug": "a", "variants": [45]}], jobs=1)
    build = [s for s in plan[0]["steps"] if s["target"] == "build"][0]
    assert "JOBS=1" in build["command"]
    with pytest.raises(ValueError):
        plan_slate([])
    with pytest.raises(ValueError):
        plan_slate([{"variants": [30]}])
    with pytest.raises(ValueError):
        plan_slate([{"slug": "a", "variants": [0]}])


def test_load_slate_yaml_and_json(tmp_path: Path) -> None:
    y = tmp_path / "slate.yaml"
    y.write_text(
        "- slug: film-a\n  variants: [30, 45]\n- slug: film-b\n",
        encoding="utf-8",
    )
    assert load_slate(y) == [
        {"slug": "film-a", "variants": [30.0, 45.0]},
        {"slug": "film-b", "variants": []},
    ]
    j = tmp_path / "slate.json"
    j.write_text(
        json.dumps({"films": [{"slug": "film-c", "variants": [60]}]}),
        encoding="utf-8",
    )
    assert load_slate(j) == [{"slug": "film-c", "variants": [60.0]}]


def test_dry_run_prints_exact_commands_and_runs_nothing(capsys) -> None:
    plan = plan_slate([{"slug": "film-a", "variants": [30]}], jobs=2)
    calls: list = []

    def runner(command, cwd=None):
        calls.append(command)
        raise AssertionError("dry-run must not execute")

    report = run_slate(plan, dry_run=True, runner=runner)
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [
        "make verify-spec SLUG=film-a",
        "make bake SLUG=film-a",
        "make build SLUG=film-a JOBS=2 VARIANT=30",
        "make verify SLUG=film-a VARIANT=30",
    ]
    assert calls == []
    assert report["ok"] is True
    assert report["films"][0]["status"] == "dry-run"


class _Result:
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode


def _runner_failing_on(target: str, slug: str):
    def runner(command, cwd=None):
        if command[1] == target and f"SLUG={slug}" in command:
            return _Result(2)
        return _Result(0)

    return runner


def test_failure_isolated_per_film_by_default(tmp_path: Path) -> None:
    # Rig v5 Phase 4: one failing film never stops the slate.
    plan = plan_slate(SLATE[:2], jobs=3)
    report = run_slate(
        plan,
        runner=_runner_failing_on("bake", "voyager-light-day-v3"),
        telemetry=lambda row: "stub",
        repo_root=_fake_masters(tmp_path, SLATE[:2]),
    )
    assert report["ok"] is False
    first, second = report["films"]
    assert first["status"] == "failed"
    # Steps after the failed bake in the same film are skipped.
    statuses = [s["status"] for s in first["steps"]]
    assert statuses[:2] == ["passed", "failed"]
    assert set(statuses[2:]) == {"skipped"}
    # The next film still runs to completion.
    assert second["status"] == "passed"
    assert second["steps"] != []


def _fake_masters(root: Path, slate) -> Path:
    """Masters + spec durations under a fake repo root.

    A passing film with no master on disk now fails (no null-sha
    telemetry), so stub-runner tests must plant the files a real
    build would have written.
    """
    for film in slate:
        film_dir = root / "films" / film["slug"]
        (film_dir / "out").mkdir(parents=True, exist_ok=True)
        (film_dir / "spec.yaml").write_text(
            f"slug: {film['slug']}\nduration_sec: 45\n", encoding="utf-8")
        for dur in film.get("variants") or [None]:
            master = film_dir / "out" / (
                f"{int(dur)}s/master.mp4" if dur else "master.mp4")
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(b"fake-master")
    return root


def test_keep_going_runs_later_films_and_records_telemetry(tmp_path: Path) -> None:
    plan = plan_slate(SLATE[:2], jobs=3)
    rows: list[dict] = []

    def telemetry(row: dict) -> str:
        rows.append(row)
        return "appended via stub"

    report = run_slate(
        plan,
        keep_going=True,
        runner=_runner_failing_on("bake", "voyager-light-day-v3"),
        telemetry=telemetry,
        repo_root=_fake_masters(tmp_path, SLATE[:2]),
    )
    assert report["ok"] is False
    assert [f["status"] for f in report["films"]] == ["failed", "passed"]
    # Telemetry only for the passing film.
    assert [r["slug"] for r in rows] == ["dart-dimorphos-loop-v3"]
    assert report["films"][1]["telemetry"] == "appended via stub"
    assert all(
        s["duration_sec"] >= 0 for f in report["films"] for s in f["steps"]
    )


def test_all_pass_report_ok(tmp_path: Path) -> None:
    plan = plan_slate(SLATE, jobs=3)
    report = run_slate(
        plan, runner=lambda command, cwd=None: _Result(0),
        telemetry=lambda row: "stub",
        repo_root=_fake_masters(tmp_path, SLATE),
    )
    assert report["ok"] is True
    assert [f["status"] for f in report["films"]] == ["passed"] * 3
