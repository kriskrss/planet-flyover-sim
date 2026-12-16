"""Batch slate runner for Rig v3 multi-variant film builds (plan F7.1).

Reads a slate file (YAML or JSON) listing films and their duration
variants, then runs the make pipeline for each film in slate order:

    verify-spec, bake, then build + verify once per variant.

Slate format (a bare list, or a mapping with a "films" key):

    - slug: voyager-light-day-v3
      variants: [30, 45, 60]
    - slug: dart-dimorphos-loop-v3
      variants: [45]

A film with no "variants" key builds once with no VARIANT override.
Variant builds pass VARIANT=<seconds> to make, which retimes the spec
(tools/build_variant.py) and builds that cut into out/<seconds>s/.

Usage:
    python -m tools.run_slate_variants slate.yaml --dry-run
    python -m tools.run_slate_variants slate.yaml --jobs 3 --keep-going

Writes slate_report.json (per-film status, per-step command, return
code, and duration) next to the slate file unless --report says
otherwise. Each passing variant appends one telemetry row through
tools.ledger with its real duration and master sha256. A missing
master, an undeterminable base duration, duplicate variants, or a
ledger failure fails the film; nothing passes with a null sha or a
null duration.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

# Make targets run once per film, before any variant build.
FILM_TARGETS = ("verify-spec", "bake")
# Make targets run once per variant, in order.
VARIANT_TARGETS = ("build", "verify")


def _normalise_slate(raw: Any) -> list[dict[str, Any]]:
    """Validate raw parsed slate data into [{slug, variants}, ...]."""
    if isinstance(raw, dict):
        raw = raw.get("films", raw.get("slate"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("slate must be a non-empty list of films")
    films: list[dict[str, Any]] = []
    seen: set[tuple[str, float | None]] = set()
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"slug": entry}
        if not isinstance(entry, dict) or not entry.get("slug"):
            raise ValueError(f"slate entry {i} has no slug: {entry!r}")
        slug = str(entry["slug"])
        variants = entry.get("variants") or []
        if not isinstance(variants, (list, tuple)):
            raise ValueError(f"slate entry {i} variants must be a list: {variants!r}")
        clean: list[float] = []
        for v in variants:
            try:
                dur = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"slate entry {i} has bad variant {v!r}") from exc
            if not math.isfinite(dur) or dur <= 0:
                raise ValueError(f"slate entry {i} has bad variant {v!r}")
            clean.append(dur)
        if len(set(clean)) != len(clean):
            raise ValueError(f"slate entry {i} ({slug}) has duplicate variants {clean}")
        # Same slug+variant twice in one slate would build the same
        # cut twice and append duplicate telemetry rows.
        for dur in clean or [None]:
            if (slug, dur) in seen:
                raise ValueError(f"slate repeats {slug} variant {dur}")
            seen.add((slug, dur))
        films.append({"slug": slug, "variants": clean})
    return films


def load_slate(path: str | Path) -> list[dict[str, Any]]:
    """Load a slate YAML or JSON file into normalised film entries."""
    text = Path(path).read_text(encoding="utf-8")
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml
        except ImportError:
            raw = json.loads(text)
        else:
            raw = yaml.safe_load(text)
    return _normalise_slate(raw)


def _fmt_variant(dur: float) -> str:
    return str(int(dur)) if float(dur).is_integer() else str(dur)


def plan_slate(
    slate: Sequence[dict[str, Any]],
    jobs: int = 3,
    make: str = "make",
) -> list[dict[str, Any]]:
    """Pure command planning: slate entries in, ordered steps out.

    Returns one dict per film: {slug, variants, steps}, where each step
    is {target, variant (seconds or None), command (argv list)}.
    Runs nothing, so it is fully testable without make.
    """
    films = _normalise_slate(list(slate))
    plan: list[dict[str, Any]] = []
    for film in films:
        slug = film["slug"]
        steps: list[dict[str, Any]] = []
        for target in FILM_TARGETS:
            steps.append(
                {
                    "target": target,
                    "variant": None,
                    "command": [make, target, f"SLUG={slug}"],
                }
            )
        for dur in film["variants"] or [None]:
            for target in VARIANT_TARGETS:
                command = [make, target, f"SLUG={slug}"]
                if target == "build":
                    command.append(f"JOBS={jobs}")
                if dur is not None:
                    command.append(f"VARIANT={_fmt_variant(dur)}")
                steps.append(
                    {"target": target, "variant": dur, "command": command}
                )
        plan.append(
            {"slug": slug, "variants": film["variants"], "steps": steps}
        )
    return plan


def _append_telemetry(row: dict[str, Any]) -> str:
    """Append one row via tools.ledger if available. Returns a status."""
    try:
        from tools import ledger
    except Exception as exc:
        raise RuntimeError(f"ledger module not importable: {exc}") from exc
    for name in ("append_ledger", "append", "record"):
        fn = getattr(ledger, name, None)
        if callable(fn):
            try:
                # tools.ledger.append_ledger takes (path, manifest);
                # a one-argument append takes just the row.
                import inspect

                params = [
                    p
                    for p in inspect.signature(fn).parameters.values()
                    if p.kind
                    in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                    and p.default is p.empty
                ]
                if len(params) >= 2:
                    fn(REPO_ROOT / "data" / "experiment_ledger.jsonl", row)
                else:
                    fn(row)
            except Exception as exc:
                raise RuntimeError(f"ledger.{name} failed: {exc}") from exc
            return f"appended via ledger.{name}"
    raise RuntimeError("ledger module has no append function")


def _base_duration_sec(repo_root: Path, slug: str) -> float:
    """Duration of a no-variant build, from the film spec.

    Telemetry must never carry a null duration, so an unreadable or
    duration-less spec is an error, not a None.
    """
    spec_path = repo_root / "films" / slug / "spec.yaml"
    if not spec_path.exists():
        raise RuntimeError(f"no spec at {spec_path}; base duration unknown")
    text = spec_path.read_text(encoding="utf-8")
    match = re.search(r"^duration_sec:\s*([0-9]+(?:\.[0-9]+)?)\s*$", text, re.M)
    if not match:
        raise RuntimeError(f"{spec_path} declares no duration_sec")
    dur = float(match.group(1))
    if not math.isfinite(dur) or dur <= 0:
        raise RuntimeError(f"{spec_path} has bad duration_sec {dur}")
    return dur


def run_slate(
    plan: Sequence[dict[str, Any]],
    dry_run: bool = False,
    keep_going: bool = False,
    runner: Callable[..., Any] = subprocess.run,
    cwd: str | Path | None = None,
    telemetry: Callable[[dict[str, Any]], str] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a plan from plan_slate and return the report dict.

    Failure policy: a failed step stops the rest of its film. A failed
    film stops the whole slate unless keep_going is set, in which case
    later films still run and the failure is recorded in the report.
    """
    append = telemetry if telemetry is not None else _append_telemetry
    report: dict[str, Any] = {
        "dry_run": dry_run,
        "keep_going": keep_going,
        "films": [],
        "ok": True,
    }
    slate_stopped = False
    for film in plan:
        film_row: dict[str, Any] = {
            "slug": film["slug"],
            "variants": film["variants"],
            "status": "skipped" if slate_stopped else "pending",
            "duration_sec": 0.0,
            "steps": [],
            "telemetry": None,
        }
        report["films"].append(film_row)
        if slate_stopped:
            continue
        film_start = time.monotonic()
        film_ok = True
        for step in film["steps"]:
            step_row: dict[str, Any] = {
                "target": step["target"],
                "variant": step["variant"],
                "command": step["command"],
                "command_str": shlex.join(step["command"]),
                "status": "pending",
                "returncode": None,
                "duration_sec": 0.0,
            }
            film_row["steps"].append(step_row)
            if not film_ok:
                step_row["status"] = "skipped"
                continue
            if dry_run:
                print(step_row["command_str"])
                step_row["status"] = "dry-run"
                continue
            step_start = time.monotonic()
            result = runner(step["command"], cwd=str(cwd or REPO_ROOT))
            step_row["duration_sec"] = round(time.monotonic() - step_start, 3)
            step_row["returncode"] = result.returncode
            if result.returncode == 0:
                step_row["status"] = "passed"
            else:
                step_row["status"] = "failed"
                film_ok = False
        film_row["duration_sec"] = round(time.monotonic() - film_start, 3)
        if dry_run:
            film_row["status"] = "dry-run"
        elif film_ok:
            film_row["status"] = "passed"
            telemetry_rows = []
            try:
                import hashlib

                root = Path(repo_root) if repo_root is not None else REPO_ROOT
                # Validate every variant before appending any row: a
                # missing master or unknown base duration fails the
                # film outright instead of passing with a null
                # master_sha256 / duration_sec in the ledger.
                rows = []
                for dur in film["variants"] or [None]:
                    master = (
                        root / "films" / film["slug"] / "out"
                        / (f"{_fmt_variant(dur)}s/master.mp4" if dur is not None else "master.mp4")
                    )
                    if not master.exists():
                        raise RuntimeError(
                            f"master missing after build: {master}")
                    rows.append({
                        "slug": film["slug"],
                        "variant_id": f"{film['slug']}-{_fmt_variant(dur)}s" if dur is not None else film["slug"],
                        "duration_sec": (
                            float(dur) if dur is not None
                            else _base_duration_sec(root, film["slug"])),
                        "master_sha256": hashlib.sha256(
                            master.read_bytes()).hexdigest(),
                        "source": "run_slate_variants",
                    })
                for row in rows:
                    telemetry_rows.append(append(row))
            except Exception as exc:
                film_row["status"] = "failed"
                film_row["telemetry"] = f"telemetry failed: {exc}"
                report["ok"] = False
                if not keep_going:
                    slate_stopped = True
            else:
                film_row["telemetry_rows"] = telemetry_rows
                film_row["telemetry"] = (
                    telemetry_rows[0] if len(telemetry_rows) == 1 else telemetry_rows
                )
        else:
            film_row["status"] = "failed"
            report["ok"] = False
            if not keep_going:
                slate_stopped = True
    if any(f["status"] == "failed" for f in report["films"]):
        report["ok"] = False
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slate", help="slate YAML or JSON file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print exact commands, run nothing",
    )
    parser.add_argument(
        "--jobs", type=int, default=3, help="JOBS passed to make build"
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="continue the slate after a film fails",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="report path (default: slate_report.json beside the slate)",
    )
    args = parser.parse_args(argv)

    slate = load_slate(args.slate)
    plan = plan_slate(slate, jobs=args.jobs)
    report = run_slate(
        plan, dry_run=args.dry_run, keep_going=args.keep_going
    )
    report_path = (
        Path(args.report)
        if args.report
        else Path(args.slate).resolve().parent / "slate_report.json"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for film in report["films"]:
        print(f"{film['slug']}: {film['status']} ({film['duration_sec']}s)")
    print(f"report: {report_path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
