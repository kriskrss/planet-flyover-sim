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


def audit_variant_reuse(summary: dict[str, Any]) -> dict[str, Any]:
    """Check the bake's variant render plan uses stride reuse (Rig v5).

    When a slate asks for both 60s and 30s, the 30s cut must stride
    from the 60s plates instead of re-rendering. Reads the plan the
    bake recorded in truth_summary (variant_render_plan).
    """
    plan = summary.get("variant_render_plan") or {}
    entries = plan.get("durations") or []
    strided = [e for e in entries if e.get("method") == "stride_2x"]
    return {
        "planned": bool(entries),
        "strided_durations": [e.get("duration_sec") for e in strided],
        "native_frames": plan.get("total_native_frames"),
        "output_frames": plan.get("total_output_frames"),
        "ok": bool(strided) if len(entries) > 1 else True,
    }


def run_slate(
    plan: Sequence[dict[str, Any]],
    dry_run: bool = False,
    keep_going: bool = False,
    runner: Callable[..., Any] = subprocess.run,
    cwd: str | Path | None = None,
    telemetry: Callable[[dict[str, Any]], str] | None = None,
    repo_root: str | Path | None = None,
    ledger_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a plan from plan_slate and return the report dict.

    Failure policy (Rig v5 Phase 4): per-film isolation always. A
    failed step stops the rest of its film, never the slate. Every
    film row records gate results, master size, gate-record
    readiness, variant reuse, and covers. keep_going is accepted for
    compatibility; isolation no longer depends on it.
    """
    append = telemetry if telemetry is not None else _append_telemetry
    report: dict[str, Any] = {
        "dry_run": dry_run,
        "keep_going": keep_going,
        "films": [],
        "ok": True,
    }
    for film in plan:
        film_row: dict[str, Any] = {
            "slug": film["slug"],
            "variants": film["variants"],
            "status": "pending",
            "duration_sec": 0.0,
            "steps": [],
            "telemetry": None,
        }
        report["films"].append(film_row)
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
            else:
                film_row["telemetry_rows"] = telemetry_rows
                film_row["telemetry"] = (
                    telemetry_rows[0] if len(telemetry_rows) == 1 else telemetry_rows
                )
                _enrich_film_row(film_row, root)
        else:
            film_row["status"] = "failed"
            report["ok"] = False
    # Analytics verdicts for the whole slate (Rig v5 Phase 4): joined
    # row count rides along so INSUFFICIENT is never a silent verdict.
    if not dry_run and ledger_path and metrics_path \
            and Path(ledger_path).exists() and Path(metrics_path).exists():
        try:
            from tools.analytics_loop import (
                join, load_ledger, load_metrics, outlier_multiples, verdicts)

            joined = outlier_multiples(join(load_ledger(ledger_path),
                                             load_metrics(metrics_path)))
            report["analytics"] = {
                "joined_rows": len(joined),
                "verdicts": verdicts(joined),
            }
        except Exception as exc:
            report["analytics"] = {"joined_rows": 0,
                                    "error": f"analytics failed: {exc}"}
    report["not_ready"] = [f["slug"] for f in report["films"]
                           if f.get("status") == "passed" and not f.get("ready", True)]
    if any(f["status"] == "failed" for f in report["films"]):
        report["ok"] = False
    return report


def _enrich_film_row(film_row: dict[str, Any], root: Path) -> None:
    """Gate record, master sizes, reuse audit, and covers for one film.

    A film is ready only with a complete gate record. Anything missing
    is recorded plainly; readiness never invents an artefact.
    """
    slug = film_row["slug"]
    film_dir = root / "films" / slug
    out_dir = film_dir / "out"
    masters = []
    for dur in film_row["variants"] or [None]:
        master = out_dir / (f"{_fmt_variant(dur)}s/master.mp4"
                            if dur is not None else "master.mp4")
        if master.exists():
            masters.append({"variant": dur, "path": str(master),
                            "bytes": master.stat().st_size})
    film_row["masters"] = masters
    film_row["gate_results"] = {
        s["target"]: s["status"] for s in film_row["steps"]}
    try:
        from tools.gate_record import write_gate_record

        pack = write_gate_record(film_dir)
        missing = pack.get("missing_artefacts") or []
    except Exception as exc:
        missing = [f"gate record failed: {exc}"]
        pack = {}
    film_row["gate_record"] = {"missing_artefacts": missing,
                                "artefacts": list((pack.get("artefacts") or {}).keys())}
    film_row["ready"] = not missing and film_row["status"] == "passed"
    summary_path = out_dir / "truth_summary.json"
    if summary_path.exists():
        try:
            film_row["variant_reuse"] = audit_variant_reuse(
                json.loads(summary_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            film_row["variant_reuse"] = {"planned": False, "ok": True}
    # Covers from the first available composited frame (Rig v5).
    frame = None
    for cand in (out_dir / "preview_comp" / "frame_0000.png",
                 out_dir / "frames_comp" / "frame_0000.png"):
        if cand.exists():
            frame = cand
            break
    if frame is None:
        gate_frames = sorted((out_dir / "gate_frames").glob("*.png")) \
            if (out_dir / "gate_frames").is_dir() else []
        frame = gate_frames[0] if gate_frames else None
    if frame is not None:
        try:
            import yaml as _yaml

            raw = _yaml.safe_load((film_dir / "spec.yaml").read_text(
                encoding="utf-8")) or {}
            claim = (raw.get("packaging") or {}).get("title") or slug
            from tools.export_covers import export_covers

            made = export_covers(frame, str(claim), out_dir / "covers")
            film_row["covers"] = {k: str(v) for k, v in made.items()}
        except Exception as exc:
            film_row["covers"] = {"error": f"covers failed: {exc}"}
    else:
        film_row["covers"] = {"error": "no composited frame available"}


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
    parser.add_argument("--ledger", default=None,
                        help="experiment ledger JSONL for slate analytics")
    parser.add_argument("--metrics", default=None,
                        help="metrics CSV or JSON for slate analytics")
    args = parser.parse_args(argv)

    slate = load_slate(args.slate)
    plan = plan_slate(slate, jobs=args.jobs)
    report = run_slate(
        plan, dry_run=args.dry_run, keep_going=args.keep_going,
        ledger_path=args.ledger, metrics_path=args.metrics,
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
