"""Nominate legacy films for Rig v6 Phase 5 proof re-cuts (D10).

Legacy re-cuts come only from analytics: 2 proofs, no bulk migration.
This helper joins a metrics pull (CSV or JSON, the shapes
tools/analytics_loop.py already reads, including the Dec 10 classified
pulls whose age is in days) onto candidate films and prints the
nomination slate from analytics_loop.recut_nominations.

Candidates come from the experiment ledger when it exists
(data/experiment_ledger.jsonl, gitignored, written by
tools/ledger.py). When it does not, candidates are the legacy film
specs under films/: no camera.shot and no v6 script contract yet, and
not already a *-recut-v6 slug. That fallback only names the films a
metrics row may join to; it adds no performance data of its own.

INSUFFICIENT is a verdict, not an error: missing metrics, a missing
ledger with no legacy candidates, a cohort under 3 joined rows, or
fewer than the requested slots above the cohort median all print an
INSUFFICIENT slate with the reason and exit 0. The slate is never
padded to reach the limit. Asking for more than 2 slots is an error
(D10 cap), exit 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.analytics_loop import (  # noqa: E402
    RECUT_LIMIT,
    RECUT_SLUG_SUFFIX,
    join,
    load_ledger,
    load_metrics,
    outlier_multiples,
    recut_nominations,
    recut_report_markdown,
)

DEFAULT_LEDGER = "data/experiment_ledger.jsonl"
DEFAULT_FILMS_DIR = "films"


def candidate_rows_from_films(films_dir: str | Path) -> list[dict]:
    """Legacy film specs as ledger-shaped candidate rows.

    A film is a re-cut candidate while it has no camera.shot and no
    v6 script contract. Films already re-cut (slug suffix) or already
    on the v6 contract are out. Unreadable specs are skipped, never
    guessed at.
    """
    import yaml

    rows = []
    for spec_path in sorted(Path(films_dir).glob("*/spec.yaml")):
        try:
            spec = yaml.safe_load(
                spec_path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(spec, dict):
            continue
        slug = str(spec.get("slug") or spec_path.parent.name)
        if slug.endswith(RECUT_SLUG_SUFFIX):
            continue
        camera = spec.get("camera") or {}
        packaging = spec.get("packaging") or {}
        if isinstance(camera, dict) and camera.get("shot"):
            continue
        if str(packaging.get("script_contract") or "").lower() == "v6":
            continue
        rows.append({
            "slug": slug,
            "variant_id": None,
            "duration_sec": spec.get("duration_sec"),
            "title": packaging.get("title") or "",
            "is_news_peg": bool(packaging.get("is_news_peg", False)),
            "candidate_source": "legacy_film_spec",
        })
    return rows


def nominate(metrics_path: str | Path | None,
             ledger_path: str | Path = DEFAULT_LEDGER,
             films_dir: str | Path = DEFAULT_FILMS_DIR,
             limit: int = RECUT_LIMIT) -> dict[str, Any]:
    """Run one nomination pass and return the result dict.

    The dict is analytics_loop.recut_nominations output plus a
    ``source`` note naming exactly which files the numbers came from,
    so a slate can be audited back to its pull.
    """
    if not 1 <= limit <= RECUT_LIMIT:
        raise ValueError(
            f"recut limit {limit} outside 1..{RECUT_LIMIT}: D10 allows "
            f"{RECUT_LIMIT} proof re-cuts, no bulk migration")
    if metrics_path is None or not Path(metrics_path).exists():
        return {"status": "INSUFFICIENT", "limit": limit,
                "reason": (f"no metrics pull at {metrics_path!r}; "
                           "re-cuts are analytics-only, so no film "
                           "is nominated without measured rows"),
                "joined_rows": 0, "cohort_n": {}, "eligible_n": 0,
                "nominations": [],
                "source": f"metrics missing: {metrics_path}"}
    ledger = Path(ledger_path)
    if ledger.exists():
        candidates = load_ledger(ledger)
        source = f"ledger {ledger} + metrics {metrics_path}"
    else:
        candidates = candidate_rows_from_films(films_dir)
        source = (f"no ledger at {ledger}; legacy candidates from "
                  f"{films_dir}/ + metrics {metrics_path}")
    joined = outlier_multiples(join(candidates, load_metrics(metrics_path)))
    result = recut_nominations(joined, limit=limit)
    result["source"] = source
    result["candidate_n"] = len(candidates)
    return result


def report_markdown(result: dict) -> str:
    return (f"# Re-cut nominations\n\nSource: {result.get('source', '-')}\n\n"
            + recut_report_markdown(result))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", default=None,
                    help="metrics CSV or JSON pull (slug/title, views, "
                         "age_hours or age in days)")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER)
    ap.add_argument("--films-dir", default=DEFAULT_FILMS_DIR)
    ap.add_argument("--limit", type=int, default=RECUT_LIMIT,
                    help=f"proof re-cut slots, 1..{RECUT_LIMIT} (D10)")
    ap.add_argument("--format", choices=("md", "json"), default="md")
    ap.add_argument("--out", default=None, help="write report here too")
    args = ap.parse_args(argv)
    try:
        result = nominate(args.metrics, ledger_path=args.ledger,
                          films_dir=args.films_dir, limit=args.limit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    text = (json.dumps(result, indent=2, sort_keys=True) + "\n"
            if args.format == "json" else report_markdown(result))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
