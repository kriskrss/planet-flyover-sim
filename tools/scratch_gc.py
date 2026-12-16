"""Bounded scratch garbage collector (Rig v4 F1.2).

Reaps render scratch only: ``films/*/out/**/frames_3d`` and
``frames_comp`` directories whose newest file is older than the age
window. Dry-run is the default; deletion needs ``--apply``.
Masters, specs, truth, previews, and gate records are never touched:
only the two named scratch directory kinds are ever candidates.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

SCRATCH_DIRS = ("frames_3d", "frames_comp")
PROTECTED_NAMES = {"master.mp4", "ig.mp4", "spec.yaml", "SCRIPT.md",
                   "GATE.md", "truth_frames.npz", "truth_summary.json"}


def _dir_stats(path: Path) -> tuple[int, int, float]:
    total, count, newest = 0, 0, 0.0
    for f in path.rglob("*"):
        if f.is_file():
            st = f.stat()
            total += st.st_size
            count += 1
            newest = max(newest, st.st_mtime)
    return total, count, newest


def scan(root: Path, max_age_hours: float = 72.0,
         now: float | None = None, slug: str | None = None) -> list[dict]:
    """Candidate scratch dirs older than the window, largest first.

    With slug set, only that film's out tree is scanned (build-end GC
    scoped to the built film, Rig v5). Global purge stays manual.
    """
    now = time.time() if now is None else now
    cutoff = now - max_age_hours * 3600.0
    found = []
    films = root / "films"
    if not films.is_dir():
        return found
    outs = sorted(films.glob("*/out"))
    if slug:
        outs = [o for o in outs if o.parent.name == slug]
    for out in outs:
        for cand in sorted(out.rglob("*")):
            if not cand.is_dir() or cand.name not in SCRATCH_DIRS:
                continue
            # Never descend into a candidate's children as candidates.
            if any(part in SCRATCH_DIRS for part in cand.relative_to(out).parts[:-1]):
                continue
            size, count, newest = _dir_stats(cand)
            if count and newest < cutoff:
                found.append({
                    "path": str(cand), "bytes": size, "files": count,
                    "age_hours": round((now - newest) / 3600.0, 1),
                    "slug": out.parent.name,
                })
    return sorted(found, key=lambda d: -d["bytes"])


def apply_gc(candidates: list[dict]) -> dict:
    deleted, freed, errors = 0, 0, []
    for cand in candidates:
        path = Path(cand["path"])
        if path.name not in SCRATCH_DIRS:
            errors.append(f"refused non-scratch dir {path}")
            continue
        if any(p.name in PROTECTED_NAMES for p in path.rglob("*") if p.is_file()):
            errors.append(f"refused {path}: contains protected file")
            continue
        try:
            shutil.rmtree(path)
            deleted += 1
            freed += cand["bytes"]
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    return {"deleted_dirs": deleted, "freed_bytes": freed, "errors": errors}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--max-age-hours", type=float, default=72.0)
    ap.add_argument("--apply", action="store_true",
                    help="actually delete (default is dry-run report only)")
    ap.add_argument("--slug", default=None,
                    help="only scan this film's out tree (build-end scope)")
    args = ap.parse_args(argv)
    candidates = scan(args.root, args.max_age_hours, slug=args.slug)
    report = {
        "dry_run": not args.apply,
        "max_age_hours": args.max_age_hours,
        "candidate_dirs": len(candidates),
        "candidate_bytes": sum(c["bytes"] for c in candidates),
        "candidate_files": sum(c["files"] for c in candidates),
        "candidates": candidates,
    }
    if args.apply:
        report.update(apply_gc(candidates))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
