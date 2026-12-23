"""Bounded scratch garbage collector (Rig v4 F1.2, Rig v8 P1-4).

Reaps render scratch only: ``films/*/out/**/`` scratch directories
(``frames_3d``, ``frames_comp``, ``preview_3d``, ``preview_comp``,
``frames_hybrid_base``) and scratch files (``score_raw.wav``) whose
newest file is older than the age window, or immediately (age 0) when
``--immediate`` is passed and ``out/upload_pack.json`` has
``publish_approved == true``. Dry-run is the default; deletion needs
``--apply``. Masters, specs, truth, and gate records are never touched:
only the named scratch directory/file kinds are ever candidates.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

SCRATCH_DIRS = (
    "frames_3d",
    "frames_comp",
    "preview_3d",
    "preview_comp",
    "frames_hybrid_base",
)
SCRATCH_FILES = ("score_raw.wav",)
PROTECTED_NAMES = {
    "master.mp4",
    "ig.mp4",
    "spec.yaml",
    "SCRIPT.md",
    "GATE.md",
    "truth_frames.npz",
    "truth_summary.json",
    "upload_pack.json",
    "gate_results.json",
}


def _dir_stats(path: Path) -> tuple[int, int, float]:
    total, count, newest = 0, 0, 0.0
    for f in path.rglob("*"):
        if f.is_file():
            st = f.stat()
            total += st.st_size
            count += 1
            newest = max(newest, st.st_mtime)
    return total, count, newest


def _is_publish_approved(out_dir: Path) -> bool:
    pack_path = out_dir / "upload_pack.json"
    if not pack_path.is_file():
        return False
    try:
        data = json.loads(pack_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("publish_approved") is True


def scan(root: Path, max_age_hours: float = 72.0,
         now: float | None = None, slug: str | None = None,
         immediate: bool = False) -> list[dict]:
    """Candidate scratch dirs/files older than the window, largest first.

    With ``slug`` set, only that film's out tree is scanned (build-end GC
    scoped to the built film, Rig v5). Global purge stays manual.
    With ``immediate=True``, ``max_age_hours`` is forced to 0 and a film's
    out tree is only eligible when ``out/upload_pack.json`` has
    ``publish_approved == true``.
    """
    now = time.time() if now is None else now
    effective_age = 0.0 if immediate else max_age_hours
    cutoff = now - effective_age * 3600.0
    found = []
    films = root / "films"
    if not films.is_dir():
        return found
    outs = sorted(films.glob("*/out"))
    if slug:
        outs = [o for o in outs if o.parent.name == slug]
    for out in outs:
        if immediate and not _is_publish_approved(out):
            continue
        for cand in sorted(out.rglob("*")):
            rel_parts = cand.relative_to(out).parts
            # Never descend into a scratch dir's children as candidates.
            if any(part in SCRATCH_DIRS for part in rel_parts[:-1]):
                continue
            if cand.is_dir() and cand.name in SCRATCH_DIRS:
                size, count, newest = _dir_stats(cand)
                eligible = (count > 0) and (
                    newest <= cutoff if immediate else newest < cutoff
                )
                if eligible:
                    found.append({
                        "path": str(cand),
                        "kind": "dir",
                        "bytes": size,
                        "files": count,
                        "age_hours": round(max(0.0, (now - newest) / 3600.0), 1),
                        "slug": out.parent.name,
                    })
            elif cand.is_file() and cand.name in SCRATCH_FILES:
                st = cand.stat()
                newest = st.st_mtime
                eligible = newest <= cutoff if immediate else newest < cutoff
                if eligible:
                    found.append({
                        "path": str(cand),
                        "kind": "file",
                        "bytes": st.st_size,
                        "files": 1,
                        "age_hours": round(max(0.0, (now - newest) / 3600.0), 1),
                        "slug": out.parent.name,
                    })
    return sorted(found, key=lambda d: -d["bytes"])


def apply_gc(candidates: list[dict]) -> dict:
    deleted_dirs, deleted_files, freed, errors = 0, 0, 0, []
    for cand in candidates:
        path = Path(cand["path"])
        if path.name in PROTECTED_NAMES:
            errors.append(f"refused protected path {path}")
            continue
        if path.is_dir() and path.name in SCRATCH_DIRS:
            if any(p.name in PROTECTED_NAMES for p in path.rglob("*") if p.is_file()):
                errors.append(f"refused {path}: contains protected file")
                continue
            try:
                shutil.rmtree(path)
                deleted_dirs += 1
                freed += cand["bytes"]
            except OSError as exc:
                errors.append(f"{path}: {exc}")
        elif path.is_file() and path.name in SCRATCH_FILES:
            try:
                path.unlink()
                deleted_files += 1
                freed += cand["bytes"]
            except OSError as exc:
                errors.append(f"{path}: {exc}")
        else:
            errors.append(f"refused non-scratch path {path}")
    return {
        "deleted_dirs": deleted_dirs,
        "deleted_files": deleted_files,
        "freed_bytes": freed,
        "errors": errors,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--max-age-hours", type=float, default=72.0)
    ap.add_argument("--immediate", action="store_true",
                    help="max_age_hours=0 gated on out/upload_pack.json publish_approved==true")
    ap.add_argument("--apply", action="store_true",
                    help="actually delete (default is dry-run report only)")
    ap.add_argument("--slug", default=None,
                    help="only scan this film's out tree (build-end scope)")
    args = ap.parse_args(argv)
    effective_age = 0.0 if args.immediate else args.max_age_hours
    candidates = scan(
        args.root,
        max_age_hours=effective_age,
        slug=args.slug,
        immediate=args.immediate,
    )
    report = {
        "dry_run": not args.apply,
        "immediate": args.immediate,
        "max_age_hours": effective_age,
        "candidate_dirs": sum(1 for c in candidates if c.get("kind", "dir") == "dir"),
        "candidate_files_entries": sum(1 for c in candidates if c.get("kind") == "file"),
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
