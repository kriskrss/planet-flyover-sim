"""Automated GATE.md + upload_pack.json compiler (Rig v4 F1.3).

Reads a film's spec.yaml and out/ artefacts (truth_summary.json,
hook_report.json, edit_cues.json, telemetry_manifest.json when present)
and writes films/<slug>/GATE.md plus out/upload_pack.json.
Deterministic: same inputs, same bytes. Missing artefacts are recorded
as missing, never invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ARTEFACTS = ("truth_summary.json", "hook_report.json", "edit_cues.json",
             "telemetry_manifest.json", "master.mp4", "ig.mp4")


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _waiver_keys(node, prefix="") -> list[str]:
    """Every nested *_waiver_reason key path in a spec, sorted.

    Waivers hide under look/camera, not only at top level; a
    publish-approval scan that reads top-level keys misses the
    cosmic occupancy waiver that defined the Dec 17 defect.
    """
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).endswith("waiver_reason") and value:
                found.append(path)
            found.extend(_waiver_keys(value, path))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found.extend(_waiver_keys(value, f"{prefix}[{i}]"))
    return sorted(found)


def compile_pack(film_dir: Path) -> dict:
    spec = yaml.safe_load((film_dir / "spec.yaml").read_text(encoding="utf-8")) or {}
    out = film_dir / "out"
    packaging = spec.get("packaging") or {}
    summary = _load_json(out / "truth_summary.json") or {}
    cues = _load_json(out / "edit_cues.json") or {}
    artefacts = {}
    for name in ARTEFACTS:
        p = out / name
        artefacts[name] = ({"bytes": p.stat().st_size, "sha256": _sha256(p)}
                           if p.is_file() else None)
    return {
        "slug": spec.get("slug") or film_dir.name,
        "schema_version": spec.get("schema_version"),
        "title": packaging.get("title") or spec.get("title"),
        "duration_sec": spec.get("duration_sec"),
        "youtube_ai_synthetic_scene": True,
        "generation_route": "hybrid_restyle" if (spec.get("hybrid") or {}).get("enabled") else "rig_only",
        "instagram_ai_label": bool((spec.get("hybrid") or {}).get("enabled")),
        "visual_bar": spec.get("visual_bar"),
        "waivers": _waiver_keys(spec),
        # Publish approval needs the full gate stream on a master;
        # compiling a pack never grants it by itself.
        "publish_approved": False,
        "review_required": True,
        "disclosures": summary.get("disclosures") or [],
        "edit_cues": cues,
        "artefacts": artefacts,
        "missing_artefacts": [n for n, v in artefacts.items() if v is None],
    }


def render_gate_md(pack: dict) -> str:
    lines = [
        f"# Gate record: {pack['slug']}",
        "",
        f"- Title: {pack['title']}",
        f"- Schema version: {pack['schema_version']}",
        f"- Duration: {pack['duration_sec']} s",
        f"- YouTube AI disclosure: {'Yes' if pack['youtube_ai_synthetic_scene'] else 'No'}",
        "",
        "## Artefacts",
        "",
    ]
    for name, info in pack["artefacts"].items():
        if info is None:
            lines.append(f"- {name}: MISSING")
        else:
            lines.append(f"- {name}: {info['bytes']} bytes, sha256 {info['sha256'][:16]}")
    lines += ["", "## Disclosures", ""]
    lines += [f"- {d}" for d in pack["disclosures"]] or ["- none recorded"]
    lines.append("")
    return "\n".join(lines)


def write_gate_record(film_dir: Path) -> dict:
    pack = compile_pack(film_dir)
    (film_dir / "out").mkdir(parents=True, exist_ok=True)
    (film_dir / "out" / "upload_pack.json").write_text(
        json.dumps(pack, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (film_dir / "GATE.md").write_text(render_gate_md(pack), encoding="utf-8")
    return pack


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film_dir", type=Path)
    args = ap.parse_args(argv)
    pack = write_gate_record(args.film_dir)
    print(json.dumps({"slug": pack["slug"],
                      "missing_artefacts": pack["missing_artefacts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
