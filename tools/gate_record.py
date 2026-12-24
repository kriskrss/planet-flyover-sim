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
    # Rig v7 Phase 2: hybrid block is typed; an invalid declaration
    # fails here instead of compiling a wrong AI label.
    from sim_core.spec_schema import HybridSpec

    hybrid = HybridSpec.model_validate(spec.get("hybrid") or {}).model_dump()
    hybrid_enabled = bool(hybrid["enabled"])
    waivers = _waiver_keys(spec)
    artefacts = {}
    for name in ARTEFACTS:
        p = out / name
        artefacts[name] = ({"bytes": p.stat().st_size, "sha256": _sha256(p)}
                           if p.is_file() else None)
    # Publish approval is bound, not claimed (Rig v7 fix): the named
    # gate record written by tools.gate_results and, for hybrid
    # films, the hybrid report must both carry the sha256 of the
    # current spec.yaml and out/master.mp4. Arbitrary gate names, a
    # stale record from an older master/spec, or an unbound hybrid
    # "passed" flag compile publish_approved false with the reason
    # recorded in publish_blockers.
    from tools.gate_results import (
        validate_gate_results,
        validate_hybrid_overlay_report,
    )

    slug = spec.get("slug") or film_dir.name
    spec_sha = _sha256(film_dir / "spec.yaml")
    master_sha = (artefacts.get("master.mp4") or {}).get("sha256")
    gates_pass, gate_blockers = validate_gate_results(
        _load_json(out / "gate_results.json"), slug=slug,
        spec_sha256=spec_sha, master_sha256=master_sha,
        spec_raw=spec, spec_path=film_dir / "spec.yaml")
    hybrid_verified = None
    publish_blockers = list(gate_blockers)
    generation_route = "rig_only"
    if hybrid_enabled:
        generation_route = "hybrid_overlay"
        hybrid_verified, hybrid_blockers = validate_hybrid_overlay_report(
            _load_json(out / "hybrid_overlay_report.json"), slug=slug,
            spec_sha256=spec_sha, master_sha256=master_sha)
        publish_blockers += hybrid_blockers
    if waivers:
        publish_blockers.append(
            "active waivers: " + ", ".join(waivers))
    from sim_core.spec_schema import FormatTrialSpec

    # Approved formats (rubric, Dec 23, 2026): recorded, no longer a blocker.
    formats = FormatTrialSpec.model_validate(spec.get("format_trial") or {}).active()
    if not artefacts.get("master.mp4"):
        publish_blockers.append("out/master.mp4 missing")
    # Disclosure stays on unless a spec opts out in writing, and a film
    # with generated footage can never opt out.
    ai_disclosure = packaging.get("youtube_ai_synthetic_scene")
    ai_disclosure = True if ai_disclosure is None else bool(ai_disclosure)
    if hybrid_enabled and not ai_disclosure:
        publish_blockers.append(
            "packaging.youtube_ai_synthetic_scene is false on a film "
            "with generated footage")
        ai_disclosure = True
    publish_approved = not publish_blockers
    return {
        "slug": spec.get("slug") or film_dir.name,
        "schema_version": spec.get("schema_version"),
        "title": packaging.get("title") or spec.get("title"),
        "duration_sec": spec.get("duration_sec"),
        "youtube_ai_synthetic_scene": ai_disclosure,
        "generation_route": generation_route,
        "instagram_ai_label": hybrid_enabled,
        "visual_bar": spec.get("visual_bar"),
        "hybrid": hybrid if hybrid_enabled else None,
        "hybrid_verified": hybrid_verified if hybrid_enabled else None,
        "waivers": waivers,
        "optional_formats": formats,
        # Publish approval needs the bound gate record on this exact
        # master and spec, zero waivers, and a bound hybrid report
        # when hybrid; compiling a pack alone never grants it.
        "gates_pass": gates_pass,
        "publish_approved": publish_approved,
        "publish_blockers": publish_blockers,
        "review_required": not publish_approved,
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
        f"- Generation route: {pack['generation_route']}",
        f"- Instagram AI label: {'Yes' if pack['instagram_ai_label'] else 'No'}",
        f"- Publish approved: {'Yes' if pack['publish_approved'] else 'No'}",
        f"- Waivers: {', '.join(pack['waivers']) or 'none'}",
        "",
        "## Publish blockers",
        "",
    ]
    lines += [f"- {b}" for b in pack.get("publish_blockers") or []] \
        or ["- none"]
    lines += [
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
                      "publish_approved": pack["publish_approved"],
                      "publish_blockers": pack["publish_blockers"],
                      "missing_artefacts": pack["missing_artefacts"]}, indent=2))
    return 0 if pack["publish_approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
