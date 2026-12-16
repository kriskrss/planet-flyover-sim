"""Legacy spec to schema 3 converter (Rig v5 Phase 5).

Bring-forward rule: when a legacy film is re-rendered, it first comes
to schema 3 so Gates A2 and B3 apply. This tool rewrites the spec in
place (schema_version, five-card format kept as authored, packaging
claims required). It fails loud where it cannot convert: a spec with
no packaging claims has nothing for Gate A2 to check, and numbers are
never lifted silently from SCRIPT.md prose into claims.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def migrate(spec: dict) -> dict:
    """Return the schema 3 spec dict, or raise ValueError."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be a mapping")
    out = dict(spec)
    packaging = dict(out.get("packaging") or {})
    claims = packaging.get("claims") or []
    if not claims:
        raise ValueError(
            "no packaging claims: Gate A2 would have nothing to check; "
            "author claims bound to bake truth keys first")
    if not str(packaging.get("title") or "").strip():
        raise ValueError("packaging.title missing: author a title first")
    out["schema_version"] = 3
    out["packaging"] = packaging
    out.setdefault("hook_opening", {"mode": "payoff_frame_zero",
                                    "trail_preroll_yr": 1.0})
    out.setdefault("loop", {"seamless": False})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--check", action="store_true",
                    help="report only, write nothing")
    args = ap.parse_args(argv)
    raw = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    try:
        out = migrate(raw)
    except ValueError as exc:
        print(f"migrate_to_v3: cannot convert {args.spec}: {exc}",
              file=sys.stderr)
        return 2
    if args.check:
        print(f"{args.spec}: convertible to schema 3")
        return 0
    args.spec.write_text(yaml.safe_dump(out, sort_keys=False),
                         encoding="utf-8")
    print(f"{args.spec}: now schema_version 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
