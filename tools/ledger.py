"""Experiment telemetry manifest and ledger (Rig v3, F1.3).

One manifest per built variant. Append it to a JSONL ledger so hook,
length, card, and claim choices can be read back against results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hud_overlay.five_cards import card_word_count  # noqa: E402


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def telemetry_manifest(
    spec_dict: dict,
    variant_id: str,
    master_sha256: str | None = None,
) -> dict:
    """Build the telemetry record for one film variant."""
    spec = spec_dict or {}
    packaging = _as_dict(spec.get("packaging"))
    hud = _as_dict(spec.get("hud"))
    hook = _as_dict(spec.get("hook_opening"))
    loop = _as_dict(spec.get("loop"))
    cards = [c for c in (hud.get("cards") or spec.get("cards") or []) if isinstance(c, dict)]
    title = str(packaging.get("title") or spec.get("title") or "")

    duration = spec.get("duration_sec")
    if isinstance(variant_id, str) and variant_id.endswith("s"):
        try:
            duration = float(variant_id[:-1])
        except ValueError:
            pass

    return {
        "slug": spec.get("slug"),
        "variant_id": variant_id,
        "duration_sec": float(duration) if duration is not None else None,
        "hook_mode": hook.get("mode") or spec.get("hook_mode"),
        "card_word_counts": [card_word_count(card) for card in cards],
        "title": title,
        "title_chars": len(title),
        "topic_class": packaging.get("topic_class") or spec.get("topic_class"),
        "series_id": spec.get("series_id") or _as_dict(spec.get("series")).get("id"),
        "is_news_peg": bool(packaging.get("is_news_peg", spec.get("is_news_peg", False))),
        "peg_lag_hours": packaging.get("peg_lag_hours", spec.get("peg_lag_hours")),
        "loop_seamless": bool(loop.get("seamless", spec.get("loop_seamless", False))),
        "master_sha256": master_sha256,
    }


def append_ledger(path: str | Path, manifest: dict) -> Path:
    """Append one manifest as a JSON line. Creates parent folders."""
    ledger_path = Path(path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, sort_keys=True) + "\n")
    return ledger_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write one telemetry ledger row")
    parser.add_argument("--spec", required=True, help="film spec YAML or JSON")
    parser.add_argument("--variant", default="45s")
    parser.add_argument("--ledger", default="data/experiment_ledger.jsonl")
    parser.add_argument("--master-sha256", default=None)
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    if spec_path.suffix.lower() == ".json":
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    else:
        import yaml

        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    manifest = telemetry_manifest(spec, args.variant, master_sha256=args.master_sha256)
    append_ledger(args.ledger, manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
