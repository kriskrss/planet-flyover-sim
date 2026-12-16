"""Gate A2: packaging claims checked against baked truth (Rig v3, F1.3).

Title rules from D10: hard fail over 55 chars or with a colon subtitle.
Warn when the title sits outside the 31 to 45 char band. Every numeric
claim must match truth_summary within its tolerance. A range truth value
needs range wording, about or to, in the claim text.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

TITLE_MAX_CHARS = 55
TITLE_BAND = (31, 45)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _lookup(truth: dict, key: str | None) -> Any:
    if not key:
        return None
    node: Any = truth
    for part in str(key).split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _range_bounds(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        return None
    low = value.get("min", value.get("low"))
    high = value.get("max", value.get("high"))
    if _is_number(low) and _is_number(high):
        return float(low), float(high)
    return None


def check_packaging(packaging: dict, truth_summary: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors fail the gate."""
    errors: list[str] = []
    warnings: list[str] = []
    packaging = packaging or {}
    truth_summary = truth_summary or {}

    title = packaging.get("title")
    if not title or not str(title).strip():
        errors.append("packaging.title is missing")
    else:
        title = str(title).strip()
        if ":" in title:
            errors.append(f"title has a colon subtitle, not allowed: {title!r}")
        if len(title) > TITLE_MAX_CHARS:
            errors.append(f"title is {len(title)} chars, hard limit is {TITLE_MAX_CHARS}: {title!r}")
        elif not (TITLE_BAND[0] <= len(title) <= TITLE_BAND[1]):
            warnings.append(
                f"title is {len(title)} chars, outside the {TITLE_BAND[0]} to {TITLE_BAND[1]} char band: {title!r}"
            )

    claims = packaging.get("claims") or []
    if not isinstance(claims, list):
        errors.append("packaging.claims must be a list")
        return errors, warnings

    for index, claim in enumerate(claims):
        if not isinstance(claim, dict):
            errors.append(f"claim {index + 1} must be a mapping")
            continue
        label = str(claim.get("label") or claim.get("truth_key") or f"claim {index + 1}")
        truth_key = claim.get("truth_key")
        if not truth_key:
            errors.append(f"{label}: claim has no truth_key")
            continue
        actual = _lookup(truth_summary, truth_key)
        if actual is None:
            errors.append(f"{label}: truth_key {truth_key!r} is missing from truth_summary")
            continue
        expected = claim.get("expected")
        if not _is_number(expected):
            errors.append(f"{label}: claim expected value must be a number, got {expected!r}")
            continue
        expected = float(expected)
        tol = claim.get("tol")
        tol = float(tol) if _is_number(tol) else max(1e-9, abs(expected) * 1e-9)

        bounds = _range_bounds(actual)
        if bounds is not None:
            low, high = bounds
            text = " ".join(
                str(claim.get(key) or "") for key in ("label", "text", "display", "value_text")
            )
            if not re.search(r"\b(about|to)\b", text, flags=re.IGNORECASE):
                errors.append(
                    f"{label}: truth is a range {low:g} to {high:g}, claim text needs range wording (about or to)"
                )
            # Hard fail (Rig v5, JARVIS D7): the exact midpoint of a
            # range asserted as the value, without naming it as the
            # midpoint, claims a precision the range does not support.
            midpoint = (low + high) / 2.0
            if abs(expected - midpoint) <= max(1e-9, abs(midpoint) * 1e-9) \
                    and "midpoint" not in text.lower():
                errors.append(
                    f"{label}: expected {expected:g} is the exact midpoint "
                    f"of range {low:g} to {high:g}; state the range or "
                    "label the value as the midpoint")
            if expected < low - tol or expected > high + tol:
                errors.append(
                    f"{label}: expected {expected:g} is outside the truth range {low:g} to {high:g} (tol {tol:g})"
                )
            continue

        if not _is_number(actual):
            errors.append(f"{label}: truth value for {truth_key!r} is not numeric: {actual!r}")
            continue
        if abs(float(actual) - expected) > tol:
            errors.append(
                f"{label}: claim says {expected:g}, truth_summary says {float(actual):g} (tol {tol:g})"
            )
    return errors, warnings


def _load_spec(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    data = yaml.safe_load(text)
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate A2 claim check")
    parser.add_argument("spec_yaml", help="film spec YAML with a packaging block")
    parser.add_argument("truth_summary_json", help="truth_summary.json from the bake")
    args = parser.parse_args(argv)

    spec = _load_spec(Path(args.spec_yaml))
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else spec
    truth = json.loads(Path(args.truth_summary_json).read_text(encoding="utf-8"))
    if isinstance(truth.get("truth_summary"), dict):
        truth = truth["truth_summary"]

    errors, warnings = check_packaging(packaging, truth)
    if int(spec.get("schema_version", 1) or 1) >= 3 and not (packaging.get("claims") or []):
        errors.append("schema v3 film declares no packaging claims; Gate A2 has nothing to check")
    for warning in warnings:
        print(f"WARN {warning}")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"Gate A2 FAIL: {len(errors)} error(s), {len(warnings)} warning(s)")
        return 1
    print(f"Gate A2 PASS: 0 errors, {len(warnings)} warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
