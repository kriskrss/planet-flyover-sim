"""Retime a film spec to one variant duration (Rig v3, finding 6).

Writes a standalone spec YAML with duration_sec set to the variant,
camera keyframe and timeline clock times scaled by the same ratio,
and card u windows unchanged. Makefile build VARIANT=<sec> builds
from this spec into out/<sec>s/, so each variant renders its own
master instead of rebuilding the base cut three times.

Usage:
    python tools/build_variant.py films/<slug>/spec.yaml 30 \
        --out films/<slug>/out/30s/spec.yaml
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_core.spec_schema import load_spec  # noqa: E402


def retime_spec(spec_dict: dict, duration_sec: float) -> dict:
    """Return a copy of spec_dict retimed to duration_sec."""
    if float(duration_sec) <= 0:
        raise ValueError("duration_sec must be positive")
    spec = copy.deepcopy(spec_dict)
    base = float(spec.get("duration_sec") or 0.0)
    if base <= 0:
        raise ValueError("spec duration_sec must be positive")
    ratio = float(duration_sec) / base
    spec["duration_sec"] = float(duration_sec)
    spec["variants"] = [float(duration_sec)]

    # Every absolute t_sec in the spec (camera keyframes, timeline
    # and epoch clock schedules, events) scales with the cut.
    def _scale_t(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "t_sec" and isinstance(value, (int, float)):
                    node[key] = round(float(value) * ratio, 6)
                else:
                    _scale_t(value)
        elif isinstance(node, list):
            for item in node:
                _scale_t(item)

    _scale_t(spec)

    hud = spec.get("hud") or {}
    if hud.get("format") == "five_cards_v1" and hud.get("cards"):
        # u windows scale with duration, but minimum hold/gap in
        # seconds does not. Retime through the variant compiler and
        # write back u windows that satisfy both at this duration.
        from sim_core.variants import retime_cards

        timed = retime_cards(
            hud["cards"], float(duration_sec),
            min_gap_sec=float(hud.get("min_card_gap_sec", 1.5)),
        )
        for card, tcard in zip(hud["cards"], timed):
            card["u_start"] = round(tcard["t_start"] / float(duration_sec), 6)
            card["u_end"] = round(tcard["t_end"] / float(duration_sec), 6)
    for card in hud.get("cards") or []:
        if not isinstance(card, dict):
            continue
        # u windows are duration-relative and stay as authored.
        for key in ("t_start_sec", "t_end_sec"):
            if card.get(key) is not None:
                card[key] = round(float(card[key]) * ratio, 6)
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retime a spec to a variant duration")
    parser.add_argument("spec", help="source spec.yaml")
    parser.add_argument("duration_sec", type=float)
    parser.add_argument("--out", required=True, help="retimed spec.yaml to write")
    args = parser.parse_args(argv)

    spec = load_spec(args.spec)
    retimed = retime_spec(spec.model_dump(), args.duration_sec)
    # Validate the retimed spec before writing it.
    from sim_core.spec_schema import FilmSpec

    FilmSpec.model_validate(retimed)

    import yaml

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(retimed, sort_keys=False), encoding="utf-8")
    print(f"Wrote {out} ({args.duration_sec:g}s variant of {spec.slug})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
