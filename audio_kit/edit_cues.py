"""Edits music cue sidecar (Rig v3, F1.3, D6).

The master keeps the house score. This sidecar gives exact card and
swell times so licensed music can land its peak in Edits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _cards(spec: dict) -> list[dict]:
    hud = spec.get("hud") if isinstance(spec.get("hud"), dict) else {}
    cards = hud.get("cards") or spec.get("cards") or []
    return [card for card in cards if isinstance(card, dict)]


def _card_times(card: dict, duration_sec: float) -> tuple[float, float]:
    if card.get("t_start") is not None or card.get("t_end") is not None:
        return float(card.get("t_start", 0.0)), float(card.get("t_end", duration_sec))
    return float(card.get("u_start", 0.0)) * duration_sec, float(card.get("u_end", 0.0)) * duration_sec


def build_edit_cues(
    spec_dict: dict,
    duration_sec: float,
    fps: int = 30,
    peak_swell_sec: float | None = None,
) -> dict:
    """Build cue times in seconds and frames for one film variant."""
    spec = spec_dict or {}
    duration = float(duration_sec or spec.get("duration_sec") or 0.0)
    if duration <= 0:
        raise ValueError("duration_sec must be positive")
    fps = int(fps or spec.get("fps") or 30)

    card_cues = []
    for index, card in enumerate(_cards(spec)):
        t_start, t_end = _card_times(card, duration)
        card_cues.append(
            {
                "id": str(card.get("id") or f"c{index + 1}"),
                "preset": card.get("preset"),
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "frame_start": int(round(t_start * fps)),
                "frame_end": int(round(t_end * fps)),
            }
        )

    if peak_swell_sec is None:
        peak_swell_sec = spec.get("peak_swell_sec")
    if peak_swell_sec is None and isinstance(spec.get("audio"), dict):
        peak_swell_sec = spec["audio"].get("peak_swell_sec")
    if peak_swell_sec is None:
        # Default: the swell lands as Card 5, the reference snapshot, opens.
        peak_swell_sec = card_cues[-1]["t_start"] if card_cues else duration * 0.82
    peak = max(0.0, min(duration, float(peak_swell_sec)))

    loop = spec.get("loop") if isinstance(spec.get("loop"), dict) else {}
    loop_seamless = bool(loop.get("seamless", spec.get("loop_seamless", False)))

    return {
        "slug": spec.get("slug"),
        "duration_sec": duration,
        "fps": fps,
        "t_hook_frame0": 0.0,
        "frame_hook_frame0": 0,
        "cards": card_cues,
        "t_peak_swell": round(peak, 3),
        "frame_peak_swell": int(round(peak * fps)),
        "t_loop_seam": round(duration, 3),
        "frame_loop_seam": int(round(duration * fps)),
        "loop_seamless": loop_seamless,
    }


def write_edit_cues(out_dir: str | Path, cues: dict) -> dict:
    """Write edit_cues.json and EDITS_CUE_SHEET.md. Return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "edit_cues.json"
    md_path = out / "EDITS_CUE_SHEET.md"
    json_path.write_text(json.dumps(cues, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Edits cue sheet",
        "",
        f"Slug: {cues.get('slug') or 'unknown'}",
        f"Duration: {cues.get('duration_sec')}s at {cues.get('fps')} fps",
        "",
        "Mute or replace the house score in Edits. Land the licensed track swell on t_peak_swell.",
        "",
        "| Cue | Time (s) | Frame |",
        "| --- | ---: | ---: |",
        f"| Hook frame 0 | {cues.get('t_hook_frame0')} | {cues.get('frame_hook_frame0')} |",
    ]
    for card in cues.get("cards") or []:
        lines.append(f"| {card['id']} start | {card['t_start']} | {card['frame_start']} |")
        lines.append(f"| {card['id']} end | {card['t_end']} | {card['frame_end']} |")
    lines.append(f"| Peak swell | {cues.get('t_peak_swell')} | {cues.get('frame_peak_swell')} |")
    lines.append(f"| Loop seam | {cues.get('t_loop_seam')} | {cues.get('frame_loop_seam')} |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
