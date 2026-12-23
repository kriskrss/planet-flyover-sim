"""Timed phrase captions for narrated exceptions (Rig v4 F8.2).

Only for named narrated_sim exceptions. Silent sims carry five cards and
zero captions (v3 D2): validate_mode hard-fails captions on silent_sim.
Phrases are <= 42 chars, one line, in the reserved band y in [1360, 1460]
(1080x1920). Collision avoidance: when an active five-card box overlaps
the caption band, the caption shifts above the card box; if no clear
slot exists the phrase is dropped and reported, never drawn over a card.
Exports clean .srt sidecars.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MAX_CHARS = 42
BAND_Y = (1360, 1460)
PILL_H = 64


def validate_mode(mode: str) -> None:
    if mode != "narrated_sim":
        raise ValueError(
            f"phrase captions only for narrated_sim exceptions, not {mode!r} "
            "(silent sims carry five cards, zero captions)")


def load_phrases(path: str | Path) -> list[dict]:
    """Load .json [{start_sec, end_sec, text}] or .vtt phrase sidecar."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        rows = json.loads(p.read_text(encoding="utf-8"))
        phrases = [{"start_sec": float(r["start_sec"]),
                    "end_sec": float(r["end_sec"]),
                    "text": str(r["text"]).strip()} for r in rows]
    else:
        phrases, cur = [], None
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*"
                         r"(\d+):(\d+):(\d+)[.,](\d+)", line.strip())
            if m:
                g = [int(x) for x in m.groups()]
                cur = {"start_sec": g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                       "end_sec": g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                       "text": ""}
                phrases.append(cur)
            elif cur is not None and line.strip() and line.strip() != "WEBVTT":
                cur["text"] = (cur["text"] + " " + line.strip()).strip()
    for ph in phrases:
        if len(ph["text"]) > MAX_CHARS:
            raise ValueError(
                f"phrase over {MAX_CHARS} chars: {ph['text']!r}")
        if ph["end_sec"] <= ph["start_sec"]:
            raise ValueError(f"phrase end <= start: {ph}")
    return sorted(phrases, key=lambda x: x["start_sec"])


def _overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_caption(card_boxes: list[tuple], width: int = 1080,
                  height: int = 1920) -> tuple[int, int, int, int] | None:
    """Caption pill box avoiding active card boxes.

    Default slot is the reserved band. If a card overlaps it, try slots
    stacked above the highest overlapping card. None when no slot fits
    above the safe top (180) without overlap: caller drops the phrase.
    """
    sx, sy = width / 1080.0, height / 1920.0
    # Right edge clears the Reels icon stack (x > 890).
    x0, x1 = int(84 * sx), int(890 * sx)
    pill_h = int(PILL_H * sy)
    y1 = int(BAND_Y[1] * sy)
    for _ in range(6):
        box = (x0, y1 - pill_h, x1, y1)
        hit = [b for b in card_boxes if _overlaps(box, b)]
        if not hit:
            return box
        y1 = int(min(b[1] for b in hit)) - int(16 * sy)
        if y1 - pill_h < int(180 * sy):
            return None
    return None


def active_phrase(phrases: list[dict], t_sec: float) -> dict | None:
    for ph in phrases:
        if ph["start_sec"] <= t_sec < ph["end_sec"]:
            return ph
    return None


def to_srt(phrases: list[dict]) -> str:
    def ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    blocks = [f"{i}\n{ts(p['start_sec'])} --> {ts(p['end_sec'])}\n{p['text']}"
              for i, p in enumerate(phrases, 1)]
    return "\n\n".join(blocks) + "\n"
