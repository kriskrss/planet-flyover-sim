"""Mission trajectory segments and franchise registry (Rig v4 F3.3).

Pure model + validation. Bake/runner wiring is a follow-up edit.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass(frozen=True)
class MissionSegment:
    label: str
    color_hex: str
    t_end_sec: float | None = None
    t_utc_end: str | None = None

    def validate(self) -> "MissionSegment":
        if not self.label.strip():
            raise ValueError("segment label is empty")
        if not _HEX.match(self.color_hex):
            raise ValueError(f"segment color must be #RRGGBB, got {self.color_hex!r}")
        if self.t_end_sec is None and not self.t_utc_end:
            raise ValueError(f"segment {self.label!r} needs an end time")
        return self


def validate_segments(segments: list[MissionSegment],
                      duration_sec: float | None = None) -> list[MissionSegment]:
    if not segments:
        raise ValueError("mission needs at least one segment")
    out, last = [], -1.0
    for seg in segments:
        seg.validate()
        if seg.t_end_sec is not None:
            if seg.t_end_sec <= last:
                raise ValueError("segment end times must increase")
            last = seg.t_end_sec
        out.append(seg)
    if duration_sec is not None and last > duration_sec:
        raise ValueError("last segment ends past film duration")
    return out


def active_segment(segments: list[MissionSegment], t_sec: float) -> MissionSegment:
    for seg in segments:
        if seg.t_end_sec is not None and t_sec <= seg.t_end_sec:
            return seg
    return segments[-1]


def load_registry(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_registry(data)


def validate_registry(data: dict) -> dict:
    """Franchise registry: series_id -> ordered episodes, no duplicates."""
    if not isinstance(data, dict) or not data:
        raise ValueError("registry must be a non-empty object")
    for series_id, entry in data.items():
        episodes = entry.get("episodes") if isinstance(entry, dict) else None
        if not episodes or not isinstance(episodes, list):
            raise ValueError(f"series {series_id!r} needs an episodes list")
        slugs = [e.get("slug") for e in episodes]
        if any(not s for s in slugs):
            raise ValueError(f"series {series_id!r} has an episode without slug")
        if len(set(slugs)) != len(slugs):
            raise ValueError(f"series {series_id!r} has duplicate episodes")
        numbers = [e.get("episode") for e in episodes]
        if numbers != list(range(1, len(episodes) + 1)):
            raise ValueError(f"series {series_id!r} episodes must run 1..N in order")
    return data


def episode_footer(registry: dict, series_id: str, slug: str) -> str:
    """Card 5 footer: EPISODE K OF N, plus NEXT title when one exists."""
    episodes = registry[series_id]["episodes"]
    for i, ep in enumerate(episodes):
        if ep["slug"] == slug:
            footer = f"EPISODE {i + 1} OF {len(episodes)}"
            if i + 1 < len(episodes):
                nxt = episodes[i + 1].get("title") or episodes[i + 1]["slug"]
                footer += f" · NEXT: {nxt.upper()}"
            return footer
    raise ValueError(f"{slug!r} is not in series {series_id!r}")
