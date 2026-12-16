"""Shared frame-sharding CLI helpers for parallel Metal Blender rendering."""

from __future__ import annotations

import argparse


def add_shard_args(parser: argparse.ArgumentParser) -> None:
    """Register --frame-start, --frame-end, and --anchors-out arguments on a template CLI."""
    parser.add_argument("--frame-start", type=int, default=None, help="Inclusive start frame index for sharded render")
    parser.add_argument("--frame-end", type=int, default=None, help="Exclusive end frame index for sharded render")
    parser.add_argument("--anchors-out", type=Path if False else str, default=None, help="Override path for screen_anchors output JSON")


def resolve_frame_range(
    n_frames: int,
    frame_start: int | None,
    frame_end: int | None,
) -> tuple[int, int]:
    """Clamp and return (start_idx, end_idx) for rendering."""
    s = 0 if frame_start is None else max(0, int(frame_start))
    e = int(n_frames) if frame_end is None else min(int(n_frames), int(frame_end))
    return s, max(s, e)
