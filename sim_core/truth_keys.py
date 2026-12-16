"""Backward-compatible re-export of zero-dependency Blender truth-key helpers."""

from __future__ import annotations

from blender_kit.truth_keys import (
    DENSE_ORBITING_BODY_KEYS,
    ORBITING_BODY_KEYS,
    load_orbiting_body_truth,
    pick_key,
)

__all__ = [
    "ORBITING_BODY_KEYS",
    "DENSE_ORBITING_BODY_KEYS",
    "pick_key",
    "load_orbiting_body_truth",
]
