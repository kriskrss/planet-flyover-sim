"""Name cards for ladder films (the-well-ladder).

Reference grammar (The Weight of the Universe, Dec 3, 2026): at each
rung's camera stop, a card at the top centre of frame carries the
body's name on one line and its mass under it, in glowing capitals.
The card text is declared per rung in the spec (card_name / card_mass)
so SCRIPT.md and the film can never drift apart.

Card windows come from the spec's camera keyframes: a rung's card
fades in as the camera arrives at its stop and fades out as the next
stop's travel begins. The final pull-back carries no cards: all rungs
are in frame at once there, and one top-centre card cannot name them
without clutter (Sai's readability rule, Dec 3, 2026).

Rendering is a small RGBA strip pasted over the frame's top band, so
the per-frame cost stays low across a full build.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hud_overlay.draw_hud import load_play_font

FADE_S = 0.45
SS = 2
STRIP_H = 430  # px at 1x; the card band at the top of frame
NAME_SIZE = 92
NAME_TOP = 192
MASS_SIZE = 38
MASS_TOP = 306
MASS_TRACKING = 7
NAME_COLOR = (245, 248, 250, 255)
MASS_COLOR = (155, 232, 255, 255)
GLOW_COLOR = (0, 229, 255, 255)


def card_windows(spec: Any) -> list[dict[str, Any]]:
    """Per-rung card windows derived from the spec's camera keyframes.

    A stop's group is the run of consecutive keyframes sharing one
    normalised target (a " surface" suffix maps back to its rung).
    The window runs from the group's first keyframe to the first
    later keyframe with a different target, or to the film's end.
    """
    rungs = {r.name.lower(): r for r in spec.subjects.ladder}

    def _norm(target: str) -> str:
        t = target.lower()
        return t[: -len(" surface")] if t.endswith(" surface") else t

    keyframes = list(spec.camera.keyframes)
    windows: list[dict[str, Any]] = []
    i = 0
    while i < len(keyframes):
        key = _norm(str(keyframes[i].target))
        if key not in rungs:
            i += 1
            continue
        j = i
        while j + 1 < len(keyframes) and _norm(str(keyframes[j + 1].target)) == key:
            j += 1
        t_start = float(keyframes[i].t_sec)
        t_end = (
            float(keyframes[j + 1].t_sec)
            if j + 1 < len(keyframes)
            else float(spec.duration_sec)
        )
        rung = rungs[key]
        windows.append(
            {
                "name": (rung.card_name or rung.name.upper()),
                "mass": (rung.card_mass or ""),
                "t_start": t_start,
                "t_end": t_end,
            }
        )
        i = j + 1
    return windows


def card_alpha(window: dict[str, Any], t_s: float) -> float:
    """Fade envelope: 0 outside the window, ramping over FADE_S."""
    t0, t1 = float(window["t_start"]), float(window["t_end"])
    if t_s < t0 or t_s >= t1:
        return 0.0
    a = min((t_s - t0) / FADE_S, (t1 - t_s) / FADE_S, 1.0)
    return max(0.0, a)


def active_window(windows: list[dict[str, Any]], t_s: float) -> tuple[dict[str, Any] | None, float]:
    for w in windows:
        a = card_alpha(w, t_s)
        if a > 0.0:
            return w, a
    return None, 0.0
