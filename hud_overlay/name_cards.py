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


def _draw_centered_tracking(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    cx: float,
    top: float,
    tracking: float,
    fill: tuple[int, int, int, int],
) -> None:
    widths = []
    for ch in text:
        bbox = draw.textbbox((0, 0), ch, font=font)
        widths.append(bbox[2] - bbox[0])
    total = sum(widths) + tracking * max(0, len(text) - 1)
    x = cx - total / 2.0
    for ch, w in zip(text, widths):
        draw.text((x, top), ch, font=font, fill=fill)
        x += w + tracking


def _draw_card_text(
    draw: ImageDraw.ImageDraw,
    name: str,
    mass: str,
    width: int,
    name_fill: tuple[int, int, int, int],
    mass_fill: tuple[int, int, int, int],
) -> None:
    cx = width * SS / 2.0
    f_name = load_play_font("bold", NAME_SIZE * SS)
    bbox = draw.textbbox((0, 0), name, font=f_name)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2.0 - bbox[0], NAME_TOP * SS), name, font=f_name, fill=name_fill)
    if mass:
        f_mass = load_play_font("regular", MASS_SIZE * SS)
        _draw_centered_tracking(
            draw, mass, f_mass, cx, MASS_TOP * SS, MASS_TRACKING * SS, mass_fill
        )


def render_card_strip(name: str, mass: str, width: int) -> Image.Image:
    """The full-alpha card as an RGBA strip (width x STRIP_H)."""
    big = Image.new("RGBA", (width * SS, STRIP_H * SS), (0, 0, 0, 0))
    glow = Image.new("RGBA", big.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    _draw_card_text(gd, name, mass, width, GLOW_COLOR, GLOW_COLOR)
    glow = glow.filter(ImageFilter.GaussianBlur(5 * SS))
    big.alpha_composite(glow)
    d = ImageDraw.Draw(big)
    _draw_card_text(d, name, mass, width, NAME_COLOR, MASS_COLOR)
    return big.resize((width, STRIP_H), Image.Resampling.LANCZOS)


def apply_card(frame: Image.Image, strip: Image.Image, alpha: float) -> Image.Image:
    """Composite a card strip over the frame's top band at the given alpha."""
    if alpha <= 0.0:
        return frame
    region = frame.crop((0, 0, strip.width, strip.height)).convert("RGBA")
    if alpha < 1.0:
        arr = np.asarray(strip).copy()
        arr[..., 3] = (arr[..., 3].astype(np.float32) * alpha).astype(np.uint8)
        strip = Image.fromarray(arr, "RGBA")
    out = Image.alpha_composite(region, strip)
    frame.paste(out.convert(frame.mode), (0, 0))
    return frame


def active_window(windows: list[dict[str, Any]], t_s: float) -> tuple[dict[str, Any] | None, float]:
    for w in windows:
        a = card_alpha(w, t_s)
        if a > 0.0:
            return w, a
    return None, 0.0
