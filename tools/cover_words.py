"""Put a film's question on a cover picture so it reads at phone size.

Instagram's profile page shows only the middle 3:4 part of a cover, about 130
points wide. The words stay inside that part, are never smaller than about 11
points there, and go where the picture is calmest and darkest.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from hud_overlay.minimal_narrated import _MINT, _draw_feathered_text_layer, _load_font

SAFE = (76, 300, 1004, 1620)  # inside the 3:4 middle of a 1080x1920 cover
SIZES = range(136, 91, -4)
CONTRAST_MIN = 4.5


def fit(question: str) -> tuple[int, list[str]]:
    """The biggest size with the fewest lines, broken so no line is left short."""
    words, draw = question.split(), ImageDraw.Draw(Image.new("L", (8, 8)))
    room = SAFE[2] - SAFE[0]
    for count, smallest in ((1, 100), (2, 100), (3, 92), (4, 92), (5, 92)):
        for px in (x for x in SIZES if x >= smallest):
            font, best = _load_font(px, bold=True), None
            for cuts in combinations(range(1, len(words)), count - 1):
                ends = (0, *cuts, len(words))
                lines = [" ".join(words[i:j]) for i, j in zip(ends, ends[1:])]
                widths = [draw.textlength(x, font=font) for x in lines]
                if max(widths) <= room and (best is None or max(widths) - min(widths) < best[0]):
                    best = (max(widths) - min(widths), lines)
            if best:
                return px, best[1]
    raise ValueError(f"Too long for a cover: {question!r}")


def _light(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def write(picture: Image.Image, question: str) -> tuple[Image.Image, tuple[int, int, int, int], float]:
    """(cover, box of the words, contrast against the brightest tenth behind them)."""
    picture = picture.convert("RGB")
    if picture.size != (1080, 1920):
        raise ValueError(f"A cover is 1080x1920, not {picture.size}")
    px, lines = fit(question)
    font, step = _load_font(px, bold=True), round(px * 1.14)
    wide = max(round(ImageDraw.Draw(picture).textlength(x, font=font)) for x in lines)
    tall = step * len(lines)
    light = _light(np.asarray(picture)) ** 0.5
    busy = light + 0.8 * np.abs(np.diff(light, axis=0, prepend=light[:1]))
    x0 = SAFE[0]
    tops = range(SAFE[1], SAFE[3] - tall + 1, 20)
    cost = [busy[y:y + tall, x0:x0 + wide].mean() + 0.6 * np.quantile(busy[y:y + tall, x0:x0 + wide], 0.95) for y in tops]
    y0 = tops[int(np.argmin(cost))]  # the first of equals, so near the top
    cmds = [{"xy": (x0, y0 + i * step), "text": x, "font": font, "fill": _MINT} for i, x in enumerate(lines)]
    layer = _draw_feathered_text_layer(picture.size, cmds, px / 50, strong=True)
    cover = Image.alpha_composite(picture.convert("RGBA"), layer).convert("RGB")
    box = (x0, y0, x0 + wide, y0 + tall)
    shade = np.asarray(layer, np.float32)[y0:box[3], x0:box[2]]
    letters = shade[..., 0] > 120
    behind = np.asarray(cover)[y0:box[3], x0:box[2]][~letters]
    ink = _light(np.array(_MINT[:3])[None])[0]
    contrast = (ink + 0.05) / (float(np.quantile(_light(behind), 0.9)) + 0.05)
    return cover, box, float(contrast)
