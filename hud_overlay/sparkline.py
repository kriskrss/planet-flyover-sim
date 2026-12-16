"""Sparkline card widget (Rig v4 F3.2).

Draws a truth trace inside a five-card pill: dim future, bright past,
gold cursor at the current frame. Pure PIL, Observatory Dark.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

BG = (5, 7, 11, 0)
FUTURE = (90, 110, 130, 160)
PAST = (120, 220, 255, 255)
CURSOR = (255, 200, 90, 255)


def sparkline_points(values, width: int, height: int, pad: int = 6):
    """Map a 1D truth array to pixel points. Returns (pts, vmin, vmax)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or len(v) < 2:
        raise ValueError("sparkline needs a 1D array of 2+ values")
    if not np.all(np.isfinite(v)):
        raise ValueError("sparkline values must be finite")
    vmin, vmax = float(v.min()), float(v.max())
    span = (vmax - vmin) or 1.0
    xs = pad + (width - 2 * pad) * np.arange(len(v)) / (len(v) - 1)
    ys = pad + (height - 2 * pad) * (1.0 - (v - vmin) / span)
    return list(zip(xs.tolist(), ys.tolist())), vmin, vmax


def render_sparkline(values, frame_idx: int, size=(440, 96),
                     supersample: int = 2) -> Image.Image:
    """RGBA sparkline at `size`, cursor synced to frame_idx."""
    v = np.asarray(values, dtype=np.float64)
    if not 0 <= frame_idx < len(v):
        raise ValueError(f"frame_idx {frame_idx} outside 0..{len(v) - 1}")
    w, h = size[0] * supersample, size[1] * supersample
    pts, _, _ = sparkline_points(v, w, h, pad=6 * supersample)
    img = Image.new("RGBA", (w, h), BG)
    draw = ImageDraw.Draw(img)
    draw.line(pts, fill=FUTURE, width=2 * supersample)
    if frame_idx > 0:
        draw.line(pts[:frame_idx + 1], fill=PAST, width=3 * supersample)
    cx, cy = pts[frame_idx]
    r = 6 * supersample
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=CURSOR)
    return img.resize(size, Image.LANCZOS)


def cursor_pixel(values, frame_idx: int, size=(440, 96), pad: int = 6):
    pts, _, _ = sparkline_points(values, size[0], size[1], pad=pad)
    return pts[frame_idx]
