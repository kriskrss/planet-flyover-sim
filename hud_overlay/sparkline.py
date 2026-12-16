"""Sparkline card widget (Rig v4 F3.2, Rig v6 Phase 4).

Draws a truth trace inside a five-card pill: dim future, bright past,
gold cursor at the current frame. Pure PIL, Observatory Dark.

Rig v6 Phase 4 adds an in-card axis: nice-number bounds with unit
ticks and faint gridlines, a live cursor (vertical guide, dot, and
the current value with its unit), and an escape-threshold line. The
threshold is a scalar (a fixed escape speed) or a per-frame array
(escape speed at the body's current distance, which falls as it
climbs out), drawn dashed in coral with a label; the cursor turns
mint once the live value reaches the threshold. Axis mode turns on
when show_axis, a unit, or a threshold is given; a bare
render_sparkline(values, frame_idx) call draws exactly the old
trace, so existing callers are unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (5, 7, 11, 0)
FUTURE = (90, 110, 130, 160)
PAST = (120, 220, 255, 255)
CURSOR = (255, 200, 90, 255)
CURSOR_ABOVE = (140, 240, 190, 255)   # live value at/above threshold
THRESHOLD = (255, 110, 90, 255)       # escape line, coral
GRID = (120, 150, 180, 70)
AXIS_TEXT = (190, 202, 216, 255)
LABEL_BG = (8, 12, 20, 205)


def _values(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or len(v) < 2:
        raise ValueError("sparkline needs a 1D array of 2+ values")
    if not np.all(np.isfinite(v)):
        raise ValueError("sparkline values must be finite")
    return v


def _threshold_array(threshold, n: int) -> np.ndarray | None:
    """Scalar threshold broadcast to n, or a per-frame array as-is."""
    if threshold is None:
        return None
    t = np.asarray(threshold, dtype=np.float64)
    if t.ndim == 0:
        if not np.isfinite(t):
            raise ValueError("sparkline threshold must be finite")
        return np.full(n, float(t))
    if t.ndim != 1 or len(t) != n:
        raise ValueError(
            f"sparkline threshold array needs {n} values, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("sparkline threshold must be finite")
    return t


def _nice_step(span: float, tick_count: int) -> float:
    raw = span / max(int(tick_count) - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= mult * mag:
            return mult * mag
    return 10.0 * mag


def axis_bounds(values, threshold=None, vmin=None, vmax=None,
                tick_count: int = 3) -> tuple[float, float, list[float]]:
    """Axis (lo, hi, ticks) covering the trace and the threshold.

    Auto bounds snap outward to nice 1/2/2.5/5 steps so tick labels
    read as round numbers; the escape line is always inside them.
    Explicit vmin/vmax are honoured exactly, and a threshold outside
    them raises instead of drawing a clamped, lying line. A constant
    trace gets a window around its value.
    """
    v = _values(values)
    t = _threshold_array(threshold, len(v))
    lo = float(v.min()) if t is None else min(float(v.min()), float(t.min()))
    hi = float(v.max()) if t is None else max(float(v.max()), float(t.max()))
    if vmin is not None or vmax is not None:
        lo = float(vmin) if vmin is not None else lo
        hi = float(vmax) if vmax is not None else hi
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"sparkline axis bounds need vmax > vmin, got {lo}..{hi}")
        if t is not None and (float(t.min()) < lo or float(t.max()) > hi):
            raise ValueError(
                f"sparkline threshold {float(t.min()):g}..{float(t.max()):g} "
                f"outside explicit axis bounds {lo:g}..{hi:g}")
        step = _nice_step(hi - lo, tick_count)
        ticks = []
        tick = math.ceil(lo / step) * step
        while tick <= hi + 1e-9 * step:
            ticks.append(round(tick, 12))
            tick += step
        if not ticks or ticks[0] > lo:
            ticks.insert(0, lo)
        if ticks[-1] < hi:
            ticks.append(hi)
        return lo, hi, ticks
    if hi <= lo:  # constant trace (and threshold, if any, equal to it)
        pad = max(1.0, abs(lo) * 0.05)
        lo, hi = lo - pad, hi + pad
    # Pick the nice step whose snapped bounds waste least plot
    # height, penalising tick counts well past the target: a
    # 10..50 trace gets 10-unit ticks on exact bounds, not 0..60.
    span = hi - lo
    best = None
    for mag_exp in range(math.floor(math.log10(span)) - 2,
                         math.floor(math.log10(span)) + 2):
        for mult in (1.0, 2.0, 2.5, 5.0):
            step = mult * 10.0 ** mag_exp
            cand_lo = math.floor(lo / step) * step
            cand_hi = math.ceil(hi / step) * step
            if cand_hi <= cand_lo:
                cand_hi = cand_lo + step
            n_ticks = round((cand_hi - cand_lo) / step) + 1
            if n_ticks < 2 or n_ticks > int(tick_count) + 3:
                continue
            waste = (cand_hi - cand_lo - span) / span
            score = waste + 0.15 * max(0, n_ticks - (int(tick_count) + 1))
            if best is None or score < best[0]:
                best = (score, step, cand_lo, cand_hi)
    _, step, lo, hi = best
    ticks = []
    tick = lo
    while tick <= hi + 1e-9 * step:
        ticks.append(round(tick, 12))
        tick += step
    return lo, hi, ticks


def format_axis_value(value: float, fmt: str | None = None,
                      unit: str | None = None) -> str:
    """Compact tick / live-value label, e.g. '42 km/s', '1.5B', '0.25'."""
    number = float(value)
    if fmt:
        try:
            text = fmt.format(number)
        except (ValueError, IndexError, KeyError):
            text = f"{number:,.2f}"
    elif number == 0:
        text = "0"
    elif abs(number) >= 1000:
        for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
            if abs(number) >= scale:
                scaled = number / scale
                text = f"{scaled:,.2f}".rstrip("0").rstrip(".") + suffix
                break
    elif float(number).is_integer():
        text = f"{number:,.0f}"
    elif abs(number) >= 10:
        text = f"{number:,.1f}".rstrip("0").rstrip(".")
    elif abs(number) >= 0.01:
        text = f"{number:,.2f}".rstrip("0").rstrip(".")
    else:
        text = f"{number:.2g}"
    return f"{text} {unit}" if unit else text


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    fonts_dir = Path(__file__).resolve().parent.parent / "data" / "fonts"
    path = fonts_dir / ("Play-Bold.ttf" if bold else "Play-Regular.ttf")
    if path.exists():
        return ImageFont.truetype(str(path), size=max(8, int(size)))
    try:
        return ImageFont.load_default(size=max(8, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _axis_on(show_axis, unit, threshold) -> bool:
    if show_axis is not None:
        return bool(show_axis)
    return bool(unit) or threshold is not None


def sparkline_layout(values, size=(440, 96), *, unit=None, fmt=None,
                     threshold=None, show_axis=None, vmin=None, vmax=None,
                     tick_count: int = 3, pad: int = 6) -> dict:
    """Plot geometry render_sparkline draws with, at output size.

    Returns the plot rect, axis bounds/ticks (axis mode), and the
    tick labels, so callers and tests measure the same layout the
    pixels use. Without axis mode the plot is the whole box inset
    by pad, exactly the pre-Phase-4 mapping.
    """
    v = _values(values)
    width, height = int(size[0]), int(size[1])
    if width < 40 or height < 24:
        raise ValueError(f"sparkline size {size} too small")
    if not _axis_on(show_axis, unit, threshold):
        return {"plot": (float(pad), float(pad), float(width - pad),
                         float(height - pad)),
                "lo": float(v.min()), "hi": float(v.max()),
                "ticks": [], "tick_labels": [], "axis": False}
    lo, hi, ticks = axis_bounds(v, threshold, vmin=vmin, vmax=vmax,
                                tick_count=tick_count)
    labels = [format_axis_value(t, fmt) for t in ticks]
    if unit:
        labels[-1] = f"{labels[-1]} {unit}"
    tick_px = max(11, min(20, int(round(height * 0.17))))
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    font = _load_font(tick_px)
    gutter = max(scratch.textlength(label, font=font) for label in labels)
    left = gutter + 14          # tick labels plus tick marks
    top = tick_px + 14          # room for the live-value label
    bottom = tick_px // 2 + 4   # bottom tick label is centred on its tick
    right = width - 10
    if right - left < 40 or height - bottom - top < 16:
        raise ValueError(
            f"sparkline size {size} too small for axis labels {labels}")
    return {"plot": (float(left), float(top), float(right),
                     float(height - bottom)),
            "lo": lo, "hi": hi, "ticks": ticks, "tick_labels": labels,
            "axis": True, "tick_px": tick_px}


def _points(v: np.ndarray, plot, lo: float, hi: float):
    x0, y0, x1, y1 = plot
    span = (hi - lo) or 1.0
    xs = x0 + (x1 - x0) * np.arange(len(v)) / (len(v) - 1)
    frac = np.clip((v - lo) / span, 0.0, 1.0)
    ys = y1 - (y1 - y0) * frac
    return list(zip(xs.tolist(), ys.tolist()))


def sparkline_points(values, width: int, height: int, pad: int = 6, *,
                     vmin=None, vmax=None, threshold=None):
    """Map a 1D truth array to pixel points. Returns (pts, vmin, vmax).

    Default bounds are the data min/max, as before. Explicit bounds
    or a threshold widen the mapping so the threshold line and the
    points share one scale; points outside explicit bounds clamp to
    the plot edge.
    """
    v = _values(values)
    if vmin is None and vmax is None and threshold is None:
        lo, hi = float(v.min()), float(v.max())
    else:
        lo, hi, _ = axis_bounds(v, threshold, vmin=vmin, vmax=vmax)
    pts = _points(v, (pad, pad, width - pad, height - pad), lo, hi)
    return pts, lo, hi


def _dashed_line(draw, pts, fill, width: int, dash: float, gap: float):
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        seg = math.hypot(bx - ax, by - ay)
        if seg == 0:
            continue
        done = 0.0
        while done < seg:
            end = min(done + dash, seg)
            draw.line([ax + (bx - ax) * done / seg, ay + (by - ay) * done / seg,
                       ax + (bx - ax) * end / seg, ay + (by - ay) * end / seg],
                      fill=fill, width=width)
            done = end + gap


def render_sparkline(values, frame_idx: int, size=(440, 96),
                     supersample: int = 2, *, unit=None, fmt=None,
                     threshold=None, threshold_label=None, show_axis=None,
                     vmin=None, vmax=None, tick_count: int = 3) -> Image.Image:
    """RGBA sparkline at `size`, cursor synced to frame_idx.

    Axis mode (show_axis, unit, or threshold given) adds bound ticks
    with the unit on the top tick, gridlines, a live cursor guide
    with the current value, and the dashed threshold line labelled
    threshold_label (default 'ESCAPE' wording is the caller's; the
    bare default is 'THRESHOLD'). The cursor dot is mint when the
    live value has reached the threshold, gold otherwise.
    """
    v = _values(values)
    if not 0 <= frame_idx < len(v):
        raise ValueError(f"frame_idx {frame_idx} outside 0..{len(v) - 1}")
    t = _threshold_array(threshold, len(v))
    ss = max(1, int(supersample))
    w, h = int(size[0]) * ss, int(size[1]) * ss
    # Layout at output size, then scaled, so cursor_pixel (output
    # pixels) and the supersampled drawing share one geometry.
    layout = sparkline_layout(
        v, size, unit=unit, fmt=fmt, threshold=threshold,
        show_axis=show_axis, vmin=vmin, vmax=vmax, tick_count=tick_count)
    if layout["axis"]:
        layout = {**layout, "tick_px": layout["tick_px"] * ss}
    plot = tuple(coord * ss for coord in layout["plot"])
    lo, hi = layout["lo"], layout["hi"]
    pts = _points(v, plot, lo, hi)
    img = Image.new("RGBA", (w, h), BG)
    draw = ImageDraw.Draw(img)

    if layout["axis"]:
        tick_font = _load_font(layout["tick_px"])
        for tick, label in zip(layout["ticks"], layout["tick_labels"]):
            _, ty = _points(np.array([tick, tick]), plot, lo, hi)[0]
            draw.line([plot[0], ty, plot[2], ty], fill=GRID, width=ss)
            draw.line([plot[0] - 5 * ss, ty, plot[0], ty],
                      fill=AXIS_TEXT, width=ss)
            tw = draw.textlength(label, font=tick_font)
            draw.text((plot[0] - 9 * ss - tw, ty),
                      label, font=tick_font, fill=AXIS_TEXT, anchor="lm")
        draw.line([plot[0], plot[1], plot[0], plot[3]],
                  fill=GRID, width=ss)
        draw.line([plot[0], plot[3], plot[2], plot[3]],
                  fill=GRID, width=ss)

    if t is not None:
        t_pts = _points(t, plot, lo, hi)
        _dashed_line(draw, t_pts, THRESHOLD, width=2 * ss,
                     dash=14 * ss, gap=8 * ss)
        label = str(threshold_label or "THRESHOLD").upper()
        label_font = _load_font(max(11 * ss, layout.get("tick_px", 13 * ss)),
                                bold=True)
        text = f"{label} {format_axis_value(t[frame_idx], fmt, unit)}"
        tw = draw.textlength(text, font=label_font)
        # Label sits beside the threshold point at the cursor (its
        # value is the live one), above the line unless that would
        # leave the plot, then below it.
        lx = min(max(plot[0] + 6 * ss, pts[frame_idx][0] - tw - 18 * ss),
                 plot[2] - tw - 6 * ss)
        ly = t_pts[frame_idx][1] - layout.get("tick_px", 13 * ss) - 8 * ss
        if ly < plot[1]:
            ly = t_pts[frame_idx][1] + 6 * ss
        draw.rounded_rectangle(
            [lx - 5 * ss, ly - 2 * ss, lx + tw + 5 * ss,
             ly + layout.get("tick_px", 13 * ss) + 4 * ss],
            radius=5 * ss, fill=LABEL_BG)
        draw.text((lx, ly), text, font=label_font, fill=THRESHOLD)

    draw.line(pts, fill=FUTURE, width=2 * ss)
    if frame_idx > 0:
        draw.line(pts[:frame_idx + 1], fill=PAST, width=3 * ss)
    cx, cy = pts[frame_idx]
    above = t is not None and v[frame_idx] >= t[frame_idx]
    if layout["axis"]:
        draw.line([cx, plot[1], cx, plot[3]],
                  fill=(255, 200, 90, 110), width=ss)
        live = format_axis_value(v[frame_idx], fmt, unit)
        live_font = _load_font(layout["tick_px"] + 2 * ss, bold=True)
        tw = draw.textlength(live, font=live_font)
        lx = cx + 8 * ss
        if lx + tw > plot[2]:
            lx = cx - 8 * ss - tw
        lx = max(plot[0], lx)
        ly = max(2.0 * ss, plot[1] - layout["tick_px"] - 10 * ss)
        draw.rounded_rectangle(
            [lx - 5 * ss, ly - 2 * ss, lx + tw + 5 * ss,
             ly + layout["tick_px"] + 6 * ss],
            radius=5 * ss, fill=LABEL_BG)
        draw.text((lx, ly), live, font=live_font,
                  fill=CURSOR_ABOVE if above else CURSOR)
    r = 6 * ss
    draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                 fill=CURSOR_ABOVE if above else CURSOR)
    return img.resize((int(size[0]), int(size[1])), Image.LANCZOS)


def cursor_pixel(values, frame_idx: int, size=(440, 96), pad: int = 6, *,
                 unit=None, fmt=None, threshold=None, show_axis=None,
                 vmin=None, vmax=None, tick_count: int = 3):
    """Cursor centre in output pixels, matching render_sparkline."""
    v = _values(values)
    if not 0 <= frame_idx < len(v):
        raise ValueError(f"frame_idx {frame_idx} outside 0..{len(v) - 1}")
    layout = sparkline_layout(
        v, size, unit=unit, fmt=fmt, threshold=threshold,
        show_axis=show_axis, vmin=vmin, vmax=vmax,
        tick_count=tick_count, pad=pad)
    return _points(v, layout["plot"], layout["lo"], layout["hi"])[frame_idx]
