"""Five sparse timed text cards for silent sim films (Rig v3, F1.1).

Card 1 is the hook. It is fully visible on frame 0. Cards 2 to 4 are
short beat pills with quiet gaps between them. Card 5 is a saveable
reference snapshot drawn over live motion. No burned in captions.
"""

from __future__ import annotations

import math
import re
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

EXPECTED_PRESETS = [
    "hook_payoff_card",
    "beat_card",
    "beat_card",
    "beat_card",
    "reference_end_card",
]
MAX_BEAT_WORDS = 14
MAX_REFERENCE_ROWS = 3
DEFAULT_FADE_SEC = 0.35

# Observatory Dark palette, matching hud_overlay.draw_hud.HudTheme.
_PILL = (8, 12, 20, 178)
_PILL_EDGE = (76, 201, 240, 120)
_WHITE = (244, 247, 250, 255)
_GOLD = (255, 210, 125, 255)
_MINT = (168, 230, 207, 255)
_CYAN = (76, 201, 240, 255)
_MUTED = (190, 202, 216, 255)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def card_window_u(card: dict) -> tuple[float, float]:
    """Return the card window in normalized time u in [0, 1]."""
    return float(card.get("u_start", 0.0)), float(card.get("u_end", 0.0))


def _text_parts(card: dict) -> list[str]:
    parts: list[str] = []
    headline = card.get("headline")
    if isinstance(headline, (list, tuple)):
        parts.extend(str(line) for line in headline)
    elif headline:
        parts.append(str(headline))
    for key in ("header", "title", "takeaway", "counter_label"):
        if card.get(key):
            parts.append(str(card[key]))
    for row in card.get("rows") or []:
        if isinstance(row, dict):
            if row.get("label"):
                parts.append(str(row["label"]))
            if row.get("value") is not None:
                parts.append(str(row["value"]))
            if row.get("unit"):
                parts.append(str(row["unit"]))
    return parts


def card_word_count(card: dict) -> int:
    """Count visible words on a card. Numbers count as words."""
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,-]*", " ".join(_text_parts(card))))


def validate_cards(cards: list[dict], duration_sec: float, min_gap_sec: float = 1.5) -> list[str]:
    """Return plain error strings. An empty list means the cards pass."""
    errors: list[str] = []
    if not _is_number(duration_sec) or float(duration_sec) <= 0:
        return ["duration_sec must be a positive number"]
    duration = float(duration_sec)
    if not isinstance(cards, list) or len(cards) != 5:
        count = len(cards) if isinstance(cards, list) else 0
        return [f"five_cards_v1 needs exactly 5 cards, got {count}"]

    windows: list[tuple[float, float]] = []
    for index, card in enumerate(cards):
        label = str(card.get("id") or f"card {index + 1}")
        preset = card.get("preset")
        if preset != EXPECTED_PRESETS[index]:
            errors.append(
                f"{label}: preset must be {EXPECTED_PRESETS[index]} in position {index + 1}, got {preset!r}"
            )
        try:
            u_start, u_end = card_window_u(card)
        except (TypeError, ValueError):
            errors.append(f"{label}: u_start and u_end must be numbers")
            windows.append((0.0, 0.0))
            continue
        windows.append((u_start, u_end))
        if not (0.0 <= u_start < u_end <= 1.0):
            errors.append(f"{label}: window must satisfy 0 <= u_start < u_end <= 1, got {u_start} to {u_end}")
        if preset == "beat_card" and card_word_count(card) > MAX_BEAT_WORDS:
            errors.append(
                f"{label}: beat_card has {card_word_count(card)} words, limit is {MAX_BEAT_WORDS}"
            )
        if preset == "reference_end_card":
            rows = card.get("rows") or []
            if len(rows) > MAX_REFERENCE_ROWS:
                errors.append(
                    f"{label}: reference_end_card has {len(rows)} rows, limit is {MAX_REFERENCE_ROWS}"
                )

    if abs(windows[0][0]) > 1e-9:
        errors.append(f"card 1 must start at u_start 0 so it is visible on frame 0, got {windows[0][0]}")

    for index in range(1, 5):
        prev_end = windows[index - 1][1]
        start = windows[index][0]
        label = str(cards[index].get("id") or f"card {index + 1}")
        if start < prev_end:
            errors.append(f"{label}: window overlaps the previous card")
        gap_sec = (start - prev_end) * duration
        if gap_sec < float(min_gap_sec) - 1e-9:
            errors.append(
                f"{label}: breathing gap is {gap_sec:.2f}s, minimum is {float(min_gap_sec):.2f}s"
            )
    return errors


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def card_alpha(card: dict, t_sec: float, duration_sec: float) -> float:
    """Card opacity at a time. Card 1 has alpha 1.0 at t 0, no fade in."""
    duration = float(duration_sec)
    if duration <= 0:
        return 0.0
    u_start, u_end = card_window_u(card)
    t_start, t_end = u_start * duration, u_end * duration
    t = float(t_sec)
    if t < t_start or t >= t_end:
        return 0.0
    fade = float(card.get("fade_sec", DEFAULT_FADE_SEC))
    fade = min(fade, max(0.0, (t_end - t_start) / 2.0))
    if fade <= 0:
        return 1.0
    alpha = 1.0
    if u_start > 0.0:
        alpha = min(alpha, _smoothstep((t - t_start) / fade))
    alpha = min(alpha, _smoothstep((t_end - t) / fade))
    return max(0.0, min(1.0, alpha))


def active_card(cards: list[dict], t_sec: float, duration_sec: float) -> dict | None:
    """Return the card on screen at a time, or None in a breathing gap."""
    for card in cards:
        if card_alpha(card, t_sec, duration_sec) > 0.0:
            return card
    return None


def format_truth_value(value: Any, fmt: str | None = None, unit: str | None = None) -> str:
    """Format a truth value for a card. Ranges read as about X to Y."""
    if value is None:
        return ""
    if isinstance(value, dict) and ("min" in value or "max" in value):
        low = value.get("min", value.get("low"))
        high = value.get("max", value.get("high"))
        text = f"about {format_truth_value(low, fmt)} to {format_truth_value(high, fmt)}"
    elif _is_number(value):
        number = float(value)
        if fmt:
            try:
                text = fmt.format(number)
            except (ValueError, IndexError, KeyError):
                text = f"{number:,.2f}"
        elif abs(number) >= 1000 or float(number).is_integer():
            text = f"{number:,.0f}"
        else:
            text = f"{number:,.2f}"
    else:
        text = str(value)
    if unit:
        text = f"{text} {unit}"
    return text


def _lookup(truth: dict, key: str | None) -> Any:
    if not key:
        return None
    node: Any = truth
    for part in str(key).split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def counter_text(card: dict, truth: dict) -> str:
    """Live counter text from counter_key or truth_key, with its unit."""
    key = card.get("counter_key") or card.get("truth_key")
    value = _lookup(truth, key)
    if value is None:
        value = card.get("counter_value", card.get("value"))
    unit = card.get("counter_unit") or card.get("unit")
    if not unit and card.get("counter_unit_key"):
        unit_value = _lookup(truth, card["counter_unit_key"])
        unit = str(unit_value) if unit_value is not None else None
    return format_truth_value(value, card.get("counter_fmt") or card.get("fmt"), unit)


def row_text(row: dict, truth: dict) -> tuple[str, str]:
    """Resolve one card row to a label and a display value."""
    label = str(row.get("label", ""))
    value = _lookup(truth, row.get("truth_key"))
    if value is None:
        value = row.get("value")
    return label, format_truth_value(value, row.get("fmt"), row.get("unit"))


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    fonts_dir = Path(__file__).resolve().parent.parent / "data" / "fonts"
    name = "Play-Bold.ttf" if bold else "Play-Regular.ttf"
    path = fonts_dir / name
    if path.exists():
        return ImageFont.truetype(str(path), size=int(size))
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        words = paragraph.split()
        if not words:
            continue
        line = words[0]
        for word in words[1:]:
            trial = f"{line} {word}"
            if draw.textlength(trial, font=font) <= max_width:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines or [str(text)]


def render_card_image(card: dict, truth: dict, size: tuple[int, int] = (1080, 1920)) -> Image.Image:
    """Render one sparse card on a transparent RGBA frame."""
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    preset = card.get("preset", "beat_card")
    margin = 64 * scale
    box_w = min(width - 2 * margin, 880 * scale)

    def font(px: float, bold: bool = False) -> ImageFont.ImageFont:
        return _load_font(max(10, int(round(px * scale))), bold=bold)

    if preset == "hook_payoff_card":
        headline = card.get("headline") or card.get("header") or ""
        headline_text = " ".join(str(line) for line in headline) if isinstance(headline, (list, tuple)) else str(headline)
        lines = _wrap(draw, headline_text, font(54, bold=True), box_w - 56 * scale)
        counter = counter_text(card, truth)
        counter_label = str(card.get("counter_label") or "")
        line_h = 66 * scale
        box_h = 44 * scale + line_h * len(lines)
        if counter:
            box_h += 78 * scale
        if counter_label:
            box_h += 34 * scale
        x0, y0 = margin, 150 * scale
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=28 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
        draw.rectangle([x0, y0 + 24 * scale, x0 + 8 * scale, y0 + box_h - 24 * scale], fill=_CYAN)
        y = y0 + 26 * scale
        for line in lines:
            draw.text((x0 + 34 * scale, y), line, font=font(54, bold=True), fill=_WHITE)
            y += line_h
        if counter_label:
            draw.text((x0 + 34 * scale, y + 4 * scale), counter_label.upper(), font=font(24, bold=True), fill=_MINT)
            y += 34 * scale
        if counter:
            draw.text((x0 + 34 * scale, y + 2 * scale), counter, font=font(58, bold=True), fill=_GOLD)
        return image

    if preset == "reference_end_card":
        header = str(card.get("header") or card.get("title") or "")
        rows = [row_text(row, truth) for row in (card.get("rows") or [])[:MAX_REFERENCE_ROWS]]
        takeaway = str(card.get("takeaway") or "")
        row_h = 58 * scale
        box_h = 104 * scale + row_h * len(rows) + (52 * scale if takeaway else 24 * scale)
        x0 = margin
        y0 = height - 300 * scale - box_h
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=28 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
        y = y0 + 28 * scale
        if header:
            draw.text((x0 + 34 * scale, y), header.upper(), font=font(30, bold=True), fill=_MINT)
            y += 52 * scale
        for label, value in rows:
            draw.text((x0 + 34 * scale, y), label, font=font(32), fill=_MUTED)
            value_font = font(36, bold=True)
            value_w = draw.textlength(value, font=value_font)
            draw.text((x0 + box_w - 34 * scale - value_w, y - 3 * scale), value, font=value_font, fill=_GOLD)
            y += row_h
        if takeaway:
            draw.text((x0 + 34 * scale, y + 6 * scale), takeaway.upper(), font=font(24, bold=True), fill=_CYAN)
        return image

    # Beat pill: header plus at most a few short rows, low on the frame.
    header = str(card.get("header") or card.get("title") or "")
    rows = [row_text(row, truth) for row in (card.get("rows") or [])]
    headline = card.get("headline")
    if headline and not header:
        header = " ".join(headline) if isinstance(headline, (list, tuple)) else str(headline)
    lines: list[tuple[str, bool]] = []
    if header:
        lines.extend((line, True) for line in _wrap(draw, header, font(36, bold=True), box_w - 68 * scale))
    for label, value in rows:
        text = f"{label}: {value}" if label and value else (label or value)
        if text:
            lines.extend((line, False) for line in _wrap(draw, text, font(34), box_w - 68 * scale))
    counter = counter_text(card, truth)
    if counter:
        lines.append((counter, True))
    line_h = 48 * scale
    box_h = 44 * scale + line_h * max(1, len(lines))
    x0 = margin
    y0 = height - 520 * scale - box_h
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=26 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
    y = y0 + 24 * scale
    for text, bold in lines:
        draw.text((x0 + 34 * scale, y), text, font=font(36 if bold else 34, bold=bold), fill=_WHITE if bold else _GOLD)
        y += line_h
    return image
