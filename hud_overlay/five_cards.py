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


def validate_card_truth(cards: list[dict], truth: dict, arrays: dict | None = None) -> None:
    """Raise when a declared counter/row truth_key is missing from truth.

    Composite calls this before rendering so a five-card film cannot
    silently ship blank counters. Cards without truth keys are fine.
    """
    def _known(key):
        if _lookup(truth, key) is not None:
            return True
        if arrays and (key in arrays or str(key).rsplit(".", 1)[-1] in arrays):
            return True
        return False

    missing = []
    for card in cards:
        label = str(card.get("id") or card.get("preset") or "card")
        for key_name in ("counter_key", "truth_key", "counter_unit_key"):
            key = card.get(key_name)
            if key and not _known(key):
                missing.append(f"{label}: {key_name} {key!r} missing from truth_summary and truth arrays")
        for row in card.get("rows") or []:
            if isinstance(row, dict) and row.get("truth_key") and not _known(row["truth_key"]):
                missing.append(
                    f"{label}: row {row.get('label')!r} truth_key {row['truth_key']!r} "
                    "missing from truth_summary and truth arrays"
                )
    if missing:
        raise ValueError("five-card truth keys unresolved: " + "; ".join(missing))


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


def _card_layout(card: dict, truth: dict, size: tuple[int, int] = (1080, 1920),
                 sparkline_height: float = 0.0) -> dict:
    """Shared five-card geometry. Render and Gate B2 both use this.

    Box width grows to fit the widest drawn line. Nothing is clamped
    to the safe zone here, so an over-wide card reports its true box
    and Gate B2 can fail it.
    """
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    preset = card.get("preset", "beat_card")
    margin = 64 * scale
    base_w = min(width - 2 * margin, 800 * scale)
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

    def font(px: float, bold: bool = False) -> ImageFont.ImageFont:
        return _load_font(max(10, int(round(px * scale))), bold=bold)

    def needed_w(text: str, px: float, bold: bool = False) -> float:
        return scratch.textlength(str(text), font=font(px, bold=bold)) + 68 * scale

    if preset == "hook_payoff_card":
        headline = card.get("headline") or card.get("header") or ""
        headline_text = " ".join(str(x) for x in headline) if isinstance(headline, (list, tuple)) else str(headline)
        lines = _wrap(scratch, headline_text, font(54, bold=True), base_w - 56 * scale)
        counter = counter_text(card, truth)
        counter_label = str(card.get("counter_label") or "")
        box_w = base_w
        for line in lines:
            box_w = max(box_w, needed_w(line, 54, bold=True))
        if counter_label:
            box_w = max(box_w, needed_w(counter_label.upper(), 24, bold=True))
        if counter:
            box_w = max(box_w, needed_w(counter, 58, bold=True))
        line_h = 66 * scale
        box_h = 44 * scale + line_h * len(lines)
        if counter:
            box_h += 78 * scale
        if counter_label:
            box_h += 34 * scale
        box_h += float(sparkline_height)
        return {"preset": preset, "x0": margin, "y0": 190 * scale, "box_w": box_w,
                "box_h": box_h, "lines": lines, "counter": counter,
                "counter_label": counter_label, "scale": scale, "font": font}

    if preset == "reference_end_card":
        header = str(card.get("header") or card.get("title") or "")
        rows = [row_text(row, truth) for row in (card.get("rows") or [])[:MAX_REFERENCE_ROWS]]
        takeaway = str(card.get("takeaway") or "")
        notes = [str(n) for n in (card.get("notes") or [])]
        note_lines: list[str] = []
        for note in notes:
            note_lines.extend(_wrap(scratch, note, font(26),
                                    base_w - 68 * scale))
        box_w = base_w
        if header:
            box_w = max(box_w, needed_w(header.upper(), 30, bold=True))
        for label, value in rows:
            pair = (scratch.textlength(label, font=font(32))
                    + scratch.textlength(value, font=font(36, bold=True)) + 92 * scale)
            box_w = max(box_w, pair)
        if takeaway:
            box_w = max(box_w, needed_w(takeaway.upper(), 24, bold=True))
        for line in note_lines:
            box_w = max(box_w, needed_w(line, 26))
        row_h = 58 * scale
        box_h = (104 * scale + row_h * len(rows)
                 + 36 * scale * len(note_lines)
                 + (52 * scale if takeaway else 24 * scale))
        box_h += float(sparkline_height)
        return {"preset": preset, "x0": margin, "y0": height - 420 * scale - box_h,
                "box_w": box_w, "box_h": box_h, "header": header, "rows": rows,
                "notes": note_lines,
                "takeaway": takeaway, "scale": scale, "font": font}

    header = str(card.get("header") or card.get("title") or "")
    rows = [row_text(row, truth) for row in (card.get("rows") or [])]
    headline = card.get("headline")
    if headline and not header:
        header = " ".join(headline) if isinstance(headline, (list, tuple)) else str(headline)
    lines: list[tuple[str, bool]] = []
    if header:
        lines.extend((line, True) for line in _wrap(scratch, header, font(36, bold=True), base_w - 68 * scale))
    for label, value in rows:
        text = f"{label}: {value}" if label and value else (label or value)
        if text:
            lines.extend((line, False) for line in _wrap(scratch, text, font(34), base_w - 68 * scale))
    counter = counter_text(card, truth)
    if counter:
        lines.append((counter, True))
    box_w = base_w
    for text, bold in lines:
        box_w = max(box_w, needed_w(text, 36 if bold else 34, bold=bold))
    line_h = 48 * scale
    box_h = 44 * scale + line_h * max(1, len(lines)) + float(sparkline_height)
    return {"preset": preset, "x0": margin, "y0": height - 520 * scale - box_h,
            "box_w": box_w, "box_h": box_h, "lines": lines, "scale": scale, "font": font}


def card_box(card: dict, truth: dict, size: tuple[int, int] = (1080, 1920),
             sparkline_height: float = 0.0) -> tuple[float, float, float, float]:
    """True unclamped (x0, y0, x1, y1) box render_card_image will draw.

    sparkline_height reserves in-card room under the text for the
    Phase 4 sparkline (see sparkline_reserved_height); the default
    0 keeps every pre-Phase-4 box identical.
    """
    lay = _card_layout(card, truth, size, sparkline_height=sparkline_height)
    return (lay["x0"], lay["y0"], lay["x0"] + lay["box_w"], lay["y0"] + lay["box_h"])


def render_card_image(card: dict, truth: dict, size: tuple[int, int] = (1080, 1920),
                      sparkline_height: float = 0.0) -> Image.Image:
    """Render one sparse card on a transparent RGBA frame.

    With sparkline_height set the pill grows downward (beat and
    reference cards grow upward from their anchored bottom) so the
    sparkline sits inside the pill, clear of the text lines.
    """
    width, height = int(size[0]), int(size[1])
    lay = _card_layout(card, truth, size, sparkline_height=sparkline_height)
    scale, font = lay["scale"], lay["font"]
    x0, y0, box_w, box_h = lay["x0"], lay["y0"], lay["box_w"], lay["box_h"]
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    preset = lay["preset"]

    if preset == "hook_payoff_card":
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=28 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
        draw.rectangle([x0, y0 + 24 * scale, x0 + 8 * scale, y0 + box_h - 24 * scale], fill=_CYAN)
        y = y0 + 26 * scale
        for line in lay["lines"]:
            draw.text((x0 + 34 * scale, y), line, font=font(54, bold=True), fill=_WHITE)
            y += 66 * scale
        if lay["counter_label"]:
            draw.text((x0 + 34 * scale, y + 4 * scale), lay["counter_label"].upper(), font=font(24, bold=True), fill=_MINT)
            y += 34 * scale
        if lay["counter"]:
            draw.text((x0 + 34 * scale, y + 2 * scale), lay["counter"], font=font(58, bold=True), fill=_GOLD)
        return image

    if preset == "reference_end_card":
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=28 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
        y = y0 + 28 * scale
        if lay["header"]:
            draw.text((x0 + 34 * scale, y), lay["header"].upper(), font=font(30, bold=True), fill=_MINT)
            y += 52 * scale
        for label, value in lay["rows"]:
            draw.text((x0 + 34 * scale, y), label, font=font(32), fill=_MUTED)
            value_font = font(36, bold=True)
            value_w = draw.textlength(value, font=value_font)
            draw.text((x0 + box_w - 34 * scale - value_w, y - 3 * scale), value, font=value_font, fill=_GOLD)
            y += 58 * scale
        for line in lay.get("notes") or []:
            draw.text((x0 + 34 * scale, y), line, font=font(26),
                      fill=_MUTED)
            y += 36 * scale
        if lay["takeaway"]:
            draw.text((x0 + 34 * scale, y + 6 * scale), lay["takeaway"].upper(), font=font(24, bold=True), fill=_CYAN)
        return image

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=26 * scale, fill=_PILL, outline=_PILL_EDGE, width=max(1, int(2 * scale)))
    y = y0 + 24 * scale
    for text, bold in lay["lines"]:
        draw.text((x0 + 34 * scale, y), text, font=font(36 if bold else 34, bold=bold), fill=_WHITE if bold else _GOLD)
        y += 48 * scale
    return image


def _dodge_candidates(u, v, pw, ph, ring, scale):
    """Four pill positions around an anchor, right/left/above/below.

    Rig v6 Phase 1: the home pin is placed first and dodges in four
    directions; tracked labels then dodge the pin (and each other)
    with the same candidate set, so the drawn label/pin set has zero
    overlaps by construction instead of by luck.
    """
    gap = 22 * scale  # clears the 8px overlap margin B2 applies
    return [
        (u + ring + gap, v - ph / 2),          # right
        (u - ring - gap - pw, v - ph / 2),     # left
        (u - pw / 2, v - ring - gap - ph),     # above
        (u - pw / 2, v + ring + gap),          # below
    ]


def _pick_dodge(u, v, pw, ph, ring, scale, width, height, placed, avoid):
    """First candidate clear of placed/avoid boxes, else least overlap.

    Candidates are safe-zone clamped before scoring. A candidate that
    covers its own anchor point is penalised so the pill stays beside
    the body it names. Returns (box, overlap_area); overlap_area is
    0.0 for a clean placement.
    """
    best = None
    for cx, cy in _dodge_candidates(u, v, pw, ph, ring, scale):
        x, y = _safe_clamp(cx, cy, pw, ph, width, height)
        box = (x, y, x + pw, y + ph)
        overlap = 0.0
        for other in list(placed) + list(avoid or []):
            ox = max(0.0, min(box[2], other[2] + 8.0) - max(box[0], other[0] - 8.0))
            oy = max(0.0, min(box[3], other[3] + 8.0) - max(box[1], other[1] - 8.0))
            overlap += ox * oy
        if box[0] <= u <= box[2] and box[1] <= v <= box[3]:
            overlap += pw * ph  # never sit on the anchor itself
        if overlap == 0.0:
            return box, 0.0
        if best is None or overlap < best[1]:
            best = (box, overlap)
    return best


def _placement_report(anchors_frame, size, max_labels, home_pin,
                      avoid_boxes=None):
    """Shared label/pin placement for render and Gate B2 measurement.

    The home pin is placed FIRST (Rig v6 Phase 1) with a 4-direction
    dodge around its anchor, avoiding avoid_boxes (the active card
    box when the caller knows it). Tracked labels are then placed
    largest-first, each dodging in four directions; a label with no
    clean candidate is dropped, never drawn over the pin or another
    label. The pin follows the same rule (Spark finding 5): a pin
    whose least-overlap candidate still overlaps an avoid box (or
    covers its own anchor) is dropped, not drawn overlapping, and
    reported under "dropped_pin" with its overlap area so Gate B2
    can fail the frame instead of measuring a pin that is not there
    (or missing one that is). Returns {"placed": [...],
    "dropped_pin": dict | None, "pin_dropped_overlap": 0 | 1};
    placed dicts carry box, kind ("pin"/"label"), label, anchor
    (u, v), r_px, overlap (0.0 for every drawn entry) and drawn.
    Pin entry comes first in placed when present.
    """
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    anchors = dict((anchors_frame or {}).get("anchors") or {})
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    font = _load_font(max(10, int(round(30 * scale))), bold=True)
    placed: list[tuple] = []
    out: list[dict] = []
    dropped_pin: dict | None = None

    pin_on = bool(home_pin and home_pin.get("enabled"))
    home = find_home_anchor(anchors, home_pin) if pin_on else None
    home_name = home[0] if home else None

    if pin_on and home and _visible_anchor(home[1], width, height):
        label = str(home_pin.get("label") or "YOU ARE HERE").upper()
        u, v = _anchor_px(home[1], width, height)
        ring = 26 * scale
        pw = scratch.textlength(label, font=font) + 36 * scale
        ph = 52 * scale
        box, overlap = _pick_dodge(u, v, pw, ph, ring, scale,
                                   width, height, placed, avoid_boxes)
        entry = {"box": box, "kind": "pin", "label": label,
                 "anchor": (u, v), "r_px": ring, "overlap": overlap,
                 "color": home_pin.get("color"),
                 "drawn": overlap == 0.0}
        if overlap > 0.0:
            # No clean slot: drop like a label. Labels below do not
            # dodge the dropped box, since it is never drawn.
            dropped_pin = entry
        else:
            placed.append(box)
            out.append(entry)

    candidates = [
        (name, entry) for name, entry in anchors.items()
        if name != home_name and _visible_anchor(entry, width, height)
    ]
    candidates.sort(key=lambda kv: (-float(kv[1].get("r_px", 0.0)), kv[0].lower()))
    limit = max(0, min(int(max_labels), MAX_FIVE_CARD_LABELS))
    drawn = 0
    for name, entry in candidates:
        if drawn >= limit:
            break
        label = str(name).strip()
        if not label:
            continue
        u, v = _anchor_px(entry, width, height)
        r = min(max(float(entry.get("r_px", 10.0)), 6.0), 90.0) * scale
        pw = scratch.textlength(label, font=font) + 36 * scale
        ph = 52 * scale
        # Label dodge ring sits just outside the body disc; the
        # above/below candidates centre the pill over the anchor.
        box, overlap = _pick_dodge(u, v, pw, ph, r, scale,
                                   width, height, placed, avoid_boxes)
        if overlap > 0.0:
            continue  # no clean slot: drop, never overlap the pin
        placed.append(box)
        out.append({"box": box, "kind": "label", "label": label,
                    "anchor": (u, v), "r_px": r, "overlap": overlap,
                    "drawn": True})
        drawn += 1
    return {"placed": out, "dropped_pin": dropped_pin,
            "pin_dropped_overlap": 1 if dropped_pin is not None else 0}


def _place_labels_and_pin(anchors_frame, size, max_labels, home_pin,
                          avoid_boxes=None):
    """Drawn label/pin entries only; see _placement_report."""
    return _placement_report(anchors_frame, size, max_labels, home_pin,
                             avoid_boxes=avoid_boxes)["placed"]


def label_and_pin_placement(anchors_frame: dict | None,
                            size: tuple[int, int] = (1080, 1920),
                            max_labels: int = 5,
                            home_pin: dict | None = None,
                            avoid_boxes=None) -> dict:
    """Placement report render_labels_image will draw from.

    {"placed": [entry, ...], "dropped_pin": entry | None,
    "pin_dropped_overlap": 0 | 1}. Each entry is a dict with box,
    kind, label, anchor, r_px, overlap and drawn. Every placed
    entry has overlap 0.0; a home pin with no clean candidate is
    absent from placed and reported as dropped_pin with overlap
    > 0, so Gate B2 can error on it. Callers must pass the same
    avoid_boxes the composite render passes (the active card box),
    or they measure a different placement than the one drawn.
    """
    return _placement_report(anchors_frame, size, max_labels, home_pin,
                             avoid_boxes=avoid_boxes)


def label_and_pin_boxes(anchors_frame: dict | None,
                        size: tuple[int, int] = (1080, 1920),
                        max_labels: int = 5,
                        home_pin: dict | None = None,
                        avoid_boxes=None) -> list[tuple]:
    """(x0, y0, x1, y1, kind, label) boxes the label layer will draw.

    Mirrors render_labels_image placement exactly (shared
    _placement_report), so Gate B2 measures the boxes that
    actually land on screen: home-pin pill first, then tracked label
    pills, zero overlaps among them and against avoid_boxes. A pin
    with no clean candidate is dropped and absent here; use
    label_and_pin_placement to see it. kind is "label" or "pin".
    """
    return [(*item["box"], item["kind"], item["label"])
            for item in _place_labels_and_pin(
                anchors_frame, size, max_labels, home_pin,
                avoid_boxes=avoid_boxes)]



def _spark_option(sparkline: dict, *names, default=None):
    for name in names:
        if sparkline.get(name) is not None:
            return sparkline[name]
    return default


def sparkline_axis_on(sparkline: dict) -> bool:
    """Phase 4 in-card axis: on unless the spec turns it off."""
    show = _spark_option(sparkline, "show_axis", "axis", "show_ticks")
    return True if show is None else bool(show)


def sparkline_height_px(sparkline: dict,
                        size: tuple[int, int] = (1080, 1920)) -> int:
    """Sparkline pixel height at frame size (height_px is at 1080 wide)."""
    scale = int(size[0]) / 1080.0
    default = 128 if sparkline_axis_on(sparkline) else 96
    height_px = _spark_option(sparkline, "height_px", default=default)
    if not _is_number(height_px) or float(height_px) <= 0:
        raise ValueError(f"sparkline height_px must be positive, got {height_px!r}")
    floor = 72 if sparkline_axis_on(sparkline) else 40
    return max(floor, int(round(float(height_px) * scale)))


def sparkline_reserved_height(sparkline: dict,
                              size: tuple[int, int] = (1080, 1920)) -> float:
    """Card growth that fits the sparkline plus its in-card padding."""
    scale = int(size[0]) / 1080.0
    return sparkline_height_px(sparkline, size) + 30 * scale


def normalize_sparkline(sparkline: Any) -> dict | None:
    """Sparkline declaration as a plain dict (schema model or dict)."""
    if sparkline is None:
        return None
    if isinstance(sparkline, dict):
        return dict(sparkline)
    if hasattr(sparkline, "model_dump"):
        return dict(sparkline.model_dump())
    return {name: getattr(sparkline, name)
            for name in ("truth_key", "card_index", "height_px",
                         "show_axis")
            if getattr(sparkline, name, None) is not None}


def sparkline_height_for_card(sparkline: Any, card_index: int | None,
                              size: tuple[int, int] = (1080, 1920),
                              ) -> float:
    """Reserved sparkline height for one card, 0 for non-host cards.

    Single source for the host-card growth: composite render, Gate
    B2 card resolution, the pixel gate and visual craft all ask
    here, so a box measured by a gate is the box render draws.
    A sparkline with no card_index hosts no card here; composite
    validation rejects that declaration before rendering.
    """
    cfg = normalize_sparkline(sparkline)
    if not cfg or card_index is None:
        return 0.0
    host = cfg.get("card_index")
    if host is None or int(host) != int(card_index):
        return 0.0
    return sparkline_reserved_height(cfg, size)


def resolved_card_box(card: dict, truth: dict | None = None,
                      size: tuple[int, int] = (1080, 1920),
                      sparkline: Any = None,
                      card_index: int | None = None,
                      ) -> tuple[float, float, float, float]:
    """The card box render draws, sparkline growth and counter included.

    Counter truth may be missing from a summary (live array key);
    a placeholder keeps the geometry identical to render, which
    grows the hook card 78px when a counter is declared. Gates
    that measure or exclude card boxes use this, never a bare
    card_box call that drops the sparkline reserve.
    """
    card_truth = dict(truth or {})
    for key in ("counter_key", "truth_key", "counter_unit_key"):
        name = card.get(key)
        if name and name not in card_truth:
            card_truth[name] = 0
    return card_box(
        card, card_truth, size=size,
        sparkline_height=sparkline_height_for_card(
            sparkline, card_index, size))


def _array_for_key(arrays: dict, key: str):
    values = (arrays or {}).get(key)
    if values is None and "." in key:
        values = (arrays or {}).get(key.rsplit(".", 1)[-1])
    return values


def sparkline_layer(card: dict, sparkline: dict, arrays: dict,
                    frame_idx: int, size: tuple[int, int] = (1080, 1920),
                    total_frames: int | None = None,
                    truth: dict | None = None) -> Image.Image:
    """Full-frame layer with the sparkline inside the host card box.

    The trace comes from the truth array named by sparkline[truth_key].
    Per-frame arrays take the cursor at frame_idx; shorter traces
    (a ladder's rung sizes) map the frame onto the trace in order.
    Rig v6 Phase 4: axis bounds with unit ticks and a live cursor
    value are on by default (show_axis: false restores the bare
    trace). Unit and format fall back to the host card's counter
    unit/format. An escape threshold comes from a scalar
    (threshold / escape_threshold) or a truth array
    (threshold_truth_key / escape_truth_key, per-frame escape speed
    resampled onto the trace when lengths differ), drawn dashed
    and labelled ESCAPE unless threshold_label says otherwise.
    Explicit axis bounds: vmin/vmax. The host card must be rendered
    with sparkline_height=sparkline_reserved_height(...) so the
    trace sits in reserved pill space, not over the text. Raises
    when a declared key is missing so Gate A2 has something to check.
    """
    from hud_overlay.sparkline import render_sparkline

    import numpy as _np

    key = str(sparkline.get("truth_key") or "")
    values = _array_for_key(arrays, key)
    if values is None:
        raise ValueError(f"sparkline truth key {key!r} missing from truth arrays")
    vals = _np.asarray(values, dtype=float)
    if vals.ndim > 1:
        col = int(_spark_option(sparkline, "column_index", "value_index",
                                default=0))
        if col < 0 or col >= vals.shape[1]:
            raise ValueError(
                f"sparkline column_index {col} out of range for {key!r}")
        vals = vals[:, col]
    vals = vals.reshape(-1)
    cursor = int(frame_idx)
    if total_frames and len(vals) != int(total_frames) and len(vals) > 1:
        cursor = int(round(int(frame_idx) / max(int(total_frames) - 1, 1)
                           * (len(vals) - 1)))
    cursor = min(max(cursor, 0), len(vals) - 1)

    threshold = _spark_option(
        sparkline, "threshold", "escape_threshold", "threshold_value",
        "escape_speed", "escape_speed_kms")
    escape_named = any(sparkline.get(name) is not None for name in
                       ("escape_threshold", "escape_speed", "escape_speed_kms"))
    threshold_key = _spark_option(
        sparkline, "threshold_truth_key", "escape_truth_key",
        "threshold_key", "escape_threshold_key")
    if threshold is None and threshold_key:
        escape_named = escape_named or "escape" in str(threshold_key)
        raw = _array_for_key(arrays, str(threshold_key))
        if raw is None:
            raise ValueError(
                f"sparkline threshold key {threshold_key!r} "
                "missing from truth arrays")
        arr = _np.asarray(raw, dtype=float)
        if arr.ndim > 1:
            arr = arr[:, 0]
        arr = arr.reshape(-1)
        if len(arr) == 1:
            threshold = float(arr[0])
        elif len(arr) != len(vals):
            # Per-frame escape speed against a shorter/longer trace:
            # resample in order so both share the cursor's clock.
            threshold = _np.interp(
                _np.linspace(0, len(arr) - 1, len(vals)),
                _np.arange(len(arr)), arr)
        else:
            threshold = arr
    threshold_label = _spark_option(
        sparkline, "threshold_label", "escape_label",
        default="ESCAPE" if escape_named else None)

    unit = _spark_option(sparkline, "unit", "value_unit", "threshold_unit")
    if not unit:
        unit = card.get("counter_unit") or card.get("unit") or None
    fmt = _spark_option(sparkline, "fmt", "value_fmt")
    if not fmt and card.get("counter_fmt") not in (None, "", "{}"):
        fmt = card["counter_fmt"]

    scale = int(size[0]) / 1080.0
    height_px = sparkline_height_px(sparkline, size)
    box = card_box(card, truth or {}, size=size,
                   sparkline_height=sparkline_reserved_height(sparkline, size))
    width_px = max(120, int(box[2] - box[0] - 68 * scale))
    spark = render_sparkline(
        vals, cursor, size=(width_px, height_px), unit=unit, fmt=fmt,
        threshold=threshold, threshold_label=threshold_label,
        show_axis=sparkline_axis_on(sparkline),
        vmin=_spark_option(sparkline, "vmin", "ymin", "min_value", "axis_min"),
        vmax=_spark_option(sparkline, "vmax", "ymax", "max_value", "axis_max"),
        tick_count=int(_spark_option(sparkline, "tick_count", "ticks",
                                     default=3)))
    layer = Image.new("RGBA", (int(size[0]), int(size[1])), (0, 0, 0, 0))
    x = int(box[0] + 34 * scale)
    y = int(box[3] - 18 * scale - height_px)
    layer.alpha_composite(spark, (x, y))
    return layer


# --- Tracked labels, home pin, live counters (production craft) ---

MAX_FIVE_CARD_LABELS = 5
_HOME_ANCHOR_HINTS = ("earth", "sun", "home", "milky way", "solar system")


def _array_value_at(arrays: dict, key: str | None, frame_idx: int, index: int | None = None):
    """Per-frame scalar from a truth array, or None when key absent."""
    if not key or not arrays:
        return None
    arr = arrays.get(key)
    if arr is None and "." in str(key):
        arr = arrays.get(str(key).rsplit(".", 1)[-1])
    if arr is None:
        return None
    try:
        import numpy as _np

        a = _np.asarray(arr)
    except Exception:
        return None
    if a.ndim == 0 or a.shape[0] == 0:
        return None
    row = a[min(max(int(frame_idx), 0), a.shape[0] - 1)]
    if getattr(row, "ndim", 0) >= 1:
        col = 0 if index is None else int(index)
        if col < 0 or col >= row.shape[0]:
            raise ValueError(f"counter_index {col} out of range for truth array {key!r}")
        row = row[col]
    if isinstance(row, bytes):
        return row.decode("utf-8", "replace")
    try:
        return float(row)
    except (TypeError, ValueError):
        return str(row)


def frame_truth(summary: dict, arrays: dict | None, frame_idx: int,
                cards: list[dict] | None = None) -> dict:
    """Summary truth overlaid with live per-frame array values.

    Every declared counter/row key that matches a truth array gets
    its value at frame_idx, so counters tick with the film instead
    of freezing at the summary value.
    """
    truth = dict(summary or {})
    if not arrays:
        return truth
    keys: list[tuple[str, int | None]] = []
    for card in cards or []:
        for key_name in ("counter_key", "truth_key"):
            if card.get(key_name):
                keys.append((str(card[key_name]), card.get("counter_index")))
        for row in card.get("rows") or []:
            if isinstance(row, dict) and row.get("truth_key"):
                keys.append((str(row["truth_key"]), row.get("counter_index")))
    for key, index in keys:
        value = _array_value_at(arrays, key, frame_idx, index)
        if value is not None:
            truth[key] = value
            truth[key.rsplit(".", 1)[-1]] = value
    return truth


def declared_truth_keys(cards: list[dict]) -> list[str]:
    keys = []
    for card in cards or []:
        for key_name in ("counter_key", "truth_key", "counter_unit_key"):
            if card.get(key_name):
                keys.append(str(card[key_name]))
        for row in card.get("rows") or []:
            if isinstance(row, dict) and row.get("truth_key"):
                keys.append(str(row["truth_key"]))
    return keys


def _anchor_xy(entry: dict) -> tuple[float, float] | None:
    try:
        return float(entry["u"]), float(entry["v"])
    except (KeyError, TypeError, ValueError):
        return None


def _anchor_px(entry: dict, width: int, height: int) -> tuple[float, float]:
    """Anchor in pixels; normalized u/v in [0,1] scale to frame size."""
    u, v = _anchor_xy(entry)
    if -0.5 <= u <= 1.5 and -0.5 <= v <= 1.5:
        return u * width, v * height
    return u, v


def _visible_anchor(entry: dict, width: int, height: int) -> bool:
    if float(entry.get("z_cam", 1.0)) <= 0.0:
        return False
    if entry.get("in_frame") is False:
        return False
    xy = _anchor_xy(entry)
    return xy is not None and -80 <= xy[0] <= width + 80 and -80 <= xy[1] <= height + 80


def find_home_anchor(anchors: dict, home_pin: dict | None) -> tuple[str, dict] | None:
    """Anchor for the home pin: spec target first, then Earth/Sun/home."""
    if not anchors:
        return None
    target = str((home_pin or {}).get("target") or "").strip().lower()
    hints = [target] if target else list(_HOME_ANCHOR_HINTS)
    lowered = {str(name).lower(): (str(name), entry) for name, entry in anchors.items()}
    for hint in hints:
        if hint in lowered:
            return lowered[hint]
    for hint in hints:
        for low, pair in lowered.items():
            if hint and hint in low:
                return pair
    return None


def _safe_clamp(x: float, y: float, w: float, h: float, width: int, height: int):
    """Clamp a pill box into the Shorts/Reels safe zone."""
    sx, sy = width / 1080.0, height / 1920.0
    left, top, bottom = 64 * sx, 180 * sy, 1540 * sy
    # Gate B2 applies the 890 right edge to any box overlapping the
    # lower zone, so clamp on box bottom, not box top: a pill at
    # y=898..950 was clamped to 1016 and failed the gate (Rig v5
    # proof previews, ladder and eclipse labels).
    right = (890 if y + h > 920 * sy else 1016) * sx
    x = min(max(x, left), max(left, right - w))
    y = min(max(y, top), max(top, bottom - h))
    return x, y


def _draw_pill(draw, x, y, text, font, scale, fill=_PILL, edge=_PILL_EDGE, text_fill=_WHITE):
    tw = draw.textlength(text, font=font)
    w, h = tw + 36 * scale, 52 * scale
    draw.rounded_rectangle([x, y, x + w, y + h], radius=26 * scale,
                           fill=fill, outline=edge, width=max(1, int(2 * scale)))
    draw.text((x + 18 * scale, y + 9 * scale), text, font=font, fill=text_fill)
    return (x, y, x + w, y + h)


def _overlaps(a, b, margin=8.0):
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0]
                or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def render_labels_image(anchors_frame: dict | None, size: tuple[int, int] = (1080, 1920),
                        max_labels: int = MAX_FIVE_CARD_LABELS,
                        home_pin: dict | None = None,
                        avoid_boxes=None) -> Image.Image:
    """Tracked body labels plus home pin on a transparent frame.

    anchors_frame is one screen_anchors frame: {"anchors": {name:
    {u, v, z_cam, in_frame, r_px}}}. Placement is shared with
    label_and_pin_boxes via _place_labels_and_pin: the home pin is
    placed first with a 4-direction dodge (avoiding avoid_boxes, the
    active card box when known), then at most max_labels tracked
    labels (hard cap 5, largest on-screen radius first) dodge the
    pin and each other; a label with no clean slot is dropped, so
    the drawn set has zero overlaps. Behind-camera anchors are
    skipped. The home pin draws only when home_pin.enabled, its
    target anchor resolves and is visible, and a candidate pill
    placement is clear of avoid_boxes; with no clean slot the whole
    pin (ring, dot and pill) is dropped rather than drawn over the
    card, and Gate B2 errors on the dropped pin via
    label_and_pin_placement. No anchor, no pin: a fixed fallback
    point would claim YOU ARE HERE about empty space.
    """
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font = _load_font(max(10, int(round(30 * scale))), bold=True)
    for item in _place_labels_and_pin(anchors_frame, size, max_labels,
                                      home_pin, avoid_boxes=avoid_boxes):
        x, y, x1, y1 = item["box"]
        u, v = item["anchor"]
        if item["kind"] == "pin":
            ring = 26 * scale
            pin_rgb = _GOLD
            _hex = str(item.get("color") or "")
            if len(_hex) == 7 and _hex.startswith("#"):
                pin_rgb = tuple(int(_hex[i:i + 2], 16)
                                for i in (1, 3, 5)) + (255,)
            draw.ellipse([u - ring, v - ring, u + ring, v + ring],
                         outline=pin_rgb, width=max(2, int(4 * scale)))
            draw.ellipse([u - 6 * scale, v - 6 * scale,
                          u + 6 * scale, v + 6 * scale], fill=pin_rgb)
            _draw_pill(draw, x, y, item["label"], font, scale,
                       fill=(20, 16, 6, 190),
                       edge=pin_rgb[:3] + (170,),
                       text_fill=pin_rgb)
        else:
            pw = x1 - x
            draw.line([u, v, x + (0 if x >= u else pw), y + (y1 - y) / 2],
                      fill=(76, 201, 240, 160),
                      width=max(1, int(2 * scale)))
            draw.ellipse([u - 5 * scale, v - 5 * scale,
                          u + 5 * scale, v + 5 * scale], fill=_CYAN)
            _draw_pill(draw, x, y, item["label"], font, scale)
    return image
