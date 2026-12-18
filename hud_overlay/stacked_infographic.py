"""Nine-row stacked infographic HUD (Rig v7 Phase 4).

Persistent Sun-through-Neptune rows locked to screen_anchors.json:
each row box centres on its body's projected anchor y, carries the
body name in Play Bold and one fact in Play Regular, and connects to
the body with a thin leader tick. Rows stay inside the dual-platform
safe zone: x1 <= 890 below y = 920 clears the Reels icon stack, and
the whole stack sits between y 180 and y 1540 at 1080x1920. A
highlight sweep illuminates rows top to bottom across the film.

Geometry here is canonical: composite draws these boxes, hud_boxes
exposes them to Gate B2 and the pixel/visual exclusions, and
verify_hud_bounds checks them against the anchors.
"""
from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

ROWS = ("Sun", "Mercury", "Venus", "Earth", "Mars",
        "Jupiter", "Saturn", "Uranus", "Neptune")

ROW_X0 = 368.0
ROW_X1 = 890.0
ROW_H = 124.0
SAFE_TOP = 180.0
SAFE_BOTTOM = 1540.0
ICON_SPLIT_Y = 920.0

_PILL = (8, 12, 20, 196)
_PILL_HOT = (16, 26, 40, 228)
_EDGE = (76, 201, 240, 110)
_EDGE_HOT = (255, 210, 125, 235)
_WHITE = (244, 247, 250, 255)
_GOLD = (255, 210, 125, 255)
_MUTED = (205, 216, 228, 255)


def _scale(size: tuple[int, int]) -> float:
    return float(size[0]) / 1080.0


def static_row_centres(size: tuple[int, int] = (1080, 1920)) -> list[float]:
    """Fallback row centres when no anchor frame is available."""
    sy = float(size[1]) / 1920.0
    return [(323.0 + 140.0 * i) * sy for i in range(len(ROWS))]


def row_boxes(width: int = 1080, height: int = 1920,
              anchors: dict[str, Any] | None = None,
              rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Row boxes for one frame, centred on anchor y where present."""
    size = (int(width), int(height))
    s = _scale(size)
    sy = float(height) / 1920.0
    names = [str(r.get("body")) for r in rows] if rows else list(ROWS)
    centres = static_row_centres(size)
    out: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        centre = centres[i] if i < len(centres) else centres[-1]
        anchor = (anchors or {}).get(name)
        if isinstance(anchor, dict) and anchor.get("y_px") is not None:
            centre = float(anchor["y_px"])
        half = ROW_H * sy / 2.0
        y0 = min(max(centre - half, SAFE_TOP * sy),
                 SAFE_BOTTOM * sy - ROW_H * sy)
        out.append({
            "name": name,
            "index": i,
            "box": (ROW_X0 * s, y0, ROW_X1 * s, y0 + ROW_H * sy),
            "centre_y": y0 + half,
            "anchor": anchor,
        })
    return out


def validate_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Gate A checks on declared stacked rows. Empty means pass."""
    errors: list[str] = []
    names = [str(r.get("body") or "") for r in rows or []]
    if names != list(ROWS):
        errors.append(
            f"stacked rows must be Sun through Neptune in order, got {names}")
    for row in rows or []:
        fact = str(row.get("fact") or "").strip()
        if not fact:
            errors.append(f"stacked row {row.get('body')}: fact is empty")
        if len(fact.split()) > 9:
            errors.append(
                f"stacked row {row.get('body')}: fact has "
                f"{len(fact.split())} words, max 9 for one line")
    for box_row in row_boxes(rows=rows or None):
        x0, y0, x1, y1 = box_row["box"]
        if x1 > ROW_X1 + 1e-9:
            errors.append(f"stacked row {box_row['name']} x1 {x1} past 890")
        if y0 < SAFE_TOP - 1e-9 or y1 > SAFE_BOTTOM + 1e-9:
            errors.append(
                f"stacked row {box_row['name']} y {y0}..{y1} outside "
                f"safe zone {SAFE_TOP}..{SAFE_BOTTOM}")
    return errors


def highlight_index(t_sec: float, duration_sec: float) -> int:
    """Row illuminated at t: a top-to-bottom sweep across the film."""
    if duration_sec <= 0:
        return 0
    u = min(1.0, max(0.0, float(t_sec) / float(duration_sec)))
    return min(len(ROWS) - 1, int(u * len(ROWS)))


def _fit_font(draw: ImageDraw.ImageDraw, text: str, px: int,
              max_w: float, bold: bool):
    from hud_overlay.five_cards import _load_font

    size = int(px)
    while size > 18:
        font = _load_font(size, bold=bold)
        if draw.textlength(text, font=font) <= max_w:
            return font
        size -= 2
    return _load_font(size, bold=bold)


def render_stacked_image(rows: list[dict[str, Any]],
                         anchors: dict[str, Any] | None,
                         t_sec: float, duration_sec: float,
                         size: tuple[int, int] = (1080, 1920)) -> Image.Image:
    """RGBA overlay with all nine rows, leader ticks, highlight."""
    width, height = int(size[0]), int(size[1])
    s = _scale(size)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    hot = highlight_index(t_sec, duration_sec)
    facts = {str(r.get("body")): str(r.get("fact") or "") for r in rows}
    for row in row_boxes(width, height, anchors=anchors, rows=rows):
        x0, y0, x1, y1 = row["box"]
        is_hot = row["index"] == hot
        anchor = row.get("anchor")
        if isinstance(anchor, dict) and anchor.get("x_px") is not None:
            ax = float(anchor["x_px"]) + float(anchor.get("r_px") or 0.0)
            ay = float(anchor["y_px"])
            tick_x0 = min(ax + 10.0 * s, x0 - 8.0 * s)
            draw.line([(tick_x0, ay), (x0 - 8.0 * s, row["centre_y"])],
                      fill=_EDGE_HOT if is_hot else _EDGE,
                      width=max(2, int(3 * s)))
            dot_r = 5.0 * s
            draw.ellipse([tick_x0 - dot_r, ay - dot_r,
                          tick_x0 + dot_r, ay + dot_r],
                         fill=_GOLD if is_hot else _EDGE)
        draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=18.0 * s,
            fill=_PILL_HOT if is_hot else _PILL,
            outline=_EDGE_HOT if is_hot else _EDGE,
            width=max(2, int(3 * s)) if is_hot else max(1, int(2 * s)))
        pad = 26.0 * s
        name_font = _fit_font(draw, row["name"].upper(),
                              int(40 * s), (x1 - x0) - 2 * pad, True)
        draw.text((x0 + pad, y0 + 16.0 * s), row["name"].upper(),
                  font=name_font, fill=_GOLD if is_hot else _WHITE)
        fact = facts.get(row["name"], "")
        if fact:
            fact_font = _fit_font(draw, fact, int(34 * s),
                                  (x1 - x0) - 2 * pad, False)
            draw.text((x0 + pad, y0 + 66.0 * s), fact,
                      font=fact_font, fill=_MUTED)
    return img


def row_text_contrast() -> float:
    """WCAG contrast of row text on the pill fill (Gate C2 input)."""
    def lum(rgb: tuple[int, int, int]) -> float:
        vals = []
        for v in rgb:
            c = v / 255.0
            vals.append(c / 12.92 if c <= 0.03928
                        else ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    pill = tuple(int(_PILL[i] * (_PILL[3] / 255.0)) for i in range(3))
    ratios = []
    for text in (_WHITE, _MUTED, _GOLD):
        lt, lp = lum(text[:3]), lum(pill)  # type: ignore[arg-type]
        ratios.append((max(lt, lp) + 0.05) / (min(lt, lp) + 0.05))
    return min(ratios)


def boxes_overlap(a: tuple, b: tuple) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def check_anchor_lock(anchors_frames: list[dict[str, Any]],
                      rows: list[dict[str, Any]],
                      size: tuple[int, int] = (1080, 1920),
                      sample_stride: int = 30) -> list[str]:
    """Sampled frames: nine anchors present, rows safe, no overlap."""
    errors: list[str] = []
    if not anchors_frames:
        return ["stacked infographic: no screen anchors to lock rows to"]
    for idx in range(0, len(anchors_frames), max(1, sample_stride)):
        frame = anchors_frames[idx]
        anchors = frame.get("anchors") or {}
        for name in ROWS:
            if name not in anchors:
                errors.append(f"frame {idx}: stacked anchor {name} missing")
        boxes = row_boxes(size[0], size[1], anchors=anchors, rows=rows)
        for row in boxes:
            x0, y0, x1, y1 = row["box"]
            if x1 > ROW_X1 * _scale(size) + 1e-9 and y1 > ICON_SPLIT_Y:
                errors.append(
                    f"frame {idx}: row {row['name']} x1 {x1:.0f} past "
                    "890 in the Reels icon stack")
            if y0 < SAFE_TOP - 1e-9 or y1 > SAFE_BOTTOM + 1e-9:
                errors.append(
                    f"frame {idx}: row {row['name']} y {y0:.0f}.."
                    f"{y1:.0f} outside safe zone")
        for a, b in zip(boxes, boxes[1:]):
            if boxes_overlap(a["box"], b["box"]):
                errors.append(
                    f"frame {idx}: rows {a['name']} and {b['name']} overlap")
        if len(errors) > 20:
            break
    return errors
