"""Canonical HUD box geometry (ARCH-05).

One resolver for the boxes every consumer must agree on: composite
drawing, Gate B2 collisions, pixel-gate banding exclusion and
visual-craft occupancy exclusion. Before this module the mission
segment pill drew at (34, 34), outside the safe zone, and no gate
measured it; the Lissajous panel was excluded from labels but not
from occupancy. Boxes are (x0, y0, x1, y1) in frame pixels.
"""
from __future__ import annotations

from typing import Any

Box = tuple[float, float, float, float]


def mission_segment_box(text_width_px: float,
                        size: tuple[int, int] = (1080, 1920)) -> Box:
    """Mission segment pill inside the safe zone (x>=64, y>=180)."""
    width, _height = int(size[0]), int(size[1])
    scale = width / 1080.0
    x0, y0 = 64.0 * scale, 180.0 * scale
    return (x0, y0, x0 + float(text_width_px) + 36.0 * scale,
            y0 + 52.0 * scale)


def mission_segment_box_for_label(label: str,
                                  size: tuple[int, int] = (1080, 1920)
                                  ) -> Box:
    """Pill box measured with the same font composite draws with."""
    from PIL import Image, ImageDraw

    from hud_overlay.five_cards import _load_font

    scale = int(size[0]) / 1080.0
    draw = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    tw = draw.textlength(str(label), font=_load_font(int(26 * scale),
                                                     bold=True))
    return mission_segment_box(tw, size=size)


def lissajous_box(spec: Any,
                  size: tuple[int, int] = (1080, 1920)) -> Box | None:
    actor = next(
        (a for a in (getattr(spec, "actors", []) or [])
         if getattr(a, "kind", "") == "orbit_event_trigger"
         and getattr(a, "lissajous_pairs", None)), None)
    if actor is None:
        return None
    from hud_overlay.lissajous import lissajous_panel_box

    return lissajous_panel_box(len(actor.lissajous_pairs), size=size)


def phrase_caption_box(size: tuple[int, int] = (1080, 1920),
                       avoid_boxes=()) -> Box | None:
    """Phrase-caption pill box avoiding the given boxes, or None
    when no slot fits (composite drops the phrase then). Canonical
    geometry: composite, Gate B2 and the pixel/visual exclusions
    all measure this box, never a re-derived band."""
    from hud_overlay.phrase_captions import place_caption

    placed = place_caption(list(avoid_boxes), width=int(size[0]),
                           height=int(size[1]))
    return tuple(float(v) for v in placed) if placed else None


def resolve_frame_hud_boxes(spec: Any,
                            size: tuple[int, int] = (1080, 1920),
                            card_box: Box | None = None,
                            mission_label: str | None = None,
                            phrase_active: bool = False,
                            ) -> dict[str, Box]:
    """All static HUD boxes for a frame, keyed by element name."""
    boxes: dict[str, Box] = {}
    if card_box is not None:
        boxes["card"] = tuple(float(v) for v in card_box)  # type: ignore[assignment]
    lis = lissajous_box(spec, size=size)
    if lis is not None:
        boxes["lissajous"] = lis
    label = mission_label
    if label is None:
        segs = list(getattr(spec, "mission_segments", []) or [])
        label = str(getattr(segs[0], "label", "") or "") if segs else ""
    if label:
        boxes["mission_segment"] = mission_segment_box_for_label(
            label, size=size)
    # Narrated exceptions draw phrase captions in the reserved
    # band; pixel/visual gates exclude that band even when the
    # caller does not know the active phrase timing.
    if phrase_active or str(getattr(spec, "mode", "")) == "narrated_sim":
        avoid = [b for k, b in boxes.items()]
        pbox = phrase_caption_box(size=size, avoid_boxes=avoid)
        if pbox is not None:
            boxes["phrase_caption"] = pbox
    return boxes
