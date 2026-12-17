"""Canonical HUD box geometry (ARCH-05).

One resolver for the boxes every consumer must agree on: composite
drawing, Gate B2 collisions, pixel-gate banding exclusion and
visual-craft occupancy exclusion. Before this module the mission
segment pill drew at (34, 34), outside the safe zone, and no gate
measured it; the Lissajous panel was excluded from labels but not
from occupancy. Boxes are (x0, y0, x1, y1) in frame pixels.

Static elements (mission pill, Lissajous panel) are placed once
per film clear of every five-card box (BL-5 box layout, Dec 16
2026): at their legacy top positions the pill sat under the hook
card (Cassini c1_hook vs mission_segment, 216 collision frames)
and the panel overlapped it (Jupiter c1_hook vs lissajous_panel).
Placement searches slots past the card edges for the smallest
displacement that stays in the safe zone, so each element keeps
one fixed slot all film and Gate B2 passes on the drawn geometry
with no timing exceptions.
"""
from __future__ import annotations

from typing import Any

Box = tuple[float, float, float, float]


def _spec_card_boxes(spec: Any,
                     size: tuple[int, int] = (1080, 1920)) -> list[Box]:
    """Every five-card box the film can draw, for static layout."""
    hud = getattr(spec, "hud", None)
    if getattr(hud, "format", "legacy") != "five_cards_v1":
        return []
    from hud_overlay.five_cards import resolved_card_box

    boxes: list[Box] = []
    for idx, card in enumerate(getattr(hud, "cards", []) or []):
        card_dict = (card.model_dump() if hasattr(card, "model_dump")
                     else dict(card))
        boxes.append(tuple(float(v) for v in resolved_card_box(
            card_dict, {}, size=size,
            sparkline=getattr(hud, "sparkline", None),
            card_index=idx)))  # type: ignore[arg-type]
    return boxes


def mission_segment_box(text_width_px: float,
                        size: tuple[int, int] = (1080, 1920),
                        avoid_boxes=()) -> Box:
    """Mission segment pill inside the safe zone, clear of cards.

    Preferred slot is the legacy top-left (x=64, y=180); with
    avoid_boxes (the film's card boxes) the pill moves to the
    nearest clean slot, below the hook card on Cassini.
    """
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    box_w = float(text_width_px) + 36.0 * scale
    box_h = 52.0 * scale
    if avoid_boxes:
        from hud_overlay.safe_zones import place_box_avoiding

        placed = place_box_avoiding(
            box_w, box_h, (64.0 * scale, 180.0 * scale),
            avoid_boxes, width=width, height=height)
        if placed is not None:
            return placed
    x0, y0 = 64.0 * scale, 180.0 * scale
    return (x0, y0, x0 + box_w, y0 + box_h)


def _mission_label_width(label: str, size: tuple[int, int]) -> float:
    from PIL import Image, ImageDraw

    from hud_overlay.five_cards import _load_font

    scale = int(size[0]) / 1080.0
    draw = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    return draw.textlength(str(label),
                           font=_load_font(int(26 * scale), bold=True))


def mission_segment_box_for_label(label: str,
                                  size: tuple[int, int] = (1080, 1920),
                                  avoid_boxes=()) -> Box:
    """Pill box measured with the same font composite draws with."""
    return mission_segment_box(_mission_label_width(label, size),
                               size=size, avoid_boxes=avoid_boxes)


def mission_segment_placement(spec: Any,
                              size: tuple[int, int] = (1080, 1920),
                              avoid_boxes=None) -> Box | None:
    """Fixed pill slot for the film, sized for its widest segment.

    Composite draws the active segment's text at this slot's
    origin with its own width; Gate B2 measures this widest box,
    which contains every drawn pill. None with no segments.
    """
    segs = list(getattr(spec, "mission_segments", []) or [])
    labels = [str(getattr(s, "label", "") or "") for s in segs]
    labels = [label for label in labels if label]
    if not labels:
        return None
    widest = max(labels, key=lambda label: _mission_label_width(label, size))
    avoid = (_spec_card_boxes(spec, size=size)
             if avoid_boxes is None else list(avoid_boxes))
    return mission_segment_box_for_label(widest, size=size,
                                         avoid_boxes=avoid)


def lissajous_box(spec: Any,
                  size: tuple[int, int] = (1080, 1920),
                  avoid_boxes=None) -> Box | None:
    actor = next(
        (a for a in (getattr(spec, "actors", []) or [])
         if getattr(a, "kind", "") == "orbit_event_trigger"
         and getattr(a, "lissajous_pairs", None)), None)
    if actor is None:
        return None
    from hud_overlay.lissajous import lissajous_panel_box

    avoid = (_spec_card_boxes(spec, size=size)
             if avoid_boxes is None else list(avoid_boxes))
    return lissajous_panel_box(len(actor.lissajous_pairs), size=size,
                               avoid_boxes=avoid)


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
    """All static HUD boxes for a frame, keyed by element name.

    Mission pill and Lissajous panel slots are laid out clear of
    every card box the film can draw (and of each other), so the
    boxes are identical on every frame.
    """
    boxes: dict[str, Box] = {}
    if card_box is not None:
        boxes["card"] = tuple(float(v) for v in card_box)  # type: ignore[assignment]
    card_boxes = _spec_card_boxes(spec, size=size)
    if mission_label:
        boxes["mission_segment"] = mission_segment_box_for_label(
            mission_label, size=size, avoid_boxes=card_boxes)
    else:
        mission = mission_segment_placement(spec, size=size,
                                            avoid_boxes=card_boxes)
        if mission is not None:
            boxes["mission_segment"] = mission
    lis = lissajous_box(
        spec, size=size,
        avoid_boxes=card_boxes + ([boxes["mission_segment"]]
                                  if "mission_segment" in boxes else []))
    if lis is not None:
        boxes["lissajous"] = lis
    # Narrated exceptions draw phrase captions in the reserved
    # band; pixel/visual gates exclude that band even when the
    # caller does not know the active phrase timing.
    if phrase_active or str(getattr(spec, "mode", "")) == "narrated_sim":
        # Avoid every card box, not only the active one, so this
        # static box is the pill composite draws on any frame and
        # the box gates exclude (Spark closure Dec 16, 2026).
        avoid = card_boxes + [b for k, b in boxes.items()]
        pbox = phrase_caption_box(size=size, avoid_boxes=avoid)
        if pbox is not None:
            boxes["phrase_caption"] = pbox
    return boxes


def label_pin_boxes_by_frame(spec: Any, anchors_frames,
                             truth: dict | None = None,
                             size: tuple[int, int] = (1080, 1920),
                             phrases=()) -> list[list[Box]]:
    """Drawn label / home-pin pill boxes per frame, composite placement.

    The tracked label pills and the home pin are the one HUD
    element with no static slot: their boxes come from the BL-5
    placement sequence over the screen anchors, dodging the active
    card and the static mission/Lissajous/phrase slots. This
    mirrors hud_overlay.composite's frame_context avoid boxes so
    the boxes returned are the boxes composite draws (truth is the
    summary dict; a live counter's exact text width can shift a
    card box by a few px, so callers excluding these boxes from a
    pixel measurement should pad them).

    Gate C2 needs this: a label pill is a flat dark fill, and a
    64px tile straddling it qualifies as a dark gradient (pill vs
    sky span) whose flat pill interior scores as Mach terrace.
    Card and mission pills are already excluded there for the
    same reason; probes-saturn-cassini card5 failed at 0.0569
    with tiles=1 on Dec 16 2026, the one qualifying tile in a
    frame whose sky is otherwise flat or steep.
    """
    from hud_overlay.five_cards import (
        active_card, label_and_pin_placement_sequence,
        resolved_card_box, sparkline_height_for_card)

    frames = list(anchors_frames or [])
    hud = getattr(spec, "hud", None)
    if not frames or getattr(hud, "format", "legacy") != "five_cards_v1":
        return [[] for _ in frames]
    cards = [
        (c.model_dump() if hasattr(c, "model_dump") else dict(c))
        for c in (getattr(hud, "cards", None) or [])]
    spark_cfg = getattr(hud, "sparkline", None)
    duration = float(getattr(spec, "duration_sec", 0) or 0)
    fps = float(getattr(spec, "fps", 30) or 30)
    home_pin = dict(getattr(hud, "home_pin", {}) or {})
    pin_color = (getattr(getattr(spec, "look", None),
                         "home_pin_color", None)
                 or getattr(getattr(spec, "look", None),
                            "home_ghost_color", None))
    if pin_color and "color" not in home_pin:
        home_pin["color"] = pin_color
    show_labels = bool(getattr(hud, "show_labels", True))
    max_labels = min(5, int(getattr(hud, "max_visible_labels", 5)))
    if not show_labels and not home_pin.get("enabled"):
        return [[] for _ in frames]
    hud_boxes = resolve_frame_hud_boxes(spec, size=size)
    avoid_per_frame: list[list[Box]] = []
    for idx in range(len(frames)):
        t_sec = idx / fps
        card = active_card(cards, t_sec, duration) if cards else None
        card_idx = next(
            (i for i, c in enumerate(cards) if c is card), None)
        avoid: list[Box] = []
        if card is not None:
            avoid.append(tuple(float(v) for v in resolved_card_box(
                card, truth or {}, size=size, sparkline=spark_cfg,
                card_index=card_idx)))
        for kind in ("lissajous", "mission_segment"):
            if kind in hud_boxes:
                avoid.append(hud_boxes[kind])
        if phrases:
            from hud_overlay.phrase_captions import active_phrase

            if active_phrase(phrases, t_sec) is not None:
                # Static canonical box, same pill composite draws.
                pbox = hud_boxes.get("phrase_caption")
                if pbox is not None:
                    avoid.append(pbox)
        avoid_per_frame.append(avoid)
    placements = label_and_pin_placement_sequence(
        frames, avoid_per_frame=avoid_per_frame, size=size,
        max_labels=max_labels if show_labels else 0,
        home_pin=home_pin)
    return [[tuple(float(v) for v in item["box"])
             for item in rep["placed"]] for rep in placements]
