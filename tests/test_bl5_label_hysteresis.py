"""BL-5: label dodge hysteresis/smoothing + static HUD box layout.

Mac validation (Dec 16, 2026) failed Gate B2 on label jumps over
15 px (voyager, star, BH, eclipse, pulsar, geminids, earthset,
three-body, TDE, Jupiter) and box collisions c1_hook vs
mission_segment (Cassini) and c1_hook vs lissajous_panel
(Jupiter). Placement now carries per-pill state across the
sequence (side hysteresis, 14 px/frame slew cap, card lookahead)
and static HUD slots are laid out clear of every card box.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parents[1]
PIN = {"enabled": True, "target": "earth", "label": "YOU ARE HERE"}


def _frame(anchors):
    return {"anchors": anchors}


def _anchor(u, v, r=20.0):
    return {"u": u, "v": v, "z_cam": 10.0, "in_frame": True, "r_px": r}


def _max_jump(reports):
    prev = {}
    worst = 0.0
    for report in reports:
        for item in report["placed"]:
            cx = (item["box"][0] + item["box"][2]) / 2.0
            cy = (item["box"][1] + item["box"][3]) / 2.0
            key = (item["kind"], item["label"])
            if key in prev:
                worst = max(worst, math.hypot(cx - prev[key][0],
                                              cy - prev[key][1]))
            prev[key] = (cx, cy)
    return worst


def _overlaps(a, b, margin=6.0):
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0]
                or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def test_fast_anchor_label_walks_at_slew_cap():
    from hud_overlay.five_cards import label_and_pin_placement_sequence

    # Anchor races 45 px/frame: the pill chases at the cap instead
    # of teleporting with the anchor.
    frames = [_frame({"Moon": _anchor(200 + 45 * i, 960)})
              for i in range(12)]
    reports = label_and_pin_placement_sequence(frames, max_labels=5)
    assert all(r["placed"] for r in reports)
    assert _max_jump(reports) <= 14.0 + 1e-6


def test_card_appearance_walks_label_out_with_lookahead():
    from hud_overlay.five_cards import label_and_pin_placement_sequence

    # Label sits right of its anchor; a card fades in over that
    # slot at frame 40. Lookahead walks it clear before the card
    # lands: no flip, no overlap, no drop after the card arrives.
    card = (420.0, 700.0, 890.0, 1100.0)
    frames = [_frame({"Moon": _anchor(360, 900)}) for _ in range(80)]
    avoids = [[] if i < 40 else [card] for i in range(80)]
    reports = label_and_pin_placement_sequence(
        frames, avoid_per_frame=avoids, max_labels=5)
    assert _max_jump(reports) <= 14.0 + 1e-6
    for i, report in enumerate(reports):
        for item in report["placed"]:
            if i >= 40:
                assert not _overlaps(item["box"], card), (i, item)
    assert reports[-1]["placed"], "label re-settles clear of the card"


def test_pin_never_dropped_by_coming_card():
    from hud_overlay.five_cards import label_and_pin_placement_sequence

    # Pin starts under where the beat card will land; lookahead
    # evacuates it, so dropped_pin never fires.
    card = (64.0, 1164.0, 864.0, 1400.0)
    frames = [_frame({"Earth": _anchor(300, 1250, r=40)})
              for _ in range(90)]
    avoids = [[] if i < 50 else [card] for i in range(90)]
    reports = label_and_pin_placement_sequence(
        frames, avoid_per_frame=avoids, max_labels=5, home_pin=PIN)
    assert all(r["dropped_pin"] is None for r in reports)
    assert _max_jump(reports) <= 14.0 + 1e-6


def test_drop_and_reentry_stays_within_slew_cap():
    from hud_overlay.five_cards import label_and_pin_placement_sequence

    # A full-width obstacle covers every slot near the anchor for
    # 20 frames (label drops), then clears with the anchor far
    # away: re-entry is within the cap of the last drawn box.
    wall = (64.0, 600.0, 1016.0, 1300.0)
    frames = []
    avoids = []
    for i in range(70):
        u = 300 if i < 30 else 760
        frames.append(_frame({"Moon": _anchor(u, 960)}))
        avoids.append([wall] if 10 <= i < 30 else [])
    reports = label_and_pin_placement_sequence(
        frames, avoid_per_frame=avoids, max_labels=5,
        lookahead_frames=0)
    assert _max_jump(reports) <= 14.0 + 1e-6
    assert reports[-1]["placed"]


def test_static_hud_slots_clear_of_every_card():
    from hud_overlay.five_cards import resolved_card_box
    from hud_overlay.hud_boxes import resolve_frame_hud_boxes
    from hud_overlay.safe_zones import BBox, is_box_in_safe_zone
    from sim_core.spec_schema import load_spec

    for slug, kind in (("probes-saturn-cassini", "mission_segment"),
                       ("jupiter-moons-laplace-resonance", "lissajous")):
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        boxes = resolve_frame_hud_boxes(spec)
        assert kind in boxes, (slug, boxes)
        box = boxes[kind]
        ok, violations = is_box_in_safe_zone(BBox(*box))
        assert ok, (slug, box, violations)
        for idx, card in enumerate(spec.hud.cards):
            card_box = resolved_card_box(
                card.model_dump(), {},
                sparkline=getattr(spec.hud, "sparkline", None),
                card_index=idx)
            assert not _overlaps(box, card_box), (slug, card.id, box,
                                                  card_box)


def test_mission_pill_slot_sized_for_widest_segment():
    from hud_overlay.hud_boxes import (
        mission_segment_box_for_label, mission_segment_placement)
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/probes-saturn-cassini/spec.yaml")
    slot = mission_segment_placement(spec)
    widest = mission_segment_box_for_label("GRAND FINALE")
    assert slot[2] - slot[0] >= widest[2] - widest[0] - 1e-6
    # Below the hook card (y 190..366), not under it.
    assert slot[1] >= 366 + 6


def test_overwide_reference_card_shrinks_to_safe_edge():
    from hud_overlay.five_cards import _card_layout, resolved_card_box
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/star-types-ladder/spec.yaml")
    card = spec.hud.cards[4].model_dump()
    box = resolved_card_box(card, {})
    assert box[2] <= 890.0 + 1e-6, box
    lay = _card_layout(card, {})
    assert lay["font_scale"] < 1.0


def test_b2_sequence_card_appearance_passes():
    from hud_overlay.safe_zones import BBox
    from verify.verify_hud_bounds import verify_hud_bounds

    spec = NS(
        hud=NS(cards=[{}], name_cards=False, mode="full",
               format="five_cards_v1", home_pin=dict(PIN),
               max_visible_labels=5, distance_decimals=1,
               distance_unit="ly", show_labels=True, sparkline=None),
        frame=NS(kind="inertial"), hook=None, actors=[],
        mission_segments=[], fps=30)
    card_box = BBox(64, 1164, 864, 1400, kind="card",
                    label_id="c2_beat")
    layouts = []
    frames = []
    for i in range(90):
        layouts.append(NS(
            frame=i, labels=[], t_yr=0.0,
            cards=[NS(box=card_box, alpha=1.0)] if i >= 50 else []))
        frames.append({"anchors": {
            "Earth": _anchor(300, 1250, r=40),
            "Moon": _anchor(700, 700, r=25)}})
    anchors = {"width": 1080, "height": 1920, "frames": frames}
    result = verify_hud_bounds(anchors_or_path=anchors,
                               solved_layouts=layouts,
                               spec_or_path=spec)
    assert result.passed, result.errors[:5]
    assert result.metrics["max_slew_px"] <= 15.0
    assert result.metrics["overlap_count"] == 0
    assert result.metrics["pin_dropped_overlap"] == 0
