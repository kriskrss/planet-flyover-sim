"""Rig v6 Phase 1: home-pin dodge, float32 dither, vignette, crf15."""
from __future__ import annotations

import numpy as np

PIN = {"enabled": True, "target": "earth", "label": "YOU ARE HERE"}


def _overlaps(a, b, margin=8.0):
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0]
                or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def _assert_zero_overlaps(boxes):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not _overlaps(boxes[i][:4], boxes[j][:4]), (
                boxes[i], boxes[j])


def test_pin_placed_first_and_labels_dodge_it():
    from hud_overlay.five_cards import label_and_pin_boxes

    # Crowded anchors around Earth: labels used to land on the pin.
    anchors = {"anchors": {
        "Earth": {"u": 540, "v": 960, "z_cam": 10, "in_frame": True,
                  "r_px": 40},
        "Moon": {"u": 700, "v": 900, "z_cam": 10, "in_frame": True,
                 "r_px": 30},
        "Mars": {"u": 380, "v": 1020, "z_cam": 10, "in_frame": True,
                 "r_px": 28},
        "Venus": {"u": 560, "v": 780, "z_cam": 10, "in_frame": True,
                  "r_px": 26},
        "Jupiter": {"u": 520, "v": 1150, "z_cam": 10, "in_frame": True,
                    "r_px": 34},
    }}
    boxes = label_and_pin_boxes(anchors, max_labels=5, home_pin=PIN)
    assert boxes[0][4] == "pin"  # placed first
    _assert_zero_overlaps(boxes)


def test_pin_dodges_active_card_box_four_directions():
    from hud_overlay.five_cards import label_and_pin_boxes

    card1 = (64, 190, 1016, 460)
    # Earth near top: right/left/above candidates hit Card 1, the
    # below candidate is clear and must win.
    anchors = {"anchors": {
        "Earth": {"u": 540, "v": 420, "z_cam": 10, "in_frame": True,
                  "r_px": 30},
    }}
    boxes = label_and_pin_boxes(anchors, home_pin=PIN,
                                avoid_boxes=[card1])
    pin = boxes[0]
    assert not _overlaps(pin[:4], card1), pin
    assert pin[1] > 460  # dodged below the card


def test_pin_zero_overlaps_sweep():
    """Random crowded frames: drawn label/pin set never overlaps."""
    from hud_overlay.five_cards import (
        label_and_pin_boxes, label_and_pin_placement)

    rng = np.random.default_rng(3)
    dropped = 0
    for trial in range(60):
        anchors = {"anchors": {
            "Earth": {"u": float(rng.uniform(100, 980)),
                      "v": float(rng.uniform(1000, 1500)),
                      "z_cam": 10, "in_frame": True, "r_px": 30},
        }}
        for k in range(6):
            anchors["anchors"][f"Body{k}"] = {
                "u": float(rng.uniform(80, 1000)),
                "v": float(rng.uniform(220, 1500)),
                "z_cam": 10, "in_frame": True,
                "r_px": float(rng.uniform(6, 60))}
        # Card deep enough that the diagonal/ladder dodge set
        # (Dec 16, 2026) still runs out of clean slots for some
        # anchors, so the sweep exercises the drop path too.
        card = (64, 900, 1016, 1750)
        boxes = label_and_pin_boxes(anchors, max_labels=5,
                                    home_pin=PIN, avoid_boxes=[card])
        _assert_zero_overlaps(boxes)
        for box in boxes:
            assert not _overlaps(box[:4], card), (box, card)
        placement = label_and_pin_placement(
            anchors, max_labels=5, home_pin=PIN, avoid_boxes=[card])
        assert all(item["overlap"] == 0.0
                   for item in placement["placed"])
        pins = [b for b in boxes if b[4] == "pin"]
        if placement["dropped_pin"] is None:
            # Clean slot existed: pin drawn, overlap 0.
            assert len(pins) == 1
            assert placement["pin_dropped_overlap"] == 0
        else:
            # No clean slot against the full-width bottom card:
            # pin dropped, never drawn overlapping (finding 5).
            dropped += 1
            assert pins == []
            assert placement["dropped_pin"]["overlap"] > 0
            assert placement["dropped_pin"]["drawn"] is False
            assert placement["pin_dropped_overlap"] == 1
    assert dropped > 0  # sweep really exercises the drop path


def test_render_matches_measured_boxes():
    from hud_overlay.five_cards import label_and_pin_boxes, render_labels_image

    anchors = {"anchors": {
        "Earth": {"u": 300, "v": 800, "z_cam": 10, "in_frame": True,
                  "r_px": 40},
        "Voyager 1": {"u": 760, "v": 500, "z_cam": 20, "in_frame": True,
                      "r_px": 12},
    }}
    boxes = label_and_pin_boxes(anchors, home_pin=PIN)
    img = render_labels_image(anchors, home_pin=PIN)
    for x0, y0, x1, y1, kind, _label in boxes:
        crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
        assert np.asarray(crop.split()[3]).max() > 0, (kind, x0, y0)


def test_pin_full_frame_avoid_dropped_not_drawn():
    """Finding 5: no clean candidate means no pin, with overlap kept."""
    from hud_overlay.five_cards import (
        label_and_pin_boxes, label_and_pin_placement,
        render_labels_image)

    anchors = {"anchors": {
        "Earth": {"u": 540, "v": 960, "z_cam": 10, "in_frame": True,
                  "r_px": 40},
        "Moon": {"u": 760, "v": 600, "z_cam": 10, "in_frame": True,
                 "r_px": 20},
    }}
    full_frame = [(0, 0, 1080, 1920)]
    placement = label_and_pin_placement(anchors, home_pin=PIN,
                                        avoid_boxes=full_frame)
    assert placement["dropped_pin"] is not None
    assert placement["dropped_pin"]["kind"] == "pin"
    assert placement["dropped_pin"]["overlap"] > 0
    assert placement["dropped_pin"]["drawn"] is False
    assert placement["pin_dropped_overlap"] == 1
    assert [i for i in placement["placed"] if i["kind"] == "pin"] == []
    boxes = label_and_pin_boxes(anchors, home_pin=PIN,
                                avoid_boxes=full_frame)
    assert [b for b in boxes if b[4] == "pin"] == []
    # Nothing drawn at all: pin (ring/dot/pill) and label all drop.
    img = render_labels_image(anchors, home_pin=PIN,
                              avoid_boxes=full_frame)
    assert np.asarray(img.split()[3]).max() == 0


def test_pin_clean_placement_overlap_zero():
    from hud_overlay.five_cards import label_and_pin_placement

    anchors = {"anchors": {
        "Earth": {"u": 300, "v": 800, "z_cam": 10, "in_frame": True,
                  "r_px": 40},
    }}
    placement = label_and_pin_placement(anchors, home_pin=PIN)
    assert placement["dropped_pin"] is None
    assert placement["pin_dropped_overlap"] == 0
    pin = placement["placed"][0]
    assert pin["kind"] == "pin" and pin["overlap"] == 0.0
    assert pin["drawn"] is True


def test_avoid_boxes_change_placement_b2_style():
    """The call B2 now makes (active card as avoid) vs card-blind."""
    from hud_overlay.five_cards import (
        label_and_pin_boxes, label_and_pin_placement)

    card1 = (64, 190, 1016, 460)
    anchors = {"anchors": {
        "Earth": {"u": 540, "v": 420, "z_cam": 10, "in_frame": True,
                  "r_px": 30},
    }}
    blind = label_and_pin_boxes(anchors, home_pin=PIN)
    aware = label_and_pin_boxes(anchors, home_pin=PIN,
                                avoid_boxes=[card1])
    assert blind != aware
    assert _overlaps(blind[0][:4], card1)  # card-blind pin hits card
    assert not _overlaps(aware[0][:4], card1)
    placement = label_and_pin_placement(anchors, home_pin=PIN,
                                        avoid_boxes=[card1])
    assert placement["placed"][0]["overlap"] == 0.0
    assert placement["dropped_pin"] is None


def _b2_result(card_box, earth_uv):
    from types import SimpleNamespace as NS

    from hud_overlay.safe_zones import BBox
    from verify.verify_hud_bounds import verify_hud_bounds

    spec = NS(
        hud=NS(cards=[{}], name_cards=False, mode="full",
               format="five_cards_v1", home_pin=dict(PIN),
               max_visible_labels=5, distance_decimals=1,
               distance_unit="ly"),
        frame=NS(kind="inertial"), hook=None)
    layout = NS(frame=0, labels=[], t_yr=0.0,
                cards=[NS(box=BBox(*card_box, kind="card",
                                   label_id="card1"), alpha=1.0)])
    anchors = {"width": 1080, "height": 1920, "frames": [{"anchors": {
        "Earth": {"u": earth_uv[0], "v": earth_uv[1], "z_cam": 10,
                  "in_frame": True, "r_px": 30}}}]}
    return verify_hud_bounds(anchors_or_path=anchors,
                             solved_layouts=[layout],
                             spec_or_path=spec)


def test_b2_passes_active_card_as_avoid_and_pin_dodges():
    # Card-blind placement would put the pin on the card; B2 passing
    # the active card box makes it measure the dodged placement.
    result = _b2_result((64, 190, 890, 460), (540, 420))
    assert result.passed, result.errors
    assert result.metrics["pin_dropped_overlap"] == 0
    assert result.metrics["label_pin_boxes"] == 1


def test_b2_errors_when_pin_has_no_clean_placement():
    # Card covers every pin candidate around Earth, diagonals and
    # the distance ladder included (the old 64,700,890,1300 card
    # now leaves a clean ladder slot above it).
    result = _b2_result((64, 500, 1016, 1500), (540, 960))
    assert not result.passed
    assert result.metrics["pin_dropped_overlap"] == 1
    assert result.metrics["label_pin_boxes"] == 0
    assert any("home pin has no clean placement overlap" in e
               for e in result.errors), result.errors


def test_b2_counter_card_geometry_matches_render_voyager(tmp_path):
    """Spark re-review: B2 truth lacked counter_key, so it measured
    Voyager Card 1 ending y400 while render draws the counter band
    to y478. A pin anchor in that band must dodge the full box."""
    from pathlib import Path

    from hud_overlay.cards import resolve_cards_for_sequence
    from hud_overlay.five_cards import card_box, label_and_pin_placement
    from sim_core.spec_schema import load_spec

    repo = Path(__file__).resolve().parent.parent
    spec = load_spec(repo / "films/voyager-light-day-v3/spec.yaml")
    card = spec.hud.cards[0].model_dump()
    assert card["counter_key"] == "actor_main_dist_au"
    truth_path = tmp_path / "truth_frames.npz"
    np.savez(truth_path,
             actor_main_dist_au=np.tile([0.0, 0.0, 173.1], (10, 1)))
    resolved = resolve_cards_for_sequence(spec, truth_path, 10)[0][0]
    rendered = card_box(card, {"actor_main_dist_au": 173.1})
    # Counter band included; +1 for the pill outline ink row.
    assert rendered[3] == 479.0
    assert (resolved.box.x0, resolved.box.y0,
            resolved.box.x1, resolved.box.y1) == rendered

    # Pin anchor inside the counter band (y400 to y478): against the
    # truncated box the pin lands right of the anchor inside the
    # rendered card; against the true box it dodges below.
    anchors = {"anchors": {"Earth": {
        "u": 540, "v": 440, "z_cam": 10, "in_frame": True,
        "r_px": 30}}}
    truncated = (rendered[0], rendered[1], rendered[2], 400.0)
    blind = label_and_pin_placement(anchors, home_pin=PIN,
                                    avoid_boxes=[truncated])
    assert _overlaps(blind["placed"][0]["box"], rendered)
    aware = label_and_pin_placement(anchors, home_pin=PIN,
                                    avoid_boxes=[rendered])
    pin = aware["placed"][0]
    assert pin["overlap"] == 0.0
    assert not _overlaps(pin["box"], rendered)
    assert pin["box"][1] > rendered[3]


def test_tpdf_dither_breaks_terraces_and_is_deterministic():
    from hud_overlay.composite import tpdf_dither_rgb24
    from verify.verify_pixel_gate import mach_banding_score

    yy, xx = np.mgrid[0:1920, 0:1080]
    r = np.sqrt(((xx - 540) / 540) ** 2 + ((yy - 960) / 960) ** 2)
    glow = ((60 * np.exp(-r * 2.2) + 4) / 255.0).astype(np.float32)
    rgb = np.stack([glow] * 3, axis=-1)
    a = tpdf_dither_rgb24(rgb, seed=5)
    b = tpdf_dither_rgb24(rgb, seed=5)
    c = tpdf_dither_rgb24(rgb, seed=6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    score = mach_banding_score(a[..., 0])["score"]
    # None = no smooth tiles left to terrace; either passes ceiling.
    assert score is None or score < 0.008
    # Dither stays within +-4 LSB of the rounded value (amplitude
    # chosen so crf15 + psy-rd does not erase it; see docstring).
    plain = np.clip(np.round(rgb * 255), 0, 255)
    assert np.abs(a.astype(int) - plain.astype(int)).max() <= 4


def test_vignette_corners_fall_center_untouched():
    from hud_overlay.composite import apply_vignette, vignette_gain

    gain = vignette_gain(1080, 1920, strength=0.15)
    assert gain[960, 540] > 0.999
    assert abs(float(gain[0, 0]) - 0.85) < 0.01
    frame = np.ones((1920, 1080, 3), np.float32) * 0.5
    out = apply_vignette(frame, 0.15)
    assert out[960, 540, 0] > 0.499
    assert out[0, 0, 0] < 0.44
    assert apply_vignette(frame, 0.0) is not None
    assert np.allclose(apply_vignette(frame, 0.0), frame)


def test_dark_space_encode_contract():
    import inspect
    from pathlib import Path

    from hud_overlay import composite

    # crf 15 / aq-strength 1.00 + two-scale sky grain: white +-4
    # at crf 16 / aq 0.90 banded on near-flat panning sky in the
    # Dec 16, 2026 Mac rebuild (0.0493 / 0.0326 / 0.0354 vs the
    # unchanged 0.02 ceiling); synthetic equivalent now 0.0011.
    assert composite.MASTER_CRF == 15
    # Preset slow, not medium: medium discarded +-4 grain on the
    # intra frame and all five v7 masters banded at frame 0 only
    # (Dec 19, 2026 preview-first batch; slow + +-6 in v7 specs
    # measured 0.0007..0.0121, crf and vignette unchanged).
    assert composite.MASTER_PRESET == "slow"
    assert composite.X264_PARAMS == \
        "aq-mode=3:aq-strength=1.00:psy-rd=1.5,0.15"
    assert inspect.signature(
        composite.tpdf_dither_rgb24).parameters[
            "amplitude_lsb"].default == 4.0
    assert inspect.signature(
        composite.encode_master_mp4).parameters["crf"].default == 15
    assert inspect.signature(
        composite.encode_master_pipe).parameters["crf"].default == 15
    assert inspect.signature(
        composite.encode_master_pipe).parameters["preset"].default == "slow"
    assert inspect.signature(
        composite.encode_master_mp4).parameters["preset"].default == "slow"
    src = inspect.getsource(composite)
    assert "aq-strength=0.85" not in src
    # Makefile encode settings stay in sync with the contract.
    makefile = (Path(__file__).resolve().parents[1]
                / "Makefile").read_text()
    assert "MASTER_CRF ?= 15" in makefile
    assert "MASTER_PRESET ?= slow" in makefile
    assert "X264_PARAMS ?= " + composite.X264_PARAMS in makefile
    # The Dec 16 banding-fail specs declare +-4 grain; TON 618 is
    # also a v7 film and now declares +-6 (Dec 19 batch above).
    from sim_core.spec_schema import load_spec

    for slug, amp in (("planets-at-moon-distance-horizon", 4.0),
                      ("ton618-kerr-strands-and-subrings", 6.0),
                      ("same-stars-every-night-recut-v6", 4.0)):
        spec = load_spec(Path(__file__).resolve().parents[1]
                         / "films" / slug / "spec.yaml")
        assert spec.look.dither_amplitude_lsb == amp, slug
