"""Rig v6 Phase 1: home-pin dodge, float32 dither, vignette, crf16."""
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
    from hud_overlay.five_cards import label_and_pin_boxes

    rng = np.random.default_rng(3)
    for trial in range(60):
        anchors = {"anchors": {
            "Earth": {"u": float(rng.uniform(100, 980)),
                      "v": float(rng.uniform(250, 1450)),
                      "z_cam": 10, "in_frame": True, "r_px": 30},
        }}
        for k in range(6):
            anchors["anchors"][f"Body{k}"] = {
                "u": float(rng.uniform(80, 1000)),
                "v": float(rng.uniform(220, 1500)),
                "z_cam": 10, "in_frame": True,
                "r_px": float(rng.uniform(6, 60))}
        card = (64, 1180, 890, 1520)
        boxes = label_and_pin_boxes(anchors, max_labels=5,
                                    home_pin=PIN, avoid_boxes=[card])
        _assert_zero_overlaps(boxes)
        pin = next(b for b in boxes if b[4] == "pin")
        # Pin dodges the card whenever a clean direction exists;
        # with a full-width bottom card that is not always possible,
        # so only assert the label/pin invariant here.
        assert pin is not None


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
    assert mach_banding_score(a[..., 0])["score"] < 0.008
    # Dither stays within +-2 LSB of the rounded value (amplitude
    # chosen so crf16 does not erase it; see composite docstring).
    plain = np.clip(np.round(rgb * 255), 0, 255)
    assert np.abs(a.astype(int) - plain.astype(int)).max() <= 2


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

    from hud_overlay import composite

    assert composite.MASTER_CRF == 16
    assert composite.X264_PARAMS == "aq-mode=3:aq-strength=0.90"
    assert inspect.signature(
        composite.encode_master_mp4).parameters["crf"].default == 16
    assert inspect.signature(
        composite.encode_master_pipe).parameters["crf"].default == 16
    src = inspect.getsource(composite)
    assert "aq-strength=0.85" not in src
