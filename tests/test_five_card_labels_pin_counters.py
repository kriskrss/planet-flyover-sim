import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from hud_overlay.five_cards import (
    counter_text, frame_truth, render_labels_image, validate_card_truth,
)

ANCHORS = {"anchors": {
    "Earth": {"u": 300, "v": 800, "z_cam": 10, "in_frame": True, "r_px": 40},
    "Voyager 1": {"u": 760, "v": 500, "z_cam": 20, "in_frame": True, "r_px": 12},
    "Neptune": {"u": 600, "v": 1100, "z_cam": 15, "in_frame": True, "r_px": 25},
    "Behind": {"u": 500, "v": 900, "z_cam": -3, "in_frame": False, "r_px": 99},
    "A": {"u": 200, "v": 400, "z_cam": 5, "in_frame": True, "r_px": 8},
    "B": {"u": 850, "v": 1300, "z_cam": 5, "in_frame": True, "r_px": 7},
    "C": {"u": 150, "v": 1250, "z_cam": 5, "in_frame": True, "r_px": 6},
}}


def _ink(img):
    return sum(1 for px in img.split()[3].getdata() if px > 0)


def test_labels_drawn_decluttered_behind_skipped():
    img = render_labels_image(ANCHORS, max_labels=5)
    assert _ink(img) > 5000
    # Behind-camera anchor at (500,900) gets no dot.
    assert img.getpixel((500, 900))[3] == 0
    # Cap: 2 labels draw less ink than 5.
    assert _ink(render_labels_image(ANCHORS, max_labels=2)) < _ink(img)


def test_home_pin_on_earth_and_fallback():
    pin = {"enabled": True, "target": "earth", "label": "YOU ARE HERE"}
    img = render_labels_image(ANCHORS, home_pin=pin)
    # Gold ring near Earth anchor (300,800): gold-ish pixel on ring.
    ring = [img.getpixel((300 + dx, 800)) for dx in range(20, 34)]
    assert any(p[0] > 200 and p[1] > 170 and p[3] > 0 for p in ring)
    # No anchors: no fake fallback pin claiming YOU ARE HERE.
    img2 = render_labels_image(None, home_pin=pin)
    assert _ink(img2) == 0
    # Disabled: no pin ink beyond labels.
    off = render_labels_image(None, home_pin={"enabled": False})
    assert _ink(off) == 0


def test_live_counter_changes_per_frame():
    cards = [{"id": "c1", "preset": "hook_payoff_card",
              "counter_key": "dist_au", "counter_unit": "AU",
              "counter_fmt": "{:,.1f}"}]
    arrays = {"dist_au": np.linspace(100.0, 200.0, 101)}
    t0 = frame_truth({"dist_au": 999.0}, arrays, 0, cards)
    t1 = frame_truth({"dist_au": 999.0}, arrays, 100, cards)
    assert counter_text(cards[0], t0) == "100.0 AU"
    assert counter_text(cards[0], t1) == "200.0 AU"
    # 2D array with counter_index.
    cards[0]["counter_index"] = 2
    arrays2 = {"dist_au": np.tile([1.0, 2.0, 3.0], (10, 1))}
    assert frame_truth({}, arrays2, 5, cards)["dist_au"] == 3.0
    # Summary fallback when no array.
    assert frame_truth({"dist_au": 42.0}, {}, 5, cards)["dist_au"] == 42.0


def test_validate_fails_loud_missing_key():
    cards = [{"id": "c1", "counter_key": "nope_key"}]
    with pytest.raises(ValueError, match="nope_key"):
        validate_card_truth(cards, {}, arrays={})
    validate_card_truth(cards, {}, arrays={"nope_key": np.zeros(3)})


def test_composite_preview_draws_labels_pin_live_counter(tmp_path):
    from hud_overlay.composite import _composite_five_cards
    from sim_core.spec_schema import load_spec

    spec = load_spec("films/voyager-light-day-v3/spec.yaml")
    spec.hud.home_pin = {"enabled": True, "target": "earth", "label": "YOU ARE HERE"}
    spec.hud.cards[0].counter_key = "live_dist"
    spec.hud.cards[0].counter_fmt = "{:,.0f}"
    out = tmp_path / "out"
    (out / "preview_3d").mkdir(parents=True)
    (out / "truth_summary.json").write_text(json.dumps({"voyager_1_dist_au": 173.14}))
    np.savez(out / "truth_frames.npz", live_dist=np.linspace(10, 999, 1350))
    # Production order: bake first, preview frames after (Rig v5 stale guard).
    for idx in (0, 900):
        Image.new("RGB", (1080, 1920), (5, 7, 11)).save(out / "preview_3d" / f"frame_{idx:04d}.png")
    frames = [ANCHORS] * 1350
    (out / "screen_anchors.json").write_text(json.dumps(
        {"width": 1080, "height": 1920, "fps": 30, "frames": frames}))
    args = SimpleNamespace(out=out, preview=True, truth=out / "truth_frames.npz",
                           anchors=out / "screen_anchors.json", audio=None)
    assert _composite_five_cards(args, spec) == 0
    f0 = Image.open(out / "preview_comp" / "frame_0000.png")
    f1 = Image.open(out / "preview_comp" / "frame_0900.png")
    assert f0.tobytes() != f1.tobytes()  # counter ticked / card changed
    # Label ink: non-background pixels in label band.
    crop = f0.crop((0, 350, 1080, 1400))
    assert sum(1 for px in crop.getdata() if px != (5, 7, 11)) > 3000
