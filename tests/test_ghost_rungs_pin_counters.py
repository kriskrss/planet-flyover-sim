"""Re-review items 1-2: ghost rungs, real pin anchors, live counters."""
from pathlib import Path

from hud_overlay.five_cards import render_labels_image
from sim_core.spec_schema import load_spec

FILMS = Path(__file__).resolve().parents[1] / "films"


def _gold_ink(img):
    return sum(1 for p in img.getdata()
               if p[0] > 200 and p[1] > 170 and p[2] < 160 and p[3] > 0)


def test_pin_skips_when_target_unresolved():
    anchors = {"anchors": {
        "Neptune": {"u": 600, "v": 1100, "z_cam": 15, "in_frame": True, "r_px": 25}}}
    pin = {"enabled": True, "target": "milky way", "label": "YOU ARE HERE"}
    assert _gold_ink(render_labels_image(anchors, home_pin=pin)) == 0


def test_pin_draws_on_milky_way_origin_anchor():
    anchors = {"anchors": {
        "Milky Way": {"u": 540, "v": 960, "z_cam": 30, "in_frame": True, "r_px": 120}}}
    pin = {"enabled": True, "target": "milky way", "label": "YOU ARE HERE"}
    assert _gold_ink(render_labels_image(anchors, home_pin=pin)) > 100


def test_proof_hook_cards_declare_live_counters():
    expected = {
        "voyager-light-day-v3": ("actor_main_dist_au", 2),
        "dart-dimorphos-loop-v3": ("actor_main_dist_au", 2),
        "probes-mercury-parker-messenger": ("actor_probes_dist_au", 1),
    }
    for slug, (key, index) in expected.items():
        spec = load_spec(FILMS / slug / "spec.yaml")
        card = spec.hud.cards[0]
        assert card.counter_key == key
        assert card.counter_index == index
        assert card.counter_label
        assert card.counter_unit == "AU"
