"""Wonder GATES fixes: preset contracts, occupancy honesty, pixel
gate blind spots, Lissajous safe zone, sparkline boxes, compilation
RGBA encode, dead sonification modes, HUD box single source."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]

# Rig v6 proof films (RIG-V6.md phases 1-6 + sonification unit)
# and the Phase 5 re-cuts. Every one carries schema_version 3 and
# a payoff_frame_zero hook opening, so Gate B3 runs on all of them
# (Makefile verify-hook condition).
V6_PROOFS_AND_RECUTS = (
    "probes-saturn-cassini", "voyager-light-day-v3",
    "black-holes-bh1-to-ton618", "star-types-ladder",
    "milky-way-halo-to-andromeda", "g5-solar-storm",
    "sky-eclipse-track", "inside-europa-ocean",
    "pulsar-flyby-ejects-uranus", "geminids-phaethon-stream",
    "halley-turns-around-recut-v6", "same-stars-every-night-recut-v6",
    "earthset-over-lunar-limb", "gravity-no-down-prem-earth",
    "planet-day-lengths-spin-race", "planets-at-moon-distance-horizon",
    "pulsar-lighthouse-light-cylinder", "tde-jet-from-earth-night-sky",
    "three-body-bh-ns-wd-tidal-stream",
    "ton618-kerr-strands-and-subrings", "ton618-vs-1000-pulsars",
    "jupiter-moons-laplace-resonance",
)


def test_v6_proofs_recuts_schema3_hook_opening_b3_runs() -> None:
    from sim_core.spec_schema import load_spec

    for slug in V6_PROOFS_AND_RECUTS:
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        assert spec.schema_version >= 3, slug
        assert spec.hook_opening.mode == "payoff_frame_zero", slug


def test_no_spec_buys_occupancy_with_ambient() -> None:
    from verify.verify_claims import check_phase2_look_guards

    for path in sorted((REPO / "films").glob("*/spec.yaml")):
        raw = yaml.safe_load(path.read_text()) or {}
        ambient = (raw.get("look") or {}).get("ambient_emission")
        if ambient is not None:
            assert float(ambient) <= 0.01, (path.parent.name, ambient)
    errors = check_phase2_look_guards(
        {"look": {"ambient_emission": 0.06}})
    assert any("ambient_emission" in e for e in errors)
    assert check_phase2_look_guards(
        {"look": {"ambient_emission": 0.01}}) == []


def _glow():
    yy, xx = np.mgrid[0:1920, 0:1080]
    r = np.sqrt(((xx - 540) / 540) ** 2 + ((yy - 960) / 960) ** 2)
    return 60.0 * np.exp(-r * 2.2) + 4.0


def test_pixel_gate_dither_and_stars_not_blind() -> None:
    """Tiles=0 blind spot: dithered gradients and staircases under
    dense starfields must qualify and score, not pass unmeasured."""
    from hud_overlay.composite import tpdf_dither_rgb24
    from verify.verify_pixel_gate import mach_banding_score

    glow = _glow()
    stair = np.clip(np.round(glow), 0, 255).astype(np.uint8)
    assert mach_banding_score(stair)["score"] > 0.06

    rgb = np.stack([(glow / 255.0).astype(np.float32)] * 3, axis=-1)
    dithered = tpdf_dither_rgb24(rgb, seed=7, amplitude_lsb=5.0)[..., 0]
    got = mach_banding_score(dithered)
    assert got["tiles"] > 0 and got["score"] is not None
    assert got["score"] < 0.008

    rng = np.random.default_rng(1)
    starred = stair.copy()
    starred.flat[rng.integers(0, starred.size, 20000)] = 220
    got = mach_banding_score(starred)
    assert got["tiles"] > 0 and got["score"] > 0.06

    flat = np.full((1920, 1080), 5, np.uint8)
    flat.flat[rng.integers(0, flat.size, 4000)] = 220
    got = mach_banding_score(flat)
    assert got["score"] is None and got["flat_tiles"] > 0


def test_card_contrast_p98_needs_ink_band() -> None:
    """P98 outside the 2-20% bright band is unmeasurable: a bright
    scene behind the pill must not pass a dim card, and a speck
    of ink must not fake a measurement."""
    from verify.verify_pixel_gate import card_contrast_ratio

    bright_scene = np.full((200, 800), 230, np.uint8)
    bright_scene[80:110, 100:600] = 120  # dim text on bright scene
    assert card_contrast_ratio(bright_scene)["contrast"] is None

    speck = np.full((200, 800), 12, np.uint8)
    speck[90:100, 100:200] = 250  # 0.6% bright: P98 is background
    assert card_contrast_ratio(speck)["contrast"] is None

    card = np.full((200, 800), 12, np.uint8)
    card[60:90, 100:600] = 244  # ~9% ink
    got = card_contrast_ratio(card)
    assert got["contrast"] is not None and got["contrast"] >= 4.5


def test_lissajous_panel_inside_safe_zone() -> None:
    from hud_overlay.lissajous import lissajous_panel_box
    from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

    for n in (1, 2, 3, 4):
        box = lissajous_panel_box(n)
        ok, violations = is_box_in_safe_zone(BBox(*box))
        assert ok, (n, box, violations)


def test_sparkline_height_single_source_boxes() -> None:
    """Resolved box grows only the host card, everywhere it is read."""
    from hud_overlay.five_cards import (
        card_box, resolved_card_box, sparkline_height_for_card)
    from verify.verify_visual_craft import _active_card_boxes

    card = {"id": "c4", "preset": "beat_card", "u_start": 0.61,
            "u_end": 0.76, "header": "BEAT",
            "rows": [{"label": "Value", "value": "1"}]}
    spark = {"truth_key": "speed", "card_index": 3, "height_px": 96}
    plain = card_box(card, {})
    host = resolved_card_box(card, {}, sparkline=spark, card_index=3)
    other = resolved_card_box(card, {}, sparkline=spark, card_index=2)
    assert host[3] - host[1] > plain[3] - plain[1]
    assert other == plain
    assert sparkline_height_for_card(spark, 3) > 0
    assert sparkline_height_for_card(spark, 2) == 0.0
    assert sparkline_height_for_card(None, 3) == 0.0

    cards = [dict(card, u_start=i * 0.2, u_end=i * 0.2 + 0.15)
             for i in range(5)]
    boxes = _active_card_boxes(
        cards, {}, 0.65 * 45.0, 45.0, (1080, 1920), sparkline=spark)
    assert boxes and boxes[0][3] - boxes[0][1] > plain[3] - plain[1]


def test_compilation_bridge_opaque_rgb_and_encode_sync(tmp_path) -> None:
    from PIL import Image

    from hud_overlay import composite
    from tools.build_compilation import (
        MASTER_CRF, X264_PARAMS, plan_compilation, write_bridge_cards)

    assert MASTER_CRF == composite.MASTER_CRF
    assert X264_PARAMS == composite.X264_PARAMS

    episodes = [
        {"slug": f"ep{i}", "master": f"ep{i}.mp4",
         "duration_sec": 40.0, "title": f"Episode {i}"}
        for i in range(3)]
    plan = plan_compilation(episodes)
    written = write_bridge_cards(plan, tmp_path / "bridges")
    assert len(written) == 2
    for path in written:
        with Image.open(path) as img:
            assert img.mode == "RGB"
            # Opaque black surround, not transparent RGBA.
            assert img.getpixel((5, 5)) == (0, 0, 0)


def test_dead_sonification_modes_fail_loud() -> None:
    from verify.verify_claims import check_phase6_guards

    for mode in ("orbital_true_pitch", "pulsar_doppler_gr"):
        errors = check_phase6_guards(
            {"score": {"sonification": {"mode": mode}}})
        assert any("no stem producer" in e for e in errors), mode
    # No film spec declares a dead mode or claims one in SCRIPT.md.
    for path in sorted((REPO / "films").glob("*/spec.yaml")):
        raw = yaml.safe_load(path.read_text()) or {}
        mode = ((raw.get("score") or {}).get("sonification")
                or {}).get("mode")
        assert mode not in ("orbital_true_pitch", "pulsar_doppler_gr"), (
            path.parent.name, mode)


def test_score_gen_rejects_dead_sonification_mode(tmp_path) -> None:
    """score_gen raises instead of silently dropping the stem."""
    from audio_kit.score_gen import generate_score_from_spec

    src = REPO / "films/ton618-vs-1000-pulsars/spec.yaml"
    raw = yaml.safe_load(src.read_text())
    raw["score"]["sonification"] = {
        "mode": "pulsar_doppler_gr", "gain_db_below_score": 8.0,
        "pitch_transpose_octaves": 2}
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="no stem producer"):
        generate_score_from_spec(spec_path, tmp_path / "score.wav")
