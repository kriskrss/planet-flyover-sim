"""Rig v6 Phase 5 part B: Indic composite, Voyager hi/te, wordless A/B.

The winding tests are the gate for the composite fix: a glyph fills
as one nonzero-winding path, so counter contours stay holes. They
run without uharfbuzz or the bootstrapped fonts (synthetic contours
plus any system Noto found); the shaper itself is Mac-verified.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
VOYAGER = REPO / "films" / "voyager-light-day-v3"


def _voyager_cards():
    spec = yaml.safe_load((VOYAGER / "spec.yaml").read_text(encoding="utf-8"))
    return spec, spec["hud"]["cards"]


# --- glyph winding / hole fill -------------------------------------------

def test_winding_fill_keeps_counter_hole_empty():
    from hud_overlay.indic_render import (
        polygon_signed_area, rasterize_contours_mask)

    outer = [(10, 10), (90, 10), (90, 90), (10, 90)]
    inner = [(35, 35), (35, 65), (65, 65), (65, 35)]  # opposite winding
    assert polygon_signed_area(outer) > 0 > polygon_signed_area(inner)
    mask = np.asarray(rasterize_contours_mask([outer, inner], 100, 100))
    assert mask[50, 50] == 0      # the hole: old per-contour fill painted it
    assert mask[20, 50] == 255    # the ring between contours is ink
    assert mask[5, 5] == 0        # outside stays empty


def test_winding_fill_same_direction_counter_is_a_hole():
    from hud_overlay.indic_render import (
        normalize_contour_winding, polygon_signed_area,
        rasterize_contours_mask)

    # The Mac bootstrapped variable Noto fonts yield glyphs whose
    # contour areas are all positive: the counter winds the same
    # way as its outer contour, so direction alone fills it solid
    # (winding 2). Containment depth must mark it as the counter.
    outer = [(10, 10), (90, 10), (90, 90), (10, 90)]
    inner = [(35, 35), (65, 35), (65, 65), (35, 65)]  # same winding
    assert polygon_signed_area(outer) > 0
    assert polygon_signed_area(inner) > 0
    fixed = normalize_contour_winding([outer, inner])
    assert polygon_signed_area(fixed[0]) > 0 > polygon_signed_area(fixed[1])
    mask = np.asarray(rasterize_contours_mask([outer, inner], 100, 100))
    assert mask[50, 50] == 0      # counter punched out, not solid
    assert mask[20, 50] == 255    # ring stays ink
    # An island inside the counter is outer again (depth 2).
    island = [(45, 45), (55, 45), (55, 55), (45, 55)]
    mask = np.asarray(
        rasterize_contours_mask([outer, inner, island], 100, 100))
    assert mask[50, 50] == 255    # island ink
    assert mask[40, 50] == 0      # counter around it still a hole


def test_winding_fill_overlapping_outers_stay_ink():
    from hud_overlay.indic_render import rasterize_contours_mask

    a = [(10, 10), (90, 10), (90, 90), (10, 90)]
    b = [(50, 10), (130, 10), (130, 90), (50, 90)]  # same winding as a
    mask = np.asarray(rasterize_contours_mask([a, b], 140, 100))
    # Overlap has winding 2: nonzero fill keeps it ink. Even-odd/XOR
    # would punch it out, which is wrong for composite glyph parts.
    assert mask[50, 70] == 255
    assert mask[50, 30] == 255


def _find_font(*names):
    roots = [REPO / "data" / "fonts",
             Path("/usr/share/fonts/truetype/noto")]
    for root in roots:
        for name in names:
            if (root / name).exists():
                return root / name
    return None


def _enclosed_hole_px(mask):
    """Empty pixels the border flood fill cannot reach: true holes.

    This proves a counter geometrically, whatever contour
    construction made it: an opposite-winding inner contour, a
    same-direction counter, or a gap between overlapping
    composite parts. Signed areas alone prove none of those: the
    Mac variable Noto fonts give all-positive areas for glyphs
    whose counters are still enclosed holes.
    """
    from collections import deque

    empty = mask <= 128
    seen = np.zeros(empty.shape, dtype=bool)
    queue = deque()
    h, w = empty.shape
    for x in range(w):
        for y in (0, h - 1):
            if empty[y, x] and not seen[y, x]:
                seen[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if empty[y, x] and not seen[y, x]:
                seen[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        # 8-connected background: a diagonal ink touch between
        # strokes must not seal an open bay into a fake hole.
        for ny, nx in ((y - 1, x - 1), (y - 1, x), (y - 1, x + 1),
                       (y, x - 1), (y, x + 1),
                       (y + 1, x - 1), (y + 1, x), (y + 1, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and empty[ny, nx] \
                    and not seen[ny, nx]:
                seen[ny, nx] = True
                queue.append((ny, nx))
    return int((empty & ~seen).sum())


@pytest.mark.parametrize("font_names,char", [
    (("NotoSansDevanagari.ttf", "NotoSansDevanagari-Regular.ttf"), "ख"),
    (("NotoSansDevanagari.ttf", "NotoSansDevanagari-Regular.ttf"), "०"),
    (("NotoSansTelugu.ttf", "NotoSansTelugu-Regular.ttf"), "అ"),
    (("NotoSansTelugu.ttf", "NotoSansTelugu-Regular.ttf"), "౦"),
])
def test_real_glyph_counter_is_a_hole(font_names, char):
    font = _find_font(*font_names)
    if font is None:
        pytest.skip("no Noto Indic font on this machine")
    TTFont = pytest.importorskip('fontTools.ttLib').TTFont

    from hud_overlay.indic_render import (
        _glyph_polygons, polygon_signed_area, rasterize_contours_mask)

    tt = TTFont(str(font))
    gid = tt.getGlyphOrder().index(tt.getBestCmap()[ord(char)])
    polys = _glyph_polygons(tt, gid, 0.1, 5, 110)
    areas = [round(polygon_signed_area(p), 1) for p in polys]
    mask = np.asarray(rasterize_contours_mask(polys, 160, 140))
    # No signed-area assertion: contour direction is font
    # construction, not the contract. The contract is an enclosed
    # empty counter inside drawn ink, proven by flood fill.
    hole = _enclosed_hole_px(mask)
    assert hole >= 20, \
        f"{char} counter is not an enclosed hole: {hole} px, areas {areas}"
    assert (mask > 128).sum() > 200  # the glyph itself still draws


def test_composite_glyph_components_resolve():
    font = _find_font("NotoSansTelugu.ttf", "NotoSansTelugu-Regular.ttf")
    if font is None:
        pytest.skip("no Noto Telugu font on this machine")
    TTFont = pytest.importorskip('fontTools.ttLib').TTFont

    from hud_overlay.indic_render import _glyph_polygons

    tt = TTFont(str(font))
    # క is a composite glyph: the old pen had no addComponent and
    # crashed on it. Components must flatten to real contours.
    gid = tt.getGlyphOrder().index(tt.getBestCmap()[ord("క")])
    polys = _glyph_polygons(tt, gid, 0.08, 5, 90)
    assert len(polys) >= 2
    assert all(len(p) >= 3 for p in polys)


# --- localize: parity and field coverage ---------------------------------

def test_localize_row_value_keyed_by_source_label():
    from hud_overlay.localize import localize_cards

    cards = [{"id": "c2", "header": "1. THE MOON",
              "rows": [{"label": "Signal time", "value": "1.3 seconds"}]}]
    out = localize_cards(cards, "hi", {"c2": {
        "header": "1. चंद्रमा",
        "row:Signal time": "संकेत का समय",
        "value:Signal time": "1.3 सेकंड"}})
    # Regression: value lookup used the already-localized label, so
    # every row value shipped in English.
    assert out[0]["rows"][0] == {"label": "संकेत का समय",
                                 "value": "1.3 सेकंड"}
    assert out[0]["untranslated_fields"] == []


def test_localize_counter_headline_lines_and_parity_rules():
    from hud_overlay.localize import (
        assert_numeric_parity, card_locale, localize_cards, numbers_in,
        shaping_required)

    assert numbers_in("24.") == ["24"]  # sentence period is not a figure
    assert shaping_required("किताब") and shaping_required("సంకేతం")
    cards = [{"id": "c1", "headline": ["Voyager 1 is", "24 light-hours away"],
              "counter_label": "Voyager 1 distance", "counter_unit": "AU"}]
    out = localize_cards(cards, "te", {"c1": {
        "headline": ["వాయేజర్ 1", "24 కాంతి-గంటల దూరంలో ఉంది"],
        "counter_label": "వాయేజర్ 1 దూరం", "counter_unit": "AU"}})
    assert out[0]["headline"][1].startswith("24 ")
    assert out[0]["untranslated_fields"] == []
    assert card_locale(out[0]) == "te"
    with pytest.raises(ValueError):  # figure changed
        localize_cards(cards, "hi", {"c1": {"headline": "वॉयेजर 1 25 घंटे"}})
    with pytest.raises(ValueError):  # Indic digits are a changed figure
        localize_cards(cards, "hi", {"c1": {"headline": "वॉयेजर १ २४ घंटे"}})
    moved = [dict(out[0], headline=["24 వాయేజర్", "1 గంట"])]
    with pytest.raises(ValueError):  # whole-card order parity
        assert_numeric_parity(cards, moved)


@pytest.mark.parametrize("locale", ["hi", "te"])
def test_flagship_voyager_variant_config_complete(locale):
    from hud_overlay.localize import (
        assert_numeric_parity, card_numbers, load_variant_config,
        localize_cards)

    _, cards = _voyager_cards()
    cfg = load_variant_config(VOYAGER / "variants" / f"{locale}.yaml")
    assert cfg["locale"] == locale and not cfg["wordless"]
    assert cfg["awe_ab"] == "carded" and cfg["home_pin_label"]
    out = localize_cards(cards, locale, cfg["translations"])
    assert_numeric_parity(cards, out)
    for source, loc in zip(cards, out):
        assert loc["untranslated_fields"] == [], (locale, loc["id"])
        assert card_numbers(loc) == card_numbers(source)
        assert loc["shaping_required"]


def test_wordless_variant_config_and_conflicts(tmp_path):
    from hud_overlay.localize import load_variant_config

    cfg = load_variant_config(VOYAGER / "variants" / "wordless.yaml")
    assert cfg["wordless"] and cfg["awe_ab"] == "wordless"
    assert cfg["locale"] is None and cfg["translations"] == {}
    bad = tmp_path / "bad.yaml"
    bad.write_text("variant: bad\nlocale: hi\nwordless: true\n"
                   "translations: {c1: {header: x}}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_variant_config(bad)


# --- build_variant --------------------------------------------------------

@pytest.mark.parametrize("locale", ["hi", "te"])
def test_build_variant_locale_spec(locale):
    from sim_core.spec_schema import FilmSpec
    from tools.build_variant import apply_variant, retime_spec

    from hud_overlay.localize import load_variant_config

    spec, _ = _voyager_cards()
    cfg = load_variant_config(VOYAGER / "variants" / f"{locale}.yaml")
    variant, manifest = apply_variant(
        retime_spec(spec, 45.0), locale=locale,
        translations=cfg["translations"], awe_ab=cfg["awe_ab"],
        home_pin_label=cfg["home_pin_label"])
    FilmSpec.model_validate(variant)
    assert variant["slug"] == f"voyager-light-day-v3-{locale}"
    assert variant["hud"]["show_labels"] is False
    assert variant["hud"]["home_pin"]["enabled"] is False
    assert manifest["untranslated_fields"] == {}
    for card_id, parity in manifest["numeric_parity"].items():
        assert parity["source"] == parity["localized"], card_id
    # No helper keys leak into the spec YAML.
    assert all("untranslated_fields" not in c
               for c in variant["hud"]["cards"])


def test_build_variant_untranslated_fails_loud():
    from tools.build_variant import apply_variant

    spec, _ = _voyager_cards()
    with pytest.raises(ValueError, match="untranslated"):
        apply_variant(spec, locale="hi",
                      translations={"c1_hook": {"headline": "वॉयेजर 1 24 घंटे"}})
    variant, manifest = apply_variant(
        spec, locale="hi", allow_untranslated=True,
        translations={"c1_hook": {"headline": "वॉयेजर 1 24 घंटे"}})
    assert manifest["untranslated_fields"]


def test_build_variant_wordless_spec_cannot_ship_text():
    from sim_core.spec_schema import FilmSpec
    from tools.build_variant import apply_variant

    spec, _ = _voyager_cards()
    variant, manifest = apply_variant(spec, wordless=True)
    FilmSpec.model_validate(variant)
    assert variant["slug"].endswith("-wordless")
    assert variant["hud"]["mode"] == "none"
    assert variant["hud"]["cards"] == []
    assert variant["hud"]["show_labels"] is False
    assert variant["hud"]["home_pin"] == {"enabled": False}
    assert manifest["awe_ab"] == "wordless"
    with pytest.raises(ValueError):
        apply_variant(spec, wordless=True, locale="hi")


def test_build_variant_cli_writes_spec_and_manifest(tmp_path):
    from sim_core.spec_schema import load_spec
    from tools.build_variant import main

    out = tmp_path / "hi" / "spec.yaml"
    assert main([str(VOYAGER / "spec.yaml"),
                 "--variant-config", str(VOYAGER / "variants" / "hi.yaml"),
                 "--out", str(out)]) == 0
    assert load_spec(out).slug == "voyager-light-day-v3-hi"
    manifest = json.loads(
        Path(str(out) + ".variant.json").read_text(encoding="utf-8"))
    assert manifest["locale"] == "hi"
    assert manifest["numeric_parity"]["c1_hook"]["source"] == ["1", "24", "1"]


# --- composite: wordless arm and Indic routing ----------------------------

def _preview_args(tmp_path, **extra):
    out = tmp_path / "out"
    (out / "preview_3d").mkdir(parents=True)
    (out / "truth_summary.json").write_text(
        json.dumps({"voyager_1_dist_au": 173.14}), encoding="utf-8")
    np.savez(out / "truth_frames.npz",
             actor_main_dist_au=np.linspace(170, 173, 1350))
    for idx in (0, 900):
        Image.new("RGB", (270, 480), (5, 7, 11)).save(
            out / "preview_3d" / f"frame_{idx:04d}.png")
    return SimpleNamespace(
        out=out, preview=True, truth=out / "truth_frames.npz",
        anchors=None, audio=None, **extra), out


def _nonbg(out):
    frame = np.asarray(Image.open(out / "preview_comp" / "frame_0000.png"))
    return int((np.abs(frame.astype(int)
                        - np.array([5, 7, 11])).sum(axis=2) > 0).sum())


def test_composite_wordless_arm_is_pure_base(tmp_path):
    from hud_overlay.composite import _composite_five_cards, _variant_options
    from sim_core.spec_schema import load_spec

    spec = load_spec(VOYAGER / "spec.yaml")
    args, out = _preview_args(tmp_path / "carded")
    assert _composite_five_cards(args, spec) == 0
    assert _nonbg(out) > 1000  # A arm carries the hook card

    for extra in ({"wordless": True}, {"awe_ab": "wordless"},
                  {"variant_config": VOYAGER / "variants" / "wordless.yaml"}):
        args, out = _preview_args(
            tmp_path / ("w" + str(abs(hash(tuple(extra))))), **extra)
        assert _composite_five_cards(args, load_spec(VOYAGER / "spec.yaml")) == 0
        assert _nonbg(out) == 0, extra  # B arm: text only difference

    with pytest.raises(ValueError):
        _variant_options(SimpleNamespace(
            wordless=True, locale="hi", variant_config=None, awe_ab=None))
    with pytest.raises(ValueError):
        _variant_options(SimpleNamespace(
            wordless=False, locale="hi", variant_config=None, awe_ab=None))


def _stub_shaper(monkeypatch):
    """Layout-only stand-in where uharfbuzz/fonts are absent.

    The real shaper path is covered by the glyph tests above and
    Mac verification; here the composite routing and pill layout
    are what is under test.
    """
    from PIL import ImageDraw, ImageFont

    import hud_overlay.composite as composite
    import hud_overlay.indic_render as indic_render

    def stub(text, locale, size_px=40, fonts_dir=None,
             fill=(244, 247, 250, 255)):
        font = ImageFont.load_default(size=int(size_px))
        img = Image.new(
            "RGBA", (max(10, int(len(text) * size_px * 0.55)),
                      int(size_px * 1.5)), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((2, 2), text, font=font, fill=tuple(fill))
        return img

    monkeypatch.setattr(indic_render, "render_text_image", stub)
    composite._INDIC_TEXT_CACHE.clear()


@pytest.mark.parametrize("locale", ["hi", "te"])
def test_composite_localized_card_layers(locale, monkeypatch):
    from hud_overlay.composite import _localized_card_layer
    from hud_overlay.localize import load_variant_config, localize_cards

    _stub_shaper(monkeypatch)
    _, cards = _voyager_cards()
    cfg = load_variant_config(VOYAGER / "variants" / f"{locale}.yaml")
    truth = {"voyager_1_dist_au": 173.14, "actor_main_dist_au": 173.14}
    for card in localize_cards(cards, locale, cfg["translations"]):
        layer = _localized_card_layer(card, truth, locale)
        assert layer.size == (1080, 1920)
        assert (np.asarray(layer)[:, :, 3] > 0).sum() > 1000, card["id"]


def test_composite_variant_config_and_prelocalized_spec(tmp_path,
                                                        monkeypatch):
    from hud_overlay.composite import _composite_five_cards
    from sim_core.spec_schema import load_spec
    from tools.build_variant import main as build_variant_main

    _stub_shaper(monkeypatch)
    # Route 1: English spec + variant config at composite time.
    args, out = _preview_args(
        tmp_path / "cfg",
        variant_config=VOYAGER / "variants" / "hi.yaml")
    assert _composite_five_cards(args, load_spec(VOYAGER / "spec.yaml")) == 0
    assert _nonbg(out) > 1000

    # Route 2: pre-localized variant spec, no flags. Script
    # detection must route cards to the Indic renderer, not Play.
    variant_spec = tmp_path / "te-spec.yaml"
    assert build_variant_main(
        [str(VOYAGER / "spec.yaml"),
         "--variant-config", str(VOYAGER / "variants" / "te.yaml"),
         "--out", str(variant_spec)]) == 0
    args, out = _preview_args(tmp_path / "pre")
    assert _composite_five_cards(args, load_spec(variant_spec)) == 0
    assert _nonbg(out) > 1000
