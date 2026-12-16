"""Indic shaping renderer (Rig v5 Phase 3, Sai override: uharfbuzz).

Hindi and Telugu card text shaped with uharfbuzz (HarfBuzz) against
Noto Sans Devanagari / Telugu, fetched and SHA-256 verified by
tools/bootstrap_data.py. Glyphs draw from their TrueType outlines, so
conjuncts and pre-base matras land where the shaper put them. There
is no naive fallback: a string flagged shaping_required in
hud_overlay/localize.py must go through this renderer, and a missing
font or shaper is an error, never a silent codepoint draw.

Numeric parity (localize.py) holds before shaping: digits are never
translated, and shaping never alters digit glyph order in Latin
digit runs.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FONT_FILES = {
    "hi": "NotoSansDevanagari.ttf",
    "te": "NotoSansTelugu.ttf",
}


def font_path(locale: str, fonts_dir: Path | None = None) -> Path:
    if locale not in FONT_FILES:
        raise ValueError(f"no Indic font for locale {locale!r}")
    root = Path(fonts_dir) if fonts_dir else REPO_ROOT / "data" / "fonts"
    path = root / FONT_FILES[locale]
    if not path.exists():
        raise FileNotFoundError(
            f"Indic font missing: {path}; run make bootstrap-data")
    return path


def shape_text(text: str, locale: str, fonts_dir: Path | None = None) -> list[dict]:
    """Shaped glyphs: [{glyph_id, cluster, x_advance, x_offset, y_offset}].

    Advances and offsets are in font units (upem scale). Raises when
    uharfbuzz or the font is unavailable: no naive fallback path.
    """
    import uharfbuzz as hb

    data = font_path(locale, fonts_dir).read_bytes()
    face = hb.Face(data)
    font = hb.Font(face)
    buf = hb.Buffer()
    buf.add_str(str(text))
    buf.guess_segment_properties()
    hb.shape(font, buf)
    out = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        out.append({
            "glyph_id": int(info.codepoint),
            "cluster": int(info.cluster),
            "x_advance": int(pos.x_advance),
            "x_offset": int(pos.x_offset),
            "y_offset": int(pos.y_offset),
        })
    return out


def _glyph_polygons(tt, glyph_id: int, scale: float, dx: float, dy: float):
    """Outline polygons for one glyph, y flipped into image space."""
    glyph_set = tt.getGlyphSet()
    order = tt.getGlyphOrder()
    name = order[glyph_id] if glyph_id < len(order) else ".notdef"
    glyph = glyph_set[name]

    class Pen:
        def __init__(self):
            self.contours: list[list[tuple[float, float]]] = []
            self._cur: list[tuple[float, float]] = []

        def moveTo(self, pt):
            if self._cur:
                self.contours.append(self._cur)
            self._cur = [(dx + pt[0] * scale, dy - pt[1] * scale)]

        def lineTo(self, pt):
            self._cur.append((dx + pt[0] * scale, dy - pt[1] * scale))

        def curveTo(self, *pts):
            # Cubic flattened to its end segments (card sizes: fine).
            steps = 8
            p0 = self._cur[-1] if self._cur else (dx, dy)
            pts_xy = [(dx + p[0] * scale, dy - p[1] * scale) for p in pts]
            for i in range(1, steps + 1):
                t = i / steps
                mt = 1 - t
                x = (mt**3 * p0[0] + 3 * mt * mt * t * pts_xy[0][0]
                     + 3 * mt * t * t * pts_xy[1][0] + t**3 * pts_xy[2][0])
                y = (mt**3 * p0[1] + 3 * mt * mt * t * pts_xy[0][1]
                     + 3 * mt * t * t * pts_xy[1][1] + t**3 * pts_xy[2][1])
                self._cur.append((x, y))

        def qCurveTo(self, *pts):
            # Quadratic chain (TrueType): split at on-curve midpoints.
            pts_xy = [(dx + p[0] * scale, dy - p[1] * scale) for p in pts if p is not None]
            if not pts_xy:
                return
            steps = 6
            p0 = self._cur[-1] if self._cur else pts_xy[0]
            for ctrl, end in zip(pts_xy[::2], pts_xy[1::2] + [pts_xy[-1]]):
                for i in range(1, steps + 1):
                    t = i / steps
                    mt = 1 - t
                    self._cur.append((
                        mt * mt * p0[0] + 2 * mt * t * ctrl[0] + t * t * end[0],
                        mt * mt * p0[1] + 2 * mt * t * ctrl[1] + t * t * end[1]))
                p0 = end

        def closePath(self):
            if self._cur:
                self.contours.append(self._cur)
                self._cur = []

        def endPath(self):
            self.closePath()

    pen = Pen()
    glyph.draw(pen)
    pen.endPath()
    return [c for c in pen.contours if len(c) >= 3]


def render_text_image(text: str, locale: str, size_px: int = 40,
                      fonts_dir: Path | None = None,
                      fill=(244, 247, 250, 255)):
    """Render shaped text to an RGBA PIL image (tight crop)."""
    from fontTools.ttLib import TTFont
    from PIL import Image, ImageDraw

    glyphs = shape_text(text, locale, fonts_dir)
    tt = TTFont(str(font_path(locale, fonts_dir)))
    upem = float(tt["head"].unitsPerEm)
    scale = float(size_px) / upem
    total_adv = sum(g["x_advance"] for g in glyphs) * scale
    width = max(2, int(total_adv + 4))
    height = max(2, int(size_px * 1.6))
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pen_x, baseline = 2.0, float(size_px) * 1.15
    for g in glyphs:
        gx = pen_x + g["x_offset"] * scale
        gy = baseline - g["y_offset"] * scale
        for poly in _glyph_polygons(tt, g["glyph_id"], scale, gx, gy):
            draw.polygon(poly, fill=fill)
        pen_x += g["x_advance"] * scale
    return img


def render_localized_cards(cards: list[dict], locale: str,
                           translations: dict, fonts_dir: Path | None = None):
    """Localize then shape-check every card (Rig v5 Phase 3).

    Returns localized card dicts with a `shaped` flag per card. Any
    card whose text needs shaping renders through the shaper here, so
    a missing font fails the build instead of shipping wrong glyphs.
    """
    from hud_overlay.localize import localize_cards, shaping_required

    out = localize_cards(cards, locale, translations)
    for card in out:
        texts = [str(card.get("header") or ""), str(card.get("takeaway") or "")]
        texts += [str(x) for x in card.get("headline") or []]
        needs = any(shaping_required(t) for t in texts if t)
        card["shaped"] = bool(needs)
        if needs:
            for t in texts:
                if t:
                    shape_text(t, locale, fonts_dir)
    return out
