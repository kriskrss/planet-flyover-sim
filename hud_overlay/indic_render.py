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

Rig v6 Phase 5 winding fix: a glyph is filled as ONE nonzero-winding
path over all of its contours. The old code filled each contour as
its own PIL polygon, so an inner counter contour (opposite winding
to its outer contour: the hole in ख, ०, అ) was painted solid instead
of punched out, and composite glyphs (addComponent, common in
Telugu) crashed the pen. rasterize_contours_mask is the fill;
_glyph_polygons now resolves components and quadratic chains with
implied on-curve midpoints. When a glyph's contours carry no
opposite-winding counter at all (the bootstrapped variable Noto
fonts on the Mac), normalize_contour_winding marks counters by
containment depth instead of authored direction.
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


def polygon_signed_area(poly) -> float:
    """Signed area in image coordinates (y down).

    Outer contours and their hole counters carry opposite signs;
    that sign difference is what the nonzero-winding fill reads.
    """
    total = 0.0
    for i, (x0, y0) in enumerate(poly):
        x1, y1 = poly[(i + 1) % len(poly)]
        total += x0 * y1 - x1 * y0
    return total / 2.0


def _point_in_polygon(pt, poly) -> bool:
    """Winding-number point test; boundary points count as inside."""
    x, y = pt
    winding = 0
    for i, (x0, y0) in enumerate(poly):
        x1, y1 = poly[(i + 1) % len(poly)]
        # On-segment (within tolerance) is inside: a counter that
        # touches its outer contour is still contained by it.
        cross = (x - x0) * (y1 - y0) - (y - y0) * (x1 - x0)
        if abs(cross) <= 1e-9 \
                and min(x0, x1) - 1e-9 <= x <= max(x0, x1) + 1e-9 \
                and min(y0, y1) - 1e-9 <= y <= max(y0, y1) + 1e-9:
            return True
        if y0 <= y:
            if y1 > y and cross > 0:
                winding += 1
        elif y1 <= y and cross < 0:
            winding -= 1
    return winding != 0


def _fully_contained(inner, outer) -> bool:
    """True when every sampled vertex of inner lies inside outer.

    Full containment, not mere overlap: a composite part that
    crosses its neighbour's boundary is an outer contour, however
    much of it sits inside. The bbox check rejects most pairs
    before any point test runs.
    """
    ix = [p[0] for p in inner]
    iy = [p[1] for p in inner]
    ox = [p[0] for p in outer]
    oy = [p[1] for p in outer]
    if min(ix) < min(ox) or max(ix) > max(ox) \
            or min(iy) < min(oy) or max(iy) > max(oy):
        return False
    step = max(1, len(inner) // 32)
    return all(_point_in_polygon(p, outer) for p in inner[::step])


def normalize_contour_winding(contours):
    """Restore counter holes when no contour winds against another.

    Authored direction is trusted whenever a glyph carries an
    opposite-winding contour: that is the TrueType convention and
    the nonzero fill already punches the hole. But the
    bootstrapped variable Noto fonts on the Mac yield glyphs whose
    contour areas are all positive, so direction alone cannot
    mark the counter. For those glyphs, containment depth
    decides: a contour fully inside an even number of others is
    outer (positive area in image coordinates), inside an odd
    number it is a counter and is reversed so the fill cancels
    to zero there. A counter formed by overlapping composite
    parts has no fully contained contour, so nothing reverses
    and the overlap gap stays the hole.
    """
    polys = [list(p) for p in contours]
    areas = [polygon_signed_area(p) for p in polys]
    if len(polys) < 2 or any(a < 0 for a in areas):
        return polys
    out = []
    for i, poly in enumerate(polys):
        depth = sum(1 for j, other in enumerate(polys)
                    if j != i and _fully_contained(poly, other))
        if depth % 2 == 1 and areas[i] > 0:
            poly = poly[::-1]
        out.append(poly)
    return out


def rasterize_contours_mask(contours, width: int, height: int,
                            supersample: int = 4):
    """Fill all contours of one glyph as a nonzero-winding path.

    Returns a PIL 'L' alpha mask (width x height). A point is ink
    when the winding number of the full contour set around it is
    nonzero, so a counter contour wound against its outer contour
    cancels to zero and stays a hole, while two overlapping outer
    contours (winding 2) stay ink. Filling contour by contour, or
    XOR/even-odd, gets one of those two cases wrong.

    Scanline over supersampled rows: each edge crossing contributes
    +1 or -1 by direction, spans between crossings accumulate the
    winding, and only nonzero spans are ink. The supersampled mask
    downscales with BOX, which is exact area coverage. Contours
    first pass normalize_contour_winding, so a counter authored
    with its outer contour's direction still punches a hole.
    """
    import numpy as np
    from PIL import Image

    contours = normalize_contour_winding(contours)
    width, height = int(width), int(height)
    ss = max(1, int(supersample))
    edges = []
    for poly in contours:
        pts = [(float(x) * ss, float(y) * ss) for x, y in poly]
        for i, (x0, y0) in enumerate(pts):
            x1, y1 = pts[(i + 1) % len(pts)]
            if y0 != y1:
                edges.append((x0, y0, x1, y1))
    mask = np.zeros((height * ss, width * ss), dtype=np.uint8)
    if not edges or width <= 0 or height <= 0:
        return Image.fromarray(mask[::ss, ::ss].copy(), mode="L") \
            if ss > 1 else Image.fromarray(mask, mode="L")
    for row in range(height * ss):
        y = row + 0.5
        crossings = []
        for x0, y0, x1, y1 in edges:
            # Half-open in y so a vertex shared by two edges counts
            # once. Direction sets the winding sign.
            if (y0 <= y < y1) or (y1 <= y < y0):
                x = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
                crossings.append((x, 1 if y1 > y0 else -1))
        if not crossings:
            continue
        crossings.sort()
        winding = 0
        for i, (x, delta) in enumerate(crossings):
            winding += delta
            if winding == 0 or i + 1 >= len(crossings):
                continue
            xa = max(0, int(round(x)))
            xb = min(width * ss, int(round(crossings[i + 1][0])))
            if xb > xa:
                mask[row, xa:xb] = 255
    img = Image.fromarray(mask, mode="L")
    if ss > 1:
        img = img.resize((width, height), Image.Resampling.BOX)
    return img


class _OutlinePen:
    """Flattening pen in image space, with component support.

    The transform maps font units to image pixels:
    (x, y) -> (dx + (xx*x + xy*y)*scale, dy - (yx*x + yy*y)*scale).
    A composite glyph component composes its own font-space
    transform under this one, so nested components land correctly.
    """

    def __init__(self, glyph_set, scale, dx, dy,
                 transform=(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)):
        self._glyph_set = glyph_set
        self._scale = float(scale)
        self._dx = float(dx)
        self._dy = float(dy)
        self._t = tuple(float(v) for v in transform)
        self.contours: list[list[tuple[float, float]]] = []
        self._cur: list[tuple[float, float]] = []

    def _pt(self, pt):
        xx, xy, yx, yy, tx, ty = self._t
        x = xx * pt[0] + xy * pt[1] + tx
        y = yx * pt[0] + yy * pt[1] + ty
        return (self._dx + x * self._scale, self._dy - y * self._scale)

    def moveTo(self, pt):
        if self._cur:
            self.contours.append(self._cur)
        self._cur = [self._pt(pt)]

    def lineTo(self, pt):
        self._cur.append(self._pt(pt))

    def curveTo(self, *pts):
        steps = 12
        p0 = self._cur[-1] if self._cur else self._pt(pts[0])
        c1, c2, end = (self._pt(p) for p in pts)
        for i in range(1, steps + 1):
            t = i / steps
            mt = 1 - t
            self._cur.append((
                mt**3 * p0[0] + 3 * mt * mt * t * c1[0]
                + 3 * mt * t * t * c2[0] + t**3 * end[0],
                mt**3 * p0[1] + 3 * mt * mt * t * c1[1]
                + 3 * mt * t * t * c2[1] + t**3 * end[1]))

    def qCurveTo(self, *pts):
        # TrueType quadratic chain: every point but the last is an
        # off-curve control, consecutive controls imply an on-curve
        # midpoint between them, and a trailing None means the
        # contour closes back to its start through the last control.
        if not pts:
            return
        controls = [self._pt(p) for p in pts if p is not None]
        closed = pts[-1] is None
        if not self._cur:
            # All-off-curve contour start: implied on-curve point is
            # the midpoint of the last and first controls.
            start = ((controls[-1][0] + controls[0][0]) / 2.0,
                     (controls[-1][1] + controls[0][1]) / 2.0) \
                if closed else controls[0]
            self._cur = [start]
            if not closed:
                controls = controls[1:]
        if closed:
            ends = [((controls[i][0] + controls[i + 1][0]) / 2.0,
                     (controls[i][1] + controls[i + 1][1]) / 2.0)
                    for i in range(len(controls) - 1)]
            ends.append(self._cur[0])
        else:
            ends = [((controls[i][0] + controls[i + 1][0]) / 2.0,
                     (controls[i][1] + controls[i + 1][1]) / 2.0)
                    for i in range(len(controls) - 2)]
            ends.append(controls[-1])
            controls = controls[:-1]
        steps = 10
        p0 = self._cur[-1]
        for ctrl, end in zip(controls, ends):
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

    def addComponent(self, glyph_name, transformation):
        # Compose: component font space -> this glyph's font space.
        xx, xy, yx, yy, tx, ty = (float(v) for v in transformation)
        axx, axy, ayx, ayy, atx, aty = self._t
        composed = (
            axx * xx + axy * yx,
            axx * xy + axy * yy,
            ayx * xx + ayy * yx,
            ayx * xy + ayy * yy,
            axx * tx + axy * ty + atx,
            ayx * tx + ayy * ty + aty,
        )
        sub = _OutlinePen(self._glyph_set, self._scale, self._dx,
                          self._dy, composed)
        self._glyph_set[glyph_name].draw(sub)
        sub.endPath()
        self.contours.extend(sub.contours)


def _glyph_polygons(tt, glyph_id: int, scale: float, dx: float, dy: float):
    """Outline polygons for one glyph, y flipped into image space.

    Contours keep their authored winding: outer contours and hole
    counters have opposite signed areas. Fill them together with
    rasterize_contours_mask, never one polygon at a time.
    """
    glyph_set = tt.getGlyphSet()
    order = tt.getGlyphOrder()
    name = order[glyph_id] if glyph_id < len(order) else ".notdef"
    pen = _OutlinePen(glyph_set, scale, dx, dy)
    glyph_set[name].draw(pen)
    pen.endPath()
    return [c for c in pen.contours if len(c) >= 3]


def render_text_image(text: str, locale: str, size_px: int = 40,
                      fonts_dir: Path | None = None,
                      fill=(244, 247, 250, 255)):
    """Render shaped text to an RGBA PIL image (tight crop).

    Each glyph fills as one nonzero-winding path, so counters stay
    holes. The canvas grows to the true ink box: a pre-base matra
    or a tall conjunct is never clipped by the advance box.
    """
    import numpy as np
    from fontTools.ttLib import TTFont
    from PIL import Image

    glyphs = shape_text(text, locale, fonts_dir)
    tt = TTFont(str(font_path(locale, fonts_dir)))
    upem = float(tt["head"].unitsPerEm)
    scale = float(size_px) / upem
    total_adv = sum(g["x_advance"] for g in glyphs) * scale
    baseline = float(size_px) * 1.15
    per_glyph = []
    pen_x = 2.0
    min_x, min_y = 0.0, 0.0
    max_x, max_y = total_adv + 4.0, float(size_px) * 1.6
    for g in glyphs:
        gx = pen_x + g["x_offset"] * scale
        gy = baseline - g["y_offset"] * scale
        polys = _glyph_polygons(tt, g["glyph_id"], scale, gx, gy)
        per_glyph.append(polys)
        for poly in polys:
            for x, y in poly:
                min_x, min_y = min(min_x, x), min(min_y, y)
                max_x, max_y = max(max_x, x), max(max_y, y)
        pen_x += g["x_advance"] * scale
    shift_x = -min(0.0, min_x - 2.0)
    shift_y = -min(0.0, min_y - 2.0)
    width = max(2, int(max_x + shift_x) + 2)
    height = max(2, int(max_y + shift_y) + 2)
    alpha = np.zeros((height, width), dtype=np.uint8)
    for polys in per_glyph:
        if not polys:
            continue
        shifted = [[(x + shift_x, y + shift_y) for x, y in poly]
                   for poly in polys]
        mask = np.asarray(rasterize_contours_mask(shifted, width, height))
        # Glyphs alpha-composite over each other (matras overlap
        # their base); max is the union for same-colour ink.
        alpha = np.maximum(alpha, mask)
    img = Image.new("RGBA", (width, height), tuple(fill[:3]) + (0,))
    if len(fill) > 3 and fill[3] != 255:
        alpha = (alpha.astype(np.uint16) * int(fill[3]) // 255) \
            .astype(np.uint8)
    img.putalpha(Image.fromarray(alpha, mode="L"))
    return img


def measure_text_px(text: str, locale: str, size_px: int = 40,
                    fonts_dir: Path | None = None) -> float:
    """Shaped advance width in pixels, for card line wrapping."""
    from fontTools.ttLib import TTFont

    glyphs = shape_text(text, locale, fonts_dir)
    tt = TTFont(str(font_path(locale, fonts_dir)))
    upem = float(tt["head"].unitsPerEm)
    return sum(g["x_advance"] for g in glyphs) * float(size_px) / upem


def render_localized_cards(cards: list[dict], locale: str,
                           translations: dict, fonts_dir: Path | None = None):
    """Localize then shape-check every card (Rig v5 Phase 3).

    Returns localized card dicts with a `shaped` flag per card. Any
    card whose text needs shaping renders through the shaper here, so
    a missing font fails the build instead of shipping wrong glyphs.
    """
    from hud_overlay.localize import card_texts, localize_cards, \
        shaping_required

    out = localize_cards(cards, locale, translations)
    for card in out:
        texts = card_texts(card)
        needs = any(shaping_required(t) for t in texts if t)
        card["shaped"] = bool(needs)
        if needs:
            for t in texts:
                if t:
                    shape_text(t, locale, fonts_dir)
    return out
