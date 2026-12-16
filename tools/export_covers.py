"""Profile-grid-safe cover exporter (Rig v4 F7.2, Rig v6 Phase 6).

Exports cover_9x16.png (1080x1920) and cover_16x9.png (1920x1080) from a
hero frame PNG. Claim typography sits inside the Instagram 1:1 + 3:4
profile-grid safe intersection x in [84, 996], y in [460, 1460] on the
9:16 canvas, so pinned-Reel grid cropping never clips the claim.
Text is white Play Bold (fallback DejaVu Sans Bold) on a dark pill,
contrast >= 5:1 by construction and verified in tests.

Phase 6 P6.2 adds the companion reference grid (decision D12): the
static comparison sheet is a PNG companion to a 45 to 60 s master,
never a 9 s grid video. export_reference_grid writes
reference_grid_9x16.png (1080x1920) and reference_grid_4x5.png
(1080x1350) from verified cell numbers, with no Blender frames.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

SAFE_X = (84, 996)
SAFE_Y = (460, 1460)
PILL = (5, 7, 11, 215)
WHITE = (255, 255, 255)

_FONT_CANDIDATES = [
    "data/fonts/Play-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for cand in _FONT_CANDIDATES:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default(size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:3]


def _draw_claim(img: Image.Image, claim: str, box: tuple[int, int, int, int],
                font_size: int) -> tuple[int, int, int, int]:
    """Draw claim pill inside box; return the pill bbox actually drawn."""
    draw = ImageDraw.Draw(img, "RGBA")
    font = _font(font_size)
    pad = 36
    lines = _wrap(draw, claim.upper(), font, box[2] - box[0] - 2 * pad)
    line_h = int(font_size * 1.25)
    pill_h = line_h * len(lines) + 2 * pad
    x0, y0 = box[0], box[3] - pill_h
    x1, y1 = box[2], box[3]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=28, fill=PILL)
    y = y0 + pad
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((x0 + x1 - w) / 2, y), line, font=font, fill=WHITE)
        y += line_h
    return (x0, y0, x1, y1)


def export_covers(frame_path: str | Path, claim: str,
                  out_dir: str | Path) -> dict[str, Path]:
    src = Image.open(frame_path).convert("RGB")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 9:16: center-crop source to 9:16, resize to 1080x1920.
    w, h = src.size
    target = 9 / 16
    if w / h > target:
        nw = int(h * target)
        crop = src.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / target)
        crop = src.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    cover_v = crop.resize((1080, 1920), Image.LANCZOS)
    _draw_claim(cover_v, claim, (SAFE_X[0], SAFE_Y[0], SAFE_X[1], SAFE_Y[1]), 64)
    path_v = out / "cover_9x16.png"
    cover_v.save(path_v)

    # 16:9: center-crop to 16:9, resize 1920x1080, claim lower third.
    target = 16 / 9
    if w / h > target:
        nw = int(h * target)
        crop = src.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / target)
        crop = src.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    cover_h = crop.resize((1920, 1080), Image.LANCZOS)
    _draw_claim(cover_h, claim, (120, 560, 1800, 1000), 72)
    path_h = out / "cover_16x9.png"
    cover_h.save(path_h)
    return {"cover_9x16": path_v, "cover_16x9": path_h}


# ------------------------------------------------------ reference grid

GRID_BG = (5, 7, 11)
GRID_CELL = (16, 22, 34)
GRID_TEXT = (244, 247, 250)
GRID_MUTED = (168, 182, 198)
GRID_ACCENT = (255, 210, 125)


def _relative_luminance(rgb: Sequence[int]) -> float:
    def channel(c: int) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(int(c)) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg: Sequence[int], bg: Sequence[int]) -> float:
    """WCAG contrast ratio between two sRGB colours."""
    lo, hi = sorted((_relative_luminance(fg), _relative_luminance(bg)))
    return (hi + 0.05) / (lo + 0.05)


def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_w: int,
              start_size: int, min_size: int = 20):
    """Largest font at or under start_size that fits text in max_w."""
    size = int(start_size)
    while size > min_size:
        font = _font(size)
        if draw.textlength(text, font=font) <= max_w:
            return font
        size -= 2
    font = _font(min_size)
    if draw.textlength(text, font=font) > max_w:
        raise ValueError(f"reference grid text {text!r} does not fit "
                         f"{max_w}px even at {min_size}px; shorten it")
    return font


def validate_grid_cells(cells: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalise and validate reference grid cells.

    Each cell needs a label and a value. Numbers arrive verified
    from the bake truth summary; this exporter never invents or
    rounds them, it only lays them out.
    """
    if not 2 <= len(cells) <= 9:
        raise ValueError("reference grid takes 2 to 9 cells "
                         "(2x4 for eight planets, 3x3 at most)")
    out = []
    for cell in cells:
        label = str(cell.get("label") or "").strip()
        value = str(cell.get("value") or "").strip()
        if not label or not value:
            raise ValueError("every reference grid cell needs a label "
                             "and a value")
        out.append({"label": label, "value": value,
                    "sub": str(cell.get("sub") or "").strip(),
                    "image": str(cell.get("image") or "").strip()})
    return out


def _draw_reference_grid(cells: list[dict[str, str]], title: str,
                         size: tuple[int, int], footer: str) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, GRID_BG)
    draw = ImageDraw.Draw(img, "RGBA")
    margin = 56
    title_font = _fit_font(draw, title.upper(), width - 2 * margin, 58)
    draw.text((margin, margin), title.upper(), font=title_font,
              fill=GRID_TEXT)
    grid_top = margin + 110
    footer_h = 84 if footer else 24
    grid_bottom = height - margin - footer_h
    cols = 2 if len(cells) <= 8 else 3
    rows = math.ceil(len(cells) / cols)
    gap = 20
    cell_w = (width - 2 * margin - (cols - 1) * gap) / cols
    cell_h = (grid_bottom - grid_top - (rows - 1) * gap) / rows
    for index, cell in enumerate(cells):
        col, row = index % cols, index // cols
        x0 = margin + col * (cell_w + gap)
        y0 = grid_top + row * (cell_h + gap)
        x1, y1 = x0 + cell_w, y0 + cell_h
        draw.rounded_rectangle([x0, y0, x1, y1], radius=24, fill=GRID_CELL)
        text_x = x0 + 28
        text_w = cell_w - 56
        y = y0 + 24
        if cell["image"]:
            hero = Image.open(cell["image"]).convert("RGB")
            hero_h = int(cell_h * 0.42)
            hero = hero.resize((int(text_w), hero_h), Image.LANCZOS)
            img.paste(hero, (int(text_x), int(y)))
            y += hero_h + 16
        label_font = _fit_font(draw, cell["label"].upper(), text_w, 34)
        draw.text((text_x, y), cell["label"].upper(), font=label_font,
                  fill=GRID_MUTED)
        y += 48
        value_font = _fit_font(draw, cell["value"], text_w, 52)
        draw.text((text_x, y), cell["value"], font=value_font,
                  fill=GRID_ACCENT)
        y += 66
        if cell["sub"]:
            sub_font = _fit_font(draw, cell["sub"], text_w, 30)
            draw.text((text_x, y), cell["sub"], font=sub_font,
                      fill=GRID_TEXT)
    if footer:
        footer_font = _fit_font(draw, footer, width - 2 * margin, 30)
        draw.text((margin, height - margin - 44), footer,
                  font=footer_font, fill=GRID_MUTED)
    return img


def export_reference_grid(cells: Sequence[dict[str, Any]], title: str,
                          out_dir: str | Path,
                          footer: str = "") -> dict[str, Path]:
    """Write the 9:16 and 4:5 companion reference grids (D12).

    Text contrast is checked before drawing: every ink on its cell
    or background must clear 5:1, the plan gate for the companion.
    """
    normalised = validate_grid_cells(cells)
    for ink, bg, where in ((GRID_TEXT, GRID_BG, "title"),
                           (GRID_MUTED, GRID_CELL, "cell label"),
                           (GRID_ACCENT, GRID_CELL, "cell value"),
                           (GRID_TEXT, GRID_CELL, "cell sub")):
        ratio = contrast_ratio(ink, bg)
        if ratio < 5.0:
            raise ValueError(f"reference grid {where} contrast "
                             f"{ratio:.2f}:1 is under the 5:1 gate")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, size in (("reference_grid_9x16", (1080, 1920)),
                       ("reference_grid_4x5", (1080, 1350))):
        img = _draw_reference_grid(normalised, title, size, footer)
        path = out / f"{name}.png"
        img.save(path)
        paths[name] = path
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame")
    ap.add_argument("--claim")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--reference-grid", action="store_true",
                    help="export companion reference grids instead of covers")
    ap.add_argument("--grid-json",
                    help="JSON file: {title, footer, cells:[{label, "
                         "value, sub, image}]} for --reference-grid")
    args = ap.parse_args(argv)
    if args.reference_grid:
        if not args.grid_json:
            ap.error("--reference-grid needs --grid-json")
        payload = json.loads(Path(args.grid_json).read_text(
            encoding="utf-8"))
        cells = payload["cells"] if isinstance(payload, dict) else payload
        title = (payload.get("title") if isinstance(payload, dict)
                 else None) or args.claim or "Reference"
        footer = payload.get("footer", "") if isinstance(payload, dict) else ""
        for name, path in export_reference_grid(
                cells, title, args.out_dir, footer=footer).items():
            print(name, path)
        return 0
    if not args.frame or not args.claim:
        ap.error("--frame and --claim are required for cover export")
    for name, path in export_covers(args.frame, args.claim, args.out_dir).items():
        print(name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
