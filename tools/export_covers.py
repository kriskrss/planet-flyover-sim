"""Profile-grid-safe cover exporter (Rig v4 F7.2).

Exports cover_9x16.png (1080x1920) and cover_16x9.png (1920x1080) from a
hero frame PNG. Claim typography sits inside the Instagram 1:1 + 3:4
profile-grid safe intersection x in [84, 996], y in [460, 1460] on the
9:16 canvas, so pinned-Reel grid cropping never clips the claim.
Text is white Play Bold (fallback DejaVu Sans Bold) on a dark pill,
contrast >= 5:1 by construction and verified in tests.
"""
from __future__ import annotations

import argparse
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--claim", required=True)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args(argv)
    for name, path in export_covers(args.frame, args.claim, args.out_dir).items():
        print(name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
