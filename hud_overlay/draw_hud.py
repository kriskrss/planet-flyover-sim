"""2x supersampled Play typography renderer with tabular digits and anti-aliased leaders."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hud_overlay.safe_zones import (
    CLOCK_BAND_Y,
    HOOK_BAND_Y,
    LEFT_X,
    RIGHT_X_LOWER,
    RIGHT_X_UPPER,
    BBox,
)

if TYPE_CHECKING:
    from hud_overlay.layout_solver import FrameLayout


def default_fonts_dir() -> Path:
    """Return the repository fonts directory containing Play-Regular and Play-Bold."""
    return Path(__file__).resolve().parent.parent / "data" / "fonts"


@dataclass(frozen=True)
class HudTheme:
    """Observatory Dark (D2) colors for crisp 2D HUD overlays."""

    hook_mint: str = "#A8E6CF"
    label_white: str = "#F4F7FA"
    value_gold: str = "#FFD27D"
    clock_cyan: str = "#4CC9F0"
    dot_fill: str = "#FFF6E5"
    dot_ring: str = "#05070B"
    leader_rgba: tuple[int, int, int, int] = (244, 247, 250, 185)
    shadow_rgba: tuple[int, int, int, int] = (5, 7, 11, 210)
    pill_rgba: tuple[int, int, int, int] = (8, 12, 20, 165)


def _hex_to_rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = hex_str.strip().lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        int(max(0, min(255, alpha))),
    )


def load_play_font(
    weight: str = "regular",
    size_px: int = 24,
    fonts_dir: Path | str | None = None,
) -> ImageFont.FreeTypeFont:
    """Load Play-Regular.ttf or Play-Bold.ttf at the given pixel size."""
    f_dir = Path(fonts_dir) if fonts_dir is not None else default_fonts_dir()
    filename = "Play-Bold.ttf" if weight.lower() == "bold" else "Play-Regular.ttf"
    path = f_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Font not found: {path}")
    return ImageFont.truetype(str(path), size=int(size_px))


def tabular_digit_advance(font: ImageFont.FreeTypeFont) -> float:
    """Return fixed cell advance width across digits 0..9 for zero-jitter counters."""
    return max(float(font.getlength(str(d))) for d in range(10))


def measure_tabular_width(font: ImageFont.FreeTypeFont, text: str) -> float:
    """Measure string width when digits 0..9 are placed in fixed tabular advance cells."""
    digit_adv = tabular_digit_advance(font)
    total = 0.0
    for ch in text:
        if "0" <= ch <= "9":
            total += digit_adv
        else:
            total += float(font.getlength(ch))
    return total


def draw_tabular_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int] | str,
) -> float:
    """Draw text with fixed-advance tabular cells for digits 0..9, returning total width."""
    x, y = float(xy[0]), float(xy[1])
    digit_adv = tabular_digit_advance(font)
    cursor = x
    for ch in text:
        if "0" <= ch <= "9":
            glyph_w = float(font.getlength(ch))
            offset = (digit_adv - glyph_w) * 0.5
            draw.text((cursor + offset, y), ch, font=font, fill=fill)
            cursor += digit_adv
        else:
            draw.text((cursor, y), ch, font=font, fill=fill)
            cursor += float(font.getlength(ch))
    return cursor - x


def format_distance(value: float, unit: str = "ly", decimals: int = 1) -> str:
    """Format a live physical distance readout for tracked star/planet labels."""
    val = float(value)
    if abs(val) >= 1000.0:
        return f"{val:,.0f} {unit}"
    return f"{val:,.{int(decimals)}f} {unit}"


def format_star_clock(t_yr: float, auto_scale: bool = False) -> str:
    """Format the simulation Star Clock readout in years.

    Standard form is the house ``+1,234,567 YR``. Auto-scale form
    (Rig v7 Phase 3, hud.clock_format: auto_scale) rescales the
    unit with magnitude so a log-time film reads ``+40.2 KYR``,
    ``+225 MYR``, ``+1.00 BILLION YR`` instead of a 10-digit year
    count. Digits render in tabular cells either way, so the
    readout never jitters sideways as it crosses a unit boundary.
    """
    if abs(float(t_yr)) < 0.5:
        return "NOW (+0 YR)"
    sign = "+" if t_yr >= 0.0 else "-"
    v = abs(float(t_yr))
    if not auto_scale:
        return f"{sign}{int(round(v)):,} YR"
    if v >= 999_500_000.0:
        return f"{sign}{v / 1e9:.2f} BILLION YR"
    if v >= 1e7:
        return f"{sign}{v / 1e6:.0f} MYR"
    if v >= 999_500.0:
        return f"{sign}{v / 1e6:.1f} MYR"
    if v >= 1e5:
        return f"{sign}{v / 1e3:.0f} KYR"
    if v >= 1e3:
        return f"{sign}{v / 1e3:.1f} KYR"
    return f"{sign}{int(round(v)):,} YR"


# Shared layout typography metrics at 1x (1080x1920) resolution.
HOOK_FONT_SIZE = 44
HOOK_LINE_GAP = 10
LABEL_NAME_FONT_SIZE = 24
LABEL_VAL_FONT_SIZE = 23
LABEL_COL_GAP = 12
LABEL_PAD_X = 10
LABEL_PAD_Y = 7
CLOCK_MAIN_FONT_SIZE = 44
CLOCK_SUB_FONT_SIZE = 22
CLOCK_LINE_GAP = 8
CLOCK_PAD_X = 16
CLOCK_PAD_Y = 10


def measure_label_size(
    name: str,
    value_text: str,
    scale: float = 1.0,
    fonts_dir: Path | str | None = None,
) -> tuple[float, float]:
    """Return exact (width, height) in 1x pixels for a tracked object label box."""
    f_name = load_play_font("regular", int(round(LABEL_NAME_FONT_SIZE * scale)), fonts_dir=fonts_dir)
    f_val = load_play_font("regular", int(round(LABEL_VAL_FONT_SIZE * scale)), fonts_dir=fonts_dir)
    name_w = float(f_name.getlength(name))
    val_w = measure_tabular_width(f_val, value_text)
    box_w = name_w + LABEL_COL_GAP * scale + val_w + 2.0 * LABEL_PAD_X * scale
    box_h = max(LABEL_NAME_FONT_SIZE, LABEL_VAL_FONT_SIZE) * 1.25 * scale + 2.0 * LABEL_PAD_Y * scale
    return box_w, box_h


def measure_hook_box(
    hook_lines: list[str],
    width: int = 1080,
    height: int = 1920,
    fonts_dir: Path | str | None = None,
) -> BBox:
    """Compute exact safe-zone bounding box for the top-center 1-to-2 line hook."""
    sx = float(width) / 1080.0
    sy = float(height) / 1920.0
    font = load_play_font("bold", max(12, int(round(HOOK_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    max_w = max((float(font.getlength(line)) for line in hook_lines), default=100.0)
    line_h = HOOK_FONT_SIZE * 1.18 * sy
    total_h = len(hook_lines) * line_h + max(0, len(hook_lines) - 1) * HOOK_LINE_GAP * sy
    pad_x = 14.0 * sx
    pad_y = 8.0 * sy
    box_w = min(max_w + 2.0 * pad_x, (RIGHT_X_UPPER - LEFT_X) * sx)
    cx = float(width) * 0.5
    y0 = HOOK_BAND_Y[0] * sy
    return BBox(
        x0=cx - box_w * 0.5,
        y0=y0,
        x1=cx + box_w * 0.5,
        y1=y0 + total_h + 2.0 * pad_y,
        kind="hook",
        label_id="hook",
    )


def measure_clock_box(
    clock_text: str,
    rate_label: str,
    width: int = 1080,
    height: int = 1920,
    fonts_dir: Path | str | None = None,
) -> BBox:
    """Compute exact bounding box for the bottom Star Clock readout inside safe margins."""
    sx = float(width) / 1080.0
    sy = float(height) / 1920.0
    f_main = load_play_font("bold", max(12, int(round(CLOCK_MAIN_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_sub = load_play_font("regular", max(10, int(round(CLOCK_SUB_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    w_main = measure_tabular_width(f_main, clock_text)
    w_sub = measure_tabular_width(f_sub, rate_label) if rate_label else 0.0
    box_w = max(w_main, w_sub) + 2.0 * CLOCK_PAD_X * sx
    h_main = CLOCK_MAIN_FONT_SIZE * 1.15 * sy
    h_sub = (CLOCK_SUB_FONT_SIZE * 1.2 * sy + CLOCK_LINE_GAP * sy) if rate_label else 0.0
    box_h = h_main + h_sub + 2.0 * CLOCK_PAD_Y * sy

    # Center visually while strictly respecting lower-right Reels/Shorts icon margin (x <= 890).
    cx = min(float(width) * 0.5, RIGHT_X_LOWER * sx - box_w * 0.5)
    cx = max(LEFT_X * sx + box_w * 0.5, cx)
    y1 = CLOCK_BAND_Y[1] * sy
    y0 = max(CLOCK_BAND_Y[0] * sy, y1 - box_h)
    return BBox(
        x0=cx - box_w * 0.5,
        y0=y0,
        x1=cx + box_w * 0.5,
        y1=y0 + box_h,
        kind="clock",
        label_id="clock",
    )


def render_hud_frame(
    layout: FrameLayout,
    hook_lines: list[str],
    clock_text: str,
    rate_label: str,
    hook_color: str = "#A8E6CF",
    width: int = 1080,
    height: int = 1920,
    supersample: int = 2,
    theme: HudTheme | None = None,
    fonts_dir: Path | str | None = None,
) -> Image.Image:
    """Render a 2x supersampled RGBA HUD frame and Lanczos-downscale to (width, height)."""
    palette = theme or HudTheme()
    ss = max(1, int(supersample))
    cw, ch = int(width) * ss, int(height) * ss
    sx = (float(width) / 1080.0) * ss
    sy = (float(height) / 1920.0) * ss

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_hook = load_play_font("bold", max(12, int(round(HOOK_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_name = load_play_font("regular", max(10, int(round(LABEL_NAME_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_val = load_play_font("regular", max(10, int(round(LABEL_VAL_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_clk_main = load_play_font("bold", max(12, int(round(CLOCK_MAIN_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_clk_sub = load_play_font("regular", max(10, int(round(CLOCK_SUB_FONT_SIZE * sy))), fonts_dir=fonts_dir)

    # 1. Hook lines at top center (crisp vector text, 1px dark drop shadow, zero blur).
    hook_rgba = _hex_to_rgba(hook_color, 255)
    hook_box = layout.hook_box
    cur_y = hook_box.y0 * ss + 8.0 * sy
    for line in hook_lines:
        line_w = float(f_hook.getlength(line))
        lx = ((hook_box.x0 + hook_box.x1) * 0.5) * ss - line_w * 0.5
        draw.text((lx + 1.5 * ss, cur_y + 1.5 * ss), line, font=f_hook, fill=palette.shadow_rgba)
        draw.text((lx, cur_y), line, font=f_hook, fill=hook_rgba)
        cur_y += (HOOK_FONT_SIZE * 1.18 + HOOK_LINE_GAP) * sy

    # 2. Tracked star/planet marker dots, anti-aliased leader lines, and tabular labels.
    dot_fill = _hex_to_rgba(palette.dot_fill, 255)
    dot_ring = _hex_to_rgba(palette.dot_ring, 240)
    white_rgba = _hex_to_rgba(palette.label_white, 255)
    gold_rgba = _hex_to_rgba(palette.value_gold, 255)

    for lbl in layout.labels:
        a_mul = max(0.0, min(1.0, float(lbl.alpha)))
        if a_mul <= 0.01:
            continue
        alpha_255 = int(round(255 * a_mul))

        au, av = lbl.anchor_u * ss, lbl.anchor_v * ss
        eu, ev = lbl.elbow_xy[0] * ss, lbl.elbow_xy[1] * ss
        tu, tv = lbl.attach_xy[0] * ss, lbl.attach_xy[1] * ss

        line_col = (
            palette.leader_rgba[0],
            palette.leader_rgba[1],
            palette.leader_rgba[2],
            int(round(palette.leader_rgba[3] * a_mul)),
        )
        draw.line([(au, av), (eu, ev), (tu, tv)], fill=line_col, width=max(1, int(round(1.6 * ss))))

        # Marker dot centered on exact projected 3D coordinate.
        r_outer = 5.2 * sx
        r_inner = 3.2 * sx
        draw.ellipse(
            [au - r_outer, av - r_outer, au + r_outer, av + r_outer],
            fill=(dot_ring[0], dot_ring[1], dot_ring[2], int(round(dot_ring[3] * a_mul))),
        )
        draw.ellipse(
            [au - r_inner, av - r_inner, au + r_inner, av + r_inner],
            fill=(dot_fill[0], dot_fill[1], dot_fill[2], alpha_255),
        )

        # Subtle dark backing pill behind label text for clean contrast over bright spiral arms.
        bx0, by0, bx1, by1 = lbl.box.x0 * ss, lbl.box.y0 * ss, lbl.box.x1 * ss, lbl.box.y1 * ss
        pill_col = (
            palette.pill_rgba[0],
            palette.pill_rgba[1],
            palette.pill_rgba[2],
            int(round(palette.pill_rgba[3] * a_mul)),
        )
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=6.0 * ss, fill=pill_col)

        tx = bx0 + LABEL_PAD_X * sx
        ty = by0 + LABEL_PAD_Y * sy
        name_w = float(f_name.getlength(lbl.text))
        # Fix 11: the drop shadow fades with the label (a_mul), like every
        # other element; an unscaled shadow painted at 82% opacity on the
        # first frame of a fade-in.
        shadow_col = (
            palette.shadow_rgba[0],
            palette.shadow_rgba[1],
            palette.shadow_rgba[2],
            int(round(palette.shadow_rgba[3] * a_mul)),
        )
        draw.text((tx + ss, ty + ss), lbl.text, font=f_name, fill=shadow_col)
        draw.text(
            (tx, ty),
            lbl.text,
            font=f_name,
            fill=(white_rgba[0], white_rgba[1], white_rgba[2], alpha_255),
        )

        vx = tx + name_w + LABEL_COL_GAP * sx
        draw_tabular_text(draw, (vx + ss, ty + ss), lbl.value_text, f_val, shadow_col)
        draw_tabular_text(
            draw,
            (vx, ty),
            lbl.value_text,
            f_val,
            (gold_rgba[0], gold_rgba[1], gold_rgba[2], alpha_255),
        )

    # 3. Bottom Star Clock readout (tabular numerals + rate label).
    cbox = layout.clock_box
    cx0, cy0, cx1, cy1 = cbox.x0 * ss, cbox.y0 * ss, cbox.x1 * ss, cbox.y1 * ss
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=8.0 * ss, fill=palette.pill_rgba)
    clk_cx = (cx0 + cx1) * 0.5
    w_main = measure_tabular_width(f_clk_main, clock_text)
    mx = clk_cx - w_main * 0.5
    my = cy0 + CLOCK_PAD_Y * sy
    draw_tabular_text(draw, (mx + 1.5 * ss, my + 1.5 * ss), clock_text, f_clk_main, palette.shadow_rgba)
    draw_tabular_text(draw, (mx, my), clock_text, f_clk_main, white_rgba)

    if rate_label:
        cyan_rgba = _hex_to_rgba(palette.clock_cyan, 255)
        w_sub = measure_tabular_width(f_clk_sub, rate_label)
        sub_x = clk_cx - w_sub * 0.5
        sub_y = my + (CLOCK_MAIN_FONT_SIZE * 1.15 + CLOCK_LINE_GAP) * sy
        draw_tabular_text(draw, (sub_x + ss, sub_y + ss), rate_label, f_clk_sub, palette.shadow_rgba)
        draw_tabular_text(draw, (sub_x, sub_y), rate_label, f_clk_sub, cyan_rgba)

    # 4. Unified 2x declarative/template data cards (Option 5A Play fonts + tabular digits).
    cards = getattr(layout, "cards", ()) or ()
    if cards:
        from hud_overlay.cards import draw_card_2x

        for card in cards:
            draw_card_2x(
                canvas=canvas,
                draw=draw,
                card=card,
                ss=ss,
                width=width,
                height=height,
                theme=palette,
                fonts_dir=fonts_dir,
            )

    if ss > 1:
        return canvas.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return canvas


_LIBPNG_CACHE: Any = ...


def _load_libpng() -> Any:
    """Load libpng16 in-process (Fix 13), or return None when unavailable."""
    global _LIBPNG_CACHE
    if _LIBPNG_CACHE is not ...:
        return _LIBPNG_CACHE
    import ctypes

    lib = None
    for candidate in (
        "/opt/homebrew/lib/libpng16.dylib",
        "/usr/local/lib/libpng16.dylib",
        "libpng16.dylib",
        "libpng16.so.16",
        "libpng16.so",
    ):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    if lib is not None:
        from ctypes import c_char_p, c_int, c_uint32, c_void_p

        try:
            lib.png_get_libpng_ver.argtypes = [c_void_p]
            lib.png_get_libpng_ver.restype = c_char_p
            lib.png_create_read_struct.argtypes = [c_char_p, c_void_p, c_void_p, c_void_p]
            lib.png_create_read_struct.restype = c_void_p
            lib.png_create_info_struct.argtypes = [c_void_p]
            lib.png_create_info_struct.restype = c_void_p
            lib.png_init_io.argtypes = [c_void_p, c_void_p]
            lib.png_read_info.argtypes = [c_void_p, c_void_p]
            lib.png_read_end.argtypes = [c_void_p, c_void_p]
            lib.png_get_IHDR.argtypes = [
                c_void_p, c_void_p,
                ctypes.POINTER(c_uint32), ctypes.POINTER(c_uint32),
                ctypes.POINTER(c_int), ctypes.POINTER(c_int),
                c_void_p, c_void_p, c_void_p,
            ]
            lib.png_get_IHDR.restype = c_int
            lib.png_read_row.argtypes = [c_void_p, c_void_p, c_void_p]
            lib.png_destroy_read_struct.argtypes = [
                ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p)
            ]
        except AttributeError:
            lib = None
    _LIBPNG_CACHE = lib
    return lib


def _read_png16_inprocess(p: Path) -> np.ndarray | None:
    """Decode a 16-bit RGB/RGBA PNG in-process via libpng; None on any doubt.

    The file is fully validated in Python first (signature, IHDR shape, and a
    complete zlib decompress of IDAT with the exact expected length), so
    libpng only ever sees a well-formed non-interlaced stream. Any mismatch
    returns None and the caller falls back to the ffmpeg path.
    """
    import ctypes
    import zlib

    lib = _load_libpng()
    if lib is None:
        return None
    try:
        data = p.read_bytes()
        if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        pos = 8
        idat = bytearray()
        ihdr: tuple[int, int, int, int, int] | None = None
        while pos + 12 <= len(data):
            ln = struct.unpack(">I", data[pos : pos + 4])[0]
            typ = data[pos + 4 : pos + 8]
            chunk = data[pos + 8 : pos + 8 + ln]
            if len(chunk) < ln:
                return None
            if typ == b"IHDR":
                w, h, bd, ct, _comp, _filt, inter = struct.unpack(">IIBBBBB", chunk)
                ihdr = (w, h, bd, ct, inter)
            elif typ == b"IDAT":
                idat.extend(chunk)
            elif typ == b"IEND":
                break
            pos += 12 + ln
        if ihdr is None:
            return None
        width, height, bit_depth, color_type, interlace = ihdr
        if bit_depth != 16 or color_type not in (2, 6) or interlace != 0:
            return None
        channels = 3 if color_type == 2 else 4
        raw = zlib.decompress(bytes(idat))
        if len(raw) != height * (1 + width * channels * 2):
            return None

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib") if sys.platform == "darwin" else ctypes.CDLL("libc.so.6")
        libc.fopen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        libc.fopen.restype = ctypes.c_void_p
        libc.fclose.argtypes = [ctypes.c_void_p]
        ver = lib.png_get_libpng_ver(None)
        if not ver:
            return None
        png = lib.png_create_read_struct(ver, None, None, None)
        if not png:
            return None
        info = lib.png_create_info_struct(png)
        fp = libc.fopen(os.fsencode(str(p)), b"rb")
        if not info or not fp:
            if fp:
                libc.fclose(fp)
            return None
        try:
            lib.png_init_io(png, fp)
            lib.png_read_info(png, info)
            w = ctypes.c_uint32()
            h = ctypes.c_uint32()
            bd = ctypes.c_int()
            ct = ctypes.c_int()
            lib.png_get_IHDR(png, info, ctypes.byref(w), ctypes.byref(h),
                             ctypes.byref(bd), ctypes.byref(ct), None, None, None)
            if (w.value, h.value, bd.value, ct.value) != (width, height, bit_depth, color_type):
                return None
            buf = np.zeros((height, width * channels * 2), dtype=np.uint8)
            for i in range(height):
                lib.png_read_row(png, buf.ctypes.data + i * buf.strides[0], None)
            lib.png_read_end(png, info)
        finally:
            p2 = ctypes.c_void_p(png)
            i2 = ctypes.c_void_p(info)
            e2 = ctypes.c_void_p(0)
            lib.png_destroy_read_struct(ctypes.byref(p2), ctypes.byref(i2), ctypes.byref(e2))
            libc.fclose(fp)
        arr = buf.view(">u2").reshape(height, width, channels)[:, :, :3]
        return arr.astype(np.float32) / 65535.0
    except Exception:
        return None


def read_png_float(path: Path | str) -> np.ndarray:
    """Read an 8-bit or 16-bit PNG frame into float32 RGB in [0.0, 1.0]."""
    p = Path(path)
    with p.open("rb") as fh:
        hdr = fh.read(26)
    if len(hdr) >= 26 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
        width, height, bit_depth, color_type = struct.unpack(">IIBB", hdr[16:26])
        if bit_depth == 16 and color_type in (2, 6):
            # Fix 13: in-process libpng decode first; the per-frame ffmpeg
            # subprocess spawn is only a fallback now.
            arr = _read_png16_inprocess(p)
            if arr is not None:
                return arr
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(p),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb48le",
                    "-",
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) == width * height * 6:
                arr16 = np.frombuffer(proc.stdout, dtype="<u2").reshape(height, width, 3)
                return arr16.astype(np.float32) / 65535.0
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def composite_hud_over_3d(
    frame_3d_path: Path | str,
    hud_image: Image.Image,
    out_path: Path | str,
    dither: bool = True,
    dither_seed: int | None = None,
    grade: dict | None = None,
) -> Path:
    """Alpha-composite a rendered 2D HUD image over a 16-bit/8-bit 3D frame with TPDF dithering.

    grade (look.grade_*) applies to the 3D base in float before
    the HUD blends, same contract as the five-card path, so the
    legacy and no-HUD paths grade identically. Saturation 0 is
    honoured (explicit None checks, no `or` defaults).
    """
    src_path = Path(frame_3d_path)
    base_f = read_png_float(src_path)
    if grade:
        from blender_kit.render_polish import apply_final_grade

        def _g(name: str, default: float) -> float:
            value = grade.get(name)
            return float(default) if value is None else float(value)

        base_f = apply_final_grade(
            base_f,
            shadow_lift=_g("shadow_lift", 0.0),
            gamma=_g("gamma", 1.0),
            gain=_g("gain", 1.0),
            saturation=_g("saturation", 1.0))
    h, w, _ = base_f.shape
    if hud_image.size != (w, h):
        raise ValueError(f"HUD size {hud_image.size} does not match 3D frame size {(w, h)}")

    hud_f = np.asarray(hud_image.convert("RGBA"), dtype=np.float32) / 255.0
    hud_rgb = hud_f[..., :3]
    hud_a = hud_f[..., 3:4]
    out_f = hud_rgb * hud_a + base_f * (1.0 - hud_a)

    if dither:
        if dither_seed is None:
            digest = hashlib.blake2b(src_path.name.encode("utf-8"), digest_size=8).digest()
            seed_val = int.from_bytes(digest, "little")
        else:
            seed_val = int(dither_seed)
        rng = np.random.default_rng(seed_val)
        # Triangular PDF dither (+-1 LSB in 8-bit) prevents dark-glow Mach banding.
        noise = (rng.random(out_f.shape, dtype=np.float32) + rng.random(out_f.shape, dtype=np.float32) - 1.0) / 255.0
        out_f = out_f + noise

    out_u8 = np.clip(np.round(out_f * 255.0), 0.0, 255.0).astype(np.uint8)
    composed = Image.fromarray(out_u8, mode="RGB")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    composed.save(dest, format="PNG")
    return dest
