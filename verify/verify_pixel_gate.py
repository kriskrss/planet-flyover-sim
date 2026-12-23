"""Gate C2: encoded-pixel checks on a rendered master (Rig v6 Phase 1).

Checks frame count, duration, and resolution against expectations,
the black-frame and whiteout fractions of sampled frames, native-
resolution 2D Mach banding outside the active card box and the
other HUD pill boxes (static mission/Lissajous slots plus the
tracked label/home-pin pills at that frame), and WCAG contrast
inside each active card box at that card midpoint.

Rig v6 repairs two v5 depth checks that measured the wrong thing
(Carbon plan 2.4, measured Dec 15, 2026): the 1D row-mean banding
metric ran on a 270x480 downscale and failed 100% of dark-space
masters (Cassini 0.1942, Europa 0.2651 against a 0.02 ceiling), and
card contrast sampled the top 35% of frame and returned null on
100% of five-card films because beat cards sit at the bottom.
Uses ffprobe/ffmpeg when available; reports what it cannot measure
instead of passing silently.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image


def _ffprobe(path: Path) -> dict | None:
    if not shutil.which("ffprobe"):
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries",
         "stream=width,height,nb_read_frames,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        return None
    data = json.loads(out.stdout)
    stream = (data.get("streams") or [{}])[0]
    fps = 0.0
    rate = stream.get("r_frame_rate") or "0/1"
    try:
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except ValueError:
        pass
    return {
        "width": stream.get("width"), "height": stream.get("height"),
        "frames": int(stream["nb_read_frames"]) if stream.get("nb_read_frames") else None,
        "duration_sec": float(data.get("format", {}).get("duration") or 0) or None,
        "fps": fps or None,
    }


def _sample_luma(path: Path, at_sec: float) -> tuple[float, float] | None:
    """(black fraction, whiteout fraction) of one decoded frame."""
    if not shutil.which("ffmpeg"):
        return None
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at_sec), "-i", str(path),
         "-frames:v", "1", "-vf", "scale=270:480", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True, timeout=120)
    data = out.stdout
    if not data:
        return None
    black = sum(1 for b in data if b <= 8) / len(data)
    white = sum(1 for b in data if b >= 250) / len(data)
    return black, white


# Rig v6 Phase 1 depth floors (Carbon plan 2.4).
MIN_CARD_CONTRAST = 4.5   # WCAG AA, inside each active card box
MAX_BANDING = 0.02        # iso-terrace ceiling share, native res
# The ceiling is a hard gate, not a target (Spark review Dec 16,
# 2026: a provisional 0.60 hard ceiling passed a 0.55 staircase).
# Calibration measured Dec 16, 2026, decoded native-res:
# quantized staircase 0.78..0.81. Moving synthetic dark glow at
# crf 16 aq: +-2 LSB dither 0.45..0.47 and the real Cassini
# master 0.1179, both above ceiling, because x264 temporally
# smooths weak dither into terraces (static-frame calibration
# missed this). +-4 LSB white dither plus psy-rd=1.5,0.15 fixed
# the glow (0.0005..0.0011) but not near-flat panning sky: the
# Dec 16 Mac rebuild still failed planets-at-moon-distance
# 0.0493, ton618-kerr 0.0326 and same-stars recut 0.0354, and
# synthetic panning near-flat gradients with disc/stars scored
# 0.028..0.124 at white +-4 / crf 16. Encode contract revised
# same day (hud_overlay.composite): two-scale sky grain (half
# white TPDF, half 4px correlated TPDF) at +-5 in those specs,
# crf 15, aq-strength 1.00; synthetic worst 0.0011. Ceiling
# unchanged. A caller passing a stricter max_banding gets that
# stricter value enforced as an error.
HARD_BANDING = MAX_BANDING
MIN_SSIM = 0.85
BANDING_SAMPLE_US = (0.0, 0.25, 0.50, 0.85)


def _apply_pixel_depth(path, duration, samples, metrics, errors, warnings,
                        preview_path, min_contrast, max_banding, min_ssim,
                        cards=None, truth=None, width=1080, height=1920,
                        sparkline=None, hud_exclude_boxes=(),
                        label_exclude_boxes=None, has_cards=True,
                        text_boxes=None, text_sample_sec=0.0,
                        text_boxes_by_u=None):
    """Contrast, banding, and SSIM depth checks (Rig v6 Phase 1; Rig v8 W1.3/W1.4).

    With spec cards: WCAG contrast >= 4.5 inside every active card
    box at its midpoint, Mach banding at native resolution outside
    the active card box, worst card/frame reported. When has_cards is
    False (card-free minimal_narrated_v1 reels), legacy top-band card
    contrast is skipped in favour of borderless text contrast on the
    rendered text boxes (when supplied), while native-res Mach banding
    samples Frame 0 plus multiple u positions (BANDING_SAMPLE_US).
    Without cards and has_cards=True (legacy masters, unit fixtures) the
    old top-band contrast floor 3.0 applies and banding samples
    BANDING_SAMPLE_US including Frame 0.
    """
    metrics["depth"] = pixel_depth_metrics(
        path, duration or 0, preview_path, cards=cards, truth=truth,
        width=width, height=height, sparkline=sparkline,
        hud_exclude_boxes=hud_exclude_boxes,
        label_exclude_boxes=label_exclude_boxes,
        has_cards=has_cards, text_boxes=text_boxes,
        text_sample_sec=text_sample_sec,
        text_boxes_by_u=text_boxes_by_u)
    depth = metrics["depth"]
    mc = (MIN_CARD_CONTRAST if (cards or depth.get("contrast_source") == "borderless_text_wcag") else 3.0) \
        if min_contrast is None else min_contrast
    mb = MAX_BANDING if max_banding is None else max_banding
    ms = MIN_SSIM if min_ssim is None else min_ssim
    if cards:
        for row in depth.get("card_contrast") or []:
            if row["contrast"] is None:
                errors.append(
                    f"card {row['card']} contrast unmeasurable at "
                    f"{row['at_sec']:.2f}s (no text ink in card box?)")
            elif row["contrast"] < mc:
                errors.append(
                    f"card {row['card']} contrast {row['contrast']:.2f} "
                    f"below WCAG floor {mc} at {row['at_sec']:.2f}s")
        if not depth.get("card_contrast"):
            errors.append(
                "card contrast unmeasurable: no decoded "
                "card-midpoint frames (ffmpeg missing or master "
                "unreadable); the gate does not pass what it "
                "cannot measure")
    elif not has_cards:
        if depth.get("contrast_source") == "borderless_text_wcag":
            if depth.get("contrast") is not None and depth["contrast"] < mc:
                errors.append(
                    f"borderless text contrast {depth['contrast']:.2f} "
                    f"below WCAG floor {mc}"
                )
    elif depth.get("contrast") is not None and depth["contrast"] < mc:
        errors.append(f"card contrast {depth['contrast']:.2f} below floor {mc}")
    elif depth.get("contrast") is None:
        warnings.append(
            "legacy contrast unmeasurable: no card ink in the "
            "top band of the decoded mid frame")
    # Banding: hard ceiling, caller-stricter value enforced,
    # unmeasurable states named instead of passed silently. Clean flat dark
    # skies (tiles==0 with flat_tiles>0) PASS as clean sky (Carbon P1-6);
    # threshold scales with actual frame area h*w instead of hardcoded 1080*1920.
    ceiling = min(mb, HARD_BANDING)
    band_frames = depth.get("banding_frames") or []
    default_frame_px = float(int(width) * int(height))
    if depth.get("banding") is not None:
        if depth["banding"] > ceiling:
            errors.append(
                f"Mach banding {depth['banding']:.4f} above hard "
                f"ceiling {ceiling} (native-res iso-terrace share; "
                "check adaptive float32 gradient dither before rgb24, "
                "look.dither_amplitude_lsb, and the encode contract)")
        else:
            depth["banding_status"] = "pass"
    elif not band_frames:
        depth["banding_status"] = "unmeasurable"
        errors.append(
            "Mach banding unmeasurable: no decoded frames to "
            "measure (ffmpeg missing or master unreadable)")
    else:
        flat_n = sum(int(f.get("flat_tiles") or 0) for f in band_frames)
        steep_n = sum(int(f.get("steep_tiles") or 0) for f in band_frames)
        dark_unexplained = any(
            float(f.get("dark_total_px") or 0)
            > 0.40 * float(f.get("frame_px") or default_frame_px)
            and int(f.get("flat_tiles") or 0) == 0
            and int(f.get("steep_tiles") or 0) == 0
            for f in band_frames
        )
        if dark_unexplained:
            depth["banding_status"] = "unscored_error"
            errors.append(
                "Mach banding unscored on a dark-sky film: no "
                "qualifying, flat, or steep tiles despite >40% dark "
                "pixels; the gate does not pass what it cannot measure")
        else:
            depth["banding_status"] = "pass_clean_sky"
            warnings.append(
                "Mach banding not scored (PASS clean sky): decoded frames "
                f"carry no qualifying dark-gradient tiles ({flat_n} flat "
                f"tiles, {steep_n} steep-gradient tiles); nothing smooth "
                "to terrace")
    if preview_path and depth.get("ssim") is not None and depth["ssim"] < ms:
        errors.append(f"SSIM {depth['ssim']:.3f} below floor {ms}")
    if not preview_path:
        warnings.append(
            "SSIM not run: no preview_comp frame; run make preview "
            "before build for the SSIM depth check")
    if preview_path and depth.get("ssim") is None:
        errors.append(
            "SSIM unavailable: preview frame not comparable "
            f"({preview_path}); re-run make preview")


def _frame_gray(path: Path, at_sec: float, w: int = 270, h: int = 480):
    """Decoded gray frame as a float array in [0, 1], or None."""
    import subprocess as _sp

    import numpy as _np

    if not shutil.which("ffmpeg"):
        return None
    out = _sp.run(
        ["ffmpeg", "-v", "error", "-ss", str(at_sec), "-i", str(path),
         "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True, timeout=120)
    if len(out.stdout) != w * h:
        return None
    return _np.frombuffer(out.stdout, dtype=_np.uint8).reshape(h, w).astype(float) / 255.0


def _ssim(a, b) -> float:
    """Global SSIM between two same-shape gray arrays in [0, 1]."""
    import numpy as _np

    a = _np.asarray(a, dtype=float)
    b = _np.asarray(b, dtype=float)
    if a.shape != b.shape:
        b = _np.array(Image.fromarray((b * 255).astype("uint8")).resize(
            (a.shape[1], a.shape[0]))) / 255.0
    mu_a, mu_b = float(a.mean()), float(b.mean())
    va, vb = float(a.var()), float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2))
                 / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def _frame_gray_native(path: Path, at_sec: float, w: int, h: int):
    """Decoded BT.709 gray frame at native resolution, uint8 HxW, or None.

    No downscale: the v5 270x480 sampling averaged dither away and
    manufactured banding steps that were not in the master.
    Decodes via native rgb24 -> BT.709 luma (matching visual_bar_v7 PNG ->
    _as_luma) instead of ffmpeg -pix_fmt gray, because swscale applies
    automatic error-diffusion dithering during 10-bit yuv420p10le -> gray
    decode that would otherwise mask real I-frame quantization terraces.
    """
    import numpy as _np
    from verify.verify_visual_craft import _as_luma

    if not shutil.which("ffmpeg"):
        return None
    w_i, h_i = int(w), int(h)
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at_sec), "-i", str(path),
         "-frames:v", "1", "-vf", f"scale={w_i}:{h_i}:sws_dither=none",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=120)
    if len(out.stdout) != w_i * h_i * 3:
        return None
    rgb = _np.frombuffer(out.stdout, dtype=_np.uint8).reshape(h_i, w_i, 3)
    return _as_luma(rgb)


def mach_banding_score(luma, exclude_boxes=()) -> dict:
    """Native-res 2D Mach-band (iso-terrace) score for one frame.

    luma is a uint8 HxW array. Dark smooth regions (luma 4..72,
    outside exclude_boxes card rectangles and bright star cores)
    are split into 64x64 tiles. A tile qualifies when it is mostly
    dark band and its 4x4 block means carry a real gradient
    (range 2..32 LSB). Score = share of dark-band pixels in
    qualifying tiles that sit in a flat 5x5 iso-terrace interior
    (all 25 neighbours equal).

    Tile qualification reads block means, not per-pixel texture:
    the old laplacian texture filter excluded every tile of a
    properly dithered gradient (house two-scale grain at +-5 LSB
    scored tiles=0, score None, and the gate warned instead of
    measuring) and every tile of a staircase under a dense
    starfield, so both passed blind. Block means average dither
    and star cores away and keep the underlying gradient: a
    dithered gradient qualifies and scores near 0 because flat
    5x5 interiors vanish, a staircase under stars qualifies and
    scores high because terraces survive between the stars.

    Why not Carbon's literal 1D plateau-run form: measured on
    synthetic radial glows, horizontal/vertical constant-run share
    scores a TPDF-dithered gradient 0.62 (slow gradients repeat
    values by chance), worse than the staircase at 0.51. The 2D
    terrace-interior form separates cleanly on the same fixtures:
    quantized staircase 0.68..0.92, TPDF-dithered 0.0003, flat
    background excluded by the gradient-range tile filter. Ceiling
    stays Carbon's 0.02 (unbanded target < 0.008, banded > 0.06).
    Terraces narrower than 5 px (steep gradients) do not count;
    their steps sit at higher spatial frequency and read as texture.

    Returns score (None when no tile qualifies), tiles, dark_px
    in qualifying tiles, dark_total_px, and the non-qualifying
    tile counts by reason (flat_tiles, steep_tiles) so the gate
    can tell a flat field from an unmeasured gradient. worst_tile
    names the qualifying tile with the highest terrace share
    (x, y, score, dark_px, hit_px, span_lsb): a one-tile failure
    (probes-saturn-cassini card5, 0.0569, tiles=1, Dec 16 2026)
    is undiagnosable without knowing which tile drove it.
    """
    import numpy as _np

    a = _np.asarray(luma, dtype=_np.uint8)
    empty = {"score": None, "tiles": 0, "dark_px": 0,
             "dark_total_px": 0, "flat_tiles": 0, "steep_tiles": 0,
             "frame_px": 0, "worst_tile": None}
    if a.ndim != 2 or a.size == 0:
        return empty
    h, w = a.shape
    excluded = _np.zeros(a.shape, dtype=bool)
    for box in exclude_boxes or ():
        x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])),
                          int(min(w, box[2])), int(min(h, box[3])))
        if x1 > x0 and y1 > y0:
            excluded[y0:y1, x0:x1] = True
    dark = (a >= 4) & (a <= 72) & ~excluded
    # Flat 5x5 terrace interiors.
    padded = _np.pad(a, 2, mode="edge")
    flat5 = _np.ones(a.shape, dtype=bool)
    for dy in range(5):
        for dx in range(5):
            flat5 &= padded[dy:dy + h, dx:dx + w] == a
    tile = 64
    hit = 0
    total = 0
    tiles = 0
    flat_tiles = 0
    steep_tiles = 0
    worst_tile = None
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            t_dark = dark[ty:ty + tile, tx:tx + tile]
            if t_dark.size == 0 or t_dark.mean() < 0.6:
                continue
            block = a[ty:ty + tile, tx:tx + tile].astype(_np.float64)
            bh, bw = block.shape[0] // 4 * 4, block.shape[1] // 4 * 4
            if bh == 0 or bw == 0:
                continue
            means = block[:bh, :bw].reshape(
                bh // 4, 4, bw // 4, 4).mean(axis=(1, 3))
            # Gradient range over block means whose block is fully
            # dark band, so a bright core does not fake a gradient.
            dark_block = t_dark[:bh, :bw].reshape(
                bh // 4, 4, bw // 4, 4).mean(axis=(1, 3)) >= 0.999
            if not dark_block.any():
                continue
            vals = means[dark_block]
            span = float(vals.max() - vals.min())
            if span < 2.0:
                flat_tiles += 1
                continue  # flat field, nothing to terrace
            if span > 32.0:
                steep_tiles += 1
                continue  # hard edge / steep gradient, steps < 5px
            tiles += 1
            t_total = int(t_dark.sum())
            t_hit = int(flat5[ty:ty + tile, tx:tx + tile][t_dark].sum())
            total += t_total
            hit += t_hit
            t_score = t_hit / t_total if t_total else 0.0
            if worst_tile is None or t_score > worst_tile["score"]:
                worst_tile = {"x": int(tx), "y": int(ty),
                              "score": round(t_score, 4),
                              "dark_px": t_total, "hit_px": t_hit,
                              "span_lsb": round(span, 2)}
    result = {"tiles": tiles, "dark_px": total,
              "dark_total_px": int(dark.sum()),
              "flat_tiles": flat_tiles, "steep_tiles": steep_tiles,
              "frame_px": int(h * w),
              "worst_tile": worst_tile}
    if total == 0:
        return {"score": None, **result}
    return {"score": round(hit / total, 4), **result}


def preview_banding_luma(frame_rgb, seed: int = 0,
                         amplitude_lsb: float = 1.5):
    """Luma of a preview_comp frame as the master encode will ship it.

    Preview PNGs are deliberately undithered (golden/SSIM stability;
    dither is an encode-step operation in hud_overlay.composite),
    so measuring Mach banding on the raw preview PNG scores the
    quantization the master never ships. Apply the same
    tpdf_dither_rgb24 the encoder applies, seeded by frame index,
    then take BT.709 luma. Master-extracted frames are already
    dithered and encoded; measure those as-is.
    """
    import numpy as _np
    from hud_overlay.composite import tpdf_dither_rgb24

    rgb = _np.asarray(frame_rgb)
    dithered = tpdf_dither_rgb24(
        rgb.astype(_np.float32) / 255.0, seed=int(seed),
        amplitude_lsb=float(amplitude_lsb))
    return _np.round(
        dithered[..., 0] * 0.2126 + dithered[..., 1] * 0.7152
        + dithered[..., 2] * 0.0722).astype(_np.uint8)


def _srgb_to_linear(v255):
    import numpy as _np

    c = _np.asarray(v255, dtype=float) / 255.0
    return _np.where(c <= 0.04045, c / 12.92,
                     ((c + 0.055) / 1.055) ** 2.4)


def card_contrast_ratio(luma_crop) -> dict:
    """WCAG contrast inside one card box crop (uint8 gray).

    Ratio of 98th to 15th percentile relative luminance. Carbon
    specified 92nd percentile; measured on rendered Voyager cards,
    beat-card text covers about 3% of the box, so P92 lands on pill
    background and returns 1.0 on every beat card. P98 sits on text
    ink only when bright pixels cover at least 2% of the box, and
    it stops being text ink when bright scene fills the box: over
    20% bright pixels P98 reads the planet or glow behind the pill
    and a dim card passes on scene brightness. Outside the 2-20%
    bright band contrast is None (unmeasurable, an upstream
    error), never a pass. P15 sits on pill background.
    """
    import numpy as _np

    crop = _np.asarray(luma_crop, dtype=float)
    if crop.size == 0:
        return {"contrast": None, "bright_frac": 0.0}
    bright_frac = float((crop > 180).mean())
    if bright_frac > 0.20 or bright_frac <= 0.0:
        return {"contrast": None, "bright_frac": round(bright_frac, 4)}
    lum = _srgb_to_linear(crop)
    # Adaptive ink percentile: short cards carry 0.3-2% ink, so
    # P98 reads pill background. Sample the middle of the ink.
    hi = float(_np.percentile(
        lum, min(99.5, max(90.0, 100.0 - 50.0 * bright_frac))))
    lo = float(_np.percentile(lum, 15))
    return {"contrast": round((hi + 0.05) / (lo + 0.05), 3),
            "bright_frac": round(bright_frac, 4)}


def pixel_depth_metrics(path: Path, duration_sec: float,
                        preview_path: str | None = None,
                        cards=None, truth=None,
                        width: int = 1080, height: int = 1920,
                        sparkline=None, hud_exclude_boxes=(),
                        label_exclude_boxes=None,
                        has_cards: bool = True,
                        text_boxes=None,
                        text_sample_sec: float = 0.0,
                        text_boxes_by_u=None) -> dict:
    """Measured contrast, banding, and SSIM for sampled frames.

    With five-card spec cards: each card is decoded at its temporal
    midpoint at native resolution; WCAG contrast is measured inside
    five_cards.card_box for that card, and Mach banding outside that
    box, the static HUD boxes, and that frame's label/home-pin pill
    boxes (label_exclude_boxes: mapping card index -> boxes, from
    hud_boxes.label_pin_boxes_by_frame). A label pill is a flat
    dark fill; a tile straddling it qualifies as a dark gradient
    and its flat interior scores as terrace, so leaving it in
    measures HUD, not scene (probes-saturn-cassini card5 0.0569,
    tiles=1, Dec 16 2026; synthetic pill tile 0.06..0.10 under
    every grain/encode variant at the +-4 LSB cap). Reported
    contrast is the worst card, banding the worst frame. Without
    cards: legacy top-band contrast (labelled) and native-res
    banding on the mid frame. SSIM compares the mid master frame
    against the preview frame when preview_path names a single
    full-frame image.
    """
    import numpy as _np

    dur = float(duration_sec or 0)
    result = {"contrast": None, "banding": None, "ssim": None,
              "card_contrast": [], "banding_frames": [],
              "contrast_source": None}
    if not dur:
        return result
    if cards:
        from hud_overlay.five_cards import card_window_u, resolved_card_box

        result["contrast_source"] = "card_boxes_wcag"
        worst_band = None
        for index, card in enumerate(cards):
            u0, u1 = card_window_u(card)
            at_sec = (u0 + u1) / 2.0 * dur
            frame = _frame_gray_native(path, at_sec, width, height)
            if frame is None:
                continue
            # Resolved box: counter growth and sparkline host
            # growth included, so a truncated box never scores
            # card-pill background as scene banding (Voyager
            # 0.0354, tiles inside the real card).
            box = resolved_card_box(
                card, truth or {}, size=(width, height),
                sparkline=sparkline, card_index=index)
            x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
            x1, y1 = int(min(width, box[2])), int(min(height, box[3]))
            got = card_contrast_ratio(frame[y0:y1, x0:x1])
            result["card_contrast"].append({
                "card": index + 1, "at_sec": round(at_sec, 3),
                "box": [round(float(v), 1) for v in box], **got})
            label_boxes = []
            if label_exclude_boxes:
                label_boxes = list(
                    label_exclude_boxes.get(index) or ())
            # hud_exclude_boxes: mapping card index -> boxes drawn
            # at that card midpoint, or a flat iterable for legacy
            # callers. Drawn-at-time matters: the Lissajous panel
            # fades in late and the phrase pill moves per card.
            hud_at = (list(hud_exclude_boxes.get(index) or ())
                      if isinstance(hud_exclude_boxes, dict)
                      else list(hud_exclude_boxes or ()))
            band = mach_banding_score(
                frame, exclude_boxes=[box, *hud_at,
                                      *label_boxes])
            result["banding_frames"].append(
                {"card": index + 1, "at_sec": round(at_sec, 3),
                 "label_exclude_boxes": len(label_boxes), **band})
            if band["score"] is not None:
                worst_band = band["score"] if worst_band is None \
                    else max(worst_band, band["score"])
        measured = [r["contrast"] for r in result["card_contrast"]
                    if r["contrast"] is not None]
        result["contrast"] = min(measured) if measured else None
        result["banding"] = worst_band
    elif not has_cards:
        # Card-free minimal_narrated_v1 reel: do not score dark sky as
        # legacy_top_band card contrast. Measure borderless text contrast on
        # the text boxes themselves when supplied; native banding samples
        # Frame 0 plus multiple u positions honestly.
        if text_boxes:
            from hud_overlay.minimal_narrated import borderless_text_contrast

            result["contrast_source"] = "borderless_text_wcag"
            text_frame = _frame_gray_native(path, float(text_sample_sec), width, height)
            if text_frame is not None:
                tc = borderless_text_contrast(text_frame, list(text_boxes))
                result["contrast"] = tc["contrast"]
                result["text_contrast_boxes"] = tc["boxes"]
        else:
            result["contrast_source"] = "card_free_opt_out"
        worst_band = None
        for u_val in BANDING_SAMPLE_US:
            at_sec = 0.0 if u_val <= 0.0 else min(dur * u_val, max(0.0, dur - 0.05))
            native = _frame_gray_native(path, at_sec, width, height)
            if native is None:
                continue
            excl = list(hud_exclude_boxes or ())
            if text_boxes_by_u and u_val in text_boxes_by_u:
                excl.extend(text_boxes_by_u[u_val] or ())
            elif text_boxes:
                excl.extend(text_boxes)
            band = mach_banding_score(native, exclude_boxes=excl)
            result["banding_frames"].append(
                {"card": None, "u": u_val, "at_sec": round(at_sec, 3), **band})
            if band["score"] is not None:
                worst_band = band["score"] if worst_band is None \
                    else max(worst_band, band["score"])
        result["banding"] = worst_band
    elif hud_exclude_boxes and not isinstance(hud_exclude_boxes, dict):
        # Stacked infographic: nine row boxes drawn all film. WCAG
        # contrast inside each row pill, banding outside all rows across
        # Frame 0 + multiple u.
        result["contrast_source"] = "stacked_row_boxes_wcag"
        mid_native = _frame_gray_native(path, dur * 0.5, width, height)
        if mid_native is not None:
            for index, box in enumerate(hud_exclude_boxes):
                x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
                x1 = int(min(width, box[2]))
                y1 = int(min(height, box[3]))
                got = card_contrast_ratio(mid_native[y0:y1, x0:x1])
                result["card_contrast"].append({
                    "card": index + 1, "at_sec": round(dur * 0.5, 3),
                    "box": [round(float(v), 1) for v in box], **got})
            measured = [r["contrast"] for r in result["card_contrast"]
                        if r["contrast"] is not None]
            result["contrast"] = min(measured) if measured else None
        worst_band = None
        for u_val in BANDING_SAMPLE_US:
            at_sec = 0.0 if u_val <= 0.0 else min(dur * u_val, max(0.0, dur - 0.05))
            native = (mid_native if abs(u_val - 0.50) < 1e-6 and mid_native is not None
                      else _frame_gray_native(path, at_sec, width, height))
            if native is None:
                continue
            band = mach_banding_score(
                native, exclude_boxes=list(hud_exclude_boxes))
            result["banding_frames"].append(
                {"card": None, "u": u_val, "at_sec": round(at_sec, 3), **band})
            if band["score"] is not None:
                worst_band = band["score"] if worst_band is None \
                    else max(worst_band, band["score"])
        result["banding"] = worst_band
    else:
        result["contrast_source"] = "legacy_top_band"
        frame = _frame_gray(path, dur * 0.5)
        if frame is not None:
            card = frame[: max(10, int(frame.shape[0] * 0.35)), :]
            hi, lo = float(_np.percentile(card, 90)), float(_np.percentile(card, 10))
            # A flat band carries no card to measure.
            if hi - lo > 0.02:
                result["contrast"] = round((hi + 0.05) / (lo + 0.05), 3)
        worst_band = None
        for u_val in BANDING_SAMPLE_US:
            at_sec = 0.0 if u_val <= 0.0 else min(dur * u_val, max(0.0, dur - 0.05))
            native = _frame_gray_native(path, at_sec, width, height)
            if native is None:
                continue
            band = mach_banding_score(native)
            result["banding_frames"].append(
                {"card": None, "u": u_val, "at_sec": round(at_sec, 3), **band})
            if band["score"] is not None:
                worst_band = band["score"] if worst_band is None \
                    else max(worst_band, band["score"])
        result["banding"] = worst_band
    if preview_path and Path(preview_path).is_file():
        frame = _frame_gray(path, dur * 0.5)
        if frame is not None:
            try:
                prev = Image.open(preview_path).convert("L")
                prev_a = _np.asarray(prev, dtype=float) / 255.0
                # Only a full-frame preview compares; contact sheets skip.
                if abs(prev_a.shape[0] / max(prev_a.shape[1], 1)
                       - frame.shape[0] / frame.shape[1]) < 0.05:
                    result["ssim"] = round(_ssim(frame, prev_a), 4)
            except Exception:
                result["ssim"] = None
    return result


def verify_pixels(path: Path, expect_width: int = 1080,
                  expect_height: int = 1920,
                  expect_duration_sec: float | None = None,
                  expect_fps: float | None = None,
                  max_black_frac: float = 0.98,
                  max_white_frac: float = 0.16,
                  preview_path: str | None = None,
                  min_contrast: float | None = None,
                  max_banding: float | None = None,
                  min_ssim: float | None = None,
                  cards=None, truth=None, sparkline=None, hud_exclude_boxes=(),
                  label_exclude_boxes=None, has_cards: bool = True,
                  text_boxes=None, text_sample_sec: float = 0.0,
                  text_boxes_by_u=None) -> dict:
    errors, warnings, metrics = [], [], {}
    if not path.is_file():
        return {"passed": False, "errors": [f"missing file {path}"],
                "warnings": [], "metrics": {}}
    probe = _ffprobe(path)
    if probe is None:
        warnings.append("ffprobe unavailable: container checks skipped")
        metrics["probe"] = None
    else:
        metrics["probe"] = probe
        if (probe["width"], probe["height"]) != (expect_width, expect_height):
            errors.append(f"resolution {probe['width']}x{probe['height']} "
                          f"!= {expect_width}x{expect_height}")
        if expect_duration_sec and probe["duration_sec"]:
            if abs(probe["duration_sec"] - expect_duration_sec) > 0.5:
                errors.append(f"duration {probe['duration_sec']:.2f}s "
                              f"!= {expect_duration_sec}s")
        if expect_duration_sec and expect_fps and probe["frames"]:
            expect_frames = round(expect_duration_sec * expect_fps)
            if abs(probe["frames"] - expect_frames) > 2:
                errors.append(f"frame count {probe['frames']} != {expect_frames}")
    duration = (probe or {}).get("duration_sec") or expect_duration_sec or 0
    samples = []
    if duration:
        for frac in (0.05, 0.5, 0.95):
            got = _sample_luma(path, duration * frac)
            if got is not None:
                samples.append({"at_frac": frac, "black_frac": round(got[0], 4),
                                "white_frac": round(got[1], 4)})
    metrics["samples"] = samples
    if not samples:
        warnings.append("no decoded frame samples: pixel checks skipped")
    for s in samples:
        if s["black_frac"] > max_black_frac:
            errors.append(f"frame at {s['at_frac']} is {s['black_frac']:.1%} black")
        if s["white_frac"] > max_white_frac:
            errors.append(f"frame at {s['at_frac']} whiteout {s['white_frac']:.1%}")
    metrics["preview_path"] = preview_path
    # Pixel depth: native-res banding, per-card WCAG contrast, SSIM.
    _apply_pixel_depth(path, duration, samples, metrics, errors, warnings,
                         preview_path, min_contrast, max_banding, min_ssim,
                         cards=cards, truth=truth,
                         width=expect_width, height=expect_height,
                         sparkline=sparkline, hud_exclude_boxes=hud_exclude_boxes,
                         label_exclude_boxes=label_exclude_boxes,
                         has_cards=has_cards, text_boxes=text_boxes,
                         text_sample_sec=text_sample_sec,
                         text_boxes_by_u=text_boxes_by_u)
    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


def resolve_preview_frame(out_dir: Path, spec_path: Path | None,
                          duration: float | None, fps: float | None):
    """(preview_path, stale_reason) for the SSIM reference frame.

    The preview must carry a stamp whose spec hash matches the
    spec being verified. A preview from an older cut, or with no
    stamp at all, is stale: Voyager Dec 15 preview frames against
    the Dec 16 re-shot spec scored SSIM 0.7137 and failed a good
    master. Stale is an error naming the fix, never an SSIM input.
    """
    import hashlib

    comp_dir = Path(out_dir) / "preview_comp"
    if not comp_dir.is_dir():
        return None, None
    frames = sorted(comp_dir.glob("frame_*.png"))
    if not frames:
        return None, None
    report_path = comp_dir / "preview_report.json"
    if not report_path.exists():
        return None, ("preview frames have no stamp "
                      "(preview_report.json missing); re-run make "
                      "preview or make build so SSIM compares "
                      "against this cut")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, "preview stamp unreadable; re-run make preview"
    if report.get("stale"):
        return None, (f"preview stale: {report.get('reason')}; "
                      "re-run make preview")
    if spec_path is not None and Path(spec_path).exists():
        h = hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()
        if report.get("spec_sha256") != h:
            return None, ("preview spec hash does not match the "
                          "spec being verified (older cut); re-run "
                          "make preview or make build")
    if duration and fps:
        want = int(round(duration * fps * 0.5))

        def _idx(q):
            tail = q.stem.split("_")[-1]
            return int(tail) if tail.isdigit() else 10 ** 9

        cand = min(frames, key=lambda q: abs(_idx(q) - want))
        if abs(_idx(cand) - want) > max(30, int(duration * fps * 0.1)):
            return None, ("nearest preview frame is not near the "
                          "master mid frame; re-run make preview")
        return cand, None
    return frames[len(frames) // 2], None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master", type=Path)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--spec", type=Path, default=None,
                    help="optional spec.yaml for expected duration/fps")
    args = ap.parse_args(argv)
    duration, fps = args.duration, args.fps
    preview = None
    cards = None
    truth = None
    sparkline = None
    has_cards = True
    text_boxes = None
    text_boxes_by_u = None
    if args.spec is not None and args.spec.exists():
        import yaml

        raw = yaml.safe_load(args.spec.read_text(encoding="utf-8")) or {}
        if duration is None and raw.get("duration_sec"):
            duration = float(raw["duration_sec"])
        if fps is None and raw.get("fps"):
            fps = float(raw["fps"])
        # Five-card films: per-card contrast + banding exclusion
        # boxes come from the spec cards (Rig v6 Phase 1).
        hud = raw.get("hud") or {}
        has_cards = (
            str(hud.get("format") or "legacy") != "minimal_narrated_v1"
            and str(hud.get("mode") or "full") != "none"
        )
        # Omitted format with cards is five-card (visual craft
        # already treats it so); legacy degradation is not allowed.
        if hud.get("format") in (None, "five_cards_v1") and hud.get("cards"):
            cards = hud["cards"]
            sparkline = hud.get("sparkline")
            summary = args.master.parent / "truth_summary.json"
            if summary.exists():
                try:
                    truth = json.loads(summary.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    truth = None
        elif hud.get("format") == "minimal_narrated_v1":
            summary = args.master.parent / "truth_summary.json"
            if summary.exists():
                try:
                    truth = json.loads(summary.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    truth = None
            try:
                import numpy as _np
                from hud_overlay.minimal_narrated import (
                    minimal_frame_layout,
                    resolve_minimal_schedule,
                )
                from sim_core.spec_schema import load_spec as _load_spec

                _mspec = _load_spec(args.spec)
                _beats = None
                _bp = args.master.parent / "narration_beats.json"
                if _bp.is_file():
                    _beats = json.loads(_bp.read_text(encoding="utf-8"))
                _tarrs: dict = {}
                _tp = args.master.parent / "truth_frames.npz"
                if _tp.is_file():
                    with _np.load(_tp) as _z:
                        for _k in _z.files:
                            _a = _z[_k]
                            if _a.ndim >= 1 and _a.shape[0] > 0 and _a.dtype.kind in "fiu":
                                _tarrs[_k] = _a
                _dur_m = float(duration or _mspec.duration_sec)
                _fps_m = float(fps or _mspec.fps or 30.0)
                _n_frames_m = max(1, int(round(_dur_m * _fps_m)))
                _sched = resolve_minimal_schedule(
                    _mspec, beats_payload=_beats, duration_sec=_dur_m
                )
                text_boxes_by_u = {}
                for _u in BANDING_SAMPLE_US:
                    _fidx = min(_n_frames_m - 1, int(round(_u * (_n_frames_m - 1))))
                    _lay = minimal_frame_layout(
                        _mspec, _fidx / _fps_m, _fidx,
                        truth_summary=truth or {},
                        truth_arrays=_tarrs,
                        beats_payload=_beats,
                        schedule=_sched,
                        size=tuple(_mspec.resolution),
                    )
                    text_boxes_by_u[_u] = _lay.get("text_boxes") or []
                text_boxes = text_boxes_by_u.get(0.0) or None
            except Exception:
                text_boxes = None
                text_boxes_by_u = None
        out_dir = args.master.parent
        # SSIM needs a full preview frame at the master mid timestamp
        # from this cut (stamp spec hash must match), not the
        # contact sheet and not an older preview.
        preview, preview_stale = resolve_preview_frame(
            out_dir, args.spec, duration, fps)
    else:
        preview, preview_stale = None, None
    hud_boxes = ()
    label_boxes = None
    label_warning = None
    if args.spec is not None and args.spec.exists():
        try:
            from hud_overlay.five_cards import card_window_u
            from hud_overlay.hud_boxes import (
                drawn_hud_boxes_at, label_pin_boxes_by_frame)
            from sim_core.spec_schema import load_spec

            spec = load_spec(args.spec)
            phrases = []
            captions = args.spec.parent / "captions.json"
            if (str(getattr(spec, "mode", "")) == "narrated_sim"
                    and captions.exists()):
                from hud_overlay.phrase_captions import load_phrases

                phrases = load_phrases(captions)
            # HUD boxes drawn at each card midpoint, not the static
            # layout set: the Lissajous panel fades in at 25-32 s
            # on Jupiter and the phrase pill moves per card, so a
            # static set excludes undrawn scene (Spark closure
            # Dec 17, 2026).
            dur0 = float(duration or spec.duration_sec)
            if cards:
                hud_boxes = {}
                for index, card in enumerate(cards):
                    u0, u1 = card_window_u(card)
                    hud_boxes[index] = list(drawn_hud_boxes_at(
                        spec, (u0 + u1) / 2.0 * dur0,
                        phrases=phrases, truth=truth).values())
            else:
                hud_boxes = tuple(drawn_hud_boxes_at(
                    spec, dur0 / 2.0, phrases=phrases,
                    truth=truth).values())
            # Label/home-pin pill boxes at each card midpoint, from
            # the same placement sequence composite draws. Without
            # them a flat label pill scores as scene Mach banding
            # (Cassini card5 0.0569, tiles=1). Boxes are padded
            # 8px: summary truth can shift a card avoid box, and
            # with it a placement, by a few px against render.
            if cards:
                anchors_path = (args.master.parent
                                / "screen_anchors.json")
                labels_on = (
                    bool(getattr(spec.hud, "show_labels", True))
                    or bool((getattr(spec.hud, "home_pin", None)
                             or {}).get("enabled")))
                anchors = None
                frames = []
                if anchors_path.exists():
                    from blender_kit.project_2d import (
                        load_screen_anchors)

                    anchors = load_screen_anchors(anchors_path)
                    frames = anchors.get("frames", []) or []
                if frames:
                    by_frame = label_pin_boxes_by_frame(
                        spec, frames, truth=truth,
                        size=(int(anchors.get("width", 1080)),
                              int(anchors.get("height", 1920))),
                        phrases=phrases)
                    label_boxes = {}
                    dur = float(duration or spec.duration_sec)
                    rate = float(fps or spec.fps)
                    for index, card in enumerate(cards):
                        u0, u1 = card_window_u(card)
                        at_sec = (u0 + u1) / 2.0 * dur
                        f_idx = int(round(at_sec * rate))
                        # Past the anchors, composite draws no
                        # labels; clamping to the last frame would
                        # exclude scene the master actually shows.
                        if 0 <= f_idx < len(by_frame):
                            label_boxes[index] = [
                                (b[0] - 8.0, b[1] - 8.0,
                                 b[2] + 8.0, b[3] + 8.0)
                                for b in by_frame[f_idx]]
                        else:
                            label_boxes[index] = []
                            label_warning = (
                                "label/home-pin pill boxes not "
                                f"excluded from Mach banding at "
                                f"card {index + 1} midpoint: frame "
                                f"{f_idx} past screen_anchors.json "
                                f"({len(by_frame)} frames); a flat "
                                "label pill tile can score as "
                                "scene banding")
                elif labels_on:
                    label_warning = (
                        "label/home-pin pill boxes not excluded "
                        "from Mach banding: no screen_anchors.json "
                        "with frames beside the master; a flat "
                        "label pill tile can score as scene banding")
        except Exception as exc:
            print(json.dumps({"passed": False, "errors": [
                f"HUD box resolution failed: {exc}"]}, indent=2))
            return 1
    report = verify_pixels(args.master, expect_duration_sec=duration,
                           expect_fps=fps,
                           preview_path=str(preview) if preview else None,
                           cards=cards, truth=truth, sparkline=sparkline,
                           hud_exclude_boxes=hud_boxes,
                           label_exclude_boxes=label_boxes,
                           has_cards=has_cards, text_boxes=text_boxes,
                           text_sample_sec=0.0,
                           text_boxes_by_u=text_boxes_by_u)
    if label_warning:
        report["warnings"].append(label_warning)
    if preview_stale:
        report["errors"].append(f"SSIM reference stale: {preview_stale}")
        report["passed"] = False
    # Rig v7 Phase 1: the pixel gate is a build/verify gate, so a
    # visual_bar: v7 master must pass V1-V7 here as well as in
    # verify_visual_craft. Same resolver, same boxes, same metrics:
    # one bar, measured identically in preview and on the master.
    if args.spec is not None and args.spec.exists():
        import tempfile

        import yaml as _yaml

        _raw = _yaml.safe_load(args.spec.read_text(encoding="utf-8")) or {}
        if _raw.get("visual_bar") == "v7":
            from verify.verify_visual_craft import (
                build_v7_report, resolve_frames)

            with tempfile.TemporaryDirectory(prefix="pixel-v7-") as _tmp:
                try:
                    _resolved = resolve_frames(
                        out_dir=args.master.parent, spec_path=args.spec,
                        master=args.master, tmp_dir=_tmp)
                    _v7 = build_v7_report(_resolved, _tmp)
                except Exception as exc:
                    _v7 = {"passed": False, "warnings": [], "metrics": {},
                           "errors": [
                               "V1-V7 master check failed to run: "
                               f"{type(exc).__name__}: {exc}"]}
            report["metrics"]["visual_bar_v7"] = _v7["metrics"]
            report["errors"].extend(_v7["errors"])
            report["warnings"].extend(_v7["warnings"])
            report["passed"] = not report["errors"]
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
