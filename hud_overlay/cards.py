"""Unified 2x-supersampled declarative data cards (Option 5A: Play Bold & Play Regular)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hud_overlay.draw_hud import (
    HudTheme,
    draw_tabular_text,
    load_play_font,
    measure_tabular_width,
)
from hud_overlay.safe_zones import (
    CLOCK_BAND_Y,
    HOOK_BAND_Y,
    LABEL_BAND_Y,
    LEFT_X,
    RIGHT_X_LOWER,
    RIGHT_X_UPPER,
    BBox,
    clamp_box_to_safe_zone,
)

# Card typography metrics at 1x (1080x1920), strictly Play Bold + Play Regular (Option 5A).
CARD_HEADER_FONT_SIZE = 21
CARD_ROW_FONT_SIZE = 25
CARD_NOTE_FONT_SIZE = 21
CARD_PAD_X = 18.0
CARD_PAD_TOP = 14.0
CARD_PAD_BOT = 12.0
CARD_HEADER_H = 30.0
CARD_ROW_H = 37.0
CARD_NOTE_H = 30.0

# Name card metrics (matches hud_overlay.name_cards at 1x, drawn at 2x in main worker pool).
NAME_CARD_SIZE = 92
NAME_CARD_TOP = 192.0
NAME_CARD_MASS_SIZE = 38
NAME_CARD_MASS_TOP = 306.0
NAME_CARD_MASS_TRACKING = 7.0
NAME_CARD_FADE_S = 0.45


@dataclass(frozen=True)
class ResolvedCard:
    """One resolved 2D data card or name card on a single frame."""

    card_id: str
    preset: str
    header: str
    rows: list[tuple[str, str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    box: BBox = field(default_factory=lambda: BBox(64.0, 356.0, 566.0, 520.0, kind="card", label_id="card"))
    alpha: float = 1.0
    subtitle: str = ""
    width_px: float = 520.0


def _hex_rgba(hex_str: str, alpha_255: int = 255) -> tuple[int, int, int, int]:
    cleaned = hex_str.strip().lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        int(max(0, min(255, alpha_255))),
    )


def _cosine_fade(t_sec: float, t_start: float, t_end: float | None, fade_sec: float) -> float:
    if t_sec < t_start:
        return 0.0
    if t_end is not None and t_sec >= t_end:
        return 0.0
    if fade_sec <= 1e-6:
        return 1.0
    a_in = 1.0 if t_start <= 0.0 else min(1.0, (t_sec - t_start) / fade_sec)
    a_out = 1.0 if t_end is None else min(1.0, (t_end - t_sec) / fade_sec)
    u = max(0.0, min(1.0, min(a_in, a_out)))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def measure_card_box(
    card_id: str,
    preset: str,
    header: str,
    rows: Sequence[tuple[str, str, str]],
    notes: Sequence[str],
    anchor: str = "top_left",
    x0: float | None = None,
    y0: float | None = None,
    width_px: float = 520.0,
    width: int = 1080,
    height: int = 1920,
    fonts_dir: Path | str | None = None,
    subtitle: str = "",
) -> BBox:
    """Compute exact 1x safe-zone-clamped BBox for a card."""
    sx = float(width) / 1080.0
    sy = float(height) / 1920.0

    if preset == "name_card":
        cx = float(width) * 0.5
        f_name = load_play_font("bold", max(16, int(round(NAME_CARD_SIZE * sy))), fonts_dir=fonts_dir)
        nw = float(f_name.getlength(header))
        sw = 0.0
        if subtitle:
            f_sub = load_play_font("regular", max(12, int(round(NAME_CARD_MASS_SIZE * sy))), fonts_dir=fonts_dir)
            sw = float(f_sub.getlength(subtitle)) + NAME_CARD_MASS_TRACKING * sx * max(0, len(subtitle) - 1)
        box_w = min(max(nw, sw) + 40.0 * sx, (RIGHT_X_UPPER - LEFT_X) * sx)
        top_y = NAME_CARD_TOP * sy
        bot_y = (NAME_CARD_MASS_TOP + NAME_CARD_MASS_SIZE * 1.25) * sy if subtitle else (NAME_CARD_TOP + NAME_CARD_SIZE * 1.2) * sy
        return clamp_box_to_safe_zone(
            BBox(cx - box_w * 0.5, top_y, cx + box_w * 0.5, bot_y, kind="card", label_id=card_id),
            width=width,
            height=height,
        )

    f_hdr = load_play_font("bold", max(10, int(round(CARD_HEADER_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_row = load_play_font("regular", max(10, int(round(CARD_ROW_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_note = load_play_font("regular", max(10, int(round(CARD_NOTE_FONT_SIZE * sy))), fonts_dir=fonts_dir)

    min_w = float(f_hdr.getlength(header)) + 2.0 * CARD_PAD_X * sx if header else 120.0 * sx
    for lbl, val, _col in rows:
        rw = float(f_row.getlength(lbl)) + (measure_tabular_width(f_row, val) if val else 0.0) + (2.0 * CARD_PAD_X + 24.0) * sx
        min_w = max(min_w, rw)
    for note in notes:
        min_w = max(min_w, float(f_note.getlength(note)) + 2.0 * CARD_PAD_X * sx)

    box_w = max(float(width_px) * sx, min_w)
    max_w = (RIGHT_X_UPPER - LEFT_X) * sx
    if anchor in ("bottom_left", "bottom_center") or (y0 is not None and y0 * sy > 920.0 * sy):
        max_w = (RIGHT_X_LOWER - LEFT_X) * sx
    box_w = min(box_w, max_w)

    hdr_block = (CARD_HEADER_H + 4.0) * sy if header else 0.0
    row_block = CARD_ROW_H * sy * len(rows)
    note_block = (6.0 + CARD_NOTE_H * len(notes)) * sy if notes else 0.0
    box_h = CARD_PAD_TOP * sy + hdr_block + row_block + note_block + CARD_PAD_BOT * sy

    if anchor == "custom" and x0 is not None and y0 is not None:
        bx0, by0 = float(x0) * sx, float(y0) * sy
    elif anchor == "top_center":
        bx0 = (float(width) - box_w) * 0.5
        by0 = (HOOK_BAND_Y[1] + 20.0) * sy
    elif anchor == "top_right":
        bx0 = RIGHT_X_UPPER * sx - box_w
        by0 = (HOOK_BAND_Y[1] + 20.0) * sy
    elif anchor == "bottom_left":
        bx0 = LEFT_X * sx
        by0 = (CLOCK_BAND_Y[0] - 16.0) * sy - box_h
    elif anchor == "bottom_center":
        bx0 = min(float(width) * 0.5, RIGHT_X_LOWER * sx - box_w * 0.5) - box_w * 0.5
        by0 = (CLOCK_BAND_Y[0] - 16.0) * sy - box_h
    else:  # top_left (standard Brief 45 left safe-zone panel position)
        bx0 = LEFT_X * sx
        by0 = (LABEL_BAND_Y[0] + 4.0) * sy

    return clamp_box_to_safe_zone(
        BBox(bx0, by0, bx0 + box_w, by0 + box_h, kind="card", label_id=card_id),
        width=width,
        height=height,
    )


def draw_card_2x(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    card: ResolvedCard,
    ss: int = 2,
    width: int = 1080,
    height: int = 1920,
    theme: HudTheme | None = None,
    fonts_dir: Path | str | None = None,
) -> None:
    """Draw one ResolvedCard directly onto the 2x supersampled RGBA HUD canvas."""
    a_mul = max(0.0, min(1.0, float(card.alpha)))
    if a_mul <= 0.004:
        return
    palette = theme or HudTheme()
    sx = (float(width) / 1080.0) * ss
    sy = (float(height) / 1920.0) * ss
    a255 = int(round(255 * a_mul))
    shadow = (
        palette.shadow_rgba[0],
        palette.shadow_rgba[1],
        palette.shadow_rgba[2],
        int(round(palette.shadow_rgba[3] * a_mul)),
    )

    if card.preset == "name_card":
        cx = float(width) * ss * 0.5
        f_name = load_play_font("bold", max(16, int(round(NAME_CARD_SIZE * sy))), fonts_dir=fonts_dir)
        f_mass = load_play_font("regular", max(12, int(round(NAME_CARD_MASS_SIZE * sy))), fonts_dir=fonts_dir)
        name_fill = (245, 248, 250, a255)
        mass_fill = (155, 232, 255, a255)
        glow_fill = (0, 229, 255, int(round(220 * a_mul)))

        glow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer, "RGBA")
        nb = gd.textbbox((0, 0), card.header, font=f_name)
        nw = nb[2] - nb[0]
        gd.text((cx - nw * 0.5 - nb[0], NAME_CARD_TOP * sy), card.header, font=f_name, fill=glow_fill)
        if card.subtitle:
            widths = [float(f_mass.getlength(ch)) for ch in card.subtitle]
            trk = NAME_CARD_MASS_TRACKING * sx
            tot = sum(widths) + trk * max(0, len(card.subtitle) - 1)
            mx = cx - tot * 0.5
            for ch, w in zip(card.subtitle, widths):
                gd.text((mx, NAME_CARD_MASS_TOP * sy), ch, font=f_mass, fill=glow_fill)
                mx += w + trk
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(5 * ss))
        canvas.alpha_composite(glow_layer)
        # Re-draw crisp foreground over glow
        draw.text((cx - nw * 0.5 - nb[0], NAME_CARD_TOP * sy), card.header, font=f_name, fill=name_fill)
        if card.subtitle:
            widths = [float(f_mass.getlength(ch)) for ch in card.subtitle]
            trk = NAME_CARD_MASS_TRACKING * sx
            tot = sum(widths) + trk * max(0, len(card.subtitle) - 1)
            mx = cx - tot * 0.5
            for ch, w in zip(card.subtitle, widths):
                draw.text((mx, NAME_CARD_MASS_TOP * sy), ch, font=f_mass, fill=mass_fill)
                mx += w + trk
        return

    bx0, by0, bx1, by1 = card.box.x0 * ss, card.box.y0 * ss, card.box.x1 * ss, card.box.y1 * ss
    pill_alpha = int(round(228 * a_mul)) if card.preset != "comparison_pill" else int(round(196 * a_mul))
    pill_col = (8, 12, 20, pill_alpha)
    radius = (14.0 if card.preset == "comparison_pill" else 10.0) * ss
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=radius, fill=pill_col)
    if card.preset == "stopwatch":
        # Subtle cyan border accent on stopwatch cards
        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=radius,
            outline=(76, 201, 240, int(round(115 * a_mul))),
            width=max(1, int(round(1.5 * ss))),
        )

    f_hdr = load_play_font("bold", max(10, int(round(CARD_HEADER_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_row = load_play_font("regular", max(10, int(round(CARD_ROW_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_state = load_play_font("bold", max(10, int(round(CARD_ROW_FONT_SIZE * sy))), fonts_dir=fonts_dir)
    f_note = load_play_font("regular", max(10, int(round(CARD_NOTE_FONT_SIZE * sy))), fonts_dir=fonts_dir)

    mint = _hex_rgba(palette.hook_mint, a255)
    white = _hex_rgba(palette.label_white, a255)

    y = by0 + CARD_PAD_TOP * sy
    pad_x = CARD_PAD_X * sx
    if card.header:
        draw.text((bx0 + pad_x + ss, y + ss), card.header, font=f_hdr, fill=shadow)
        draw.text((bx0 + pad_x, y), card.header, font=f_hdr, fill=mint)
        y += (CARD_HEADER_H + 4.0) * sy

    for lbl, val, val_hex in card.rows:
        is_state = (not val) or lbl.strip().lower() == "apparent motion"
        if not val:
            state_col = _hex_rgba(val_hex, a255)
            draw.text((bx0 + pad_x + ss, y + ss), lbl, font=f_state, fill=shadow)
            draw.text((bx0 + pad_x, y), lbl, font=f_state, fill=state_col)
        else:
            draw.text((bx0 + pad_x + ss, y + ss), lbl, font=f_row, fill=shadow)
            draw.text((bx0 + pad_x, y), lbl, font=f_row, fill=white)
            v_font = f_state if is_state else f_row
            val_col = _hex_rgba(val_hex, a255)
            vw = measure_tabular_width(v_font, val)
            vx = bx1 - pad_x - vw
            draw_tabular_text(draw, (vx + ss, y + ss), val, v_font, shadow)
            draw_tabular_text(draw, (vx, y), val, v_font, val_col)
        y += CARD_ROW_H * sy

    if card.notes:
        y += 6.0 * sy
        for note in card.notes:
            draw.text((bx0 + pad_x + ss, y + ss), note, font=f_note, fill=shadow)
            draw.text((bx0 + pad_x, y), note, font=f_note, fill=white)
            y += CARD_NOTE_H * sy


def _eval_truth_row(row_spec: Any, truth: Any, frame_idx: int) -> str:
    if row_spec.value is not None:
        return str(row_spec.value)
    if row_spec.truth_key and truth is not None and row_spec.truth_key in truth.files:
        arr = truth[row_spec.truth_key]
        if arr.ndim == 0:
            val = arr.item()
        elif arr.ndim == 1:
            idx = max(0, min(len(arr) - 1, int(frame_idx))) if row_spec.index is None else int(row_spec.index)
            val = arr[idx]
        else:
            f_idx = max(0, min(arr.shape[0] - 1, int(frame_idx)))
            c_idx = int(row_spec.index or 0)
            val = arr[f_idx, c_idx]
        if isinstance(val, (str, bytes, np.str_, np.bytes_)):
            formatted = str(val)
        else:
            formatted = row_spec.fmt.format(float(val))
        return f"{formatted} {row_spec.unit}".strip() if row_spec.unit else formatted
    return ""


def _truth_value_at(truth: Any, key: str | None, frame_idx: int,
                    index: int | None = None) -> Any:
    """Raw per-frame truth value for a counter/unit key, or None.

    Mirrors hud_overlay.five_cards.frame_truth array semantics
    (dotted keys fall back to the last segment, counter_index picks
    the column) so Gate B2 geometry resolves the same counter text
    composite renders from frame_truth.
    """
    if not key or truth is None:
        return None
    name = key if key in truth.files else str(key).rsplit(".", 1)[-1]
    if name not in truth.files:
        return None
    arr = truth[name]
    if arr.ndim == 0:
        val = arr.item()
    elif arr.ndim == 1:
        val = arr[max(0, min(len(arr) - 1, int(frame_idx)))]
    else:
        f_idx = max(0, min(arr.shape[0] - 1, int(frame_idx)))
        c_idx = 0 if index is None else int(index)
        if c_idx < 0 or c_idx >= arr.shape[1]:
            raise ValueError(
                f"counter_index {c_idx} out of range for truth array {key!r}")
        val = arr[f_idx, c_idx]
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", "replace")
    if isinstance(val, (str, np.str_)):
        return str(val)
    return float(val)


def _resolve_declarative_cards(
    spec: Any,
    truth: Any,
    n_frames: int,
    width: int,
    height: int,
    fonts_dir: Path | str | None,
) -> list[list[ResolvedCard]]:
    per_frame: list[list[ResolvedCard]] = [[] for _ in range(n_frames)]
    fps = float(getattr(spec, "fps", 30))

    five_cards = getattr(spec.hud, "format", "legacy") == "five_cards_v1"
    duration_sec = float(getattr(spec, "duration_sec", 0.0) or (n_frames / fps))
    for card_index, card_spec in enumerate(
            getattr(spec.hud, "cards", []) or []):
        for f_idx in range(n_frames):
            t_sec = f_idx / fps
            if five_cards:
                from hud_overlay.five_cards import card_alpha

                alpha = card_alpha(card_spec.model_dump(), t_sec, duration_sec)
            else:
                alpha = _cosine_fade(t_sec, card_spec.t_start_sec, card_spec.t_end_sec, card_spec.fade_sec)
            if alpha <= 0.004:
                continue

            _headline = getattr(card_spec, "headline", "") or ""
            header = " ".join(_headline) if isinstance(_headline, (list, tuple)) else (_headline or card_spec.header)
            row_specs = list(card_spec.rows)
            notes = list(card_spec.notes)
            width_px = float(card_spec.width_px)

            for st in card_spec.stages:
                if t_sec >= st.t_start_sec and (st.t_end_sec is None or t_sec < st.t_end_sec):
                    if st.header:
                        header = st.header
                    if st.rows:
                        row_specs = list(st.rows)
                    if st.notes:
                        notes = list(st.notes)
                    if st.width_px is not None:
                        width_px = float(st.width_px)

            rows = [
                (r.label, _eval_truth_row(r, truth, f_idx), r.color)
                for r in row_specs
            ]
            if five_cards:
                # Gate B2 must measure the box composite actually draws:
                # shared five_cards geometry, unclamped.
                from hud_overlay.five_cards import resolved_card_box

                card_dict = card_spec.model_dump()
                truth_dict = {
                    r.truth_key: _eval_truth_row(r, truth, f_idx)
                    for r in row_specs if getattr(r, "truth_key", None)
                }
                # Counter truth too: composite passes full frame_truth
                # to card_box, and a live counter adds 78px to a hook
                # card. Without this B2 measured Voyager Card 1 ending
                # at y400 while render draws to y478, so B2 could pass
                # a pin sitting in the counter band (Spark re-review).
                for key_name in ("counter_key", "truth_key",
                                 "counter_unit_key"):
                    key = card_dict.get(key_name)
                    if not key:
                        continue
                    index = (card_dict.get("counter_index")
                             if key_name != "counter_unit_key" else None)
                    value = _truth_value_at(truth, key, f_idx, index)
                    if value is not None:
                        truth_dict[key] = value
                # Sparkline host growth included: B2 measures the
                # grown pill composite draws, not the text-only box.
                box = BBox(
                    *resolved_card_box(
                        card_dict, truth_dict, size=(width, height),
                        sparkline=getattr(spec.hud, "sparkline", None),
                        card_index=card_index),
                    kind="card", label_id=card_spec.id,
                )
                per_frame[f_idx].append(
                    ResolvedCard(
                        card_id=card_spec.id, preset=card_spec.preset,
                        header=header, rows=rows, notes=notes, box=box,
                        alpha=alpha, width_px=width_px,
                    )
                )
                continue
            box = measure_card_box(
                card_id=card_spec.id,
                preset=card_spec.preset,
                header=header,
                rows=rows,
                notes=notes,
                anchor=card_spec.anchor,
                x0=card_spec.x0,
                y0=card_spec.y0,
                width_px=width_px,
                width=width,
                height=height,
                fonts_dir=fonts_dir,
            )
            per_frame[f_idx].append(
                ResolvedCard(
                    card_id=card_spec.id,
                    preset=card_spec.preset,
                    header=header,
                    rows=rows,
                    notes=notes,
                    box=box,
                    alpha=alpha,
                    width_px=width_px,
                )
            )

    if getattr(spec.hud, "name_cards", False) and getattr(spec.subjects, "ladder", None):
        from hud_overlay import name_cards as nc

        windows = nc.card_windows(spec)
        for f_idx in range(n_frames):
            window, alpha = nc.active_window(windows, f_idx / fps)
            if window is None or alpha <= 0.004:
                continue
            box = measure_card_box(
                card_id=f"name_card_{window['name']}",
                preset="name_card",
                header=window["name"],
                rows=(),
                notes=(),
                subtitle=window["mass"],
                width=width,
                height=height,
                fonts_dir=fonts_dir,
            )
            per_frame[f_idx].append(
                ResolvedCard(
                    card_id=f"name_card_{window['name']}",
                    preset="name_card",
                    header=window["name"],
                    subtitle=window["mass"],
                    box=box,
                    alpha=float(alpha),
                )
            )
    return per_frame


# Legacy v1 card builders live in hud_overlay/legacy_v1_cards.py
# (Rig v3 Phase 7 split, Dec 15, 2026). Re-exported here so
# existing imports keep working bit-identically.
from hud_overlay.legacy_v1_cards import (  # noqa: E402,F401
    _build_legacy_card_fn,
    _fmt_mass_compact,
    _fmt_year_era,
)

def _inject_corotating_badge_cards(
    per_frame: list[list[ResolvedCard]],
    spec: Any,
    truth: Any,
    n_frames: int,
    width: int,
    height: int,
    fonts_dir: Path | str | None,
) -> None:
    """Auto-inject Option 2B co-rotating HUD badge whenever spec.frame.kind == 'corotating'."""
    frame_cfg = getattr(spec, "frame", None)
    if frame_cfg is None or getattr(frame_cfg, "kind", "inertial") != "corotating":
        return

    badge_str = (getattr(frame_cfg, "badge_text", None) or "").strip()
    if not badge_str:
        sec = str(getattr(frame_cfg, "secondary", "Earth")).strip().upper() or "BODY"
        badge_str = f"FRAME: {sec} CO-ROTATING"

    fps = float(getattr(spec, "fps", 30))
    blend_start = getattr(frame_cfg, "blend_start_sec", None)
    blend_arr = truth["frame_blend"].astype(np.float64) if (truth is not None and "frame_blend" in truth.files) else None

    cand_boxes = [
        measure_card_box(
            card_id="frame_corotating_badge",
            preset="comparison_pill",
            header=badge_str,
            rows=(),
            notes=(),
            anchor=anch,
            width_px=260.0,
            width=width,
            height=height,
            fonts_dir=fonts_dir,
        )
        for anch in ("top_right", "bottom_left", "bottom_center")
    ]
    base_box = cand_boxes[0]

    for f_idx in range(n_frames):
        if any(c.card_id == "frame_corotating_badge" for c in per_frame[f_idx]):
            continue
        if blend_arr is not None and f_idx < len(blend_arr):
            w = float(blend_arr[f_idx])
            if w <= 0.01:
                continue
            alpha = min(1.0, w / 0.15) if w < 0.15 else 1.0
        else:
            t_sec = f_idx / fps
            if blend_start is not None and t_sec < float(blend_start) - 1e-9:
                continue
            alpha = 1.0

        chosen_box = None
        for cbox in cand_boxes:
            if not any(cbox.intersects(other.box, margin=16.0) for other in per_frame[f_idx]):
                chosen_box = cbox
                break
        if chosen_box is None:
            max_y1 = max((c.box.y1 for c in per_frame[f_idx]), default=base_box.y0)
            chosen_box = clamp_box_to_safe_zone(
                BBox(
                    base_box.x0,
                    max_y1 + 16.0,
                    base_box.x1,
                    max_y1 + 16.0 + base_box.height,
                    kind="card",
                    label_id="frame_corotating_badge",
                ),
                width=width,
                height=height,
            )

        per_frame[f_idx].append(
            ResolvedCard(
                card_id="frame_corotating_badge",
                preset="comparison_pill",
                header=badge_str,
                rows=[],
                notes=[],
                box=chosen_box,
                alpha=float(alpha),
                width_px=chosen_box.width,
            )
        )


def resolve_cards_for_sequence(
    spec: Any,
    truth_npz_path: Path | str | None,
    n_frames: int,
    width: int = 1080,
    height: int = 1920,
    fonts_dir: Path | str | None = None,
) -> list[list[ResolvedCard]]:
    """Resolve declarative hud.cards, name_cards, legacy Brief 45 panels, and Option 2B badges."""
    truth = np.load(Path(truth_npz_path), allow_pickle=False) if truth_npz_path is not None and Path(truth_npz_path).exists() else None
    try:
        per_frame = _resolve_declarative_cards(spec, truth, n_frames, width, height, fonts_dir)
        # If no declarative table cards were declared on hud.cards, translate legacy Brief 45 template panels.
        has_declarative_table = any(
            getattr(c, "preset", "table") != "name_card"
            for c in (getattr(spec.hud, "cards", []) or [])
        )
        template = str(getattr(spec, "template", ""))
        if not has_declarative_table and truth is not None and getattr(spec.hud, "mode", "full") != "none":
            legacy_fn = _build_legacy_card_fn(template, spec, truth)
            if legacy_fn is not None:
                fps = float(getattr(spec, "fps", 30))
                cached: dict[tuple[str, tuple[Any, ...]], BBox] = {}
                for f_idx in range(n_frames):
                    header, rows, notes, width_px = legacy_fn(f_idx, f_idx / fps)
                    key = (header, tuple((r[0], len(r[1])) for r in rows), len(notes), width_px)
                    box = cached.get(key)
                    if box is None:
                        box = measure_card_box(
                            card_id=f"{template}_card",
                            preset="table",
                            header=header,
                            rows=rows,
                            notes=notes,
                            anchor="top_left",
                            width_px=width_px,
                            width=width,
                            height=height,
                            fonts_dir=fonts_dir,
                        )
                        cached[key] = box
                    per_frame[f_idx].append(
                        ResolvedCard(
                            card_id=f"{template}_card",
                            preset="table",
                            header=header,
                            rows=rows,
                            notes=notes,
                            box=box,
                            alpha=1.0,
                            width_px=width_px,
                        )
                    )
        _inject_corotating_badge_cards(per_frame, spec, truth, n_frames, width, height, fonts_dir)
        return per_frame
    finally:
        if truth is not None:
            truth.close()


resolve_effective_cards = resolve_cards_for_sequence
