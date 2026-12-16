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

    for card_spec in getattr(spec.hud, "cards", []) or []:
        for f_idx in range(n_frames):
            t_sec = f_idx / fps
            alpha = _cosine_fade(t_sec, card_spec.t_start_sec, card_spec.t_end_sec, card_spec.fade_sec)
            if alpha <= 0.004:
                continue

            header = card_spec.header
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


def _fmt_year_era(year: float) -> str:
    y = int(np.floor(float(year) + 0.5))
    return f"{y:,} CE" if y >= 1 else f"{1 - y:,} BCE"


def _fmt_mass_compact(m_msun: float) -> str:
    if m_msun >= 1.0e9:
        return f"{m_msun / 1.0e9:g} billion Suns"
    if m_msun >= 1.0e6:
        return f"{m_msun / 1.0e6:g} million Suns"
    return f"{m_msun:,.0f} Suns"


def _build_legacy_card_fn(template: str, spec: Any, truth: Any) -> Any:
    """Return a callable (f_idx, t_sec) -> tuple[header, rows, notes, width_px] or None."""
    dur = float(spec.duration_sec)
    end_start = dur - 5.0
    gold = "#FFD27D"
    coral = "#FF5964"

    if template == "nearest_neighbor":
        names = [str(n) for n in truth["planet_names"]]
        share = truth["share_pct_frame"].astype(np.float64)
        idxs = [names.index(p) for p in ("Mercury", "Venus", "Mars")]

        def _fn(f: int, _t: float):
            rows = [(p, f"{float(share[f, i]):.1f}%", gold) for p, i in zip(("Mercury", "Venus", "Mars"), idxs)]
            return "SHARE OF DAYS NEAREST TO EARTH", rows, ["Jupiter and the outer planets: 0 days"], 502.0
        return _fn

    if template == "barycenter":
        dist_r = truth["barycenter_dist_radii"].astype(np.float64)
        out = truth["barycenter_outside"].astype(bool)
        share = truth["share_outside_pct_frame"].astype(np.float64)

        def _fn(f: int, _t: float):
            st = ("OUTSIDE THE SUN", "", coral) if bool(out[f]) else ("INSIDE THE SUN", "", gold)
            rows = [("Distance", f"{float(dist_r[f]):.2f} solar radii", gold), st, ("Days outside so far", f"{float(share[f]):.1f}%", gold)]
            return "BARYCENTER DISTANCE FROM SUN CENTER", rows, [], 584.0
        return _fn

    if template == "moon_path":
        loops = truth["loops_frame"].astype(np.int64)
        waves = truth["waves_frame"].astype(np.int64)
        pull = float(truth["pull_ratio_mean"])
        notes = [f"The Sun pulls the Moon {pull:.1f} times", "as hard as the Earth does"]

        def _fn(f: int, _t: float):
            rows = [("Loops found", f"{int(loops[f])}", gold), ("Moon orbits so far", f"{int(waves[f])}", gold)]
            return "MOON'S PATH AROUND THE SUN", rows, notes, 536.0
        return _fn

    if template == "retrograde":
        backward = truth["apparent_backward_frame"].astype(bool)
        syn = float(truth["synodic_days"])
        ret = float(truth["marked_retro_days"])
        rev = int(truth["mars_helio_reversals"])
        t_yr_all = truth["t_yr"].astype(np.float64)
        rate_all = truth["rate_yr_per_sec"].astype(np.float64)
        span_days = float((t_yr_all[-1] - t_yr_all[0]) * 365.25 + rate_all[-1] / float(spec.fps) * 365.25)
        notes = ["In the true view, Mars ran backward", f"{rev} times in {span_days:.0f} days"]

        def _fn(f: int, _t: float):
            st = ("BACKWARD", coral) if bool(backward[f]) else ("FORWARD", gold)
            rows = [
                ("Apparent motion", st[0], st[1]),
                ("Opposition to opposition", f"{syn:.0f} days", gold),
                ("Station to station", f"{ret:.0f} days", gold),
            ]
            return "MARS AGAINST THE STARS", rows, notes, 584.0
        return _fn

    if template == "precession":
        sep = truth["sep_deg_frame"].astype(np.float64)
        snames = [str(n) for n in truth["star_names"]]
        c_yr = truth["closest_year"].astype(np.float64)
        c_sep = truth["closest_sep_deg"].astype(np.float64)
        period = float(truth["period_yr"])
        era = [(snames[i], f"{_fmt_year_era(float(c_yr[i]))}, {float(c_sep[i]):.2f} DEG", gold) for i in range(len(snames))]
        notes = ["The pole circles the north ecliptic pole", f"once every {period:,.0f} years."]

        def _fn(f: int, _t: float):
            ni = int(np.argmin(sep[f]))
            rows = [("Nearest the pole", f"{snames[ni]} {float(sep[f, ni]):.2f} DEG", gold)] + era
            return "THE NORTH STAR CHANGES", rows, notes, 492.0
        return _fn

    if template == "hypervelocity":
        speed = truth["star_speed_kms"].astype(np.float64)
        dist = truth["star_dist_kpc"].astype(np.float64)
        sname = str(truth["hvs_name"])
        fixed = [
            ("KICKED OUT", f"{abs(float(truth['kick_t_yr'])) / 1e6:.1f} MILLION YEARS AGO", gold),
            ("SPEED AT THE KICK", f"{float(truth['kick_speed_kms']):,.0f} KM/S", gold),
            ("SPEED TODAY", f"{float(truth['speed_now_kms']):,.0f} KM/S", gold),
            ("ESCAPE SPEED TODAY", f"{float(truth['escape_speed_now_kms']):,.0f} KM/S", gold),
        ]
        notes = [f"It beats escape speed by {float(truth['margin_kms']):,.0f} km/s.", "It does not come back."]

        def _fn(f: int, _t: float):
            rows = [("SPEED NOW", f"{float(speed[f]):,.0f} KM/S", gold), ("DISTANCE FROM CENTRE", f"{float(dist[f]):.1f} KPC", gold)] + fixed
            return f"{sname} IS LEAVING FOR GOOD", rows, notes, 536.0
        return _fn

    if template == "kepler_orbit":
        dist = truth["dist_au_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        period = float(truth["period_yr_measured"])
        peri = float(truth["pericenter_au"])
        peak_s = float(truth["peak_speed_kms"])
        peak_p = float(truth["peak_speed_pct_c"])
        share_2x = float(truth["share_within_2x_pct"])
        mass = float(truth["central_mass_msun"])
        mass_text = f"{mass / 1.0e6:.2f} million" if mass >= 1.0e6 else f"{mass:,.0f}"
        cal = "aphelion_speed_kms" in truth.files
        if cal:
            apo = float(truth["apocenter_au"])
            aph_s = float(truth["aphelion_speed_kms"])
            aph_d = str(truth["aphelion_date_text"])
            sb = float(truth["share_beyond_ref_pct"])
            np_yr = int(float(truth["next_perihelion_yr"]))
            pp_yr = int(float(truth["prev_perihelion_yr"]))

        def _fn(f: int, t: float):
            if cal and t >= end_start:
                return "HALLEY: THE FULL COUNT", [("Aphelion", f"{apo:.1f} AU", gold), ("Speed at aphelion", f"{aph_s:.2f} km/s", gold), ("Perihelion", f"{peri:.2f} AU", gold), ("Peak speed", f"{peak_s:.1f} km/s", gold)], [f"Last perihelion: {pp_yr}.", f"Next perihelion: {np_yr}."], 600.0
            if cal and t < 4.0:
                return "HALLEY: THE TURN", [("Turn", aph_d, gold), ("Distance", f"{apo:.1f} AU", gold), ("Speed", f"{aph_s:.2f} km/s", gold)], ["Its slowest point of the whole orbit.", "From here it falls back toward the Sun."], 584.0
            if cal:
                dn, sn = float(dist[f]), float(speed[f])
                return "HALLEY'S COMET", [("Distance from the Sun", f"{dn:.2f} AU" if dn < 10.0 else f"{dn:.1f} AU", gold), ("Speed", f"{sn:.2f} km/s" if sn < 10.0 else f"{sn:.1f} km/s", gold)], ["Neptune's orbit is the faint blue ring.", f"Halley spends {sb:.0f}% of its orbit beyond it."], 584.0
            if t >= end_start:
                return "S2: THE FULL COUNT", [("Orbit period", f"{period:.2f} years", gold), ("Pericenter", f"{peri:,.0f} AU", gold), ("Peak speed", f"{peak_s:,.0f} km/s", gold), ("Share of light speed", f"{peak_p:.2f}%", gold)], ["Time within twice the pericenter", f"distance: {share_2x:.1f}% of each orbit"], 600.0
            return "S2 AROUND THE EMPTY POINT", [("Distance from the point", f"{float(dist[f]):,.0f} AU", gold), ("Speed", f"{float(speed[f]):,.0f} km/s", gold)], ["Nothing shines at the marked point.", f"Its pull comes from {mass_text} solar masses."], 584.0
        return _fn

    if template == "seasons":
        names = [str(n) for n in truth["season_names"]]
        lengths = truth["quadrant_lengths_days"].astype(np.float64)
        quad = truth["quadrant_frame"].astype(np.int64)
        days_in = truth["days_in_quadrant_frame"].astype(np.float64)
        mkm = truth["dist_mkm_frame"].astype(np.float64)
        spd = truth["speed_kms_frame"].astype(np.float64)
        dates = [str(d) for d in truth["crossing_date_text"]]
        diff = float(truth["summer_minus_winter_days"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [(nm, f"{float(lengths[i]):.2f} days", gold) for i, nm in enumerate(names)]
                return "THE FOUR SEASONS, MEASURED", rows, [f"Northern winter runs {diff:.2f} days shorter", "than northern summer."], 620.0
            q = int(quad[f])
            notes = [f"This season began {dates[q]}."]
            if q > 0:
                notes.insert(0, f"{names[q - 1]} ended after {float(lengths[q - 1]):.2f} days.")
            rows = [
                ("Season", names[q], gold),
                ("Sun distance", f"{float(mkm[f]):.1f} million km", gold),
                ("Orbital speed", f"{float(spd[f]):.2f} km/s", gold),
                ("Days into the season", f"{float(days_in[f]):.1f}", gold),
            ]
            return f"EARTH AROUND THE SUN: {names[q].upper()}", rows, notes, 584.0
        return _fn

    if template == "venus_days":
        elapsed = truth["elapsed_days_frame"].astype(np.float64)
        solar = float(truth["solar_day_days"])
        orbit = float(truth["orbit_period_days"])
        spin = float(truth["spin_period_days"])
        solar_t = float(truth["solar_day_stamp_t_sec"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Solar noon to solar noon", f"{solar:.2f} days", gold),
                    ("One full orbit", f"{orbit:.2f} days", gold),
                    ("One star-to-star spin", f"{spin:.2f} days", gold),
                ]
                return "VENUS: THE FULL COUNT", rows, ["One spin outlasts one whole year.", "The Sun still comes back to noon first."], 620.0
            if t >= solar_t:
                notes = [f"Solar noon returned after {solar:.2f} days.", "The amber line always points at the Sun."]
            else:
                notes = ["The cyan arrow stays locked to one spot on Venus.", "The amber line always points at the Sun."]
            rows = [
                ("Days counted", f"{float(elapsed[f]):.2f}", gold),
                ("Solar noon", f"{solar:.2f} days", gold),
                ("One orbit", f"{orbit:.2f} days", gold),
                ("One spin", f"{spin:.2f} days", gold),
            ]
            return "VENUS: THREE DIFFERENT DAYS", rows, notes, 584.0
        return _fn

    if template == "uranus_daylight":
        lat = truth["subsolar_lat_frame"].astype(np.float64)
        north_lit = truth["north_daylight_frame"].astype(bool)
        days_in = truth["days_in_pole_state_frame"].astype(np.float64)
        mkm = truth["dist_mkm_frame"].astype(np.float64)
        spd = truth["speed_kms_frame"].astype(np.float64)
        period = float(truth["orbit_period_days"])
        tilt = float(truth["axial_tilt_orbit_deg"])
        lat_n = float(truth["subsolar_lat_north_deg"])
        lat_s = float(truth["subsolar_lat_south_deg"])
        south_yrs = float(truth["south_daylight_days"]) / 365.25
        north_yrs = float(truth["north_daylight_days"]) / 365.25
        spin_h = float(truth["sidereal_spin_days"]) * 24.0
        t_sol_s = float(truth["solstice_south_stamp_t_sec"])
        t_eq = float(truth["equinox_mid_stamp_t_sec"])
        t_sol_n = float(truth["solstice_north_stamp_t_sec"])
        d_sol_s = str(truth["solstice_south_date_text"])
        d_eq = str(truth["equinox_mid_date_text"])
        d_sol_n = str(truth["solstice_north_date_text"])

        def _pole_row(lit: bool, days: float) -> str:
            state = "DAYLIGHT" if lit else "DARKNESS"
            return f"{state} {max(float(days), 0.0) / 365.25:.2f} years"

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("One full orbit", f"{period:.2f} days", gold),
                    ("Axial tilt", f"{tilt:.2f} degrees", gold),
                    ("Sun farthest north", f"{lat_n:.2f} degrees", gold),
                    ("Sun farthest south", f"{lat_s:.2f} degrees", gold),
                    ("South pole daylight", f"{south_yrs:.2f} years", gold),
                    ("North pole daylight", f"{north_yrs:.2f} years", gold),
                ]
                return "URANUS: THE FULL COUNT", rows, ["Each pole gets about 42 years of day,", f"then 42 of night. One spin takes {spin_h:.2f} hours, backward."], 620.0
            if t >= t_sol_n:
                notes = [f"Northern summer solstice: {d_sol_n}.", "The north pole now faces the Sun."]
            elif t >= t_eq:
                notes = [f"Equinox: {d_eq}. The Sun crosses the equator.", "The rings stand edge-on to the Sun."]
            elif t >= t_sol_s:
                notes = [f"Southern summer solstice: {d_sol_s}.", "Voyager 2 flew by four months later, the south pole still sunlit."]
            else:
                notes = ["The south pole has faced the Sun since 1966.", "Voyager 2 flies by in January 1986."]
            rows = [
                ("Subsolar latitude", f"{float(lat[f]):.1f} degrees", gold),
                ("North pole", _pole_row(bool(north_lit[f]), float(days_in[f])), gold),
                ("South pole", _pole_row(not bool(north_lit[f]), float(days_in[f])), gold),
                ("Sun distance", f"{float(mkm[f]):.1f} million km", gold),
                ("Orbital speed", f"{float(spd[f]):.2f} km/s", gold),
            ]
            return "URANUS: FORTY-TWO YEARS OF DAYLIGHT", rows, notes, 584.0
        return _fn

    if template == "kamo_oalewa":
        _cfg = getattr(getattr(spec, "subjects", None), "kamo_oalewa", None)
        _name = str(getattr(_cfg, "asteroid", None) or "Kamo'oalewa")
        _intro = list(getattr(_cfg, "card_intro_notes", None) or [
            "Kamo'oalewa's orbit nearly overlaps Earth's.",
            "Earth draws the silver trail; Kamo'oalewa draws the coral trail.",
            "It stays at least ten times outside Earth's Hill sphere.",
        ])
        _frame = list(getattr(_cfg, "card_frame_notes", None) or [
            "The frame now turns with Earth.",
            "Kamo'oalewa winds its yearly loop around us.",
        ])
        _end = list(getattr(_cfg, "card_end_notes", None) or [
            "Its orbit is almost Earth's, but never the same.",
            "The loop is the proof: it is not caught, and it never leaves.",
        ])
        rel = truth["rel_dist_mkm_frame"].astype(np.float64)
        hill = truth["hill_clearance_frame"].astype(np.float64)
        dates = [str(d) for d in truth["date_text_frame"]]
        period = float(truth["orbit_period_days"])
        rel_min = float(truth["rel_dist_min_mkm"])
        rel_max = float(truth["rel_dist_max_mkm"])
        hill_min = float(truth["hill_clearance_min"])
        hill_mkm = float(truth["hill_radius_mkm"])
        loop_close = float(truth["loop_close_stamp_t_sec"])
        loop_size = float(truth["loop_size_au"])
        blend_start = float(truth["blend_start_sec"])
        blend_end = float(truth["blend_end_sec"])

        if "variant_capture" in getattr(truth, "files", truth) and float(truth["variant_capture"]) > 0.5:
            cap_days = float(truth["capture_days"])
            cap_sweep = float(truth["capture_sweep_deg"])
            cap_min = float(truth["capture_rel_min_mkm"])
            cap_max = float(truth["capture_rel_max_mkm"])
            cap_start_t = float(truth["capture_start_t_sec"])
            cap_end_t = float(truth["capture_end_t_sec"])
            bound_days = truth["bound_days_frame"].astype(np.float64)
            _bound = list(getattr(_cfg, "card_bound_notes", None) or [
                "Its energy relative to Earth is negative.",
                "It never completes one revolution.",
            ])
            _released = list(getattr(_cfg, "card_released_notes", None) or [
                "The energy count turns positive again.",
                "The Sun takes it back.",
            ])

            def _cap_fn(f: int, t: float):
                if t >= end_start:
                    rows = [
                        ("Days bound, by energy", f"{cap_days:.1f} days", gold),
                        ("Closest while bound", f"{cap_min:.1f} million km", gold),
                        ("Farthest while bound", f"{cap_max:.1f} million km", gold),
                        ("Earth's Hill sphere", f"{hill_mkm:.2f} million km", gold),
                        ("Sweep around Earth", f"{cap_sweep:.0f} degrees of 360", gold),
                    ]
                    return f"{_name.upper()}: THE FULL COUNT", rows, _end, 620.0
                if t >= cap_end_t:
                    rows = [
                        ("Date", dates[f], gold),
                        ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                        ("Days bound in all", f"{cap_days:.1f} days", gold),
                    ]
                    return "RELEASED", rows, _released, 584.0
                if t >= cap_start_t:
                    rows = [
                        ("Date", dates[f], gold),
                        ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                        ("Days bound so far", f"{float(bound_days[f]):.1f} days", gold),
                        ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
                    ]
                    return "BOUND, BY THE ENERGY COUNT", rows, _bound, 620.0
                if t >= blend_end:
                    rows = [
                        ("Date", dates[f], gold),
                        ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                        ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
                    ]
                    return "IN EARTH'S FRAME", rows, _frame, 584.0
                if t >= blend_start:
                    rows = [
                        ("Date", dates[f], gold),
                        ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                        ("Frame", "Sun-centred to Earth", gold),
                    ]
                    return "CHANGING FRAMES", rows, ["The camera locks to Earth.", "Watch the path bend around us."], 584.0
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                    ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
                ]
                return "ONE ORBIT, ALMOST EARTH'S", rows, _intro, 584.0

            return _cap_fn

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("One orbit", f"{period:.2f} days", gold),
                    ("Closest to Earth", f"{rel_min:.1f} million km", gold),
                    ("Farthest from Earth", f"{rel_max:.1f} million km", gold),
                    ("Earth's Hill sphere", f"{hill_mkm:.2f} million km", gold),
                    ("Closest approach", f"{hill_min:.1f} times outside it", gold),
                ]
                return f"{_name.upper()}: THE FULL COUNT", rows, _end, 620.0
            if t >= loop_close:
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                    ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
                ]
                return "THE LOOP IS CLOSED", rows, ["The asteroid is back where it sat one year ago.", "It traces the same kidney-bean loop, year after year."], 584.0
            if t >= blend_end:
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                    ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
                ]
                return "IN EARTH'S FRAME", rows, _frame, 584.0
            if t >= blend_start:
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                    ("Frame", "Sun-centred to Earth", gold),
                ]
                return "CHANGING FRAMES", rows, ["The camera locks to Earth.", "Watch the asteroid's path bend into a loop."], 584.0
            rows = [
                ("Date", dates[f], gold),
                ("Distance from Earth", f"{float(rel[f]):.1f} million km", gold),
                ("Hill sphere clearance", f"{float(hill[f]):.1f} times outside", gold),
            ]
            return "TWO ORBITS, ALMOST ONE", rows, _intro, 584.0
        return _fn

    if template == "hd20782b":
        dist = truth["dist_au_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        flux = truth["flux_earth_frame"].astype(np.float64)
        elapsed = truth["elapsed_days_frame"].astype(np.float64)
        period_d = float(truth["period_days_measured"])
        peri = float(truth["pericenter_au"])
        apo = float(truth["apocenter_au"])
        peak_s = float(truth["peak_speed_kms"])
        apo_s = float(truth["apocenter_speed_kms"])
        speed_ratio = float(truth["speed_ratio"])
        flux_ratio = float(truth["flux_ratio"])
        flux_peri = float(truth["flux_at_pericenter"])

        def _flux_text(v: float) -> str:
            if v >= 99.5:
                return f"{v:.0f} x Earth's"
            if v >= 9.95:
                return f"{v:.1f} x Earth's"
            return f"{v:.2f} x Earth's"

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("One orbit", f"{period_d:.2f} days", gold),
                    ("Closest to the star", f"{peri:.2f} AU", gold),
                    ("Farthest from the star", f"{apo:.2f} AU", gold),
                    ("Fastest", f"{peak_s:.1f} km/s", gold),
                    ("Slowest", f"{apo_s:.1f} km/s", gold),
                    ("Speed gain at the dive", f"{speed_ratio:.1f} times", gold),
                    ("Starlight swing", f"{flux_ratio:,.0f} times", gold),
                ]
                return "HD 20782 b: THE FULL COUNT", rows, ["It dives twice in this film.", f"It does it again every {period_d:.0f} days."], 620.0
            rows = [
                ("Distance from the star", f"{float(dist[f]):.2f} AU", gold),
                ("Speed", f"{float(speed[f]):.1f} km/s", gold),
                ("Starlight", _flux_text(float(flux[f])), gold),
                ("Days counted", f"{float(elapsed[f]):.0f}", gold),
            ]
            d = float(dist[f])
            if d <= 0.39:
                return "INSIDE MERCURY'S ORBIT", rows, ["The dashed rings are the orbits of Mercury, Earth and Mars.", f"At closest pass the starlight reaches {flux_peri:.0f} times Earth's."], 584.0
            if d > 1.52:
                return "BEYOND MARS'S ORBIT", rows, ["Coasting at the far end of the dive.", "Out here the starlight is a seventh of Earth's."], 584.0
            return "THE LONG FALL", rows, ["Falling inward, gathering speed.", "The dashed rings are the orbits of Mercury, Earth and Mars."], 584.0
        return _fn

    if template == "mars_flyby":
        dist_sun = truth["dist_sun_au_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        mars_d = truth["mars_dist_au_frame"].astype(np.float64)
        earth_d = truth["earth_dist_au_frame"].astype(np.float64)
        dates = [str(d) for d in truth["date_text_frame"]]
        ecc = float(truth["eccentricity_measured"])
        excess = float(truth["excess_speed_kms"])
        peak = float(truth["peak_speed_kms"])
        peri = float(truth["perihelion_au"])
        peri_date_long = str(truth["perihelion_date_long"])
        mars_min = float(truth["mars_min_au"])
        mars_mkm = float(truth["mars_min_mkm"])
        mars_t = float(truth["mars_min_t_sec"])
        mars_date_long = str(truth["mars_min_date_long"])
        earth_min = float(truth["earth_min_au"])
        earth_date_long = str(truth["earth_min_date_long"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Eccentricity", f"{ecc:.2f}", gold),
                    ("Speed in from deep space", f"{excess:.1f} km/s", gold),
                    ("Closest to Mars", f"{mars_min:.2f} AU", gold),
                    ("Perihelion", f"{peri:.2f} AU", gold),
                    ("Fastest at perihelion", f"{peak:.1f} km/s", gold),
                    ("Closest to Earth", f"{earth_min:.2f} AU", gold),
                ]
                return "3I/ATLAS: THE FULL COUNT", rows, ["The third interstellar object ever seen.", "It came from another star, and it is heading back out."], 620.0
            if abs(t - mars_t) <= 2.5:
                rows = [
                    ("Closest to Mars", f"{mars_min:.2f} AU", gold),
                    ("In kilometres", f"{mars_mkm:.1f} million km", gold),
                    ("Date", mars_date_long, gold),
                ]
                return "THE PASS BY MARS", rows, ["It passed Mars at under a fifth of", "the distance from Earth to the Sun."], 584.0
            if t >= 20.0:
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from Earth", f"{float(earth_d[f]):.2f} AU", gold),
                    ("Distance from the Sun", f"{float(dist_sun[f]):.2f} AU", gold),
                ]
                return "ITS CLOSEST PASS BY EARTH", rows, [f"Closest to Earth: {earth_min:.2f} AU on {earth_date_long}.", "It never came near us. It was already leaving."], 584.0
            if t >= mars_t + 2.5:
                rows = [
                    ("Date", dates[f], gold),
                    ("Distance from the Sun", f"{float(dist_sun[f]):.2f} AU", gold),
                    ("Speed", f"{float(speed[f]):.1f} km/s", gold),
                ]
                return "AROUND THE SUN, THEN BACK OUT", rows, [f"Perihelion: {peri:.2f} AU on {peri_date_long}.", "It moves too fast for the Sun to keep it."], 584.0
            rows = [
                ("Date", dates[f], gold),
                ("Distance from the Sun", f"{float(dist_sun[f]):.2f} AU", gold),
                ("Distance from Mars", f"{float(mars_d[f]):.2f} AU", gold),
            ]
            return "A VISITOR FROM ANOTHER STAR", rows, ["3I/ATLAS is the third interstellar object ever seen.", "It fell in from deep space, on its way past Mars."], 584.0
        return _fn

    if template == "apophis_flyby":
        dist = truth["dist_earth_km_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        dates = [str(d) for d in truth["date_time_text_frame"]]
        min_alt = float(truth["published_min_alt_km"])
        min_t = float(truth["min_t_sec"])
        min_time = str(truth["min_time_text"])
        cross1 = str(truth["geo_crossing_time_1"])
        cross2 = str(truth["geo_crossing_time_2"])
        inside = float(truth["geo_inside_minutes"])
        speed_min = float(truth["speed_at_min_kms"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Closest to Earth", f"{min_alt:,.0f} km up", gold),
                    ("Geostationary ring", "35,786 km up", gold),
                    ("Inside the ring for", f"{inside:.0f} minutes", gold),
                    ("Fastest, at closest pass", f"{speed_min:.1f} km/s", gold),
                    ("Closest pass", f"13 April 2029 {min_time}", gold),
                ]
                return "APOPHIS 2029: THE FULL COUNT", rows, ["A mountain passed beneath our satellites.", "It will not hit Earth for at least 100 years."], 620.0
            if abs(t - min_t) <= 2.5:
                rows = [
                    ("Closest to Earth", f"{min_alt:,.0f} km up", gold),
                    ("Geostationary ring", "35,786 km up", gold),
                    ("Time of closest pass", min_time, gold),
                ]
                return "INSIDE THE SATELLITE RING", rows, ["It passes beneath the ring where our satellites sit.", "Its path is tilted, so it clears every satellite."], 584.0
            if t >= min_t + 2.5:
                rows = [
                    ("Date and time", dates[f], gold),
                    ("Distance from Earth", f"{float(dist[f]):,.0f} km", gold),
                    ("Speed", f"{float(speed[f]):.1f} km/s", gold),
                ]
                return "OUT THROUGH THE RING", rows, [f"It entered the ring at {cross1} and leaves at {cross2}.", "Earth's pull bends its path as it goes."], 584.0
            rows = [
                ("Date and time", dates[f], gold),
                ("Distance from Earth", f"{float(dist[f]):,.0f} km", gold),
                ("Speed", f"{float(speed[f]):.1f} km/s", gold),
            ]
            return "A MOUNTAIN FALLS TOWARD EARTH", rows, ["99942 Apophis is about 340 metres across.", "It has no chance of hitting Earth for at least 100 years."], 584.0
        return _fn

    if template == "yr4_moon_flyby":
        dist = truth["dist_moon_km_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        dates = [str(d) for d in truth["date_time_text_frame"]]
        min_alt = float(truth["published_min_alt_km"])
        min_centre = float(truth["min_centre_km"])
        min_t = float(truth["min_t_sec"])
        min_time = str(truth["min_time_text"])
        min_date = str(truth["min_date_long"])
        cad_lo = float(truth["cad_min_alt_km"])
        cad_hi = float(truth["cad_max_alt_km"])
        speed_min = float(truth["speed_at_min_kms"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Miss above the surface", f"{min_alt:,.0f} km", gold),
                    ("Earth risk peaked", "3.1%, now zero", gold),
                    ("Lunar risk was", "4.3%, ruled out February 2026", gold),
                    ("Closest pass", f"{min_date} {min_time}", gold),
                    ("3-sigma range", f"{cad_lo:,.0f} to {cad_hi:,.0f} km", gold),
                ]
                return "2024 YR4: THE FULL COUNT", rows, ["The risk collapsed observation by observation.", "It will miss the Moon by 21,200 km."], 620.0
            if abs(t - min_t) <= 2.5:
                rows = [
                    ("Miss above the surface", f"{min_alt:,.0f} km", gold),
                    ("From the Moon's centre", f"{min_centre:,.0f} km", gold),
                    ("Time of closest pass", min_time, gold),
                ]
                return "THE MEASURED MISS", rows, ["Webb measured the pass in February 2026.", "The old 4.3% lunar risk is gone."], 584.0
            if t >= min_t + 2.5:
                rows = [
                    ("Date and time", dates[f], gold),
                    ("Distance from the Moon", f"{float(dist[f]):,.0f} km", gold),
                    ("Speed", f"{float(speed[f]):.1f} km/s", gold),
                ]
                return "OUT PAST THE MOON", rows, ["It will miss the Moon by 21,200 km on 22 December 2032.", "No impact, on Earth or the Moon."], 584.0
            rows = [
                ("Date and time", dates[f], gold),
                ("Distance from the Moon", f"{float(dist[f]):,.0f} km", gold),
                ("Speed", f"{float(speed[f]):.1f} km/s", gold),
            ]
            return "THE RISK THAT COLLAPSED", rows, ["In February 2025 it carried a 3.1% chance of hitting Earth, the highest ever recorded.", "By May the Earth risk was gone, and the Moon risk stood at 4.3%."], 584.0
        return _fn

    if template == "jupiter_moon_cloud":
        field = truth["field_radius_mkm_frame"].astype(np.float64)
        days = truth["elapsed_days_frame"].astype(np.float64)
        n_reg = int(truth["count_regular"])
        n_irr = int(truth["count_outer"])
        n_pro = int(truth["count_prograde"])
        n_ret = int(truth["count_irregular_retrograde"])
        far_name = str(truth["farthest_moon_name"])
        far_a = float(truth["farthest_moon_a_mkm"])

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Inner regular moons", f"{n_reg}", gold),
                    ("Outer irregular moons", f"{n_irr}", gold),
                    ("Prograde", f"{n_pro}", gold),
                    ("Retrograde", f"{n_ret}", gold),
                    ("Farthest moon", f"{far_name}, {far_a:.1f} million km", gold),
                ]
                return "JUPITER'S TWO-WAY MOON CLOUD: THE FULL COUNT", rows, ["The inner eight formed with Jupiter.", "The outer 107 were captured."], 620.0
            rows = [
                ("Field radius", f"{float(field[f]):.1f} million km", gold),
                ("Days counted", f"{float(days[f]):.1f}", gold),
            ]
            if t >= 20.0:
                rows.append(("Prograde", f"{n_pro}", gold))
                rows.append(("Retrograde", f"{n_ret}", gold))
                return "TWO DIRECTIONS, ONE PLANET", rows, ["The flat disc turns one way.", "The cloud turns the other way."], 584.0
            if t >= 10.0:
                rows.append(("Outer irregular moons", f"{n_irr}", gold))
                rows.append(("Retrograde", f"{n_ret}", gold))
                return "THE CLOUD APPEARS", rows, ["The outer moons did not form here.", "They were caught, then broken apart."], 584.0
            rows.append(("Inner regular moons", f"{n_reg}", gold))
            rows.append(("All eight orbit", "Counterclockwise", gold))
            return "EIGHT MOONS, ONE FLAT DISC", rows, ["The inner eight formed with Jupiter.", "They circle in the direction Jupiter spins."], 584.0
        return _fn

    if template == "stellar_kinematics":
        names = [str(n) for n in truth["star_names"]]
        dist = truth["star_dist_ly_frame"].astype(np.float64)
        nearest = truth["nearest_idx_frame"].astype(np.int64)
        nearest_d = truth["nearest_dist_ly_frame"].astype(np.float64)
        second = truth["second_nearest_idx_frame"].astype(np.int64)
        second_d = truth["second_nearest_dist_ly_frame"].astype(np.float64)
        years = truth["elapsed_years_frame"].astype(np.float64)
        min_d = truth["star_min_dist_ly"].astype(np.float64)
        min_y = truth["star_min_year"].astype(np.float64)
        proxima_i = names.index("Proxima Centauri")
        alpha_i = names.index("Alpha Centauri AB")
        ross_i = names.index("Ross 248")
        gliese_i = names.index("Gliese 445")

        def _fn(f: int, t: float):
            if t >= end_start:
                rows = [
                    (f"{names[i]} closest", f"{float(min_d[i]):.2f} ly in +{float(min_y[i]):,.0f} years", gold)
                    for i in range(len(names))
                ]
                return (
                    "THE STAR THAT REPLACES PROXIMA: THE FULL COUNT",
                    rows,
                    ["Ross 248 takes the lead in about 37,100 years.", "Gliese 445 takes its turn in about 43,900 years."],
                    620.0,
                )
            near = int(nearest[f])
            yr = float(years[f])
            rows = [
                ("Nearest star", f"{names[near]}, {float(nearest_d[f]):.2f} ly", gold),
                ("Next nearest", f"{names[int(second[f])]}, {float(second_d[f]):.2f} ly", gold),
                ("Years counted", f"+{yr:,.0f}", gold),
            ]
            if near == proxima_i:
                return "PROXIMA CENTAURI, NEAREST FOR NOW", rows, ["The nearest star today, at 4.23 light-years.", "It will not keep that place."], 584.0
            if near == ross_i:
                return "ROSS 248 TAKES THE LEAD", rows, ["It started 10.33 light-years away.", "The far stars can still win the race."], 584.0
            if near == gliese_i:
                return "GLIESE 445 TAKES ITS TURN", rows, ["It started 17.45 light-years away.", "The farthest star of the five takes the lead."], 584.0
            if yr < float(min_y[alpha_i]):
                return "ALPHA CENTAURI CLOSES IN", rows, ["The pair closes to 2.87 light-years.", "Closer than any of the five comes."], 584.0
            if yr < 39700.0:
                return "ALPHA CENTAURI PULLS AWAY", rows, ["Past its closest point now.", "Ross 248 is closing from behind."], 584.0
            return "THE LEAD CHANGES HANDS", rows, ["Alpha Centauri takes the lead back.", "Gliese 445 is closing from behind."], 584.0
        return _fn

    if template == "light_day":
        d_au = truth["voyager_dist_au_frame"].astype(np.float64)
        lh = truth["voyager_light_hours_frame"].astype(np.float64)
        ld = truth["voyager_light_days_frame"].astype(np.float64)
        frac = float(truth["voyager_fraction"])
        prox_ld = float(truth["proxima_light_days"])
        ratio = float(truth["distance_ratio"])
        yrs = f"about {int(round(float(truth['years_to_proxima']) / 100.0) * 100):,} years"
        p2_t = float(truth["phase2_t_sec"])

        def _fn(f: int, t: float):
            if t >= end_start:
                return "ONE LIGHT-DAY: THE FULL COUNT", [("Voyager 1 at epoch 2026", f"{frac:.2f} light-days", gold), ("Proxima Centauri", f"{prox_ld:,.0f} light-days", gold), ("How much farther", f"{ratio:,.0f} times", gold), ("Voyager time to cover it", yrs, gold)], ["Light crosses one light-day in one day.", "Voyager 1 took 49 years to almost reach it."], 652.0
            if t < p2_t:
                return "VOYAGER 1: OUTWARD FROM THE SUN", [("Distance from the Sun", f"{float(d_au[f]):,.1f} AU", gold), ("Light travel time", f"{float(lh[f]):.2f} light-hours", gold)], ["The ring is one light-day from the Sun.", "The widening circle is light on the same clock."], 636.0
            return "VOYAGER 1: OUTWARD FROM THE SUN", [("Distance from the Sun", f"{float(d_au[f]):,.1f} AU", gold), ("Light travel time", f"{float(ld[f]):.2f} light-days", gold)], ["Voyager 1 has flown since 1977.", "It travels at about 17 km/s."], 636.0
        return _fn

    if template == "hyperbolic_visitors":
        names = [str(n) for n in truth["visitor_names"]]
        years = truth["visitor_years"].astype(np.int64)
        active = truth["active_idx_frame"].astype(np.int64)
        dist = truth["dist_au_frame"].astype(np.float64)
        speed = truth["speed_kms_frame"].astype(np.float64)
        peri = truth["stat_perihelion_au"].astype(np.float64)
        excess = truth["stat_excess_speed_kms"].astype(np.float64)
        d1 = truth["stat_days_inside_1au"].astype(np.float64)
        d3 = truth["stat_days_inside_3au"].astype(np.float64)
        q_el = truth["stat_q_au"].astype(np.float64)

        def _fn(f: int, t: float):
            if t >= end_start:
                return "THREE VISITORS: THE FULL COUNT", [(names[k], f"{float(excess[k]):.1f} km/s", gold) for k in range(len(names))], ["Each one keeps that speed forever.", "Each beat the Sun's escape speed at every distance."], 636.0
            k = int(active[f])
            inside = f"Inside Earth's orbit for {float(d1[k]):.0f} days" if float(q_el[k]) < 1.0 else f"Inside 3 AU for {float(d3[k]):.0f} days; never inside 1 AU"
            return f"{names[k].upper()} - PERIHELION {int(years[k])}", [("Distance from the Sun", f"{float(dist[f]):,.2f} AU", gold), ("Speed", f"{float(speed[f]):,.1f} km/s", gold), ("Visitor", f"{k + 1} of {len(names)}", gold)], [f"Closest pass: {float(peri[k]):.2f} AU", inside], 624.0
        return _fn

    if template == "black_hole_swap":
        names = [str(n) for n in truth["planet_names"]]
        dist = truth["planet_dist_au"].astype(np.float64)
        swap_f = int(truth["swap_frame"])
        ab = truth["orbit_a_before_au"].astype(np.float64)
        aa = truth["orbit_a_after_au"].astype(np.float64)
        sb = float(truth["earth_sweep_period_before_days"])
        sa = float(truth["earth_sweep_period_after_days"])
        chg = int(truth["orbits_changed_count"])
        ei = names.index("Earth")

        def _fn(f: int, t: float):
            if t >= end_start:
                return "THE FULL COUNT", [("Earth's year before", f"{sb:.1f} days", gold), ("Earth's year after", f"{sa:.1f} days", gold), ("Earth's orbit size before", f"{float(ab[ei]):.4f} AU", gold), ("Earth's orbit size after", f"{float(aa[ei]):.4f} AU", gold), ("Orbits changed by the swap", f"{chg} of 8", gold)], ["Same mass, same pull, same orbits.", "What ends is the light."], 600.0
            if f < swap_f:
                return "THE SUN: ONE SOLAR MASS", [("Earth's distance", f"{float(dist[f, ei]):.2f} AU", gold), ("Earth's year", f"{sb:.0f} days", gold)], ["The planets circle the Sun's pull.", "The swap comes at the halfway mark."], 584.0
            return "A BLACK HOLE: ONE SOLAR MASS", [("Earth's distance", f"{float(dist[f, ei]):.2f} AU", gold), ("Earth's year", f"{sa:.0f} days", gold)], ["The pull is unchanged.", "Only the light is gone."], 584.0
        return _fn

    if template == "white_dwarf_transit":
        cov = truth["coverage_frame"].astype(np.float64)
        s_re = float(truth["star_radius_rearth"])
        p_re = float(truth["planet_radius_rearth"])
        ratio = float(truth["radius_ratio"])
        spd = float(truth["vis_viva_speed_kms"])
        per = float(truth["period_days"])
        fmin = float(truth["full_transit_min"])
        tmin = float(truth["total_coverage_min"])

        def _fn(f: int, t: float):
            if t >= end_start:
                return "THE FULL COUNT", [("Star radius", f"{s_re:.2f} Earth radii", gold), ("Planet radius", f"{p_re:.1f} Earth radii", gold), ("Wider by", f"{ratio:.2f} times", gold), ("One full turn", f"{per:.3f} days", gold), ("Full crossing lasts", f"{fmin:.1f} min", gold), ("Star fully covered for", f"{tmin:.1f} min", gold)], ["When it crosses, the planet blocks the whole star."], 636.0
            return "THE STAR AND ITS PLANET", [("Star radius", f"{s_re:.2f} Earth radii", gold), ("Planet radius", f"{p_re:.1f} Earth radii", gold), ("Wider by", f"{ratio:.2f} times", gold), ("Star covered now", f"{100.0 * float(cov[f]):.0f}%", gold), ("Planet speed", f"{spd:.0f} km/s", gold)], ["The white dwarf packs half the Sun's mass", "into a ball barely wider than Earth."], 596.0
        return _fn

    if template == "size_weight_wells":
        names = [str(n) for n in truth["body_names"]]
        r_km = truth["body_radius_km"].astype(np.float64)
        m_kg = truth["body_mass_kg"].astype(np.float64)
        dens = truth["body_density_kg_m3"].astype(np.float64)
        m_rat = truth["body_mass_ratio"].astype(np.float64)
        d_u = truth["body_depth_units"].astype(np.float64)
        ref = str(truth["reference_name"])
        ref_i = names.index(ref)
        moons = [i for i in range(len(names)) if i != ref_i]

        def _fn(_f: int, t: float):
            if t >= end_start:
                rows = [(f"{names[i]} mass", f"{m_kg[i] / 1e23:.3f}e23 kg", gold) for i in range(len(names))]
                rows += [(f"{names[i]} density", f"{dens[i] / 1000.0:.2f} g/cm3", gold) for i in range(len(names))]
                rows += [(f"{names[i]} well depth", f"{d_u[i]:.2f} units", gold) for i in range(len(names))]
                return "THE FULL COUNT", rows, ["Well depth: 1 unit for each 1 m/s2", "of surface gravity. Size is not weight."], 636.0
            rows = [(f"{names[i]} radius", f"{r_km[i]:,.1f} km", gold) for i in moons] + [(f"{ref} radius", f"{r_km[ref_i]:,.1f} km", gold)]
            rows += [(f"{names[i]} mass", f"{m_rat[i]:.2f} of {ref}", gold) for i in moons]
            return "WIDER, BUT LIGHTER", rows, [f"{ref} outweighs both wider moons.", "Well depth follows surface gravity."], 596.0
        return _fn

    if template == "well_comparison":
        names = [str(n) for n in truth["body_names"]]
        r_km = truth["body_radius_km"].astype(np.float64)
        dens = truth["body_density_kg_m3"].astype(np.float64)
        v_esc = truth["body_v_esc_kms"].astype(np.float64)
        g = truth["body_g_ms2"].astype(np.float64)
        d_u = truth["body_depth_units"].astype(np.float64)
        slope = truth["slope_angle_deg"].astype(np.float64)
        m_rat = truth["body_mass_ratio"].astype(np.float64)
        w_rat = truth["body_width_ratio"].astype(np.float64)
        ref = str(truth["reference_name"])
        wc = getattr(spec.subjects, "well_comparison", None)

        def _ratio(v: float) -> str:
            if v >= 1000.0:
                return f"{v:,.0f}"
            if v >= 10.0:
                return f"{v:,.1f}"
            return f"{v:.2f}"

        def _pull(v: float) -> str:
            # A white dwarf's pull runs to millions of m/s2;
            # spell those out instead of printing seven digits.
            if v >= 1.0e6:
                return f"{v / 1.0e6:.2f} million m/s2"
            if v >= 1.0e4:
                return f"{v:,.0f} m/s2"
            return f"{v:.2f} m/s2"

        def _rows_for(kinds: list[str]) -> list[tuple[str, str, str]]:
            rows: list[tuple[str, str, str]] = []
            for kind in kinds:
                if kind == "mass_ratio":
                    rows += [(f"{names[i]} mass", f"{_ratio(float(m_rat[i]))} of {ref}", gold) for i in range(len(names))]
                elif kind == "radius":
                    rows += [(f"{names[i]} radius", f"{float(r_km[i]):,.0f} km", gold) for i in range(len(names))]
                elif kind == "escape_speed":
                    rows += [(f"{names[i]} escape speed", f"{float(v_esc[i]):.2f} km/s", gold) for i in range(len(names))]
                elif kind == "surface_pull":
                    rows += [(f"{names[i]} surface pull", _pull(float(g[i])), gold) for i in range(len(names))]
                elif kind == "slope":
                    rows += [(f"{names[i]} slope at surface", f"{float(slope[i]):.1f} deg", gold) for i in range(len(names))]
                elif kind == "well_depth":
                    rows += [(f"{names[i]} well depth", f"{float(d_u[i]):.2f} units", gold) for i in range(len(names))]
                elif kind == "width_ratio":
                    rows += [(f"{names[i]} width", f"{_ratio(float(w_rat[i]))} of {ref}", gold) for i in range(len(names))]
                elif kind == "density":
                    rows += [(f"{names[i]} density", f"{float(dens[i]) / 1000.0:.2f} g/cm3", gold) for i in range(len(names))]
            return rows

        # The Uranus film's rows and text are the defaults, so an
        # older spec renders exactly as it did; the Sirius B film
        # declares its own rows, title and footnotes in its spec.
        mid_kinds = list(getattr(wc, "card_mid_rows", None) or ["escape_speed", "surface_pull", "slope"])
        end_kinds = list(getattr(wc, "end_rows", None) or ["well_depth", "mass_ratio"])
        mid_title = getattr(wc, "card_title", None) or "DEEPER WELL, LIGHTER STEP"
        mid_notes = list(getattr(wc, "card_notes", None) or ["Uranus digs deeper, yet pulls less hard.", "Its wall runs flatter at the surface."])
        end_title = getattr(wc, "end_title", None) or "THE FULL COUNT"
        end_notes = list(getattr(wc, "end_notes", None) or ["Well depth follows escape speed.", "Uranus is wider, so its wall runs flatter."])

        # A stages film shows one card per stage while it holds,
        # then the full count of all three stages at the end.
        # The stage table lives in the truth; the stage titles
        # and notes come from the spec's stage declarations.
        if "stage_names" in truth:
            s_names = [str(n) for n in truth["stage_names"]]
            s_r_km = truth["stage_radius_km"].astype(np.float64)
            s_dens = truth["stage_density_kg_m3"].astype(np.float64)
            s_v_esc = truth["stage_v_esc_kms"].astype(np.float64)
            s_g = truth["stage_g_ms2"].astype(np.float64)
            s_d_u = truth["stage_depth_units"].astype(np.float64)
            s_slope = truth["stage_slope_angle_deg"].astype(np.float64)
            s_m_rat = truth["stage_mass_ratio"].astype(np.float64)
            s_w_rat = truth["stage_width_ratio"].astype(np.float64)
            s_hold_start = truth["stage_hold_start_sec"].astype(np.float64)
            s_stages = list(getattr(wc, "stages", None) or [])

            def _stage_rows_for(kinds: list[str], s: int) -> list[tuple[str, str, str]]:
                rows: list[tuple[str, str, str]] = []
                for kind in kinds:
                    if kind == "mass_ratio":
                        rows.append((f"{s_names[s]} mass", f"{_ratio(float(s_m_rat[s]))} of {ref}", gold))
                    elif kind == "radius":
                        rows.append((f"{s_names[s]} radius", f"{float(s_r_km[s]):,.0f} km", gold))
                    elif kind == "escape_speed":
                        rows.append((f"{s_names[s]} escape speed", f"{float(s_v_esc[s]):.2f} km/s", gold))
                    elif kind == "surface_pull":
                        rows.append((f"{s_names[s]} surface pull", _pull(float(s_g[s])), gold))
                    elif kind == "slope":
                        rows.append((f"{s_names[s]} slope at surface", f"{float(s_slope[s]):.1f} deg", gold))
                    elif kind == "well_depth":
                        rows.append((f"{s_names[s]} well depth", f"{float(s_d_u[s]):.2f} units", gold))
                    elif kind == "width_ratio":
                        rows.append((f"{s_names[s]} width", f"{_ratio(float(s_w_rat[s]))} of {ref}", gold))
                    elif kind == "density":
                        rows.append((f"{s_names[s]} density", f"{float(s_dens[s]) / 1000.0:.2f} g/cm3", gold))
                return rows

            def _stage_fn(_f: int, t: float):
                if t >= end_start:
                    rows: list[tuple[str, str, str]] = []
                    for s in range(len(s_names)):
                        rows += _stage_rows_for(end_kinds, s)
                    return end_title, rows, end_notes, 636.0
                s_idx = 0
                for s in range(len(s_names)):
                    if t >= float(s_hold_start[s]):
                        s_idx = s
                stage = s_stages[s_idx] if s_idx < len(s_stages) else None
                title = getattr(stage, "card_title", None) or mid_title
                notes = list(getattr(stage, "card_notes", None) or mid_notes)
                return title, _stage_rows_for(mid_kinds, s_idx), notes, 636.0

            return _stage_fn

        def _fn(_f: int, t: float):
            if t >= end_start:
                return end_title, _rows_for(end_kinds), end_notes, 636.0
            return mid_title, _rows_for(mid_kinds), mid_notes, 636.0

        return _fn

    if template == "belt_rollup":
        names = [str(n) for n in truth["member_names"]]
        mm = truth["member_mass_kg"].astype(np.float64)
        ms = truth["member_belt_share"].astype(np.float64)
        ci = names.index("Ceres") if "Ceres" in names else int(np.argmax(mm))
        bm = float(truth["belt_mass_kg"])
        mom = float(truth["moon_mass_kg"])
        bsm = float(truth["belt_share_of_moon"])
        top_s = float(truth["top_members_share"])
        bd = float(truth["ball_diameter_km"])
        md = float(truth["moon_diameter_km"])
        wr = float(truth["ball_width_vs_moon"])
        bg = float(truth["ball_g_ms2"])
        bdens = float(truth["ball_density_kg_m3"])

        def _fn(_f: int, t: float):
            if t >= end_start:
                return "ROLLED INTO ONE BALL", [("Ball width", f"{bd:,.1f} km", gold), ("Moon width", f"{md:,.1f} km", gold), ("Ball vs Moon width", f"{wr:.2f} times", gold), ("Ball surface gravity", f"{bg:.2f} m/s2", gold)], [f"Rolled at Ceres's density, {bdens / 1000.0:.2f} g/cm3.", "No time passes in this film."], 636.0
            return "THE WHOLE BELT", [("Belt total mass", f"{bm / 1e21:.2f}e21 kg", gold), ("Moon mass", f"{mom / 1e21:.2f}e21 kg", gold), ("Belt share of Moon", f"{100.0 * bsm:.2f}%", gold), (f"{names[ci]} share of belt", f"{100.0 * float(ms[ci]):.1f}%", gold)], [f"The four biggest members hold {100.0 * top_s:.0f}%", "of the belt between them."], 596.0
        return _fn

    if template == "phobos_decay":
        af = truth["orbit_radius_km_frame"].astype(np.float64)
        pf = truth["period_hr_frame"].astype(np.float64)
        dr = float(truth["drift_m_per_century"])
        rk = float(truth["roche_rigid_km"])
        ra = float(truth["roche_alt_km"])
        cm = float(truth["crossing_myr"])
        pr = float(truth["period_roche_hr"])

        def _fn(f: int, t: float):
            if t >= end_start:
                return "ONE DAY, A RING", [("Roche limit crossed", f"{cm:.1f} million years", gold), ("One full turn at the end", f"{pr:.2f} hours", gold), ("Height at breakup", f"{ra:,.0f} km", gold), ("What is left", "A ring around Mars", gold)], ["Estimates in print run 30 to 50 million years;", f"the measured drift and this model give {cm:.1f}."], 696.0
            return "PHOBOS IS FALLING IN", [("Orbit radius", f"{float(af[f]):,.0f} km", gold), ("One full turn", f"{float(pf[f]):.2f} hours", gold), ("Inward drift today", f"{dr:.1f} m per century", gold), ("Roche limit", f"{rk:,.0f} km", gold)], ["It circles Mars faster than Mars turns,", "so the tides it raises drag it inward."], 596.0
        return _fn

    if template == "pluto_charon":
        dp = float(truth["d_pluto_km"])
        dc = float(truth["d_charon_km"])
        hk = float(truth["bary_height_pluto_km"])
        pd = float(truth["period_days"])
        sep = float(truth["separation_km"])
        ps = float(truth["pluto_speed_kms"])
        cs = float(truth["charon_speed_kms"])
        rat = float(truth["mass_ratio_pluto_charon"])

        def _fn(_f: int, t: float):
            if t >= end_start:
                return "A DOUBLE WORLD", [("Separation, centre to centre", f"{sep:,.0f} km", gold), ("Pluto's speed", f"{ps * 1000.0:,.0f} m per second", gold), ("Charon's speed", f"{cs * 1000.0:,.0f} m per second", gold), ("Mass, Pluto to Charon", f"{rat:.2f} to 1", gold)], ["Each keeps the same face to the other.", "Pluto's heart holds the far side of the line."], 716.0
            return "THE SHARED SADDLE", [("Pluto circles the point at", f"{dp:,.0f} km", gold), ("Charon circles it at", f"{dc:,.0f} km", gold), ("Point above Pluto's surface", f"{hk:,.0f} km", gold), ("One shared turn", f"{pd:.2f} days", gold)], ["The balance point sits in open space,", "outside Pluto. Neither body is the centre."], 676.0
        return _fn

    if template == "hill_spheres":
        names = [str(n) for n in truth["planet_names"]]
        h_km = truth["planet_hill_radius_km"].astype(np.float64)
        s_km = truth["planet_stable_radius_km"].astype(np.float64)
        ms = float(truth["moon_share"])
        mnames = [str(n) for n in truth["moon_names"]]
        mdist = truth["moon_distance_km_arr"].astype(np.float64)
        mshare = truth["moon_share_arr"].astype(np.float64)
        by_n = {names[i]: i for i in range(len(names))}
        hi = mnames.index("Hydra")

        def _fn(_f: int, t: float):
            if t >= end_start:
                return "THE FOUR SPHERES", [("Mercury's Hill sphere", f"{h_km[by_n['Mercury']]:,.0f} km", gold), ("Venus's Hill sphere", f"{h_km[by_n['Venus']]:,.0f} km", gold), ("Earth's Hill sphere", f"{h_km[by_n['Earth']]:,.0f} km", gold), ("Pluto's Hill sphere", f"{h_km[by_n['Pluto']]:,.0f} km", gold), ("Moon's share of Earth's sphere", f"{100.0 * ms:.1f}%", gold), ("Hydra's share of Pluto's sphere", f"{100.0 * mshare[hi]:.2f}%", gold)], ["Prograde moons hold within about half", "a Hill sphere (Domingos et al. 2006).", "Both spheres drawn at one shared scale."], 716.0
            if t >= 15.0:
                return "FAR OUT, THE SPHERE GROWS", [("Pluto's Hill sphere", f"{h_km[by_n['Pluto']]:,.0f} km", gold), ("Stable zone reaches", f"{s_km[by_n['Pluto']]:,.0f} km", gold), ("Hydra, the outermost moon", f"{mdist[hi]:,.0f} km", gold), ("Hydra's share of the sphere", f"{100.0 * mshare[hi]:.2f}%", gold)], ["Five moons circle deep inside the sphere.", "Pluto and Charon ride at its centre."], 676.0
            return "CLOSE IN, THE SPHERE SHRINKS", [("Venus's Hill sphere", f"{h_km[by_n['Venus']]:,.0f} km", gold), ("Stable zone reaches", f"{s_km[by_n['Venus']]:,.0f} km", gold), ("Moons inside it", "None", gold)], ["The Sun's pull across the sphere is strong.", "Nothing holds an orbit here."], 656.0
        return _fn

    if template == "horizon_crossing":
        names = [str(n) for n in truth["bh_names"]]
        msun = truth["bh_mass_msun"].astype(np.float64)
        rs = truth["bh_rs_km"].astype(np.float64)
        rt = truth["bh_rt_km"].astype(np.float64)
        rat = truth["bh_ratio"].astype(np.float64)
        si, mi = names.index("Sagittarius A*"), names.index("M87*")
        rtxt = lambda idx: f"{float(rat[idx]):.2f}" if float(rat[idx]) >= 1.0 else f"{float(rat[idx]):.3f}"

        def _fn(_f: int, t: float):
            if t >= end_start:
                return "WHERE THE STAR BREAKS", [("Sgr A*: disruption / horizon", rtxt(si), gold), ("M87*: disruption / horizon", rtxt(mi), gold), ("Sgr A* horizon radius", f"{float(rs[si]):,.0f} km", gold), ("M87* horizon radius", f"{float(rs[mi]):,.0f} km", gold)], ["A star breaks only where its disruption", "radius sits outside the horizon.", "Each encounter drawn at its own scale."], 752.0
            if t >= 15.0:
                return "M87*: SWALLOWED WHOLE", [("Black hole mass", _fmt_mass_compact(float(msun[mi])), gold), ("Event horizon radius", f"{float(rs[mi]):,.0f} km", gold), ("Disruption radius", f"{float(rt[mi]):,.0f} km", gold), ("Disruption radius / horizon", rtxt(mi), gold)], ["The disruption radius lies inside", "the horizon, so the star crosses whole."], 752.0
            return "SAGITTARIUS A*: TORN APART IN THE OPEN", [("Black hole mass", _fmt_mass_compact(float(msun[si])), gold), ("Event horizon radius", f"{float(rs[si]):,.0f} km", gold), ("Disruption radius", f"{float(rt[si]):,.0f} km", gold), ("Disruption radius / horizon", rtxt(si), gold)], ["The gold rings mark the disruption radius.", "The star comes apart far outside the horizon."], 716.0
        return _fn

    if template == "eighty_jupiters":
        names = [str(n) for n in truth["body_names"]]
        r_km = truth["body_radius_km"].astype(np.float64)
        m_kg = truth["body_mass_kg"].astype(np.float64)
        m_mj = truth["body_mass_mjup"].astype(np.float64)
        m_ms = truth["body_mass_msun"].astype(np.float64)
        dens = truth["body_density_kg_m3"].astype(np.float64)
        r_sh = float(truth["radius_share"])
        d_rat = float(truth["density_ratio"])
        lim = float(truth["burning_limit_mjup"])
        sname = str(truth["star_name"])
        ji, si = names.index("Jupiter"), names.index(sname)

        def _fn(_f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Jupiter mass", f"{m_kg[ji]:.4e}".replace("e+", "e") + " kg", gold),
                    (f"{sname} mass", f"{m_kg[si]:.4e}".replace("e+", "e") + " kg", gold),
                    (f"{sname} mass", f"{m_mj[si]:.1f} Jupiter masses", gold),
                    (f"{sname} mass", f"{m_ms[si]:.4f} Suns", gold),
                    ("Jupiter density", f"{dens[ji] / 1000.0:.2f} g/cm3", gold),
                    (f"{sname} density", f"{dens[si] / 1000.0:.1f} g/cm3", gold),
                    ("Density contrast", f"{d_rat:.0f} to 1", gold),
                    ("Hydrogen-burning limit", f"{lim:.1f} Jupiter masses", gold),
                ]
                return "THE FULL COUNT", rows, [f"The star holds {m_mj[si]:.1f} Jupiter masses", f"inside {r_sh:.2f} of Jupiter's radius."], 696.0
            rows = [
                ("Jupiter radius", f"{r_km[ji]:,.0f} km", gold),
                (f"{sname} radius", f"{r_km[si]:,.0f} km", gold),
                ("Radius share", f"{r_sh:.2f} of Jupiter", gold),
                ("Jupiter mass", "1 Jupiter mass", gold),
                (f"{sname} mass", f"{m_mj[si]:.1f} Jupiter masses", gold),
            ]
            return "HEAVIER, BUT SMALLER", rows, ["Past Jupiter's mass, added gas squeezes", "about as fast as it piles on."], 656.0
        return _fn

    if template == "rogue_well":
        names = [str(n) for n in truth["body_names"]]
        r_km = truth["body_radius_km"].astype(np.float64)
        m_kg = truth["body_mass_kg"].astype(np.float64)
        m_mj = truth["body_mass_mjup"].astype(np.float64)
        g_ms2 = truth["body_g_ms2"].astype(np.float64)
        v_esc = truth["body_v_esc_kms"].astype(np.float64)
        depths = truth["body_depth_units"].astype(np.float64)
        pname = str(truth["planet_name"])
        sink = float(truth["sink_depth_units"])
        pull = float(truth["star_pull_mms2"])
        orb = float(truth["orbit_distance_au"])
        m_depth = float(truth["moon_depth_units"])
        d_cap = float(truth["depth_cap"])
        si, pi = names.index("Sun"), names.index(pname)
        mid_start = dur / 2.0

        def _fn(_f: int, t: float):
            if t >= end_start:
                rows = [
                    ("Planet mass", f"{m_kg[pi]:.4e}".replace("e+", "e") + " kg", gold),
                    ("Planet mass", f"{m_mj[pi]:.1f} Jupiter masses", gold),
                    ("Planet radius", f"{r_km[pi]:,.0f} km", gold),
                    ("Planet surface gravity", f"{g_ms2[pi]:.2f} m/s2", gold),
                    ("Planet escape speed", f"{v_esc[pi]:.2f} km/s", gold),
                    ("Planet well depth", f"{depths[pi]:.2f} units", gold),
                    ("Sun well depth", f"{depths[si]:.2f} units", gold),
                    ("Depth cap (a black hole)", f"{d_cap:.2f} units", gold),
                ]
                return "THE ONE DENT", rows, ["Well depth follows escape speed on the", f"well ladder scale. The Moon's well: {m_depth:.2f}."], 696.0
            if t >= mid_start:
                rows = [(f"{pname} mass", f"{m_mj[pi]:.1f} Jupiter masses", gold), ("Its own well depth", f"{depths[pi]:.2f} units", gold), ("Sheet sink around it", "0.00 units", gold), ("Sheet slope around it", "none, level", gold)]
                return "AS IT IS: NO SUN", rows, ["The same well, on a sheet that stays", "level to every edge. The only dent."], 656.0
            rows = [(f"{pname} mass", f"{m_mj[pi]:.1f} Jupiter masses", gold), ("Its own well depth", f"{depths[pi]:.2f} units", gold), ("The Sun's well depth", f"{depths[si]:.2f} units", gold), (f"Sheet sink at {orb:.0f} AU", f"{sink:.2f} units", gold), (f"The Sun's pull at {orb:.0f} AU", f"{pull:.2f} mm/s2", gold)]
            return f"SET AT {orb:.0f} AU FROM THE SUN", rows, ["Its well would ride the slope of the", "Sun's well, sunk and tilted with the sheet."], 656.0
        return _fn

    return None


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
