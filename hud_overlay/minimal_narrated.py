"""Borderless narrated HUD overlay (hud.format: minimal_narrated_v1, Rig v8 W1.3).

Design contract (Carbon W1.3 / P0-5 / Section 6A):
- ZERO rounded-rect borders, fills, boxes, or pills anywhere in this renderer.
- High-contrast borderless typography using a soft feathered glyph-shaped dark
  scrim + drop shadow only.
- Frame-0 hook question (unresolved_question mode) at full alpha on frame 0;
  answer/payoff text strictly withheld until u >= reveal_u (>= 0.55).
- Optional bottom-left tabular live counter ALWAYS printing counter_label +
  tabular value + unit (fixed digit advance so digits never jitter).
- Minimal object callouts: thin leader ticks + borderless labels for at most
  3 named anchors at a time, inside dual-platform safe zones with zero overlaps.
- Hook, beat lines, and counter windows driven by spec + out/narration_beats.json
  produced by audio_kit.narration_align (mlx-whisper).
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

_FEATHER_CACHE_LOCK = threading.Lock()
_FEATHER_CACHE: OrderedDict[tuple, Image.Image] = OrderedDict()
_FEATHER_CACHE_MAX = 128

from hud_overlay.five_cards import (
    _load_font,
    _lookup,
    _wrap,
    active_rung_at,
    format_truth_value,
)
from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

_WHITE = (244, 247, 250, 255)
_MINT = (168, 230, 207, 255)
_GOLD = (255, 210, 125, 255)
_CYAN = (76, 201, 240, 255)
_MUTED = (205, 216, 228, 255)

DEFAULT_HOOK_END_U = 0.16
DEFAULT_FADE_IN_SEC = 0.25
DEFAULT_FADE_OUT_SEC = 0.35
MAX_MINIMAL_CALLOUTS = 3


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def _window_alpha(
    t_sec: float,
    t_start: float,
    t_end: float,
    *,
    fade_in: float = DEFAULT_FADE_IN_SEC,
    fade_out: float = DEFAULT_FADE_OUT_SEC,
    instant_frame0: bool = False,
) -> float:
    t = float(t_sec)
    if t < t_start - 1e-9 or t >= t_end:
        return 0.0
    span = max(1e-6, t_end - t_start)
    fi = 0.0 if (instant_frame0 and t_start <= 1e-9) else min(fade_in, span * 0.4)
    fo = min(fade_out, span * 0.4)
    alpha = 1.0
    if fi > 0.0:
        alpha = min(alpha, _smoothstep((t - t_start) / fi))
    if fo > 0.0:
        alpha = min(alpha, _smoothstep((t_end - t) / fo))
    return max(0.0, min(1.0, alpha))


def _beats_by_marker(beats_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(beats_payload, dict):
        return out
    for entry in beats_payload.get("beats") or []:
        if isinstance(entry, dict) and entry.get("marker"):
            out[str(entry["marker"]).strip().upper()] = entry
    return out


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def resolve_minimal_schedule(
    spec: Any,
    beats_payload: dict[str, Any] | None = None,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Resolve hook and kinetic beat display windows from spec + narration beats.

    Fails loud if hook_opening.mode == 'unresolved_question' and any reveal /
    answer beat lands before hook_opening.reveal_u (>= 0.55).
    """
    dur = float(duration_sec if duration_sec is not None else _get_attr(spec, "duration_sec", 50.0))
    hook_opening = _get_attr(spec, "hook_opening", None)
    hook_mode = str(_get_attr(hook_opening, "mode", "none") or "none")
    reveal_u = float(_get_attr(hook_opening, "reveal_u", 0.55) or 0.55)
    question = str(_get_attr(hook_opening, "question", "") or "").strip()
    answer = str(_get_attr(hook_opening, "answer", "") or "").strip()

    markers = _beats_by_marker(beats_payload)

    # Frame-0 hook text + end time
    if hook_mode == "unresolved_question":
        hook_text = question
    else:
        hook_obj = _get_attr(spec, "hook", None)
        lines = _get_attr(hook_obj, "lines", None) or []
        hook_text = " ".join(str(x).strip() for x in lines if str(x).strip())

    hook_end_beat = markers.get("HOOK_END")
    if hook_end_beat is not None:
        hook_t_end = max(1.0, min(dur * 0.45, float(hook_end_beat["t_sec"])))
    else:
        hook_t_end = min(dur, DEFAULT_HOOK_END_U * dur)
    if hook_mode == "unresolved_question":
        hook_t_end = min(hook_t_end, max(1.0, reveal_u * dur - 0.5))

    hud = _get_attr(spec, "hud", None)
    raw_beats = list(_get_attr(hud, "minimal_beats", None) or [])

    resolved_beats: list[dict[str, Any]] = []
    has_explicit_reveal = False
    ans_low = answer.lower()

    for idx, b in enumerate(raw_beats):
        bid = str(_get_attr(b, "id", f"beat_{idx + 1}"))
        marker = str(_get_attr(b, "marker", "") or "").strip().upper()
        text = str(_get_attr(b, "text", "") or "").strip()
        is_reveal = bool(_get_attr(b, "is_reveal", False)) or marker == "REVEAL"
        if ans_low and text and ans_low in text.lower():
            is_reveal = True
        if is_reveal and not text and answer:
            text = answer
        if is_reveal:
            has_explicit_reveal = True

        u_start = _get_attr(b, "u_start", None)
        u_end = _get_attr(b, "u_end", None)
        beat_dur = float(_get_attr(b, "duration_sec", 4.0) or 4.0)
        position = str(_get_attr(b, "position", "top") or "top")
        sync_active_rung = bool(_get_attr(b, "sync_active_rung", False))

        if marker and marker in markers:
            t_start = float(markers[marker]["t_sec"])
        elif u_start is not None:
            t_start = float(u_start) * dur
        elif is_reveal and hook_mode == "unresolved_question":
            t_start = reveal_u * dur
        else:
            raise ValueError(
                f"minimal_beat {bid!r} has neither matching narration marker "
                f"{marker!r} nor explicit u_start"
            )

        if u_end is not None and not (marker and marker in markers):
            t_end = float(u_end) * dur
        else:
            t_end = min(dur, t_start + beat_dur)

        if hook_mode == "unresolved_question" and is_reveal:
            actual_u = t_start / max(dur, 1e-9)
            if actual_u < reveal_u - 1e-6:
                raise ValueError(
                    f"minimal_beat {bid!r} reveals answer at u={actual_u:.4f} "
                    f"(t={t_start:.3f}s), before reveal_u={reveal_u:.2f}"
                )

        resolved_beats.append({
            "id": bid,
            "marker": marker,
            "text": text,
            "t_start": round(t_start, 4),
            "t_end": round(max(t_start + 0.1, t_end), 4),
            "u_start": round(t_start / max(dur, 1e-9), 5),
            "u_end": round(max(t_start + 0.1, t_end) / max(dur, 1e-9), 5),
            "is_reveal": is_reveal,
            "position": position,
            "sync_active_rung": sync_active_rung,
        })

    # If unresolved_question is declared without an explicit reveal beat in
    # hud.minimal_beats, schedule the answer at the REVEAL marker (or reveal_u).
    if hook_mode == "unresolved_question" and answer and not has_explicit_reveal:
        rev_beat = markers.get("REVEAL")
        t_start = float(rev_beat["t_sec"]) if rev_beat is not None else reveal_u * dur
        actual_u = t_start / max(dur, 1e-9)
        if actual_u < reveal_u - 1e-6:
            raise ValueError(
                f"Narration [REVEAL] beat landed at u={actual_u:.4f}, "
                f"before hook_opening.reveal_u={reveal_u:.2f}"
            )
        t_end = min(dur, t_start + 5.0)
        resolved_beats.append({
            "id": "auto_reveal",
            "marker": "REVEAL",
            "text": answer,
            "t_start": round(t_start, 4),
            "t_end": round(t_end, 4),
            "u_start": round(actual_u, 5),
            "u_end": round(t_end / max(dur, 1e-9), 5),
            "is_reveal": True,
            "position": "top",
            "sync_active_rung": False,
        })

    # Sort beats chronologically and clamp overlapping beats at the same position.
    resolved_beats.sort(key=lambda item: item["t_start"])
    for pos in ("top", "lower_third"):
        group = [b for b in resolved_beats if b["position"] == pos]
        for prev, nxt in zip(group, group[1:]):
            if prev["t_end"] > nxt["t_start"]:
                prev["t_end"] = round(max(prev["t_start"] + 0.2, nxt["t_start"] - 0.15), 4)
                prev["u_end"] = round(prev["t_end"] / max(dur, 1e-9), 5)

    # Also ensure hook ends before the first top beat starts.
    top_beats = [b for b in resolved_beats if b["position"] == "top"]
    if top_beats and hook_t_end > top_beats[0]["t_start"]:
        hook_t_end = max(0.5, top_beats[0]["t_start"] - 0.15)

    earliest_answer_u: float | None = None
    for b in resolved_beats:
        if b["is_reveal"] or (ans_low and ans_low in (b["text"] or "").lower()):
            u_val = b["u_start"]
            if earliest_answer_u is None or u_val < earliest_answer_u:
                earliest_answer_u = u_val

    return {
        "duration_sec": dur,
        "hook_mode": hook_mode,
        "reveal_u": reveal_u,
        "hook": {
            "text": hook_text,
            "t_start": 0.0,
            "t_end": round(hook_t_end, 4),
            "u_start": 0.0,
            "u_end": round(hook_t_end / max(dur, 1e-9), 5),
        },
        "beats": resolved_beats,
        "earliest_answer_u": earliest_answer_u,
    }


def _resolve_counter_value(
    live_counter: Any,
    truth_summary: dict[str, Any],
    truth_arrays: dict[str, Any] | None,
    frame_idx: int,
) -> tuple[str, str]:
    """Return (counter_label_upper, formatted_value_with_unit)."""
    if live_counter is None:
        return "", ""
    label = str(_get_attr(live_counter, "counter_label", "") or "").strip()
    key = str(_get_attr(live_counter, "counter_key", "") or "").strip()
    fmt = str(_get_attr(live_counter, "counter_fmt", "{:,.0f}") or "{:,.0f}")
    unit = str(_get_attr(live_counter, "counter_unit", "") or "").strip()
    unit_key = _get_attr(live_counter, "counter_unit_key", None)
    idx_col = _get_attr(live_counter, "counter_index", None)

    val: Any = None
    if truth_arrays and key in truth_arrays:
        arr = truth_arrays[key]
        if len(arr) > 0:
            fi = min(max(0, int(frame_idx)), len(arr) - 1)
            val = float(arr[fi, idx_col]) if (arr.ndim > 1 and idx_col is not None) else float(arr[fi])
    if val is None:
        val = _lookup(truth_summary or {}, key)
    if not unit and unit_key:
        uv = _lookup(truth_summary or {}, str(unit_key))
        unit = str(uv) if uv is not None else ""
    value_text = format_truth_value(val, fmt, unit) if val is not None else ""
    return label.upper(), value_text


def _tabular_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
) -> float:
    """Measure string width with fixed-width tabular digit advance."""
    digit_w = max(draw.textlength(d, font=font) for d in "0123456789")
    total = 0.0
    for ch in str(text):
        total += digit_w if ch.isdigit() else draw.textlength(ch, font=font)
    return total


def _draw_tabular_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
) -> None:
    """Draw string with fixed-width digit cells so updating numbers never jitter."""
    digit_w = max(draw.textlength(d, font=font) for d in "0123456789")
    x, y = float(xy[0]), float(xy[1])
    for ch in str(text):
        if ch.isdigit():
            cw = draw.textlength(ch, font=font)
            draw.text((x + (digit_w - cw) * 0.5, y), ch, font=font, fill=fill)
            x += digit_w
        else:
            draw.text((x, y), ch, font=font, fill=fill)
            x += draw.textlength(ch, font=font)


def _draw_feathered_text_layer(
    size: tuple[int, int],
    draw_commands: list[dict[str, Any]],
    scale: float,
    alpha_mult: float = 1.0,
    strong: bool = False,
) -> Image.Image:
    """Render borderless text with a soft glyph-shaped dark scrim + drop shadow.

    Strictly zero rectangles, zero rounded-rect boxes, zero solid panels: the
    scrim is generated solely by blurring the rasterized glyph mask itself.
    Static text layers are cached across frames and blurred within the tight
    glyph bounding box (using OpenCV when available) for fast multi-threaded
    compositing. ``strong`` widens and deepens the scrim, for text such as the
    counter that stays put while bright things pass behind it.
    """
    w, h = int(size[0]), int(size[1])
    if not draw_commands or alpha_mult <= 1e-4:
        return Image.new("RGBA", (w, h), (0, 0, 0, 0))

    alpha_q = round(float(alpha_mult), 3)
    cache_key = (
        w,
        h,
        round(float(scale), 4),
        alpha_q,
        bool(strong),
        tuple(
            (
                round(float(cmd["xy"][0]), 1),
                round(float(cmd["xy"][1]), 1),
                str(cmd["text"]),
                getattr(cmd["font"], "size", 0),
                tuple(cmd["fill"]),
                bool(cmd.get("tabular", False)),
            )
            for cmd in draw_commands
        ),
    )
    with _FEATHER_CACHE_LOCK:
        cached = _FEATHER_CACHE.get(cache_key)
        if cached is not None:
            _FEATHER_CACHE.move_to_end(cache_key)
            return cached

    # 1. Rasterize pure glyph alpha mask on a blank L image
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    for cmd in draw_commands:
        if cmd.get("tabular"):
            _draw_tabular_text(mdraw, cmd["xy"], cmd["text"], cmd["font"], 255)
        else:
            mdraw.text(cmd["xy"], cmd["text"], font=cmd["font"], fill=255)

    bbox = mask.getbbox()
    if bbox is None:
        return Image.new("RGBA", (w, h), (0, 0, 0, 0))

    wide_r = max(2.0, (16.0 if strong else 10.0) * scale)

    def halo(blurred: np.ndarray) -> np.ndarray:
        if strong:  # levels off smoothly, so it never turns into a flat panel
            return 116.0 * (1.0 - np.exp(-blurred / 22.0))
        return np.clip(blurred * 1.15, 0.0, 105.0)

    tight_r = max(1.0, 3.0 * scale)
    dy = max(1, int(round(3.0 * scale)))
    pad = int(math.ceil(wide_r * 3.2)) + dy + 4
    bx0 = max(0, bbox[0] - pad)
    by0 = max(0, bbox[1] - pad)
    bx1 = min(w, bbox[2] + pad)
    by1 = min(h, bbox[3] + pad)

    # 2 & 3. Soft wide feathered halo + tight drop shadow strictly inside glyph ROI
    roi_mask = mask.crop((bx0, by0, bx1, by1))
    roi_w, roi_h = bx1 - bx0, by1 - by0
    if _cv2 is not None:
        m_arr = np.asarray(roi_mask, dtype=np.float32)
        wide_arr = _cv2.GaussianBlur(m_arr, (0, 0), sigmaX=wide_r, sigmaY=wide_r)
        wide_alpha = halo(wide_arr)
        sh_arr = np.zeros_like(m_arr)
        if dy < roi_h:
            sh_arr[dy:, :] = m_arr[:-dy, :]
        tight_arr = _cv2.GaussianBlur(sh_arr, (0, 0), sigmaX=tight_r, sigmaY=tight_r)
        tight_alpha = np.clip(tight_arr * 0.95, 0.0, 200.0)
    else:
        wide_blur = roi_mask.filter(ImageFilter.GaussianBlur(radius=wide_r))
        wide_alpha = halo(np.asarray(wide_blur, dtype=np.float32))
        shadow_roi = Image.new("L", (roi_w, roi_h), 0)
        shadow_roi.paste(roi_mask, (0, dy))
        tight_blur = shadow_roi.filter(ImageFilter.GaussianBlur(radius=tight_r))
        tight_alpha = np.clip(np.asarray(tight_blur, dtype=np.float32) * 0.95, 0.0, 200.0)

    scrim_alpha = np.maximum(wide_alpha, tight_alpha)
    if alpha_mult < 1.0:
        scrim_alpha *= float(alpha_mult)

    scrim_roi = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)
    scrim_roi[..., 0] = 4
    scrim_roi[..., 1] = 6
    scrim_roi[..., 2] = 10
    scrim_roi[..., 3] = np.clip(np.round(scrim_alpha), 0, 255).astype(np.uint8)

    # 4. Crisp foreground glyphs composited inside ROI, then pasted into full frame
    fg_roi = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg_roi)
    for cmd in draw_commands:
        fill = cmd["fill"]
        if alpha_mult < 1.0:
            fill = (fill[0], fill[1], fill[2], int(round(fill[3] * alpha_mult)))
        rel_xy = (float(cmd["xy"][0]) - bx0, float(cmd["xy"][1]) - by0)
        if cmd.get("tabular"):
            _draw_tabular_text(fdraw, rel_xy, cmd["text"], cmd["font"], fill)
        else:
            fdraw.text(rel_xy, cmd["text"], font=cmd["font"], fill=fill)

    comp_roi = Image.alpha_composite(Image.fromarray(scrim_roi, mode="RGBA"), fg_roi)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(comp_roi, (bx0, by0))

    with _FEATHER_CACHE_LOCK:
        _FEATHER_CACHE[cache_key] = out
        while len(_FEATHER_CACHE) > _FEATHER_CACHE_MAX:
            _FEATHER_CACHE.popitem(last=False)
    return out


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], margin: float = 8.0) -> bool:
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


TAG_PX, TAG_NOTE_PX = 32.0, 22.0


def tag_box(text: str, note: str, side: str, u: float, v: float, r_px: float, scale: float
            ) -> tuple[float, float, float, float]:
    """Where a name tag's words sit beside a body of radius ``r_px``."""
    big = _load_font(max(10, int(round(TAG_PX * scale))), bold=True)
    w = big.getlength(text)
    h = 40.0 * scale
    if note:
        w = max(w, _load_font(max(8, int(round(TAG_NOTE_PX * scale))), bold=True).getlength(note))
        h += 28.0 * scale
    away = r_px + 40.0 * scale
    x0, y0 = {"right": (u + away, v - 0.5 * h), "left": (u - away - w, v - 0.5 * h),
              "above": (u - 0.5 * w, v - away - h), "below": (u - 0.5 * w, v + away)}[side]
    return (x0, y0, x0 + w, y0 + h)


def _place_minimal_callouts(
    anchors_frame: dict[str, Any] | None,
    *,
    size: tuple[int, int],
    max_callouts: int,
    avoid_boxes: list[tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Place at most max_callouts (<= 3) borderless anchor callouts inside safe zone."""
    cap = min(MAX_MINIMAL_CALLOUTS, max(0, int(max_callouts)))
    if cap == 0 or not anchors_frame:
        return []
    anchors = anchors_frame.get("anchors") or {}
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    font = _load_font(max(10, int(round(24 * scale))), bold=True)
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

    candidates: list[tuple[float, str, dict[str, Any]]] = []
    for name, rec in anchors.items():
        if not isinstance(rec, dict):
            continue
        if not rec.get("in_frame", True) or float(rec.get("z_cam", 1.0)) <= 0.0:
            continue
        u = float(rec.get("u", -1.0))
        v = float(rec.get("v", -1.0))
        if not (0.0 <= u <= width and 0.0 <= v <= height):
            continue
        if float(rec.get("label_alpha", 1.0)) <= 0.004:
            continue
        r_px = float(rec.get("r_px", 10.0) or 10.0)
        candidates.append((r_px, str(name), rec))

    # Largest hero/primary anchors first
    candidates.sort(key=lambda item: (-item[0], item[1]))

    placed: list[dict[str, Any]] = []
    occupied = list(avoid_boxes)
    text_h = 30.0 * scale

    for r_px, name, rec in candidates:
        if len(placed) >= cap:
            break
        u = float(rec["u"])
        v = float(rec["v"])
        tag = rec.get("tag")
        if tag:
            # Planned for the whole film in sim_core.kit_tags: one side, no jumps.
            side, r_px = str(rec["label_side"]), float(tag["r_px"])
            box = tag_box(tag["text"], tag["note"], side, u, v, r_px, scale)
            if is_box_in_safe_zone(BBox(*box), width=width, height=height)[0] and not any(
                    _overlaps(box, occ, margin=6.0 * scale) for occ in occupied):
                placed.append({"name": name, "label": tag["text"], "note": tag["note"],
                               "anchor": (u, v), "r_px": r_px, "box": box, "side": side,
                               "alpha": float(rec.get("label_alpha", 1.0)), "tag": True})
                occupied.append(box)
            continue
        label = name.upper()
        tw = scratch.textlength(label, font=font)
        tick = max(24.0 * scale, min(r_px * 0.6 + 22.0 * scale, 90.0 * scale))

        # Try 4 clean radial slots around anchor
        slots = [
            (u + tick, v - text_h * 0.5, "right"),
            (u - tick - tw, v - text_h * 0.5, "left"),
            (u - tw * 0.5, v - tick - text_h, "above"),
            (u - tw * 0.5, v + tick, "below"),
        ]
        want = rec.get("label_side")
        slots.sort(key=lambda slot: slot[2] != want)
        for x0, y0, side in slots:
            box = (x0, y0, x0 + tw, y0 + text_h)
            bbox = BBox(box[0], box[1], box[2], box[3], kind="callout", label_id=name)
            if not is_box_in_safe_zone(bbox, width=width, height=height)[0]:
                continue
            if any(_overlaps(box, occ, margin=10.0 * scale) for occ in occupied):
                continue
            placed.append({
                "name": name,
                "label": label,
                "anchor": (u, v),
                "box": box,
                "side": side,
                "alpha": float(rec.get("label_alpha", 1.0)),
            })
            occupied.append(box)
            break
    return placed


def minimal_frame_layout(
    spec: Any,
    t_sec: float,
    frame_idx: int,
    *,
    truth_summary: dict[str, Any] | None = None,
    truth_arrays: dict[str, Any] | None = None,
    anchors_frame: dict[str, Any] | None = None,
    beats_payload: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute exact per-frame elements and bounding boxes for minimal_narrated_v1."""
    if size is None:
        res = _get_attr(spec, "resolution", (1080, 1920))
        size = (int(res[0]), int(res[1]))
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    dur = float(_get_attr(spec, "duration_sec", 50.0))
    sched = schedule if schedule is not None else resolve_minimal_schedule(spec, beats_payload, dur)

    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    margin_x = 68.0 * scale
    top_max_w = (1016.0 - 68.0) * scale - 16.0 * scale
    low_max_w = (890.0 - 68.0) * scale - 16.0 * scale

    elements: dict[str, Any] = {
        "hook": None,
        "beats": [],
        "counter": None,
        "callouts": [],
        "boxes": [],
        "text_boxes": [],
    }
    avoid: list[tuple[float, float, float, float]] = []

    # 1. Hook text (frame 0 at full alpha)
    hook_info = sched["hook"]
    h_alpha = _window_alpha(
        t_sec,
        hook_info["t_start"],
        hook_info["t_end"],
        instant_frame0=True,
    )
    if hook_info["text"] and h_alpha > 0.004:
        h_font = _load_font(max(12, int(round(50 * scale))), bold=True)
        lines = _wrap(scratch, hook_info["text"], h_font, top_max_w)[:3]
        line_h = 62.0 * scale
        y0 = 204.0 * scale
        max_lw = max(scratch.textlength(ln, font=h_font) for ln in lines)
        box = (margin_x, y0, margin_x + max_lw, y0 + line_h * len(lines))
        elements["hook"] = {
            "text": hook_info["text"],
            "lines": lines,
            "alpha": h_alpha,
            "box": box,
            "y0": y0,
            "line_h": line_h,
            "font_px": 50.0 * scale,
        }
        avoid.append(box)
        elements["boxes"].append(("hook", box))
        elements["text_boxes"].append(box)

    # 2. Active narration beats
    ladder_home_ref = next(
        (
            str(_get_attr(a, "home_reference", "") or "")
            for a in (_get_attr(spec, "actors", None) or [])
            if _get_attr(a, "kind", "") == "scale_journey"
            and _get_attr(a, "home_reference", "")
        ),
        "",
    )
    for beat in sched["beats"]:
        b_alpha = _window_alpha(t_sec, beat["t_start"], beat["t_end"])
        if b_alpha <= 0.004:
            continue
        text = beat["text"]
        if beat.get("sync_active_rung"):
            rung_now = active_rung_at(
                truth_summary,
                truth_arrays,
                frame_idx=frame_idx,
                t_sec=t_sec,
                duration_sec=dur,
            )
            if rung_now is not None:
                rname = str(rung_now["name"]).upper()
                if ladder_home_ref and ladder_home_ref.strip().upper() == rname:
                    text = f"{rname}, HOME"
                else:
                    text = rname
        if not text:
            continue
        pos = beat["position"]
        px = 46.0 if beat["is_reveal"] else 40.0
        b_font = _load_font(max(12, int(round(px * scale))), bold=True)
        max_w = top_max_w if pos == "top" else low_max_w
        lines = _wrap(scratch, text, b_font, max_w)[:3]
        line_h = (px + 12.0) * scale
        max_lw = max(scratch.textlength(ln, font=b_font) for ln in lines)
        y0 = 204.0 * scale if pos == "top" else 1180.0 * scale
        box = (margin_x, y0, margin_x + max_lw, y0 + line_h * len(lines))
        elements["beats"].append({
            "id": beat["id"],
            "marker": beat["marker"],
            "is_reveal": beat["is_reveal"],
            "text": text,
            "lines": lines,
            "alpha": b_alpha,
            "box": box,
            "y0": y0,
            "line_h": line_h,
            "font_px": px * scale,
        })
        avoid.append(box)
        elements["boxes"].append((f"beat:{beat['id']}", box))
        elements["text_boxes"].append(box)

    # 3. Bottom-left tabular live counter (ALWAYS prints counter_label + value)
    hud = _get_attr(spec, "hud", None)
    live_counter = _get_attr(hud, "live_counter", None)
    if live_counter is not None:
        c_t0 = float(_get_attr(live_counter, "u_start", 0.0) or 0.0) * dur
        c_t1 = float(_get_attr(live_counter, "u_end", 1.0) or 1.0) * dur
        c_alpha = _window_alpha(
            t_sec,
            c_t0,
            c_t1,
            instant_frame0=(c_t0 <= 1e-9),
            fade_out=0.0 if c_t1 >= dur - 1e-6 else DEFAULT_FADE_OUT_SEC,
        )
        if c_alpha > 0.004:
            label_upper, value_text = _resolve_counter_value(
                live_counter, truth_summary or {}, truth_arrays, frame_idx
            )
            if label_upper and value_text:
                lbl_font = _load_font(max(10, int(round(22 * scale))), bold=True)
                val_font = _load_font(max(12, int(round(48 * scale))), bold=True)
                lbl_w = scratch.textlength(label_upper, font=lbl_font)
                val_w = _tabular_text_width(scratch, value_text, val_font)
                box_w = min(low_max_w, max(lbl_w, val_w))
                y0 = 1380.0 * scale
                box_h = (30.0 + 56.0) * scale
                box = (margin_x, y0, margin_x + box_w, y0 + box_h)
                elements["counter"] = {
                    "label": label_upper,
                    "value": value_text,
                    "alpha": c_alpha,
                    "box": box,
                    "x0": margin_x,
                    "y0": y0,
                }
                avoid.append(box)
                elements["boxes"].append(("counter", box))
                elements["text_boxes"].append(box)

    # Split screen: a small name for each picture, on its side of the dividing line.
    split = next((s for a in (_get_attr(spec, "actors", None) or [])
                  if (s := _get_attr(a, "split", None)) is not None), None)
    elements["split"] = []
    if split is not None:
        t0 = split.start_sec + split.slide_sec
        t1 = split.end_sec - split.slide_sec if split.end_sec is not None else dur + 1.0
        s_alpha = _window_alpha(t_sec, t0, t1)
        s_font = _load_font(max(10, int(round(34 * scale))), bold=True)
        for text, upper in zip(split.labels, (split.put == "bottom", split.put == "top")):
            if not text or s_alpha <= 0.004:
                continue
            y0 = 0.5 * height + (-64.0 if upper else 18.0) * scale
            box = (margin_x, y0, margin_x + scratch.textlength(text, font=s_font),
                   y0 + 44.0 * scale)
            elements["split"].append({"text": text, "alpha": s_alpha, "box": box})
            avoid.append(box)
            elements["boxes"].append((f"split:{text}", box))
            elements["text_boxes"].append(box)

    # 4. Minimal object callouts (at most 3 named anchors)
    show_labels = bool(_get_attr(hud, "show_labels", True))
    max_callouts = int(_get_attr(hud, "max_callouts", MAX_MINIMAL_CALLOUTS))
    if show_labels and max_callouts > 0 and anchors_frame:
        callouts = _place_minimal_callouts(
            anchors_frame,
            size=size,
            max_callouts=max_callouts,
            avoid_boxes=avoid,
        )
        elements["callouts"] = callouts
        for c in callouts:
            elements["boxes"].append((f"callout:{c['name']}", c["box"]))

    return elements


def render_minimal_frame(
    spec: Any,
    t_sec: float,
    frame_idx: int,
    *,
    truth_summary: dict[str, Any] | None = None,
    truth_arrays: dict[str, Any] | None = None,
    anchors_frame: dict[str, Any] | None = None,
    beats_payload: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Image.Image:
    """Render one borderless minimal_narrated_v1 RGBA HUD overlay frame.

    Contains ZERO rounded-rect boxes, panels, or pill fills.
    """
    if size is None:
        res = _get_attr(spec, "resolution", (1080, 1920))
        size = (int(res[0]), int(res[1]))
    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0

    lay = minimal_frame_layout(
        spec,
        t_sec,
        frame_idx,
        truth_summary=truth_summary,
        truth_arrays=truth_arrays,
        anchors_frame=anchors_frame,
        beats_payload=beats_payload,
        schedule=schedule,
        size=size,
    )
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    # 1. Hook text
    hook = lay["hook"]
    if hook is not None:
        h_font = _load_font(max(12, int(round(hook["font_px"]))), bold=True)
        cmds = []
        y = hook["y0"]
        for line in hook["lines"]:
            cmds.append({"xy": (hook["box"][0], y), "text": line, "font": h_font, "fill": _MINT})
            y += hook["line_h"]
        canvas = Image.alpha_composite(
            canvas,
            _draw_feathered_text_layer(size, cmds, scale, alpha_mult=hook["alpha"]),
        )

    # 2. Active kinetic beats
    for beat in lay["beats"]:
        b_font = _load_font(max(12, int(round(beat["font_px"]))), bold=True)
        color = _GOLD if beat["is_reveal"] else _WHITE
        cmds = []
        y = beat["y0"]
        for line in beat["lines"]:
            cmds.append({"xy": (beat["box"][0], y), "text": line, "font": b_font, "fill": color})
            y += beat["line_h"]
        canvas = Image.alpha_composite(
            canvas,
            _draw_feathered_text_layer(size, cmds, scale, alpha_mult=beat["alpha"]),
        )

    # 3. Bottom-left tabular live counter (label + value)
    counter = lay["counter"]
    if counter is not None:
        lbl_font = _load_font(max(10, int(round(22 * scale))), bold=True)
        val_font = _load_font(max(12, int(round(48 * scale))), bold=True)
        cmds = [
            {
                "xy": (counter["x0"], counter["y0"]),
                "text": counter["label"],
                "font": lbl_font,
                "fill": _MINT,
                "tabular": False,
            },
            {
                "xy": (counter["x0"], counter["y0"] + 30.0 * scale),
                "text": counter["value"],
                "font": val_font,
                "fill": _GOLD,
                "tabular": True,
            },
        ]
        canvas = Image.alpha_composite(
            canvas,
            _draw_feathered_text_layer(size, cmds, scale, alpha_mult=counter["alpha"],
                                       strong=True),
        )

    if lay["split"]:
        s_font = _load_font(max(10, int(round(34 * scale))), bold=True)
        canvas = Image.alpha_composite(canvas, _draw_feathered_text_layer(size, [
            {"xy": s["box"][:2], "text": s["text"], "font": s_font, "fill": _MINT}
            for s in lay["split"]], scale, alpha_mult=lay["split"][0]["alpha"]))

    # 4. Minimal object callouts (thin leader tick + borderless label)
    if lay["callouts"]:
        ticks = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(ticks)
        c_font = _load_font(max(10, int(round(24 * scale))), bold=True)
        labels = []
        for c in lay["callouts"]:
            u, v = c["anchor"]
            x0, y0, x1, y1 = c["box"]
            if c.get("tag"):
                # A short line from the body's edge; nothing is drawn on the body.
                dx, dy = {"right": (1, 0), "left": (-1, 0), "above": (0, -1),
                          "below": (0, 1)}[c["side"]]
                a, b = c["r_px"] + 8.0 * scale, c["r_px"] + 30.0 * scale
                if _get_attr(_get_attr(spec, "hud", None), "tag_ring", False):
                    b = a + (b - a) * c["alpha"]
                    shine = 4.0 * c["alpha"] * (1.0 - c["alpha"])      # only while it arrives or leaves
                    r0 = c["r_px"] + (6.0 + 16.0 * c["alpha"]) * scale
                    if shine > 0.01:
                        # Drawn four times larger, then shrunk, so the edge is smooth.
                        half = int(math.ceil(r0 + 8.0 * scale))
                        big_ring = Image.new("L", (8 * half, 8 * half), 0)
                        rdraw = ImageDraw.Draw(big_ring)
                        for wide, level in ((7.0, 45), (4.0, 70), (1.8, 190)):
                            r1 = 4.0 * (r0 + 0.5 * wide * scale)
                            mid = 4.0 * half
                            rdraw.ellipse([mid - r1, mid - r1, mid + r1, mid + r1],
                                          outline=int(round(level * shine)),
                                          width=max(1, int(round(4.0 * wide * scale))))
                        ring = big_ring.resize((2 * half, 2 * half), Image.Resampling.BOX)
                        patch = Image.new("RGBA", ring.size, (*_MINT[:3], 0))
                        patch.putalpha(ring)
                        ticks.paste(patch, (int(round(u)) - half, int(round(v)) - half))
                tdraw.line([u + a * dx, v + a * dy, u + b * dx, v + b * dy],
                           fill=(*_MUTED[:3], int(round(150 * c["alpha"]))),
                           width=max(1, int(round(2.0 * scale))))
                big = _load_font(max(10, int(round(TAG_PX * scale))), bold=True)
                rows = [(c["label"], big, _WHITE, y0)]
                if c["note"]:
                    rows.append((c["note"], _load_font(
                        max(8, int(round(TAG_NOTE_PX * scale))), bold=True), _MUTED,
                        y0 + 40.0 * scale))
                for words, font, fill, top in rows:
                    w = font.getlength(words)
                    left = {"right": x0, "left": x1 - w}.get(c["side"], 0.5 * (x0 + x1 - w))
                    labels.append((c["alpha"], {"xy": (left, top), "text": words,
                                                "font": font, "fill": fill}))
                continue
            if c["side"] == "right":
                lx, ly = x0 - 6.0 * scale, (y0 + y1) * 0.5
            elif c["side"] == "left":
                lx, ly = x1 + 6.0 * scale, (y0 + y1) * 0.5
            elif c["side"] == "above":
                lx, ly = (x0 + x1) * 0.5, y1 + 4.0 * scale
            else:
                lx, ly = (x0 + x1) * 0.5, y0 - 4.0 * scale
            tdraw.line(
                [u, v, lx, ly],
                fill=(76, 201, 240, int(round(170 * c["alpha"]))),
                width=max(1, int(round(1.5 * scale))),
            )
            r_dot = 3.5 * scale
            tdraw.ellipse(
                [u - r_dot, v - r_dot, u + r_dot, v + r_dot],
                fill=(*_CYAN[:3], int(round(255 * c["alpha"]))),
            )
            labels.append((c["alpha"], {"xy": (x0, y0), "text": c["label"],
                                        "font": c_font, "fill": _MUTED}))
        canvas = Image.alpha_composite(canvas, ticks)
        for alpha in sorted({a for a, _ in labels}):
            canvas = Image.alpha_composite(canvas, _draw_feathered_text_layer(
                size, [cmd for a, cmd in labels if a == alpha], scale,
                alpha_mult=alpha))

    return canvas


def detect_rounded_rect_panels(overlay: Image.Image | np.ndarray) -> dict[str, Any]:
    """Detect rounded-rect textbox / pill panel pixels in a HUD RGBA alpha channel.

    Detection method:
    1. A rounded-rect textbox panel (e.g. five_cards.py _PILL alpha=178) paints a
       large connected uniform semi-opaque plateau (60 <= alpha <= 245) with
       zero 3x3 local alpha gradient, OR a solid opaque block (>= 36x18 px all
       with alpha >= 120).
    2. Feathered borderless typography (minimal_narrated_v1) has smooth Gaussian
       alpha gradients everywhere around thin glyph strokes (< 12 px stroke
       width), so zero pixels belong to any uniform-alpha rectangular panel.

    Returns {panel_pixels, plateau_pixels, solid_block_pixels, method}.
    """
    if isinstance(overlay, Image.Image):
        arr = np.asarray(overlay.convert("RGBA"), dtype=np.uint8)
        alpha = arr[..., 3]
    else:
        arr = np.asarray(overlay)
        alpha = arr[..., 3] if arr.ndim == 3 and arr.shape[2] >= 4 else arr
        alpha = alpha.astype(np.uint8)

    h, w = alpha.shape
    if h < 20 or w < 40:
        return {
            "panel_pixels": 0,
            "plateau_pixels": 0,
            "solid_block_pixels": 0,
            "method": "alpha_uniform_plateau_and_solid_block_36x18",
        }

    # Check 1: Uniform semi-opaque interior plateau (60 <= alpha <= 245,
    # zero difference with 4-neighbors) eroded/verified over a 17x17 window
    # so tiny anti-aliasing coincidences never false-trigger while every
    # rounded-rect panel interior lights up strongly.
    semi = (alpha >= 60) & (alpha <= 245)
    flat = np.zeros_like(semi)
    flat[1:-1, 1:-1] = (
        semi[1:-1, 1:-1]
        & (alpha[1:-1, 1:-1] == alpha[:-2, 1:-1])
        & (alpha[1:-1, 1:-1] == alpha[2:, 1:-1])
        & (alpha[1:-1, 1:-1] == alpha[1:-1, :-2])
        & (alpha[1:-1, 1:-1] == alpha[1:-1, 2:])
    )
    # 2D integral image over 15x25 window: a uniform panel has full 15x25 flat blocks.
    win_h, win_w = 15, 25
    cs = np.pad(flat.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    box_sum = cs[win_h:, win_w:] - cs[:-win_h, win_w:] - cs[win_h:, :-win_w] + cs[:-win_h, :-win_w]
    plateau_mask = box_sum >= int(win_h * win_w * 0.90)
    plateau_pixels = int(plateau_mask.sum())

    # Check 2: Any solid opaque rectangular block >= 36x18 px with alpha >= 120
    # (catches opaque boxes even if gradient-filled).
    opaque = (alpha >= 120).astype(np.int32)
    sh, sw = 18, 36
    ocs = np.pad(opaque, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ob_sum = ocs[sh:, sw:] - ocs[:-sh, sw:] - ocs[sh:, :-sw] + ocs[:-sh, :-sw]
    solid_block_pixels = int((ob_sum == sh * sw).sum())

    panel_pixels = max(plateau_pixels, solid_block_pixels)
    return {
        "panel_pixels": panel_pixels,
        "plateau_pixels": plateau_pixels,
        "solid_block_pixels": solid_block_pixels,
        "method": "alpha_uniform_plateau_and_solid_block_36x18",
    }


def _srgb_to_linear(v255: np.ndarray) -> np.ndarray:
    c = np.asarray(v255, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def borderless_text_contrast(
    luma_frame: np.ndarray,
    text_boxes: list[tuple[float, float, float, float]],
) -> dict[str, Any]:
    """Measure WCAG contrast directly on rendered borderless text boxes.

    Samples ink luminance (top bright pixels > 160/255) against the dark
    feathered glyph scrim / local background (P10 luminance inside the padded
    text box). Returns worst contrast across active text boxes.
    """
    luma = np.asarray(luma_frame, dtype=float)
    h, w = luma.shape[:2]
    measured: list[float] = []
    details: list[dict[str, Any]] = []
    pad = 12
    for box in text_boxes or ():
        x0 = max(0, int(math.floor(box[0])) - pad)
        y0 = max(0, int(math.floor(box[1])) - pad)
        x1 = min(w, int(math.ceil(box[2])) + pad)
        y1 = min(h, int(math.ceil(box[3])) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        crop = luma[y0:y1, x0:x1]
        bright_frac = float((crop > 160).mean())
        if bright_frac <= 0.0:
            details.append({"box": [x0, y0, x1, y1], "contrast": None, "bright_frac": 0.0})
            continue
        lum = _srgb_to_linear(crop)
        ink_pct = min(99.5, max(90.0, 100.0 - 45.0 * bright_frac))
        hi = float(np.percentile(lum, ink_pct))
        lo = float(np.percentile(lum, 10))
        ratio = round((hi + 0.05) / (lo + 0.05), 3)
        measured.append(ratio)
        details.append({
            "box": [x0, y0, x1, y1],
            "contrast": ratio,
            "bright_frac": round(bright_frac, 4),
        })
    return {
        "contrast": min(measured) if measured else None,
        "boxes": details,
    }
