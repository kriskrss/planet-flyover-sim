"""Lissajous figure inset for orbit-event sonification films.

The bake (sim_core.orbit_events) computes each pair's figure at
the true period ratio and stores unit-box points in the scene
package actor record. This layer draws the figure in a top-right
inset that fades in on the baked lissajous_alpha array, with a
live dot at the pair's current phases from the baked phase array.
The inset stays readable while the camera tilts to the side view,
where the 3D orbit rings flatten into the wave the cards name.

Geometry: inset box at top right, clear of Card 1 (top centre,
gone before the fade) and the bottom cards. Two figures stack in
one panel with a ratio label under each.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_PILL = (8, 12, 20, 178)
_PILL_EDGE = (76, 201, 240, 120)
_WHITE = (244, 247, 250, 255)
_MUTED = (190, 202, 216, 255)


def _hex_rgb(color_hex: str) -> tuple[int, int, int]:
    text = str(color_hex).strip().lstrip("#")
    if len(text) != 6:
        return (255, 210, 125)
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def lissajous_config(spec: Any, truth_summary: dict | None,
                     truth_arrays: dict | None) -> dict | None:
    """Resolve the inset config from the spec actor, or None.

    The curves themselves come from the scene package actor record
    when present in the truth summary's orbit actor mirror; the
    spec declaration names the pairs and the bake's truth arrays
    carry alpha and phase. Fails loud when a film declares pairs
    but the bake arrays are missing, so the figure cannot silently
    vanish.
    """
    actors = getattr(spec, "actors", []) or []
    actor = next((a for a in actors
                  if getattr(a, "kind", "") == "orbit_event_trigger"),
                 None)
    if actor is None or not getattr(actor, "lissajous_pairs", None):
        return None
    prefix = f"actor_{actor.id}"
    alpha_key = f"{prefix}_lissajous_alpha"
    phase_key = f"{prefix}_phase_cycles"
    arrays = truth_arrays or {}
    if alpha_key not in arrays or phase_key not in arrays:
        raise ValueError(
            f"lissajous inset needs baked arrays {alpha_key!r} and "
            f"{phase_key!r}; re-bake the film")
    # Curves: recompute from the declared periods at the true
    # ratio. This is the same computation the bake records in the
    # scene package (sim_core.orbit_events.lissajous_points); the
    # HUD recomputes so composite needs no scene package read.
    from sim_core.orbit_events import (
        OrbitEventBody, TempoSchedule, lissajous_points)

    tempo = TempoSchedule(
        speedup_start=float(actor.speedup_start),
        speedup_final=float(actor.speedup_final),
        hold_until_sec=float(actor.hold_until_sec),
        ramp_end_sec=float(actor.ramp_end_sec))
    bodies = {b.name: OrbitEventBody(
        name=b.name, period_days=float(b.period_days),
        orbit_radius_units=float(b.orbit_radius_units),
        radius_units=float(b.radius_units), color_hex=b.color_hex,
        phase0_cycles=float(b.phase0_cycles))
        for b in actor.bodies}
    body_index = {b.name: i for i, b in enumerate(actor.bodies)}
    curves = []
    for pair in actor.lissajous_pairs:
        bx, by = bodies[pair[0]], bodies[pair[1]]
        curves.append({
            "pair": [str(pair[0]), str(pair[1])],
            "ratio": float(by.period_seconds / bx.period_seconds),
            "color_hex": bx.color_hex,
            "points": lissajous_points(bx, by, tempo),
            "x_index": body_index[pair[0]],
            "y_index": body_index[pair[1]],
        })
    return {
        "alpha_key": alpha_key,
        "phase_key": phase_key,
        "curves": curves,
    }


def render_lissajous_layer(config: dict, truth_arrays: dict,
                           frame_idx: int,
                           size: tuple[int, int] = (1080, 1920),
                           ) -> Image.Image | None:
    """Full-frame transparent layer with the inset, or None."""
    alpha_arr = truth_arrays[config["alpha_key"]]
    phase_arr = truth_arrays[config["phase_key"]]
    idx = min(max(int(frame_idx), 0), len(alpha_arr) - 1)
    alpha = float(alpha_arr[idx])
    if alpha <= 0.01:
        return None
    width, height = size
    scale = width / 1080.0
    from hud_overlay.five_cards import _load_font

    curves = config["curves"]
    panel_w = 340 * scale
    fig_h = 240 * scale
    label_h = 44 * scale
    panel_h = 58 * scale + len(curves) * (fig_h + label_h) \
        + 18 * scale
    x1 = width - 36 * scale
    x0 = x1 - panel_w
    y0 = 120 * scale
    y1 = y0 + panel_h

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    a = int(255 * alpha)
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=24 * scale,
        fill=(_PILL[0], _PILL[1], _PILL[2], int(_PILL[3] * alpha)),
        outline=(_PILL_EDGE[0], _PILL_EDGE[1], _PILL_EDGE[2],
                 int(_PILL_EDGE[3] * alpha)),
        width=max(1, int(2 * scale)))
    title_font = _load_font(int(26 * scale), bold=True)
    draw.text(((x0 + x1) / 2, y0 + 30 * scale), "LISSAJOUS",
              font=title_font,
              fill=(_WHITE[0], _WHITE[1], _WHITE[2], a),
              anchor="mm")
    label_font = _load_font(int(24 * scale), bold=False)
    cy = y0 + 58 * scale
    for curve in curves:
        pts = np.asarray(curve["points"], dtype=np.float64)
        cx = (x0 + x1) / 2
        fig_cy = cy + fig_h / 2
        amp_x = panel_w * 0.40
        amp_y = fig_h * 0.42
        screen = [(cx + float(px) * amp_x,
                   fig_cy - float(py) * amp_y) for px, py in pts]
        rgb = _hex_rgb(curve["color_hex"])
        draw.line(screen + [screen[0]],
                  fill=(rgb[0], rgb[1], rgb[2], a),
                  width=max(1, int(3 * scale)))
        # Live dot at the pair's current phases: x from one
        # body's phase, y from the other's, the same pairing the
        # figure is drawn from.
        phi_x = float(phase_arr[idx, curve["x_index"]])
        phi_y = float(phase_arr[idx, curve["y_index"]])
        dot_x = cx + np.cos(2.0 * np.pi * phi_x) * amp_x
        dot_y = fig_cy - np.sin(2.0 * np.pi * phi_y) * amp_y
        r = 9 * scale
        draw.ellipse([dot_x - r, dot_y - r, dot_x + r, dot_y + r],
                     fill=(255, 255, 255, a))
        pair = curve["pair"]
        label = (f"{pair[0]} x {pair[1]}  "
                 f"{curve['ratio']:.3f} : 1")
        draw.text((cx, cy + fig_h + label_h / 2), label,
                  font=label_font,
                  fill=(_MUTED[0], _MUTED[1], _MUTED[2], a),
                  anchor="mm")
        cy += fig_h + label_h
    return layer
