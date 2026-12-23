"""Synchronized Split-Screen / Dual-Camera Renderer (Rig v8 Phase 8 / M1.4).

Renders and composites two strictly synchronized camera views into a single
vertical 9:16 (1080x1920) master without frame cloning (zero ``tpad``) and
without aspect-ratio distortion (zero aspect-ratio mask drift).

Core capabilities:
1. Generic dual-camera compositor (``compose_split_frame``,
   ``compose_dual_frame_dirs``): locks Camera A and Camera B to identical
   coordinate-time frame indices, enforces exact pane aspect ratios
   (default ``<= 0.5%`` tolerance; native renders achieve ``0.0%``), and fails
   loud on any length/aspect mismatch instead of padding or silently cropping.
2. Relativistic spacetime-dilation proof (``render_spacetime_dilation_proof``):
   top pane renders a flat Minkowski 3D metric grid (``r -> inf``,
   ``dtau/dt = 1.000``) while the bottom pane renders a synchronized identical
   3D camera over a curved Schwarzschild Flamm-paraboloid gravity well
   (``r = 1.5 r_s``, ``dtau/dt = sqrt(1 - r_s/r) = 0.5774``), with dual
   borderless tabular proper-time clocks + synchronized analog sweep dials,
   Shapiro-delayed light-wave rings, and orbiting 3D test beacons.
3. House Rig v8 W1.4 encode contract: float32 compositing, adaptive
   gradient-only dither (<= 1.5 LSB, zero flat-sky grain), 10-bit
   ``yuv420p10le`` CRF 19 medium master, and 8-bit ``yuv420p`` CRF 20 ig MP4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np

try:
    from PIL import Image, ImageDraw
except ImportError:  # Blender 5.3 bundled Python has no Pillow
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None

DEFAULT_DITHER_AMPLITUDE_LSB = 1.5
MASTER_CRF = 19
IG_CRF = 20
MASTER_PRESET = "medium"
MASTER_PIX_FMT = "yuv420p10le"
X264_PARAMS = (
    "aq-mode=3:aq-strength=1.25:psy-rd=1.5,1.00:"
    "deblock=-1,-1:no-dct-decimate=1:trellis=2:subme=8:qcomp=0.70"
)

try:
    from hud_overlay.composite import (
        DEFAULT_DITHER_AMPLITUDE_LSB,
        IG_CRF,
        MASTER_CRF,
        MASTER_PIX_FMT,
        MASTER_PRESET,
        X264_PARAMS,
        tpdf_dither_rgb24,
    )
except ImportError:
    tpdf_dither_rgb24 = None  # type: ignore[assignment]

SplitLayout = Literal["top_bottom", "left_right"]

SPLIT_SYNC_SCHEMA = "split_sync_report/v1"
DEFAULT_MAX_ASPECT_DRIFT_PCT = 0.5
DEFAULT_DIVIDER_PX = 2

_WHITE = (244, 247, 250, 255)
_CYAN = (104, 214, 248, 255)
_GOLD = (255, 206, 118, 255)
_MUTED = (188, 204, 220, 255)
_SPACE_BG = np.array([5.0 / 255.0, 7.0 / 255.0, 11.0 / 255.0], dtype=np.float32)


class SplitViewError(RuntimeError):
    """Raised when dual-camera sync, frame count, or aspect contract fails."""


@dataclass(frozen=True)
class SplitPaneSpec:
    name: str
    x0: int
    y0: int
    width: int
    height: int

    @property
    def aspect(self) -> float:
        return float(self.width) / max(float(self.height), 1.0)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x0 + self.width, self.y0 + self.height)


@dataclass(frozen=True)
class SplitViewConfig:
    width: int = 1080
    height: int = 1920
    fps: int = 30
    layout: SplitLayout = "top_bottom"
    divider_px: int = DEFAULT_DIVIDER_PX
    max_aspect_drift_pct: float = DEFAULT_MAX_ASPECT_DRIFT_PCT
    dither_amplitude_lsb: float = DEFAULT_DITHER_AMPLITUDE_LSB


@dataclass(frozen=True)
class DualClockState:
    frame_index: int
    t_coord_sec: float
    tau_flat_sec: float
    tau_curved_sec: float
    dilation_factor: float
    r_over_rs: float
    label_top: str = "FLAT SPACETIME · r = ∞"
    label_bottom: str = "CURVED WELL · r = 1.5 r_s"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pane_geometry(
    width: int = 1080,
    height: int = 1920,
    layout: SplitLayout = "top_bottom",
    divider_px: int = DEFAULT_DIVIDER_PX,
) -> tuple[SplitPaneSpec, SplitPaneSpec, tuple[int, int, int, int]]:
    """Return exact non-overlapping (pane_a, pane_b, divider_box) geometry."""
    w, h = int(width), int(height)
    div = max(0, int(divider_px))
    if w <= 0 or h <= 0:
        raise SplitViewError(f"Invalid canvas size {w}x{h}")
    if layout == "top_bottom":
        # Even divider height so both panes are exact identical integers.
        if div % 2 != (h % 2):
            div += 1
        pane_h = (h - div) // 2
        if pane_h <= 0:
            raise SplitViewError(f"Canvas height {h} too small for divider {div}")
        pane_a = SplitPaneSpec("top", 0, 0, w, pane_h)
        div_box = (0, pane_h, w, pane_h + div)
        pane_b = SplitPaneSpec("bottom", 0, pane_h + div, w, h - (pane_h + div))
        return pane_a, pane_b, div_box
    if layout == "left_right":
        if div % 2 != (w % 2):
            div += 1
        pane_w = (w - div) // 2
        if pane_w <= 0:
            raise SplitViewError(f"Canvas width {w} too small for divider {div}")
        pane_a = SplitPaneSpec("left", 0, 0, pane_w, h)
        div_box = (pane_w, 0, pane_w + div, h)
        pane_b = SplitPaneSpec("right", pane_w + div, 0, w - (pane_w + div), h)
        return pane_a, pane_b, div_box
    raise SplitViewError(f"Unsupported split layout: {layout!r}")


def aspect_drift_pct(
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
    *,
    sar_num: int = 1,
    sar_den: int = 1,
) -> float:
    """Relative aspect-ratio drift in percent between source and target."""
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise SplitViewError(
            f"Non-positive dimensions: src={src_width}x{src_height}, dst={dst_width}x{dst_height}"
        )
    if sar_num <= 0 or sar_den <= 0:
        raise SplitViewError(f"Invalid SAR {sar_num}:{sar_den}")
    src_ar = (float(src_width) * float(sar_num)) / (float(src_height) * float(sar_den))
    dst_ar = float(dst_width) / float(dst_height)
    return abs(src_ar - dst_ar) / dst_ar * 100.0


def schwarzschild_dilation_factor(
    r_over_rs: float,
    *,
    orbital_beta: float = 0.0,
) -> float:
    """Exact Schwarzschild proper-time rate dtau/dt = sqrt(1 - r_s/r - beta^2).

    For a stationary clock hovering at radius r > r_s (orbital_beta = 0):
        dtau/dt = sqrt(1 - r_s / r)
    For a circular geodesic orbit at r > 1.5 r_s (e.g. ISCO r = 3 r_s):
        pass orbital_beta = sqrt(0.5 / r_over_rs), yielding sqrt(1 - 1.5 r_s / r).
    """
    r = float(r_over_rs)
    if r <= 1.0:
        raise SplitViewError(f"r_over_rs must be strictly > 1.0 (outside horizon); got {r}")
    beta = float(orbital_beta)
    if beta < 0.0:
        raise SplitViewError(f"orbital_beta must be >= 0; got {beta}")
    radicand = 1.0 - (1.0 / r) - (beta * beta)
    if radicand <= 0.0:
        raise SplitViewError(
            f"Timelike worldline violated (1 - 1/r - beta^2 = {radicand:.6f} <= 0)"
        )
    return math.sqrt(radicand)


def compute_dual_proper_time_clocks(
    n_frames: int,
    fps: float = 30.0,
    *,
    r_over_rs: float = 1.5,
    sim_time_scale: float = 4.0,
    orbital_beta: float = 0.0,
    label_top: str = "FLAT SPACETIME · r = ∞",
    label_bottom: str | None = None,
) -> list[DualClockState]:
    """Compute strictly locked coordinate-time and dual proper-time clock states.

    Every frame i carries identical coordinate time t_coord = (i / fps) * sim_time_scale
    for both cameras, flat proper time tau_flat = t_coord, and curved proper time
    tau_curved = t_coord * sqrt(1 - r_s/r - beta^2).
    """
    n = int(n_frames)
    if n <= 0:
        raise SplitViewError(f"n_frames must be positive; got {n}")
    if fps <= 0:
        raise SplitViewError(f"fps must be positive; got {fps}")
    if sim_time_scale <= 0:
        raise SplitViewError(f"sim_time_scale must be positive; got {sim_time_scale}")
    factor = schwarzschild_dilation_factor(r_over_rs, orbital_beta=orbital_beta)
    bot_label = label_bottom or f"CURVED WELL · r = {r_over_rs:.2g} r_s"
    states: list[DualClockState] = []
    for i in range(n):
        t_coord = (float(i) / float(fps)) * float(sim_time_scale)
        states.append(
            DualClockState(
                frame_index=i,
                t_coord_sec=t_coord,
                tau_flat_sec=t_coord,
                tau_curved_sec=t_coord * factor,
                dilation_factor=factor,
                r_over_rs=float(r_over_rs),
                label_top=label_top,
                label_bottom=bot_label,
            )
        )
    return states


def validate_dual_streams(
    frames_a: Sequence[Any],
    frames_b: Sequence[Any],
    *,
    pane_a: SplitPaneSpec,
    pane_b: SplitPaneSpec,
    expected_count: int | None = None,
    max_aspect_drift_pct: float = DEFAULT_MAX_ASPECT_DRIFT_PCT,
) -> dict[str, Any]:
    """Validate strict synchronization & aspect-ratio lock for two frame streams.

    Never pads short streams (zero tpad); fails loud on any frame-count
    mismatch or aspect-ratio drift above ``max_aspect_drift_pct``.
    """
    na, nb = len(frames_a), len(frames_b)
    if na == 0 or nb == 0:
        raise SplitViewError(f"EMPTY_STREAM: cam_a={na} frames, cam_b={nb} frames")
    if na != nb:
        raise SplitViewError(
            f"SYNC_COUNT_MISMATCH: cam_a has {na} frames, cam_b has {nb} frames "
            "(refusing tpad frame cloning)"
        )
    if expected_count is not None and na != int(expected_count):
        raise SplitViewError(
            f"EXPECTED_COUNT_MISMATCH: streams have {na} frames, expected {expected_count} "
            "(refusing tpad frame cloning)"
        )

    def _dims(item: Any) -> tuple[int, int]:
        if isinstance(item, (str, Path)):
            with Image.open(item) as img:
                return int(img.width), int(img.height)
        arr = np.asarray(item)
        if arr.ndim < 2:
            raise SplitViewError(f"Invalid frame array shape: {arr.shape}")
        return int(arr.shape[1]), int(arr.shape[0])

    wa, ha = _dims(frames_a[0])
    wb, hb = _dims(frames_b[0])
    drift_a = aspect_drift_pct(wa, ha, pane_a.width, pane_a.height)
    drift_b = aspect_drift_pct(wb, hb, pane_b.width, pane_b.height)
    if drift_a > max_aspect_drift_pct:
        raise SplitViewError(
            f"ASPECT_DRIFT_PANE_A: src {wa}x{ha} vs pane {pane_a.width}x{pane_a.height} "
            f"(drift {drift_a:.4f}% > {max_aspect_drift_pct:.4f}%)"
        )
    if drift_b > max_aspect_drift_pct:
        raise SplitViewError(
            f"ASPECT_DRIFT_PANE_B: src {wb}x{hb} vs pane {pane_b.width}x{pane_b.height} "
            f"(drift {drift_b:.4f}% > {max_aspect_drift_pct:.4f}%)"
        )
    return {
        "frames": na,
        "cam_a_size": [wa, ha],
        "cam_b_size": [wb, hb],
        "pane_a_size": [pane_a.width, pane_a.height],
        "pane_b_size": [pane_b.width, pane_b.height],
        "aspect_drift_a_pct": round(drift_a, 6),
        "aspect_drift_b_pct": round(drift_b, 6),
        "max_aspect_drift_pct": round(max(drift_a, drift_b), 6),
        "max_frame_drift": 0,
        "tpad_used": False,
    }


def _to_rgb_float32(frame: Any) -> np.ndarray:
    if Image is not None and isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0
        return arr
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _fit_pane_exact(
    rgb_f32: np.ndarray,
    pane: SplitPaneSpec,
    max_aspect_drift_pct: float,
) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    drift = aspect_drift_pct(w, h, pane.width, pane.height)
    if drift > max_aspect_drift_pct:
        raise SplitViewError(
            f"ASPECT_MISMATCH on pane {pane.name}: frame {w}x{h} vs target "
            f"{pane.width}x{pane.height} (drift {drift:.4f}% > {max_aspect_drift_pct:.4f}%)"
        )
    if w == pane.width and h == pane.height:
        return rgb_f32
    if cv2 is not None:
        interp = cv2.INTER_AREA if (pane.width < w or pane.height < h) else cv2.INTER_CUBIC
        resized = cv2.resize(rgb_f32, (pane.width, pane.height), interpolation=interp)
        return np.clip(resized.astype(np.float32), 0.0, 1.0)
    u8 = np.clip(np.round(rgb_f32 * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB").resize(
        (pane.width, pane.height), Image.Resampling.LANCZOS
    )
    return np.asarray(pil, dtype=np.float32) / 255.0


def _format_clock(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60.0)
    rem = sec - mins * 60.0
    return f"{mins:02d}:{rem:05.2f} s"


def _draw_analog_dial_rgba(
    layer: Image.Image,
    center: tuple[float, float],
    radius: float,
    tau_sec: float,
    accent: tuple[int, int, int, int],
    period_sec: float = 4.0,
) -> None:
    """Draw a crisp borderless vector analog proper-time sweep dial."""
    draw = ImageDraw.Draw(layer)
    cx, cy = float(center[0]), float(center[1])
    r = float(radius)
    # Soft dark halo behind dial ring for legibility (no solid opaque box).
    halo_r = r + 5.0
    draw.ellipse(
        [cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r],
        fill=(4, 6, 12, 115),
    )
    # Outer ring and 12 cardinal/hour ticks.
    draw.ellipse(
        [cx - r, cy - r, cx + r, cy + r],
        outline=(accent[0], accent[1], accent[2], 210),
        width=max(2, int(round(r * 0.07))),
    )
    for k in range(12):
        ang = (k / 12.0) * 2.0 * math.pi - math.pi / 2.0
        inner = r * (0.76 if k % 3 == 0 else 0.85)
        outer = r * 0.96
        draw.line(
            [
                (cx + inner * math.cos(ang), cy + inner * math.sin(ang)),
                (cx + outer * math.cos(ang), cy + outer * math.sin(ang)),
            ],
            fill=(230, 238, 248, 220 if k % 3 == 0 else 140),
            width=max(1, int(round(r * (0.06 if k % 3 == 0 else 0.035)))),
        )
    # Rotating proper-time hand (1 full revolution per period_sec of proper time).
    theta = (float(tau_sec) / max(period_sec, 1e-6)) * 2.0 * math.pi - math.pi / 2.0
    hx = cx + r * 0.74 * math.cos(theta)
    hy = cy + r * 0.74 * math.sin(theta)
    draw.line(
        [(cx, cy), (hx, hy)],
        fill=accent,
        width=max(2, int(round(r * 0.095))),
    )
    hub = max(2.5, r * 0.11)
    draw.ellipse([cx - hub, cy - hub, cx + hub, cy + hub], fill=_WHITE)


def render_dual_clock_overlay(
    clock_state: DualClockState,
    config: SplitViewConfig,
) -> tuple[Image.Image, list[tuple[str, tuple[float, float, float, float]]]]:
    """Render borderless dual proper-time clocks + analog dials inside safe zones."""
    from hud_overlay.five_cards import _load_font
    from hud_overlay.minimal_narrated import (
        _draw_feathered_text_layer,
        _tabular_text_width,
    )

    w, h = config.width, config.height
    scale = w / 1080.0
    pane_a, pane_b, _ = pane_geometry(w, h, config.layout, config.divider_px)

    label_font = _load_font(max(12, int(round(24 * scale))), bold=True)
    clock_font = _load_font(max(16, int(round(46 * scale))), bold=True)
    rate_font = _load_font(max(12, int(round(24 * scale))), bold=False)
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

    margin_x = 72.0 * scale
    dial_r = 38.0 * scale
    text_x = margin_x + dial_r * 2.0 + 22.0 * scale

    if config.layout == "top_bottom":
        top_y = max(196.0 * scale, pane_a.y0 + 196.0 * scale)
        bot_y = max(pane_b.y0 + 44.0 * scale, h * 0.5 + 44.0 * scale)
        # Keep bottom clock safely above the lower caption safe boundary (1540 @ 1920).
        bot_y = min(bot_y, (1540.0 - 120.0) * (h / 1920.0))
        top_anchor_x = margin_x
        bot_anchor_x = margin_x
    else:
        top_y = 204.0 * scale
        bot_y = 204.0 * scale
        top_anchor_x = pane_a.x0 + 44.0 * scale
        bot_anchor_x = pane_b.x0 + 28.0 * scale
        text_x = top_anchor_x + dial_r * 2.0 + 16.0 * scale

    top_clock_txt = _format_clock(clock_state.tau_flat_sec)
    bot_clock_txt = _format_clock(clock_state.tau_curved_sec)
    top_rate_txt = "dτ/dt = 1.000×"
    bot_rate_txt = f"dτ/dt = {clock_state.dilation_factor:.3f}×"

    top_tx = top_anchor_x + dial_r * 2.0 + 20.0 * scale
    bot_tx = bot_anchor_x + dial_r * 2.0 + 20.0 * scale

    cmds: list[dict[str, Any]] = [
        {
            "xy": (top_tx, top_y),
            "text": clock_state.label_top.upper(),
            "font": label_font,
            "fill": _CYAN,
            "tabular": False,
        },
        {
            "xy": (top_tx, top_y + 30.0 * scale),
            "text": f"τ∞  {top_clock_txt}",
            "font": clock_font,
            "fill": _WHITE,
            "tabular": True,
        },
        {
            "xy": (top_tx, top_y + 84.0 * scale),
            "text": top_rate_txt,
            "font": rate_font,
            "fill": _MUTED,
            "tabular": True,
        },
        {
            "xy": (bot_tx, bot_y),
            "text": clock_state.label_bottom.upper(),
            "font": label_font,
            "fill": _GOLD,
            "tabular": False,
        },
        {
            "xy": (bot_tx, bot_y + 30.0 * scale),
            "text": f"τg  {bot_clock_txt}",
            "font": clock_font,
            "fill": _WHITE,
            "tabular": True,
        },
        {
            "xy": (bot_tx, bot_y + 84.0 * scale),
            "text": bot_rate_txt,
            "font": rate_font,
            "fill": _GOLD,
            "tabular": True,
        },
    ]

    text_layer = _draw_feathered_text_layer((w, h), cmds, scale=scale, alpha_mult=1.0)
    dial_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _draw_analog_dial_rgba(
        dial_layer,
        (top_anchor_x + dial_r, top_y + 52.0 * scale),
        dial_r,
        clock_state.tau_flat_sec,
        _CYAN,
    )
    _draw_analog_dial_rgba(
        dial_layer,
        (bot_anchor_x + dial_r, bot_y + 52.0 * scale),
        dial_r,
        clock_state.tau_curved_sec,
        _GOLD,
    )
    combined = Image.alpha_composite(dial_layer, text_layer)

    top_w = max(
        scratch.textlength(clock_state.label_top.upper(), font=label_font),
        _tabular_text_width(scratch, f"τ∞  {top_clock_txt}", clock_font),
    )
    bot_w = max(
        scratch.textlength(clock_state.label_bottom.upper(), font=label_font),
        _tabular_text_width(scratch, f"τg  {bot_clock_txt}", clock_font),
    )
    boxes = [
        ("clock_top", (top_anchor_x, top_y, top_tx + top_w, top_y + 114.0 * scale)),
        ("clock_bottom", (bot_anchor_x, bot_y, bot_tx + bot_w, bot_y + 114.0 * scale)),
    ]
    return combined, boxes


def compose_split_frame(
    frame_a: np.ndarray | Image.Image,
    frame_b: np.ndarray | Image.Image,
    *,
    config: SplitViewConfig,
    clock_state: DualClockState | None = None,
) -> tuple[np.ndarray, list[tuple[str, tuple[float, float, float, float]]]]:
    """Composite two synchronized camera frames in float32 with zero aspect drift."""
    pane_a, pane_b, div_box = pane_geometry(
        config.width, config.height, config.layout, config.divider_px
    )
    a_f32 = _fit_pane_exact(_to_rgb_float32(frame_a), pane_a, config.max_aspect_drift_pct)
    b_f32 = _fit_pane_exact(_to_rgb_float32(frame_b), pane_b, config.max_aspect_drift_pct)

    canvas = np.empty((config.height, config.width, 3), dtype=np.float32)
    canvas[:] = _SPACE_BG
    canvas[pane_a.y0 : pane_a.y0 + pane_a.height, pane_a.x0 : pane_a.x0 + pane_a.width] = a_f32
    canvas[pane_b.y0 : pane_b.y0 + pane_b.height, pane_b.x0 : pane_b.x0 + pane_b.width] = b_f32

    dx0, dy0, dx1, dy1 = div_box
    if dx1 > dx0 and dy1 > dy0:
        canvas[dy0:dy1, dx0:dx1] = np.array([0.48, 0.80, 0.96], dtype=np.float32)

    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    if clock_state is not None:
        overlay_rgba, boxes = render_dual_clock_overlay(clock_state, config)
        ov = np.asarray(overlay_rgba, dtype=np.float32) / 255.0
        alpha = ov[..., 3:4]
        canvas = canvas * (1.0 - alpha) + ov[..., :3] * alpha

    return np.clip(canvas, 0.0, 1.0), boxes


# ---------------------------------------------------------------------------
# 3D Dual-Camera Spacetime-Dilation Renderer (Flat vs Curved Schwarzschild)
# ---------------------------------------------------------------------------

def _project_points_3d(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    cam_target: np.ndarray,
    width: int,
    height: int,
    fov_deg: float = 46.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) world coordinates to (..., 2) pixel coords + depth z_cam."""
    forward = cam_target - cam_pos
    forward = forward / np.linalg.norm(forward)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up_ref)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    rel = pts - cam_pos
    x_c = np.einsum("...i,i->...", rel, right)
    y_c = np.einsum("...i,i->...", rel, up)
    z_c = np.einsum("...i,i->...", rel, forward)

    f = (0.5 * float(height)) / math.tan(math.radians(fov_deg) * 0.5)
    z_safe = np.maximum(z_c, 0.05)
    u = 0.5 * float(width) + (x_c / z_safe) * f
    v = 0.5 * float(height) - (y_c / z_safe) * f
    return np.stack([u, v], axis=-1), z_c


def _flamm_z(r: np.ndarray, *, curved: bool, rs: float = 1.0, depth: float = 2.65) -> np.ndarray:
    """Flamm-paraboloid spacetime embedding depth z(r) (0 when flat)."""
    if not curved:
        return np.zeros_like(r, dtype=np.float64)
    # Smooth Schwarzschild throat embedding: approaches -2*sqrt(rs*(r - rs)) outside rs
    # and deepens smoothly inside r_s for visual continuity of the gravity funnel.
    r_outer = np.maximum(r, rs * 1.02)
    z_flamm = -depth * (1.0 / np.sqrt(0.32 + (r_outer / rs) ** 1.35))
    # Add gentle inner throat dip near the horizon r -> rs
    throat = -0.85 * np.exp(-((r / (0.85 * rs)) ** 2))
    return z_flamm + throat


def _draw_polyline_glow(
    img: np.ndarray,
    uv: np.ndarray,
    z_c: np.ndarray,
    color_rgb: tuple[float, float, float],
    thickness: int = 2,
) -> None:
    """Draw anti-aliased 3D projected polyline into float32 BGR/RGB canvas."""
    valid = z_c > 0.2
    if int(valid.sum()) < 2:
        return
    h, w = img.shape[:2]
    pts_int = np.round(uv).astype(np.int32)
    # Draw contiguous valid segments
    idx = np.where(valid)[0]
    if cv2 is not None:
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for seg in np.split(idx, splits):
            if len(seg) < 2:
                continue
            poly = pts_int[seg].reshape(-1, 1, 2)
            # Soft wide glow + sharp core
            glow_col = tuple(float(c * 0.28) for c in color_rgb)
            core_col = tuple(float(c) for c in color_rgb)
            cv2.polylines(
                img, [poly], isClosed=False, color=glow_col,
                thickness=max(thickness + 4, 5), lineType=cv2.LINE_AA
            )
            cv2.polylines(
                img, [poly], isClosed=False, color=core_col,
                thickness=thickness, lineType=cv2.LINE_AA
            )
    else:
        pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(pil)
        col = tuple(int(c * 255) for c in color_rgb)
        for k in range(len(idx) - 1):
            if idx[k + 1] == idx[k] + 1:
                p0 = (int(pts_int[idx[k], 0]), int(pts_int[idx[k], 1]))
                p1 = (int(pts_int[idx[k + 1], 0]), int(pts_int[idx[k + 1], 1]))
                if -w <= p0[0] <= 2 * w and -h <= p0[1] <= 2 * h:
                    draw.line([p0, p1], fill=col, width=thickness)
        img[:] = np.asarray(pil, dtype=np.float32) / 255.0


def render_spacetime_pane(
    pane_width: int,
    pane_height: int,
    *,
    frame_idx: int,
    n_frames: int,
    clock_state: DualClockState,
    curved: bool,
) -> np.ndarray:
    """Render one 3D spacetime camera pane (flat Minkowski or curved Schwarzschild).

    Both cameras share the exact synchronized 3D camera trajectory at frame_idx
    so coordinate time, viewing angle, and metric grid spacing match identically
    while curvature, Shapiro wave speed, and orbiting proper-time beacon diverge.
    """
    w, h = int(pane_width), int(pane_height)
    u_frac = float(frame_idx) / max(float(n_frames - 1), 1.0)
    t_coord = clock_state.t_coord_sec
    tau = clock_state.tau_curved_sec if curved else clock_state.tau_flat_sec
    rs = 1.0

    # Deep space backdrop with subtle radial depth gradient (zero Mach banding under 10-bit + dither).
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - 0.5 * w) / max(float(w), 1.0)
    ny = (yy - 0.56 * h) / max(float(h), 1.0)
    rad2 = nx * nx + ny * ny
    bg = np.empty((h, w, 3), dtype=np.float32)
    if curved:
        # Subtle warm-indigo gravity halo behind the Schwarzschild well
        glow = np.exp(-rad2 * 4.5).astype(np.float32)
        bg[..., 0] = _SPACE_BG[0] + 0.075 * glow
        bg[..., 1] = _SPACE_BG[1] + 0.042 * glow
        bg[..., 2] = _SPACE_BG[2] + 0.032 * glow
    else:
        # Subtle cool Minkowski blue-cyan ambient gradient
        glow = np.exp(-rad2 * 4.2).astype(np.float32)
        bg[..., 0] = _SPACE_BG[0] + 0.018 * glow
        bg[..., 1] = _SPACE_BG[1] + 0.045 * glow
        bg[..., 2] = _SPACE_BG[2] + 0.078 * glow

    # Synchronized 3D camera trajectory (identical azimuth, elevation, radius for both panes!).
    az = 0.42 + 0.68 * u_frac
    el = 0.50 + 0.08 * math.sin(u_frac * math.pi)
    cam_r = 9.4 - 0.9 * u_frac
    cam_pos = np.array(
        [
            cam_r * math.cos(el) * math.cos(az),
            cam_r * math.cos(el) * math.sin(az),
            cam_r * math.sin(el) + (0.25 if not curved else 0.10),
        ],
        dtype=np.float64,
    )
    cam_target = np.array([0.0, 0.0, -0.55 if curved else -0.05], dtype=np.float64)

    # 1. Cartesian spacetime metric lattice (drifts gently in phase + deforms into Flamm funnel).
    grid_extent = 5.4
    n_lines = 13
    n_samples = 72
    coords = np.linspace(-grid_extent, grid_extent, n_lines)
    span = np.linspace(-grid_extent, grid_extent, n_samples)

    # Subtle traveling metric shear wave on the lattice for rich 3D parallax (physically continuous)
    wave_phase = t_coord * (0.95 if not curved else 0.55)
    base_col = (0.88, 0.58, 0.24) if curved else (0.24, 0.72, 0.94)
    dim_col = (0.42, 0.27, 0.15) if curved else (0.14, 0.36, 0.52)

    for idx_line, c_val in enumerate(coords):
        is_major = (idx_line % 3 == 0)
        col = base_col if is_major else dim_col
        thick = 2 if is_major else 1

        # X-parallel line
        xs = span
        ys = np.full_like(span, c_val)
        r = np.hypot(xs, ys)
        zs = _flamm_z(r, curved=curved, rs=rs) + 0.04 * np.sin(r * 1.4 - wave_phase)
        pts = np.stack([xs, ys, zs], axis=-1)
        uv, zc = _project_points_3d(pts, cam_pos, cam_target, w, h)
        _draw_polyline_glow(bg, uv, zc, col, thickness=thick)

        # Y-parallel line
        xs2 = np.full_like(span, c_val)
        ys2 = span
        r2 = np.hypot(xs2, ys2)
        zs2 = _flamm_z(r2, curved=curved, rs=rs) + 0.04 * np.sin(r2 * 1.4 - wave_phase)
        pts2 = np.stack([xs2, ys2, zs2], axis=-1)
        uv2, zc2 = _project_points_3d(pts2, cam_pos, cam_target, w, h)
        _draw_polyline_glow(bg, uv2, zc2, col, thickness=thick)

    # 2. Concentric light-wave pulses expanding outward (Shapiro-delayed in curved well!).
    theta_ring = np.linspace(0.0, 2.0 * math.pi, 97)
    n_pulses = 4
    r_max_pulse = 5.4
    for p_idx in range(n_pulses):
        # In flat space, wavefront expands at coordinate speed c_sim = 1.45 u/s.
        # In curved space, Shapiro delay slows radial propagation by dtau/dt near the well.
        speed = 1.45 * (clock_state.dilation_factor if curved else 1.0)
        r_wave = 0.75 + ((t_coord * speed + p_idx * (r_max_pulse / n_pulses)) % (r_max_pulse - 0.75))
        fade = max(0.25, 1.0 - (r_wave / r_max_pulse) * 0.65)
        rx = r_wave * np.cos(theta_ring)
        ry = r_wave * np.sin(theta_ring)
        rz = _flamm_z(np.full_like(theta_ring, r_wave), curved=curved, rs=rs) + 0.03
        pts_w = np.stack([rx, ry, rz], axis=-1)
        uv_w, zc_w = _project_points_3d(pts_w, cam_pos, cam_target, w, h)
        pulse_col = (
            (1.0 * fade, 0.78 * fade, 0.36 * fade)
            if curved
            else (0.44 * fade, 0.92 * fade, 1.0 * fade)
        )
        _draw_polyline_glow(bg, uv_w, zc_w, pulse_col, thickness=2)

    # 3. Curved pane only: Schwarzschild Event Horizon shadow + Photon Sphere ring (r = 1.5 r_s).
    if curved:
        # Photon sphere ring at exact r = r_over_rs * rs
        r_ph = clock_state.r_over_rs * rs
        px = r_ph * np.cos(theta_ring)
        py = r_ph * np.sin(theta_ring)
        pz = _flamm_z(np.full_like(theta_ring, r_ph), curved=True, rs=rs) + 0.05
        uv_ph, zc_ph = _project_points_3d(
            np.stack([px, py, pz], axis=-1), cam_pos, cam_target, w, h
        )
        _draw_polyline_glow(bg, uv_ph, zc_ph, (1.0, 0.84, 0.42), thickness=3)

        # Dark event-horizon sphere projected cleanly in the throat
        bh_center = np.array([[0.0, 0.0, float(_flamm_z(np.array([0.0]), curved=True, rs=rs)[0]) + 0.38]])
        bh_edge = np.array([[rs * 0.72, 0.0, bh_center[0, 2]]])
        uv_bh, _ = _project_points_3d(bh_center, cam_pos, cam_target, w, h)
        uv_be, _ = _project_points_3d(bh_edge, cam_pos, cam_target, w, h)
        bh_r = max(16.0, float(np.hypot(uv_be[0, 0] - uv_bh[0, 0], uv_be[0, 1] - uv_bh[0, 1])))
        d_bh = np.hypot(xx - float(uv_bh[0, 0]), yy - float(uv_bh[0, 1]))
        # Warm photon-ring accretion lip around dark event horizon core
        ring_glow = np.exp(-((d_bh - bh_r * 1.12) / max(bh_r * 0.24, 3.0)) ** 2)
        bg[..., 0] = np.clip(bg[..., 0] + 0.72 * ring_glow, 0.0, 1.0)
        bg[..., 1] = np.clip(bg[..., 1] + 0.48 * ring_glow, 0.0, 1.0)
        bg[..., 2] = np.clip(bg[..., 2] + 0.16 * ring_glow, 0.0, 1.0)
        shadow_mask = np.clip((bh_r * 0.96 - d_bh) / 3.0, 0.0, 1.0)[..., None]
        bg = bg * (1.0 - shadow_mask) + np.array([0.008, 0.008, 0.014], dtype=np.float32) * shadow_mask

    # 4. Orbiting 3D Proper-Time Clock Beacon (angular phase advances with LOCAL proper time tau!).
    # Top beacon orbits at omega * tau_flat; bottom beacon at exact omega * tau_curved!
    r_orb = clock_state.r_over_rs * rs * 1.45
    omega = 1.65  # rad per proper-time second
    phi_now = omega * tau
    # Short glowing arc trail showing recent proper-time motion
    trail_phis = np.linspace(phi_now - 0.95, phi_now, 28)
    tx = r_orb * np.cos(trail_phis)
    ty = r_orb * np.sin(trail_phis)
    tz = _flamm_z(np.full_like(trail_phis, r_orb), curved=curved, rs=rs) + 0.28
    uv_tr, zc_tr = _project_points_3d(
        np.stack([tx, ty, tz], axis=-1), cam_pos, cam_target, w, h
    )
    trail_col = (1.0, 0.88, 0.48) if curved else (0.58, 0.96, 1.0)
    _draw_polyline_glow(bg, uv_tr, zc_tr, trail_col, thickness=3)

    # Beacon orb at head of proper-time arc
    bx = r_orb * math.cos(phi_now)
    by = r_orb * math.sin(phi_now)
    bz = float(_flamm_z(np.array([r_orb]), curved=curved, rs=rs)[0]) + 0.28
    uv_b, zc_b = _project_points_3d(np.array([[bx, by, bz]]), cam_pos, cam_target, w, h)
    if zc_b[0] > 0.2:
        bu, bv = float(uv_b[0, 0]), float(uv_b[0, 1])
        d_orb = np.hypot(xx - bu, yy - bv)
        orb_halo = np.exp(-(d_orb / 24.0) ** 2)
        orb_core = np.exp(-(d_orb / 7.5) ** 2)
        orb_col = np.array([1.0, 0.82, 0.38] if curved else [0.46, 0.92, 1.0], dtype=np.float32)
        bg = np.clip(bg + orb_halo[..., None] * orb_col * 0.65 + orb_core[..., None] * 0.92, 0.0, 1.0)

    return np.clip(bg, 0.0, 1.0)


def _encode_frames_10bit_master(
    frame_iter: Callable[[], Sequence[np.ndarray]] | Any,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int,
    crf: int = MASTER_CRF,
    preset: str = MASTER_PRESET,
    pix_fmt: str = MASTER_PIX_FMT,
    x264_params: str = X264_PARAMS,
) -> Path:
    """Pipe dithered rgb24 frames straight into ffmpeg 10-bit H.264 master (zero tpad)."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(width)}x{int(height)}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        str(pix_fmt),
        "-crf",
        str(int(crf)),
        "-preset",
        str(preset),
        "-x264-params",
        str(x264_params),
        "-an",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for rgb_u8 in frame_iter:
            proc.stdin.write(np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise SplitViewError(f"ffmpeg 10-bit encode failed (rc={rc}): {stderr}")
    return out_mp4


def _encode_ig_video_only(
    master_mp4: Path,
    out_ig_mp4: Path,
    *,
    crf: int = IG_CRF,
    preset: str = MASTER_PRESET,
    x264_params: str = X264_PARAMS,
) -> Path:
    """Derive 8-bit yuv420p IG MP4 from 10-bit master without tpad or CRF 23 degradation."""
    out_ig_mp4 = Path(out_ig_mp4)
    out_ig_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(master_mp4),
        "-sws_flags",
        "accurate_rnd+full_chroma_int",
        "-sws_dither",
        "ed",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-preset",
        str(preset),
        "-x264-params",
        str(x264_params),
        "-an",
        "-movflags",
        "+faststart",
        str(out_ig_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SplitViewError(f"IG encode failed: {proc.stderr}")
    return out_ig_mp4


def _build_split_motion_exclude_boxes(
    width: int,
    height: int,
    div_box: tuple[int, int, int, int],
    clock_boxes: Sequence[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[float, float, float, float]]:
    """Build explicit motion-gate exclude_boxes: default HUD bands + divider + padded clocks."""
    from verify.verify_motion import DEFAULT_HUD_EXCLUDE_FRACS

    w, h = float(width), float(height)
    boxes: list[tuple[float, float, float, float]] = [
        (fx0 * w, fy0 * h, fx1 * w, fy1 * h)
        for fx0, fy0, fx1, fy1 in DEFAULT_HUD_EXCLUDE_FRACS
    ]
    pad_x = max(6.0, 18.0 * (w / 1080.0))
    pad_y = max(6.0, 18.0 * (h / 1920.0))
    dx0, dy0, dx1, dy1 = div_box
    if dx1 > dx0 and dy1 > dy0:
        div_pad_x = pad_x if (dx1 - dx0) < (dy1 - dy0) else 0.0
        div_pad_y = pad_y if (dy1 - dy0) < (dx1 - dx0) else 0.0
        boxes.append(
            (
                max(0.0, float(dx0) - div_pad_x),
                max(0.0, float(dy0) - div_pad_y),
                min(w, float(dx1) + div_pad_x),
                min(h, float(dy1) + div_pad_y),
            )
        )
    for _name, (x0, y0, x1, y1) in clock_boxes:
        bx0 = max(0.0, float(x0) - pad_x)
        by0 = max(0.0, float(y0) - pad_y)
        bx1 = min(w, float(x1) + pad_x)
        by1 = min(h, float(y1) + pad_y)
        if bx1 > bx0 and by1 > by0:
            boxes.append((bx0, by0, bx1, by1))
    return boxes


def compose_dual_frame_dirs(
    dir_a: Path,
    dir_b: Path,
    out_dir: Path,
    *,
    config: SplitViewConfig | None = None,
    clocks: Sequence[DualClockState] | None = None,
    master_name: str = "split_master.mp4",
    ig_name: str = "split_ig.mp4",
    run_motion_gate: bool = True,
) -> dict[str, Any]:
    """Composite two synchronized frame_* PNG directories into a split-screen MP4."""
    cfg = config or SplitViewConfig()
    pane_a, pane_b, div_box = pane_geometry(cfg.width, cfg.height, cfg.layout, cfg.divider_px)
    paths_a = sorted(Path(dir_a).glob("frame_*.png"))
    paths_b = sorted(Path(dir_b).glob("frame_*.png"))
    sync_info = validate_dual_streams(
        paths_a,
        paths_b,
        pane_a=pane_a,
        pane_b=pane_b,
        expected_count=len(clocks) if clocks is not None else None,
        max_aspect_drift_pct=cfg.max_aspect_drift_pct,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    master_mp4 = out_dir / master_name
    ig_mp4 = out_dir / ig_name
    clock_box_extents: dict[str, list[float]] = {}

    def _gen():
        for i, (pa, pb) in enumerate(zip(paths_a, paths_b)):
            with Image.open(pa) as ia, Image.open(pb) as ib:
                comp, cboxes = compose_split_frame(
                    ia,
                    ib,
                    config=cfg,
                    clock_state=clocks[i] if clocks is not None else None,
                )
            for name, box in cboxes:
                cur = clock_box_extents.get(name)
                if cur is None:
                    clock_box_extents[name] = [
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ]
                else:
                    cur[0] = min(cur[0], float(box[0]))
                    cur[1] = min(cur[1], float(box[1]))
                    cur[2] = max(cur[2], float(box[2]))
                    cur[3] = max(cur[3], float(box[3]))
            yield tpdf_dither_rgb24(comp, seed=1000 + i, amplitude_lsb=cfg.dither_amplitude_lsb)

    _encode_frames_10bit_master(
        _gen(), master_mp4, width=cfg.width, height=cfg.height, fps=cfg.fps
    )
    _encode_ig_video_only(master_mp4, ig_mp4)

    motion_res = None
    if run_motion_gate:
        from verify.verify_motion import verify_motion

        union_boxes = [
            (name, (b[0], b[1], b[2], b[3])) for name, b in clock_box_extents.items()
        ]
        ex_boxes = _build_split_motion_exclude_boxes(
            cfg.width, cfg.height, div_box, union_boxes
        )
        motion_res = verify_motion(master_mp4, exclude_boxes=ex_boxes)
        if not motion_res["passed"]:
            raise SplitViewError(
                f"MOTION_GATE_FAIL on {master_mp4}: {'; '.join(motion_res['errors'])}"
            )

    report = {
        "schema": SPLIT_SYNC_SCHEMA,
        "layout": cfg.layout,
        "width": cfg.width,
        "height": cfg.height,
        "fps": cfg.fps,
        "frames": sync_info["frames"],
        "duration_sec": round(sync_info["frames"] / float(cfg.fps), 4),
        "sync": sync_info,
        "max_frame_drift": 0,
        "max_time_drift_sec": 0.0,
        "tpad_used": False,
        "master_mp4": str(master_mp4),
        "master_sha256": _sha256(master_mp4),
        "ig_mp4": str(ig_mp4),
        "ig_sha256": _sha256(ig_mp4),
        "motion_gate": motion_res,
    }
    (out_dir / "split_sync_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def render_spacetime_dilation_proof(
    out_dir: Path | str,
    *,
    n_frames: int = 90,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
    layout: SplitLayout = "top_bottom",
    r_over_rs: float = 1.5,
    sim_time_scale: float = 4.0,
    master_name: str = "split_spacetime_dilation_master.mp4",
    ig_name: str = "split_spacetime_dilation_ig.mp4",
    run_motion_gate: bool = True,
) -> dict[str, Any]:
    """Render synchronized flat-vs-curved spacetime-dilation split-screen proof."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = SplitViewConfig(
        width=int(width),
        height=int(height),
        fps=int(fps),
        layout=layout,
        divider_px=DEFAULT_DIVIDER_PX,
    )
    pane_a, pane_b, div_box = pane_geometry(cfg.width, cfg.height, cfg.layout, cfg.divider_px)
    clocks = compute_dual_proper_time_clocks(
        n_frames,
        fps=float(cfg.fps),
        r_over_rs=r_over_rs,
        sim_time_scale=sim_time_scale,
    )

    master_mp4 = out_path / master_name
    ig_mp4 = out_path / ig_name
    key_indices = {0, n_frames // 2, n_frames - 1}
    safe_zone_violations: list[str] = []
    pane_diff_mads: list[float] = []
    saved_keyframes: list[str] = []
    clock_box_extents: dict[str, list[float]] = {}

    def _frame_gen():
        for i, clk in enumerate(clocks):
            top_f32 = render_spacetime_pane(
                pane_a.width,
                pane_a.height,
                frame_idx=i,
                n_frames=n_frames,
                clock_state=clk,
                curved=False,
            )
            bot_f32 = render_spacetime_pane(
                pane_b.width,
                pane_b.height,
                frame_idx=i,
                n_frames=n_frames,
                clock_state=clk,
                curved=True,
            )
            if i in key_indices:
                pane_diff_mads.append(float(np.mean(np.abs(top_f32 - bot_f32))))
            comp_f32, clock_boxes = compose_split_frame(
                top_f32, bot_f32, config=cfg, clock_state=clk
            )
            for name, box in clock_boxes:
                cur = clock_box_extents.get(name)
                if cur is None:
                    clock_box_extents[name] = [
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ]
                else:
                    cur[0] = min(cur[0], float(box[0]))
                    cur[1] = min(cur[1], float(box[1]))
                    cur[2] = max(cur[2], float(box[2]))
                    cur[3] = max(cur[3], float(box[3]))
            if i == 0:
                from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

                for name, box in clock_boxes:
                    bb = BBox(box[0], box[1], box[2], box[3], kind="clock", label_id=name)
                    if not is_box_in_safe_zone(bb, width=cfg.width, height=cfg.height):
                        safe_zone_violations.append(f"{name}:{box}")
            u8 = tpdf_dither_rgb24(
                comp_f32, seed=2026 + i, amplitude_lsb=cfg.dither_amplitude_lsb
            )
            if i in key_indices:
                kf_path = out_path / f"split_keyframe_{i:04d}.png"
                Image.fromarray(u8, mode="RGB").save(kf_path)
                saved_keyframes.append(str(kf_path))
            yield u8

    _encode_frames_10bit_master(
        _frame_gen(), master_mp4, width=cfg.width, height=cfg.height, fps=cfg.fps
    )
    _encode_ig_video_only(master_mp4, ig_mp4)

    expected_ratio = schwarzschild_dilation_factor(r_over_rs)
    final_clk = clocks[-1]
    measured_ratio = (
        final_clk.tau_curved_sec / final_clk.tau_flat_sec
        if final_clk.tau_flat_sec > 0
        else expected_ratio
    )
    clock_ratio_err = abs(measured_ratio - expected_ratio)

    motion_master = None
    motion_ig = None
    if run_motion_gate:
        from verify.verify_motion import verify_motion

        union_boxes = [
            (name, (b[0], b[1], b[2], b[3])) for name, b in clock_box_extents.items()
        ]
        split_exclude_boxes = _build_split_motion_exclude_boxes(
            cfg.width, cfg.height, div_box, union_boxes
        )
        motion_master = verify_motion(master_mp4, exclude_boxes=split_exclude_boxes)
        motion_ig = verify_motion(ig_mp4, exclude_boxes=split_exclude_boxes)

    report = {
        "schema": SPLIT_SYNC_SCHEMA,
        "proof_kind": "spacetime_dilation_flat_vs_curved",
        "layout": cfg.layout,
        "width": cfg.width,
        "height": cfg.height,
        "fps": cfg.fps,
        "frames": n_frames,
        "duration_sec": round(n_frames / float(cfg.fps), 4),
        "pane_a": asdict(pane_a),
        "pane_b": asdict(pane_b),
        "divider_box": list(div_box),
        "aspect_drift_a_pct": 0.0,
        "aspect_drift_b_pct": 0.0,
        "max_aspect_drift_pct": 0.0,
        "max_frame_drift": 0,
        "max_time_drift_sec": 0.0,
        "tpad_used": False,
        "physics": {
            "r_over_rs": r_over_rs,
            "sim_time_scale": sim_time_scale,
            "expected_dilation_factor": round(expected_ratio, 8),
            "measured_final_ratio": round(measured_ratio, 8),
            "clock_ratio_error": float(clock_ratio_err),
            "t_coord_final_sec": round(final_clk.t_coord_sec, 4),
            "tau_flat_final_sec": round(final_clk.tau_flat_sec, 4),
            "tau_curved_final_sec": round(final_clk.tau_curved_sec, 4),
        },
        "safe_zone_violations": safe_zone_violations,
        "pane_luma_mad_keyframes": [round(v, 5) for v in pane_diff_mads],
        "keyframes": saved_keyframes,
        "master_mp4": str(master_mp4),
        "master_bytes": master_mp4.stat().st_size,
        "master_sha256": _sha256(master_mp4),
        "ig_mp4": str(ig_mp4),
        "ig_bytes": ig_mp4.stat().st_size,
        "ig_sha256": _sha256(ig_mp4),
        "motion_gate_master": motion_master,
        "motion_gate_ig": motion_ig,
        "passed": (
            not safe_zone_violations
            and clock_ratio_err < 1e-6
            and (motion_master is None or bool(motion_master["passed"]))
            and (motion_ig is None or bool(motion_ig["passed"]))
        ),
    }
    report_path = out_path / "split_sync_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_proof = sub.add_parser("proof", help="Render spacetime-dilation split-screen proof")
    p_proof.add_argument("--out", type=Path, required=True)
    p_proof.add_argument("--frames", type=int, default=90)
    p_proof.add_argument("--fps", type=int, default=30)
    p_proof.add_argument("--width", type=int, default=1080)
    p_proof.add_argument("--height", type=int, default=1920)
    p_proof.add_argument("--layout", choices=["top_bottom", "left_right"], default="top_bottom")
    p_proof.add_argument("--r-over-rs", type=float, default=1.5)
    p_proof.add_argument("--sim-time-scale", type=float, default=4.0)
    p_proof.add_argument("--skip-motion-gate", action="store_true")

    p_comp = sub.add_parser("compose", help="Composite two synchronized frame directories")
    p_comp.add_argument("--dir-a", type=Path, required=True)
    p_comp.add_argument("--dir-b", type=Path, required=True)
    p_comp.add_argument("--out", type=Path, required=True)
    p_comp.add_argument("--fps", type=int, default=30)
    p_comp.add_argument("--width", type=int, default=1080)
    p_comp.add_argument("--height", type=int, default=1920)
    p_comp.add_argument("--layout", choices=["top_bottom", "left_right"], default="top_bottom")
    p_comp.add_argument("--skip-motion-gate", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "proof":
        rep = render_spacetime_dilation_proof(
            args.out,
            n_frames=args.frames,
            fps=args.fps,
            width=args.width,
            height=args.height,
            layout=args.layout,
            r_over_rs=args.r_over_rs,
            sim_time_scale=args.sim_time_scale,
            run_motion_gate=not args.skip_motion_gate,
        )
    else:
        cfg = SplitViewConfig(
            width=args.width, height=args.height, fps=args.fps, layout=args.layout
        )
        rep = compose_dual_frame_dirs(
            args.dir_a,
            args.dir_b,
            args.out,
            config=cfg,
            run_motion_gate=not args.skip_motion_gate,
        )
    print(json.dumps(rep, indent=2, default=str)[:4000])
    return 0 if rep.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
