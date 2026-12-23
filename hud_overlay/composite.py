"""FFmpeg video compositing, single-pass 2x HUD overlay, and MP4 encoding."""

from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as _np
from PIL import Image

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

from blender_kit.preview_plan import build_annotated_contact_sheet
from blender_kit.project_2d import load_screen_anchors
from hud_overlay.cards import draw_card_2x, resolve_cards_for_sequence
from hud_overlay.draw_hud import (
    composite_hud_over_3d,
    format_star_clock,
    read_png_float,
    render_hud_frame,
)
from hud_overlay.layout_solver import FrameLayout, HudLayoutSolver
from sim_core.spec_schema import load_spec


# Rig v6 dark-space encode contract (Carbon plan 2.4, revised
# Dec 16, 2026 after the Mac rebuild): crf 15 with stronger
# adaptive quantization and psy-rd so dithered dark gradients
# survive H.264 instead of re-banding into Mach terraces.
# The first contract (crf 16, aq-strength 0.90, +-4 LSB white
# TPDF) passed static/moving synthetic glows (Mach 0.0005..0.004)
# but three real masters still failed the 0.02 ceiling:
# planets-at-moon-distance-horizon 0.0493,
# ton618-kerr-strands-and-subrings 0.0326,
# same-stars-every-night-recut-v6 0.0354. Their qualifying tiles
# are near-flat sky fields (slope well under 1 LSB per 64px tile,
# decoded RGB std ~0.3-1.0 LSB): with a bright disc/stars in frame
# and a slow camera pan, x264 motion-compensates the gradient and
# discards per-pixel white dither as noise. Reproduced on
# synthetic panning near-flat gradients (dark blue luma ~10 and
# warm luma ~47 plus disc/stars, 90 frames native res): white
# +-4 at crf 16 scored 0.028..0.124. Fixes that passed but
# exploded size (12-18 MB per 3 s vs 2.5-3.0 MB baseline):
# white +-6, crf 14, aq-strength 1.30, mbtree=0. The shipped fix
# is two-scale sky grain in tpdf_dither_rgb24 (half white TPDF,
# half 4px bilinear correlated TPDF, which DCT codes cheaply and
# motion prediction cannot average away) at +-5 LSB in the three
# film specs, plus crf 15 / aq-strength 1.00 here: synthetic
# worst score 0.0011 at 6.1-6.7 MB per 3 s. The gate ceiling is
# unchanged at 0.02. Makefile MASTER_CRF / X264_PARAMS override
# these via the composite --crf / --x264-params flags.
#
# Rig v7 batch fix, Dec 19, 2026: the five visual_bar v7 masters
# failed V7 banding at frame 0 only (0.0616..0.1499; u=.25/.50/.85
# all passed). Preview-first batch measurement on the Mac captured
# the first 150 composited frames of all five films and encoded
# variants before any rebuild: crf 14, aq-strength 1.30, mbtree=0,
# vignette 0 and vignette 0.15 (from 0.05) did not fix frame 0;
# preset slow (trellis=2, subme=8) plus +-6 LSB dither in the five
# v7 specs scored frame-0 banding 0.0007..0.0121 with no HUD
# exclude boxes (gate scores run lower), at about 1.2x master
# size. CRF stays 15 and vignette stays 0.05: the intra frame was
# discarding grain under preset medium, not starving for bits.
# Rig v8 W1.4 dark-space encode contract (Carbon P0-7 / 6A rule #2):
# Replaces the legacy +-4..6 LSB full-sky noise + CRF 15 slow path that
# bloated 50s masters to 85-111 MB, contaminated V1 occupancy, slowed encode
# 3x, and triggered destructive CRF 23 ig.mp4 re-encodes.
#
# New contract:
# - Adaptive gradient-only white TPDF dither capped at +-1.5 LSB (0 grain on
#   flat sky where grad==0, grain only on dark gradients where Mach terraces
#   form, 0 chroma speckle).
# - CRF 19 medium 10-bit yuv420p10le master with intra-preserving x264 params
#   (aq-mode=3:aq-strength=1.25:psy-rd=1.5,1.00:deblock=-1,-1:no-dct-decimate=1:
#   trellis=2:subme=8:qcomp=0.70) so Frame-0 I-frame macroblocks retain +-1.5 LSB
#   dark-halo dither (Mach banding <=0.015 on Frame 0/mid/end) while keeping 50s
#   masters <45 MB (<7 Mbps) and composite+encode <45 s.
# - 8-bit yuv420p ig.mp4 derived at IG_CRF (20, never destructive CRF 23) with
#   accurate_rnd+full_chroma_int + error-diffusion dither and the same x264
#   intra-preserving params, holding <45 MB and Mach banding <=0.015.
# Makefile MASTER_CRF / MASTER_PRESET / X264_PARAMS stay in sync.
MASTER_CRF = 19
IG_CRF = 20
MASTER_PRESET = "medium"
MASTER_PIX_FMT = "yuv420p10le"
X264_PARAMS = (
    "aq-mode=3:aq-strength=1.25:psy-rd=1.5,1.00:"
    "deblock=-1,-1:no-dct-decimate=1:trellis=2:subme=8:qcomp=0.70"
)
# Adaptive gradient-only dither cap and default (Carbon P0-7).
# Legacy specs declaring 4.0-6.0 LSB are clamped to MAX_DITHER_AMPLITUDE_LSB
# at encode time so no silent +-6 LSB full-sky noise path remains.
MAX_DITHER_AMPLITUDE_LSB = 1.5
DEFAULT_DITHER_AMPLITUDE_LSB = 1.5
IG_COPY_MAX_BYTES = 80 * 1024 * 1024


def _spec_dither_amplitude(spec) -> float:
    """look.dither_amplitude_lsb clamped to [0.0, MAX_DITHER_AMPLITUDE_LSB]."""
    raw = getattr(getattr(spec, "look", None), "dither_amplitude_lsb", None)
    val = DEFAULT_DITHER_AMPLITUDE_LSB if raw is None else float(raw)
    return min(max(val, 0.0), MAX_DITHER_AMPLITUDE_LSB)


def _base_frames_dir(args, default_name: str) -> Path:
    """Base frame dir: --base-frames (hybrid restyle) or the default.

    Rig v7 Phase 2: cards composite after generation restyle, so
    the hybrid build points this at out/frames_restyled. Without
    the flag every path keeps reading frames_3d / preview_3d.
    """
    base = getattr(args, "base_frames", None)
    return Path(base) if base else Path(args.out) / default_name


def _grade_from_spec(spec) -> dict | None:
    """look.grade_* as a grade dict, None when identity.

    Saturation 0 is a real authored grade (full desaturation),
    so values are read with explicit None checks, never `or`
    defaults that would turn 0 back into 1.0. Every composite
    path (five-card, legacy, no-HUD) consumes this dict; a
    declared grade is never silently dropped by path choice.
    """
    look = getattr(spec, "look", None)

    def _val(name: str, default: float) -> float:
        value = getattr(look, name, None)
        return float(default) if value is None else float(value)

    grade = {
        "shadow_lift": _val("grade_shadow_lift", 0.0),
        "gamma": _val("grade_gamma", 1.0),
        "gain": _val("grade_gain", 1.0),
        "saturation": _val("grade_saturation", 1.0),
    }
    if grade == {"shadow_lift": 0.0, "gamma": 1.0, "gain": 1.0,
                 "saturation": 1.0}:
        return None
    return grade


def _encode_settings(args) -> dict:
    """Master crf / preset / x264 params / pix_fmt: CLI over house contract."""
    return {
        "crf": int(getattr(args, "crf", None) or MASTER_CRF),
        "preset": getattr(args, "preset", None) or MASTER_PRESET,
        "x264_params": getattr(args, "x264_params", None) or X264_PARAMS,
        "pix_fmt": getattr(args, "pix_fmt", None) or MASTER_PIX_FMT,
    }

# Vignette strength 0.15 (visual-look brainstorm). The scene owns
# it: blender_kit/scene_runner.py applies look.vignette_strength in
# the Blender compositor, so composite must NOT apply it again or
# corners fall off twice. The helpers below stay for non-Blender
# bases and explicit opt-in via look.vignette_composite_strength;
# the five-card path defaults to 0.
DEFAULT_VIGNETTE_STRENGTH = 0.15


def vignette_gain(width: int, height: int,
                  strength: float = DEFAULT_VIGNETTE_STRENGTH):
    """Per-pixel vignette multiplier in (1-strength)..1, float32.

    Gain is 1.0 across the central field and falls smoothly to
    1-strength at the corners.
    """
    if strength <= 0:
        return None
    yy, xx = _np.mgrid[0:int(height), 0:int(width)]
    nx = (xx - (width - 1) / 2.0) / max(width / 2.0, 1.0)
    ny = (yy - (height - 1) / 2.0) / max(height / 2.0, 1.0)
    r = _np.sqrt(nx * nx + ny * ny) / _np.sqrt(2.0)  # corner r = 1
    t = _np.clip((r - 0.45) / 0.55, 0.0, 1.0)
    return (1.0 - float(strength) * t * t).astype(_np.float32)


def apply_vignette(rgb_f32, strength: float = DEFAULT_VIGNETTE_STRENGTH):
    """Multiply a float32 RGB frame in [0, 1] by the vignette gain."""
    arr = _np.asarray(rgb_f32, dtype=_np.float32)
    gain = vignette_gain(arr.shape[1], arr.shape[0], strength)
    if gain is None:
        return arr
    return arr * gain[..., None]


def _sky_grain_noise(shape, seed: int, amplitude_lsb: float):
    """Correlated TPDF grain on a 4px bilinear grid, HxWx1 float32.

    Uses OpenCV bilinear resize when available (~20x faster than NumPy grid
    indexing, releases GIL for ThreadPoolExecutor). Amplitude is +-amplitude_lsb.
    """
    h, w = int(shape[0]), int(shape[1])
    cell = 4
    rng = _np.random.default_rng(int(seed) + 99991)
    gh = int(_np.ceil(h / cell)) + 1
    gw = int(_np.ceil(w / cell)) + 1
    grid = (
        rng.random((gh, gw), dtype=_np.float32)
        + rng.random((gh, gw), dtype=_np.float32)
        - _np.float32(1.0)
    ) * _np.float32(float(amplitude_lsb) / 255.0)
    if _cv2 is not None:
        up = _cv2.resize(grid, (w, h), interpolation=_cv2.INTER_LINEAR)
        return up[..., None].astype(_np.float32)
    yy = _np.arange(h, dtype=_np.float32) / cell
    xx = _np.arange(w, dtype=_np.float32) / cell
    y0 = _np.floor(yy).astype(int)
    x0 = _np.floor(xx).astype(int)
    fy = (yy - y0)[:, None]
    fx = (xx - x0)[None, :]
    top = grid[y0][:, x0] * (1.0 - fx) + grid[y0][:, x0 + 1] * fx
    bot = grid[y0 + 1][:, x0] * (1.0 - fx) \
        + grid[y0 + 1][:, x0 + 1] * fx
    return (top * (1.0 - fy) + bot * fy)[..., None].astype(_np.float32)


def _gradient_dark_mask(arr: _np.ndarray) -> _np.ndarray:
    """Float32 HxW adaptive mask in [0, 1]: 0 on flat sky, 1 on dark gradients.

    Uses BT.709 luma and local spatial range (35x35 separable box dilate-erode
    via OpenCV when present, or multi-scale finite differences fallback):
    - Flat sky (#05070B, grad==0) has span==0 -> mask==0.0 -> strictly 0 grain.
    - Smooth float32 dark gradients and 8-bit quantized dark terraces (up to
      ~34 px wide) get span > 0 -> full dither in the dark band (luma <= 0.35),
      tapering smoothly to 0 in bright areas (luma >= 0.55).
    """
    luma = (
        arr[..., 0] * _np.float32(0.2126)
        + arr[..., 1] * _np.float32(0.7152)
        + arr[..., 2] * _np.float32(0.0722)
    )
    if _cv2 is not None:
        # 5x5 median suppresses isolated 1-2 px point stars so they do not
        # dilate into 35x35 grain squares on flat #05070B space, while
        # preserving smooth dark gradients and >=5 px Mach terraces intact.
        luma_for_span = (
            _cv2.medianBlur(luma, 5)
            if luma.shape[0] >= 5 and luma.shape[1] >= 5
            else luma
        )
        kernel = _cv2.getStructuringElement(_cv2.MORPH_RECT, (35, 35))
        span = _cv2.dilate(luma_for_span, kernel) - _cv2.erode(luma_for_span, kernel)
    else:
        dx1 = _np.abs(_np.diff(luma, axis=1, prepend=luma[:, :1]))
        dy1 = _np.abs(_np.diff(luma, axis=0, prepend=luma[:1, :]))
        span = _np.maximum(dx1, dy1)
        for step in (4, 16):
            if luma.shape[1] > step:
                dxs = _np.abs(luma[:, step:] - luma[:, :-step])
                span[:, step:] = _np.maximum(span[:, step:], dxs)
                span[:, :-step] = _np.maximum(span[:, :-step], dxs)
            if luma.shape[0] > step:
                dys = _np.abs(luma[step:, :] - luma[:-step, :])
                span[step:, :] = _np.maximum(span[step:, :], dys)
                span[:-step, :] = _np.maximum(span[:-step, :], dys)
    grad_mask = _np.clip(
        (span - _np.float32(1e-5)) * _np.float32(5000.0), 0.0, 1.0
    )
    dark_mask = _np.clip(
        _np.float32(1.0)
        - _np.maximum(luma - _np.float32(0.35), _np.float32(0.0)) * _np.float32(5.0),
        0.0,
        1.0,
    )
    return (grad_mask * dark_mask).astype(_np.float32)


def tpdf_dither_rgb24(
    rgb_f32,
    seed: int = 0,
    amplitude_lsb: float = DEFAULT_DITHER_AMPLITUDE_LSB,
):
    """Float32 frame in [0, 1] to uint8 rgb24 with adaptive gradient-only TPDF dither.

    Rig v8 W1.4 / Carbon P0-7:
    - Amplitude is clamped to MAX_DITHER_AMPLITUDE_LSB (1.5 LSB).
    - Flat sky regions (grad == 0) receive strictly 0 grain, preserving clean
      #05070B space, V1 occupancy parity, and compact H.264 compression.
    - Dark gradient regions (luma <= 0.35 with non-zero local gradient) receive
      per-frame seeded luma TPDF dither (no chroma speckle), breaking Mach
      banding terraces without inflating file size.
    - Deterministic per seed so parallel multi-threaded compositing produces
      bit-identical pixels to single-threaded execution.
    """
    arr = _np.asarray(rgb_f32, dtype=_np.float32)
    amp = min(max(float(amplitude_lsb), 0.0), MAX_DITHER_AMPLITUDE_LSB)
    if amp <= 0.0:
        return _np.clip(_np.round(arr * 255.0), 0, 255).astype(_np.uint8)
    mask = _gradient_dark_mask(arr)
    if not mask.any():
        return _np.clip(_np.round(arr * 255.0), 0, 255).astype(_np.uint8)
    rng = _np.random.default_rng(int(seed))
    h, w = arr.shape[:2]
    # Pure white luma TPDF noise strictly within [-amp, +amp] LSB, masked
    # strictly to dark gradients (0 grain on flat sky, 0 chroma speckle).
    # Keeping full variance at pixel scale preserves the +-1.5 LSB dither
    # across Frame-0 intra coding without exceeding the 1.5 LSB ceiling.
    white = (
        rng.random((h, w), dtype=_np.float32)
        + rng.random((h, w), dtype=_np.float32)
        - _np.float32(1.0)
    ) * _np.float32(amp / 255.0)
    noise = (white * mask)[..., None]
    return _np.clip(_np.round((arr + noise) * _np.float32(255.0)), 0, 255).astype(
        _np.uint8
    )


def _streak_axis(excess, axis: int, tau_px: float):
    """Exponential streak of a threshold-excess image along one axis.

    FFT convolution with exp(-|x|/tau), normalized so a uniform field
    passes through unchanged; wrap-around is negligible at frame size
    because the kernel decays to ~0 well inside the frame.
    """
    n = excess.shape[axis]
    x = _np.arange(n, dtype=_np.float64)
    dist = _np.minimum(x, n - x)
    kernel = _np.exp(-dist / max(float(tau_px), 1e-6))
    kernel /= kernel.sum()
    spec = _np.fft.rfft(excess, axis=axis)
    kspec = _np.fft.rfft(kernel)
    kspec = kspec.reshape(-1, 1, 1) if axis == 0 else kspec.reshape(1, -1, 1)
    return _np.fft.irfft(spec * kspec, n=n, axis=axis)


def apply_star_glare(rgb_f32, threshold: float = 0.85,
                     strength: float = 0.35, length_px: float = 64.0):
    """Four-point star streaks from pixels above threshold (Rig v6 P2).

    Applied to the 3D base BEFORE HUD layers blend, so cards and
    labels stay crisp: glare belongs to the scene, never to the text.
    Awe films only; the schema and the five-card path enforce that.
    strength 0 or no pixel above threshold returns the base unchanged.
    """
    arr = _np.asarray(rgb_f32, dtype=_np.float32)
    if float(strength) <= 0.0:
        return arr
    excess = _np.clip(arr - float(threshold), 0.0, None).astype(_np.float64)
    if not excess.any():
        return arr
    streaks = (_streak_axis(excess, axis=1, tau_px=length_px)
               + _streak_axis(excess, axis=0, tau_px=length_px))
    out = arr.astype(_np.float64) + float(strength) * streaks
    return _np.clip(out, 0.0, 1.0).astype(_np.float32)


def composite_layers_float(base_rgb_f32, layers,
                           vignette_strength: float = DEFAULT_VIGNETTE_STRENGTH,
                           star_glare: dict | None = None,
                           grade: dict | None = None):
    """Vignette the 3D base, then alpha-blend RGBA HUD layers, float32.

    base_rgb_f32 is HxWx3 in [0, 1] (16-bit PNG precision preserved
    via read_png_float). layers are PIL RGBA images at frame size.
    Returns HxWx3 float32 in [0, 1]; dither happens at rgb24 encode.
    star_glare (awe films only) streaks the base before any HUD
    layer blends; None, the default, is byte-identical to before.
    """
    out = apply_vignette(base_rgb_f32, vignette_strength).astype(_np.float32)
    if grade:
        # Final grade on the 3D base only, before HUD: cards and
        # labels keep authored colour, sky gets the lift. Identity
        # grade values are a no-op (render_polish defaults).
        from blender_kit.render_polish import apply_final_grade
        def _g(name, default):
            value = grade.get(name)
            return float(default) if value is None else float(value)
        out = apply_final_grade(
            out,
            shadow_lift=_g("shadow_lift", 0.0),
            gamma=_g("gamma", 1.0),
            gain=_g("gain", 1.0),
            saturation=_g("saturation", 1.0))
    if star_glare:
        out = apply_star_glare(
            out,
            threshold=float(star_glare.get("threshold", 0.85)),
            strength=float(star_glare.get("strength", 0.35)),
            length_px=float(star_glare.get("length_px", 64.0)))
    for layer in layers:
        if isinstance(layer, _np.ndarray):
            if layer.dtype == _np.float32:
                hud = layer
            else:
                hud = layer.astype(_np.float32) * _np.float32(1.0 / 255.0)
        else:
            img_rgba = layer if layer.mode == "RGBA" else layer.convert("RGBA")
            hud = _np.asarray(img_rgba, dtype=_np.uint8).astype(_np.float32) * _np.float32(1.0 / 255.0)
        alpha = hud[..., 3:4]
        out = out * (_np.float32(1.0) - alpha) + hud[..., :3] * alpha
    return out.astype(_np.float32)


def _hero_px_from_truth(
    spec: Any,
    truth_path: Path,
    manifest_path: Path,
    frame_indices: Sequence[int],
    width: int,
    height: int,
) -> dict[int, float | None]:
    """Fix 16: projected hero diameter (px) per frame, computed from the
    truth bake and frame manifest with the same projection machinery as
    verify.verify_visibility. Preview contact sheets use this when
    screen_anchors.json carries no r_px (films rendered before Fix 10 made
    templates record radii) and in the no-HUD path, which has no anchors at
    all. Advisory only: any failure returns an empty map."""
    try:
        import math as _math

        import numpy as _np

        from blender_kit.camera_rigs import (
            compute_fov_xy,
            project_points_numpy,
            resolve_effective_lens_mm,
        )
        from verify.verify_visibility import _camera_basis_from_look, _extract_hero_targets

        truth_path = Path(truth_path)
        manifest_path = Path(manifest_path)
        if not truth_path.exists() or not manifest_path.exists():
            return {}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary: dict[str, Any] = {}
        summary_path = truth_path.parent / "truth_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        frames = manifest.get("frames", [])
        cam_spec = spec.camera
        sensor_fit = str(getattr(cam_spec, "sensor_fit", "HORIZONTAL"))
        fov_x_deg = getattr(cam_spec, "fov_x_deg", None)
        eff_lens = resolve_effective_lens_mm(
            float(getattr(cam_spec, "lens_mm", 30.0)),
            sensor_fit,
            fov_x_deg,
            int(width),
            int(height),
            lens_explicit="lens_mm" in getattr(cam_spec, "model_fields_set", set()),
        )
        fov_x_rad, fov_y_rad = compute_fov_xy(
            lens_mm=eff_lens, width=width, height=height, sensor_fit=sensor_fit, fov_x_deg=fov_x_deg
        )
        tan_hx = _math.tan(fov_x_rad * 0.5)
        out: dict[int, float | None] = {}
        with _np.load(truth_path) as truth:
            positions, radii, _ovr, _aliases, presence = _extract_hero_targets(spec, truth, summary)
            if not positions:
                return {}
            for idx in frame_indices:
                if idx >= len(frames):
                    out[idx] = None
                    continue
                fr = frames[idx]
                cam_pos = _np.asarray(fr["cam_pos"], dtype=_np.float64)
                cam_tgt = _np.asarray(fr["cam_target"], dtype=_np.float64)
                cam_up = _np.asarray(fr["cam_up"], dtype=_np.float64) if fr.get("cam_up") else None
                xr, yu, zb = _camera_basis_from_look(cam_pos, cam_tgt, cam_up)
                best: float | None = None
                for key, pos_arr in positions.items():
                    pmask = presence.get(key)
                    if pmask is not None and not bool(pmask[min(idx, len(pmask) - 1)]):
                        continue
                    pos = pos_arr if pos_arr.ndim == 1 else pos_arr[min(idx, len(pos_arr) - 1)]
                    proj = project_points_numpy(pos, cam_pos, xr, yu, zb, fov_x_rad, fov_y_rad, width, height)
                    z_cam = float(proj["z_cam"][0])
                    if z_cam <= 0.0 or not bool(proj["in_frame"][0]):
                        continue
                    d_px = (2.0 * float(radii.get(key, 0.0)) / (z_cam * tan_hx)) * (width * 0.5)
                    best = d_px if best is None else max(best, d_px)
                out[idx] = best
        return out
    except Exception:
        return {}


def _run_checked(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr:\n{proc.stderr}"
        )
    return proc


def encode_ig_mp4(
    master_mp4: Path | str,
    out_ig_mp4: Path | str,
    duration_sec: float,
    max_mb: float = 95.0,
    crf: int = IG_CRF,
    preset: str = MASTER_PRESET,
    x264_params: str = X264_PARAMS,
    audio_bitrate: str = "160k",
) -> Path:
    """Create an Instagram-sized (<95 MB) 8-bit yuv420p MP4 without destructive CRF 23."""
    src = Path(master_mp4)
    dst = Path(out_ig_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur_str = f"{float(duration_sec):.6f}"

    current_crf = int(crf)
    for _attempt in range(3):
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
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
            str(current_crf),
            "-preset",
            str(preset),
            "-x264-params",
            x264_params,
            "-af",
            f"apad=whole_dur={dur_str}",
            "-t",
            dur_str,
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(dst),
        ]
        _run_checked(cmd)
        size_mb = dst.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_mb:
            return dst
        current_crf += 2

    raise RuntimeError(
        f"Instagram encode {dst} exceeded {max_mb} MB even at CRF {current_crf - 2}"
    )


def _finalize_ig_mp4(
    master_mp4: Path,
    ig_mp4: Path,
    duration_sec: float,
    enc_settings: dict[str, Any],
) -> Path:
    """Copy master.mp4 -> ig.mp4 when already 8-bit yuv420p & <=80 MB; else encode 8-bit."""
    pix_fmt = str(enc_settings.get("pix_fmt") or MASTER_PIX_FMT)
    if pix_fmt == "yuv420p" and master_mp4.stat().st_size <= IG_COPY_MAX_BYTES:
        shutil.copyfile(master_mp4, ig_mp4)
        print("Master is 8-bit yuv420p under 80 MB: ig.mp4 is a lossless copy (no re-encode).")
        return ig_mp4
    ig_crf = min(int(enc_settings.get("crf", MASTER_CRF)) + 1, 20)
    return encode_ig_mp4(
        master_mp4=master_mp4,
        out_ig_mp4=ig_mp4,
        duration_sec=duration_sec,
        crf=ig_crf,
        preset=str(enc_settings.get("preset", MASTER_PRESET)),
        x264_params=str(enc_settings.get("x264_params", X264_PARAMS)),
    )


def _composite_one_frame(task: tuple[Any, ...]) -> str:
    (
        src_png_str,
        dst_png_str,
        layout,
        hook_lines,
        clock_text,
        rate_label,
        hook_color,
        width,
        height,
        supersample,
        grade,
    ) = task
    hud_img = render_hud_frame(
        layout=layout,
        hook_lines=hook_lines,
        clock_text=clock_text,
        rate_label=rate_label,
        hook_color=hook_color,
        width=width,
        height=height,
        supersample=supersample,
    )
    out_png = composite_hud_over_3d(src_png_str, hud_img, dst_png_str, grade=grade)
    return str(out_png)


def _composite_cards_only_frame(task: tuple[Any, ...]) -> str:
    src_png_str, dst_png_str, cards, width, height, supersample, grade = task
    src_p = Path(src_png_str)
    dst_p = Path(dst_png_str)
    if not cards and not grade:
        if dst_p.exists():
            dst_p.unlink()
        try:
            os.link(src_p, dst_p)
        except OSError:
            shutil.copy2(src_p, dst_p)
        return str(dst_p)

    ss = max(1, int(supersample))
    canvas = Image.new("RGBA", (int(width) * ss, int(height) * ss), (0, 0, 0, 0))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas, "RGBA")
    for card in cards or []:
        draw_card_2x(canvas, draw, card, ss=ss, width=width, height=height)
    hud_img = canvas.resize((int(width), int(height)), Image.Resampling.LANCZOS) if ss > 1 else canvas
    out_png = composite_hud_over_3d(src_p, hud_img, dst_p, grade=grade)
    return str(out_png)


def composite_sequence(
    frames_3d_dir: Path | str,
    frames_comp_dir: Path | str,
    layouts: Sequence[FrameLayout],
    hook_lines: list[str],
    rate_labels: Sequence[str],
    clock_texts: Sequence[str],
    hook_color: str = "#A8E6CF",
    width: int = 1080,
    height: int = 1920,
    supersample: int = 2,
    frame_pattern: str = "frame_{:04d}.png",
    workers: int = 8,
    grade: dict | None = None,
) -> list[Path]:
    """Render 2x supersampled HUD + declarative cards and alpha-composite over 3D PNGs.

    grade (look.grade_*) applies to the 3D base before HUD, the
    same contract as the five-card path.
    """
    src_dir = Path(frames_3d_dir)
    dst_dir = Path(frames_comp_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[Any, ...]] = []
    for idx, layout in enumerate(layouts):
        fname = frame_pattern.format(layout.frame)
        src_png = src_dir / fname
        if not src_png.exists():
            raise FileNotFoundError(f"Missing 3D render frame: {src_png}")
        tasks.append(
            (
                str(src_png),
                str(dst_dir / fname),
                layout,
                hook_lines,
                str(clock_texts[idx]),
                str(rate_labels[idx]),
                hook_color,
                int(width),
                int(height),
                int(supersample),
                grade,
            )
        )

    if int(workers) <= 1 or len(tasks) <= 8:
        return [Path(_composite_one_frame(task)) for task in tasks]

    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as pool:
        results = list(pool.map(_composite_one_frame, tasks, chunksize=8))
    return [Path(p) for p in results]


def _load_clock_and_rates(
    frames_anchors: Sequence[dict[str, Any]],
    manifest_path: Path,
    clock_format: str = "standard",
) -> tuple[list[str], list[str]]:
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_frames = manifest.get("frames", [])
        if len(m_frames) == len(frames_anchors):
            clock_texts = [
                str(m_frames[i].get("clock_text", format_star_clock(
                    frames_anchors[i]["t_yr"],
                    auto_scale=clock_format == "auto_scale")))
                for i in range(len(frames_anchors))
            ]
            rate_labels = [
                str(m_frames[i].get("rate_label", frames_anchors[i].get("rate_label", "")))
                for i in range(len(frames_anchors))
            ]
            return clock_texts, rate_labels

    clock_texts = [format_star_clock(f.get("t_yr", 0.0),
                                     auto_scale=clock_format == "auto_scale")
                   for f in frames_anchors]
    rate_labels = [str(f.get("rate_label", "")) for f in frames_anchors]
    return clock_texts, rate_labels


def _composite_no_hud(args: argparse.Namespace, spec: Any) -> int:
    """hud.mode 'none': composites any 2x cards/name_cards in parallel or hardlinks 3D frames."""
    from verify.verify_hud_bounds import verify_hud_bounds

    width, height = spec.resolution
    grade = _grade_from_spec(spec)
    n_frames = int(round(float(spec.duration_sec) * float(spec.fps)))
    _no_hud_variant = _variant_options(args)
    if _no_hud_variant["locale"]:
        raise ValueError(
            "locale variants need five cards to localize; this "
            "hud.mode none film has no Indic card route")
    if _no_hud_variant["wordless"]:
        # Wordless export on a hud.mode none film: declarative
        # cards are text too, so the export carries none of them.
        cards_per_frame = [[] for _ in range(n_frames)]
    else:
        cards_per_frame = resolve_cards_for_sequence(
            spec=spec,
            truth_npz_path=args.truth,
            n_frames=n_frames,
            width=width,
            height=height,
        )
    has_cards = any(cards_per_frame)
    if has_cards:
        # Gate B2 checks all card safe-zone bounds even on hud.mode == 'none' films.
        from hud_overlay.safe_zones import BBox

        # Gate B2 compares each layout's t_yr against the truth clock, so the
        # layouts must carry the real per-frame t_yr (Fix 8: this was
        # hardcoded 0.0, which failed the clock check on every frame past 0).
        # Source order: truth npz "t_yr", then frame_manifest.json, else 0.0.
        import numpy as _np

        t_yr_values: list[float] = [0.0] * n_frames
        try:
            with _np.load(args.truth) as _z:
                if "t_yr" in _z:
                    _arr = _np.asarray(_z["t_yr"], dtype=np.float64)
                    for _i in range(min(n_frames, len(_arr))):
                        t_yr_values[_i] = float(_arr[_i])
        except Exception:
            try:
                _manifest_path = Path(args.truth).parent / "frame_manifest.json"
                _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
                for _i, _mf in enumerate(_manifest.get("frames", [])[:n_frames]):
                    if _mf.get("t_yr") is not None:
                        t_yr_values[_i] = float(_mf["t_yr"])
            except Exception:
                pass

        dummy_box = BBox(64.0, 188.0, 65.0, 189.0, kind="hook", label_id="none")
        card_layouts = [
            FrameLayout(
                frame=i,
                t_sec=i / float(spec.fps),
                t_yr=t_yr_values[i],
                hook_box=dummy_box,
                clock_box=dummy_box,
                labels=[],
                cards=list(cards_per_frame[i]),
            )
            for i in range(n_frames)
        ]
        gate = verify_hud_bounds(
            anchors_or_path=None,
            solved_layouts=card_layouts,
            truth_npz_path=args.truth,
            spec_or_path=spec,
        )
        if not gate.passed:
            raise RuntimeError(f"Gate B2 card bounds check failed: {gate.errors[:10]}")

    if args.preview:
        if not getattr(args, "base_frames", None):
            assert_preview_fresh(args.out, Path(args.truth))
        prev_3d_dir = _base_frames_dir(args, "preview_3d")
        prev_comp_dir = args.out / "preview_comp"
        prev_comp_dir.mkdir(parents=True, exist_ok=True)
        matched: list[tuple[int, Path]] = []
        for png in sorted(prev_3d_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if m:
                matched.append((int(m.group(1)), png))
        if not matched:
            raise FileNotFoundError(f"No preview frames found in {prev_3d_dir}")

        out_pngs: list[Path] = []
        for idx, png in matched:
            c_list = cards_per_frame[idx] if idx < len(cards_per_frame) else []
            out_pngs.append(
                Path(
                    _composite_cards_only_frame(
                        (str(png), str(prev_comp_dir / png.name), c_list, width, height, 2, grade)
                    )
                )
            )
        pw, ph = width // 2, height // 2
        sheet = Image.new("RGB", (pw * len(out_pngs), ph), (5, 7, 11))
        for i, p in enumerate(out_pngs):
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 0))
        sheet_path = prev_comp_dir / "preview_sheet_4up.png"
        sheet.save(sheet_path, format="PNG")
        manifest_path = args.out / "frame_manifest.json"
        if not manifest_path.exists():
            manifest_path = args.truth.parent / "frame_manifest.json"
        m_frames = json.loads(manifest_path.read_text(encoding="utf-8")).get("frames", []) if manifest_path.exists() else []
        hero_map = _hero_px_from_truth(spec, Path(args.truth), manifest_path, [i for i, _ in matched], width, height)
        items = []
        for (idx, _), p in zip(matched, out_pngs):
            fr_m = m_frames[idx] if idx < len(m_frames) else {}
            items.append(
                {
                    "frame": idx,
                    "path": p,
                    "t_sec": fr_m.get("t_sec", idx / float(spec.fps)),
                    "cam_dist": fr_m.get("cam_dist", 0.0),
                    "cam_elev_deg": fr_m.get("cam_elev_deg", 0.0),
                    "cam_azim_deg": fr_m.get("cam_azim_deg", 0.0),
                    "hero_px": hero_map.get(idx),
                }
            )
        smart_sheet_path = prev_comp_dir / "preview_sheet.png"
        build_annotated_contact_sheet(items, smart_sheet_path)
        print(f"Wrote {len(out_pngs)} preview frames, {smart_sheet_path}, and {sheet_path} (hud.mode none)")
        return 0

    frames_3d_dir = _base_frames_dir(args, "frames_3d")
    frames_comp_dir = args.out / "frames_comp"
    frames_comp_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Any, ...]] = []
    for png in sorted(frames_3d_dir.glob("frame_*.png")):
        m = re.fullmatch(r"frame_(\d+)", png.stem)
        if not m:
            continue
        idx = int(m.group(1))
        c_list = cards_per_frame[idx] if idx < len(cards_per_frame) else []
        tasks.append((str(png), str(frames_comp_dir / png.name), c_list, width, height, 2, grade))
    if not tasks:
        raise FileNotFoundError(f"No frames found in {frames_3d_dir}")

    workers = int(args.workers)
    if workers <= 1 or len(tasks) <= 8 or not has_cards:
        for task in tasks:
            _composite_cards_only_frame(task)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_composite_cards_only_frame, tasks, chunksize=8))
    print(f"Composited {len(tasks)} frames into {frames_comp_dir} (hud.mode none, cards={has_cards})")

    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")
    master_mp4 = args.out / "master.mp4"
    enc = _encode_settings(args)
    encode_frames_dir_dithered(
        frames_dir=frames_comp_dir,
        audio_wav=audio_wav,
        out_mp4=master_mp4,
        fps=spec.fps,
        width=width,
        height=height,
        dither_amplitude_lsb=_spec_dither_amplitude(spec),
        workers=int(args.workers),
        **enc,
    )
    ig_mp4 = args.out / "ig.mp4"
    _finalize_ig_mp4(master_mp4, ig_mp4, spec.duration_sec, enc)
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0


def _ffmpeg_pipe_cmd(
    audio_wav: Path | str,
    out_mp4: Path | str,
    *,
    fps: int | float,
    width: int,
    height: int,
    crf: int = MASTER_CRF,
    preset: str = MASTER_PRESET,
    x264_params: str = X264_PARAMS,
    pix_fmt: str = MASTER_PIX_FMT,
) -> list[str]:
    profile = "high10" if str(pix_fmt) == "yuv420p10le" else "high"
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{int(width)}x{int(height)}", "-r", str(int(fps)),
        "-i", "-", "-i", str(audio_wav),
        "-c:v", "libx264", "-profile:v", profile, "-pix_fmt", str(pix_fmt),
        "-crf", str(int(crf)), "-preset", str(preset),
        "-x264-params", str(x264_params),
        "-r", str(int(fps)), "-c:a", "aac", "-b:a", "192k",
        "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
        "-shortest", str(out_mp4),
    ]


def _pipe_frames_parallel(
    n_frames: int,
    render_rgb24_fn: Callable[[int], bytes],
    audio_wav: Path | str,
    out_mp4: Path | str,
    *,
    fps: int | float = 30,
    width: int = 1080,
    height: int = 1920,
    crf: int = MASTER_CRF,
    preset: str = MASTER_PRESET,
    x264_params: str = X264_PARAMS,
    pix_fmt: str = MASTER_PIX_FMT,
    workers: int = 8,
) -> Path:
    """Multi-threaded bounded-window frame render/dither piped in strict order.

    Uses ThreadPoolExecutor(max_workers=workers) because OpenCV PNG decode,
    NumPy float32 alpha-blend, and NumPy RNG/dither all release the GIL.
    Bounded lookahead (max 2*workers frames in flight) caps RAM while feeding
    ffmpeg stdin in deterministic order 0..n_frames-1.
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = _ffmpeg_pipe_cmd(
        audio_wav, out_path, fps=fps, width=width, height=height,
        crf=crf, preset=preset, x264_params=x264_params, pix_fmt=pix_fmt,
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    w_count = max(1, int(workers))
    try:
        if w_count <= 1 or n_frames <= 4:
            for idx in range(int(n_frames)):
                proc.stdin.write(render_rgb24_fn(idx))
                count += 1
        else:
            max_inflight = max(w_count * 2, 16)
            with concurrent.futures.ThreadPoolExecutor(max_workers=w_count) as pool:
                pending: deque[concurrent.futures.Future[bytes]] = deque()
                for idx in range(int(n_frames)):
                    pending.append(pool.submit(render_rgb24_fn, idx))
                    if len(pending) >= max_inflight:
                        proc.stdin.write(pending.popleft().result())
                        count += 1
                while pending:
                    proc.stdin.write(pending.popleft().result())
                    count += 1
    finally:
        if proc.stdin:
            proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg pipe encode failed rc={proc.returncode}")
    print(f"Pipe-encoded {count} frames into {out_path} (workers={w_count}, crf={crf}, preset={preset}, pix_fmt={pix_fmt})")
    return out_path


def encode_master_pipe(frame_images, audio_wav, out_mp4, fps=30, width=1080,
                       height=1920, crf=MASTER_CRF, dither=True,
                       dither_amplitude_lsb=DEFAULT_DITHER_AMPLITUDE_LSB,
                       x264_params=X264_PARAMS, preset=MASTER_PRESET,
                       pix_fmt=MASTER_PIX_FMT):
    """Direct-pipe compositor encode (Rig v3 F1.2, v8 W1.4).

    Streams RGB24 frames into ffmpeg stdin. No intermediate PNG
    writes. frame_images yields PIL Images, uint8 HxWx3 arrays, or
    float32 HxWx3 arrays in [0, 1]. Float frames are adaptive
    gradient-only TPDF-dithered in float32 before rgb24 conversion
    (seed = frame index, capped at +-1.5 LSB).
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = _ffmpeg_pipe_cmd(
        audio_wav, out_path, fps=fps, width=width, height=height,
        crf=crf, preset=preset, x264_params=x264_params, pix_fmt=pix_fmt,
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    try:
        for img in frame_images:
            if isinstance(img, _np.ndarray) and img.dtype == _np.float32:
                frame = (tpdf_dither_rgb24(
                    img, seed=count,
                    amplitude_lsb=float(dither_amplitude_lsb)) if dither
                         else _np.clip(_np.round(img * 255.0), 0, 255)
                         .astype(_np.uint8))
                proc.stdin.write(frame.tobytes())
            elif isinstance(img, _np.ndarray):
                proc.stdin.write(img.astype(_np.uint8).tobytes())
            else:
                proc.stdin.write(img.convert("RGB").tobytes())
            count += 1
    finally:
        if proc.stdin:
            proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg pipe encode failed rc={proc.returncode}")
    print(f"Pipe-encoded {count} frames into {out_path}")
    return out_path


def encode_frames_dir_dithered(frames_dir, audio_wav, out_mp4, fps=30,
                               width=1080, height=1920,
                               dither_amplitude_lsb=DEFAULT_DITHER_AMPLITUDE_LSB,
                               crf=MASTER_CRF, x264_params=X264_PARAMS,
                               preset=MASTER_PRESET, pix_fmt=MASTER_PIX_FMT,
                               workers: int = 8):
    """Encode a composited PNG sequence through the multi-threaded dither pipe."""
    pngs = sorted(Path(frames_dir).glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No frame_*.png in {frames_dir}")
    amp = float(dither_amplitude_lsb)
    w_int, h_int = int(width), int(height)

    def _render_one(idx: int) -> bytes:
        base_f = _base_float(pngs[idx], w_int, h_int)
        return tpdf_dither_rgb24(base_f, seed=idx, amplitude_lsb=amp).tobytes()

    return _pipe_frames_parallel(
        len(pngs), _render_one, audio_wav, out_mp4,
        fps=fps, width=w_int, height=h_int,
        crf=crf, preset=preset, x264_params=x264_params,
        pix_fmt=pix_fmt, workers=int(workers),
    )


def _sha256_file(path: Path) -> str | None:
    import hashlib

    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def write_preview_stamp(out_dir: Path, spec_path, truth_path,
                        source: str) -> Path:
    """Stamp preview_comp with the spec/truth it was composited from.

    Gate C2 SSIM compares the master mid frame against a preview
    frame; without this stamp a preview from an older cut (Voyager
    Dec 15 preview vs Dec 16 re-shot spec, SSIM 0.7137) fed the
    gate and failed a good master. The gate now requires the stamp
    spec hash to match the spec being verified.
    """
    report_dir = Path(out_dir) / "preview_comp"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "stale": False,
        "reason": None,
        "source": source,
        "spec": str(spec_path) if spec_path else None,
        "spec_sha256": _sha256_file(Path(spec_path)) if spec_path else None,
        "truth": str(truth_path) if truth_path else None,
        "truth_sha256": _sha256_file(Path(truth_path)) if truth_path else None,
    }
    path = report_dir / "preview_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def preview_stale_reason(out_dir: Path, truth_path: Path) -> str | None:
    """Why preview_3d is stale against the current bake, or None.

    The runner stamps preview_3d/bake_hash.json with the truth hash
    and frame count it rendered from. A hash or count mismatch means
    the frames underneath have changed since the render. Without a
    stamp (older renders), frame mtimes older than the truth file
    count as stale. Re-bake plus re-render clears the flag.
    """
    import hashlib

    prev = Path(out_dir) / "preview_3d"
    if not prev.is_dir() or not any(prev.glob("frame_*.png")):
        return None
    truth = Path(truth_path)
    if not truth.exists():
        return "truth file missing beside preview"
    stamp_path = prev / "bake_hash.json"
    if stamp_path.exists():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "preview bake stamp unreadable"
        h = hashlib.sha256()
        with truth.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if stamp.get("truth_frames_sha256") != h.hexdigest():
            return "bake hash changed since preview render"
        return None
    truth_mtime = truth.stat().st_mtime
    newest = max(p.stat().st_mtime for p in prev.glob("frame_*.png"))
    if newest < truth_mtime:
        return "preview frames older than the bake (no bake stamp)"
    return None


def assert_preview_fresh(out_dir: Path, truth_path: Path) -> None:
    """Refuse to present a stale preview as current (Rig v5)."""
    reason = preview_stale_reason(out_dir, truth_path)
    report_dir = Path(out_dir) / "preview_comp"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "preview_report.json").write_text(json.dumps({
        "stale": reason is not None,
        "reason": reason,
        "truth": str(truth_path),
    }, indent=2) + "\n", encoding="utf-8")
    if reason is not None:
        raise RuntimeError(
            f"stale preview: {reason}; re-render the preview before "
            "compositing (make preview re-bakes and re-renders)")


_PHRASE_CACHE: dict[str, list] = {}


def _load_phrases_for(spec: Any, args: Any) -> list:
    """Phrase sidecar for a narrated film: captions.json beside the spec."""
    spec_path = getattr(args, "spec", None)
    key = str(spec_path) if spec_path else getattr(spec, "slug", "?")
    if key in _PHRASE_CACHE:
        return _PHRASE_CACHE[key]
    phrases: list = []
    candidates = []
    if spec_path:
        candidates.append(Path(spec_path).parent / "captions.json")
    out_dir = getattr(args, "out", None)
    if out_dir:
        candidates.append(Path(out_dir) / "captions.json")
    for cand in candidates:
        if cand.exists():
            from hud_overlay.phrase_captions import load_phrases, validate_mode

            validate_mode(str(getattr(spec, "mode", "silent_sim")))
            phrases = load_phrases(cand)
            break
    _PHRASE_CACHE[key] = phrases
    return phrases


def _phrase_caption_layers(phrases: list, spec: Any, cards: list, t_sec: float,
                           frame_idx: int, width: int, height: int,
                           sparkline: Any = None,
                           truth: dict | None = None,
                           placed_box=None, hud_boxes=None) -> list:
    """Draw the active phrase pill, collision-solved against cards.

    Returns [] when no phrase is active or no clear slot exists (the
    phrase is dropped, never drawn over a card).
    """
    from hud_overlay.five_cards import active_card, resolved_card_box
    from hud_overlay.phrase_captions import active_phrase, place_caption

    if not phrases:
        return []
    active = active_phrase(phrases, float(t_sec))
    if active is None:
        return []
    boxes = []
    card = active_card(cards, float(t_sec), float(spec.duration_sec))
    if card is not None:
        card_index = next((i for i, c in enumerate(cards) if c is card),
                          None)
        boxes.append(resolved_card_box(
            card, truth or {}, size=(width, height),
            sparkline=sparkline, card_index=card_index))
    if hud_boxes is None:
        from hud_overlay.hud_boxes import resolve_frame_hud_boxes
        hud_boxes = resolve_frame_hud_boxes(spec, size=(width, height))
    boxes.extend(b for k, b in hud_boxes.items() if k != "card")
    placed = placed_box if placed_box is not None else \
        place_caption(boxes, width=width, height=height)
    if placed is None:
        return []
    from PIL import ImageDraw

    from hud_overlay.five_cards import _load_font

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = placed
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16,
                           fill=(8, 12, 20, 200), outline=(76, 201, 240, 140), width=2)
    font = _load_font(30)
    tw = draw.textlength(active["text"], font=font)
    draw.text((x0 + (x1 - x0 - tw) / 2, y0 + (y1 - y0) / 2 - 16),
              active["text"], font=font, fill=(244, 247, 250, 255))
    return [layer]


def _mission_segment_layer(spec: Any, truth_arrays: dict, frame_idx: int,
                           width: int, height: int, box=None):
    """Active mission segment pill (Rig v5): the bake segment index
    drives this overlay, so mission_segments has a render consumer
    and the segment on screen cannot drift from the bake truth."""
    segs = list(getattr(spec, "mission_segments", []) or [])
    idx_arr = truth_arrays.get("mission_segment_index")
    if not segs or idx_arr is None or frame_idx >= len(idx_arr):
        return None
    seg = segs[min(int(idx_arr[frame_idx]), len(segs) - 1)]
    label = str(getattr(seg, "label", "") or "")
    if not label:
        return None
    from PIL import ImageDraw

    from hud_overlay.five_cards import _load_font

    scale = width / 1080.0
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = _load_font(int(26 * scale), bold=True)
    tw = draw.textlength(label, font=font)
    if box is not None:
        # Fixed film slot from hud_boxes (clear of the hook card,
        # sized for the widest segment); this segment's pill draws
        # at its origin with its own text width.
        x0, y0 = float(box[0]), float(box[1])
        x1, y1 = x0 + tw + 36.0 * scale, y0 + 52.0 * scale
    else:
        from hud_overlay.hud_boxes import mission_segment_placement
        slot = mission_segment_placement(spec, size=(width, height))
        if slot is not None:
            x0, y0 = float(slot[0]), float(slot[1])
            x1, y1 = x0 + tw + 36.0 * scale, y0 + 52.0 * scale
        else:
            from hud_overlay.hud_boxes import mission_segment_box
            x0, y0, x1, y1 = mission_segment_box(tw, size=(width, height))
    hexcol = str(getattr(seg, "color_hex", "#4CC9F0") or "#4CC9F0").lstrip("#")
    try:
        rgb = tuple(int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        rgb = (76, 201, 240)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16 * scale,
                           fill=(8, 12, 20, 200), outline=(*rgb, 220), width=2)
    draw.text((x0 + 18 * scale, y0 + 10 * scale), label, font=font,
              fill=(*rgb, 255))
    return layer


def _star_clock_layer(spec: Any, truth_arrays: dict, frame_idx: int,
                      width: int, height: int, box=None):
    """Persistent auto-scale Star Clock pill (Rig v7 Phase 3).

    Drawn only for hud.clock_format: auto_scale. Clock text and
    live rate read the baked t_yr / rate_yr_per_sec truth arrays,
    digits in tabular cells inside the fixed hud_boxes slot, so
    unit changes never resize or jitter the pill.
    """
    if getattr(getattr(spec, "hud", None), "clock_format",
               "standard") != "auto_scale":
        return None
    t_arr = truth_arrays.get("t_yr")
    if t_arr is None or frame_idx >= len(t_arr):
        return None
    from PIL import ImageDraw

    from hud_overlay.draw_hud import draw_tabular_text, format_star_clock
    from hud_overlay.five_cards import _load_font
    from sim_core.milkyway import format_rate_label

    rate_arr = truth_arrays.get("rate_yr_per_sec")
    rate = (float(rate_arr[frame_idx])
            if rate_arr is not None and frame_idx < len(rate_arr) else 0.0)
    clock_text = format_star_clock(float(t_arr[frame_idx]), auto_scale=True)
    rate_text = format_rate_label(rate)
    scale = width / 1080.0
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if box is not None:
        x0, y0, x1, y1 = (float(box[0]), float(box[1]),
                          float(box[2]), float(box[3]))
    else:
        from hud_overlay.hud_boxes import star_clock_box

        slot = star_clock_box(spec, size=(width, height))
        if slot is None:
            return None
        x0, y0, x1, y1 = (float(slot[0]), float(slot[1]),
                          float(slot[2]), float(slot[3]))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16 * scale,
                           fill=(8, 12, 20, 200),
                           outline=(76, 201, 240, 220), width=2)
    clock_font = _load_font(int(34 * scale), bold=True)
    rate_font = _load_font(int(21 * scale), bold=False)
    draw_tabular_text(draw, (x0 + 20 * scale, y0 + 12 * scale),
                      clock_text, clock_font, (76, 201, 240, 255))
    draw_tabular_text(draw, (x0 + 20 * scale, y0 + 58 * scale),
                      rate_text, rate_font, (244, 247, 250, 230))
    return layer


def _base_float(png: Path, width: int, height: int):
    """3D render PNG as float32 HxWx3 in [0, 1] at frame size.

    Uses OpenCV imread(IMREAD_UNCHANGED) when available (4-6x faster than PIL,
    GIL-free for ThreadPoolExecutor, preserves 16-bit uint16 precision), with
    read_png_float fallback.
    """
    w_int, h_int = int(width), int(height)
    if _cv2 is not None:
        raw = _cv2.imread(str(png), _cv2.IMREAD_UNCHANGED)
        if raw is not None:
            if raw.ndim == 2:
                rgb = _cv2.cvtColor(raw, _cv2.COLOR_GRAY2RGB)
            elif raw.shape[2] == 4:
                rgb = _cv2.cvtColor(raw, _cv2.COLOR_BGRA2RGB)
            else:
                rgb = _cv2.cvtColor(raw, _cv2.COLOR_BGR2RGB)
            if rgb.dtype == _np.uint16:
                base_f = rgb.astype(_np.float32) * _np.float32(1.0 / 65535.0)
            else:
                base_f = rgb.astype(_np.float32) * _np.float32(1.0 / 255.0)
            if base_f.shape[0] != h_int or base_f.shape[1] != w_int:
                base_f = _cv2.resize(
                    base_f, (w_int, h_int), interpolation=_cv2.INTER_AREA
                )
            return base_f.astype(_np.float32)
    base_f = read_png_float(png)
    if base_f.shape[0] != h_int or base_f.shape[1] != w_int:
        img = Image.fromarray(
            _np.clip(_np.round(base_f * 255.0), 0, 255).astype(_np.uint8))
        base_f = (_np.asarray(img.resize((w_int, h_int)),
                              dtype=_np.float32) / 255.0)
    return base_f.astype(_np.float32)



_SPARKLINE_EXTRA_FIELDS = (
    "unit", "value_unit", "threshold_unit", "fmt", "value_fmt",
    "threshold", "escape_threshold", "threshold_value", "escape_speed",
    "escape_speed_kms", "threshold_label", "escape_label",
    "threshold_truth_key", "escape_truth_key", "threshold_key",
    "escape_threshold_key", "show_axis", "axis", "show_ticks",
    "vmin", "vmax", "ymin", "ymax", "min_value", "max_value",
    "axis_min", "axis_max", "tick_count", "ticks",
    "column_index", "value_index",
)


def _sparkline_config(spec: Any, truth_summary: dict | None = None,
                      truth_arrays: dict | None = None,
                      n_cards: int | None = None) -> dict | None:
    """Normalised sparkline dict from the spec, validated up front.

    Rig v6 Phase 4: accepts the schema model, a plain dict (hand-built
    specs), and Phase 4 fields (unit, escape threshold scalar or
    truth key, axis bounds) whether they arrive via model_dump or as
    extra attributes, so the schema can grow them without a composite
    change. A threshold_key naming a truth-summary scalar resolves to
    that scalar; one naming a truth array stays a key for the layer.
    Declared truth keys are checked here, before any frame renders,
    instead of failing mid-film when the host card first appears.
    """
    spark = getattr(getattr(spec, "hud", None), "sparkline", None)
    if spark is None:
        return None
    if isinstance(spark, dict):
        cfg = dict(spark)
    elif hasattr(spark, "model_dump"):
        cfg = dict(spark.model_dump())
        for name in _SPARKLINE_EXTRA_FIELDS:
            if cfg.get(name) is None and getattr(spark, name, None) is not None:
                cfg[name] = getattr(spark, name)
    else:
        cfg = {name: getattr(spark, name) for name in
               ("truth_key", "card_index", "height_px")
               + _SPARKLINE_EXTRA_FIELDS
               if getattr(spark, name, None) is not None}
    card_index = cfg.get("card_index")
    if card_index is None or not 0 <= int(card_index) < (n_cards or 5):
        raise ValueError(
            f"sparkline card_index {card_index!r} outside 0..{(n_cards or 5) - 1}")
    cfg["card_index"] = int(card_index)

    def _known(key) -> bool:
        if not truth_arrays:
            return False
        return key in truth_arrays or str(key).rsplit(".", 1)[-1] in truth_arrays

    threshold_key = next(
        (cfg[name] for name in ("threshold_truth_key", "escape_truth_key",
                                "threshold_key", "escape_threshold_key")
         if cfg.get(name)), None)
    if threshold_key and truth_summary is not None:
        summary_value = truth_summary.get(str(threshold_key))
        if summary_value is None and "." in str(threshold_key):
            summary_value = truth_summary.get(str(threshold_key).rsplit(".", 1)[-1])
        if isinstance(summary_value, (int, float)) and not _known(threshold_key):
            cfg.setdefault("threshold", float(summary_value))
            for name in ("threshold_truth_key", "escape_truth_key",
                         "threshold_key", "escape_threshold_key"):
                cfg.pop(name, None)
            threshold_key = None
    if truth_arrays is not None:
        if not _known(cfg.get("truth_key")):
            raise ValueError(
                f"sparkline truth key {cfg.get('truth_key')!r} "
                "missing from truth arrays")
        if threshold_key and cfg.get("threshold") is None                 and cfg.get("escape_threshold") is None                 and not _known(threshold_key):
            raise ValueError(
                f"sparkline threshold key {threshold_key!r} "
                "missing from truth arrays")
    return cfg



# --- Rig v6 Phase 5: Indic locale cards + wordless awe A/B export ---
#
# A locale variant composites from the same bake and frames as the
# English cut: --variant-config films/<slug>/variants/hi.yaml (or a
# variant spec whose cards already carry Indic text, detected by
# script) routes card text through hud_overlay.indic_render, whose
# nonzero-winding fill keeps glyph counters as holes. Play has no
# Indic glyphs, so the five-card renderer must never see these
# strings. Tracked labels and the home pin turn off in a locale cut
# for the same reason. --wordless (awe_ab wordless, the B arm)
# suppresses every text layer and nothing else: base, vignette, and
# star glare are identical to the carded A arm, so the pair differs
# only in text. Both flags are opt-in; defaults are the old cut.

_INDIC_TEXT_CACHE: dict = {}


def _variant_options(args) -> dict:
    """Resolve locale / wordless / awe arm from CLI or variant config."""
    cfg = {}
    config_path = getattr(args, "variant_config", None)
    if config_path:
        from hud_overlay.localize import load_variant_config

        cfg = load_variant_config(config_path)
    locale = getattr(args, "locale", None) or cfg.get("locale")
    if cfg.get("locale") and getattr(args, "locale", None) \
            and cfg["locale"] != args.locale:
        raise ValueError(
            f"--locale {args.locale} contradicts variant config "
            f"locale {cfg['locale']}")
    awe_ab = getattr(args, "awe_ab", None) or cfg.get("awe_ab")
    if awe_ab is not None and awe_ab not in ("carded", "wordless"):
        raise ValueError(f"awe_ab must be carded or wordless, got {awe_ab!r}")
    wordless = bool(getattr(args, "wordless", False) or cfg.get("wordless"))
    if awe_ab == "wordless":
        wordless = True
    if awe_ab == "carded" and wordless:
        raise ValueError("awe_ab carded contradicts --wordless")
    if wordless and locale:
        raise ValueError(
            "wordless export has no text to localize; drop the locale")
    if locale and not cfg.get("translations"):
        raise ValueError(
            f"locale {locale} needs --variant-config with translations; "
            "a pre-localized variant spec needs no locale flag")
    return {"locale": locale, "translations": cfg.get("translations") or {},
            "wordless": wordless, "awe_ab": awe_ab,
            "home_pin_label": cfg.get("home_pin_label")}


def _indic_text_image(text: str, locale: str, size_px: int, fill):
    """Cached shaped-text image; counters tick, card lines repeat."""
    key = (text, locale, int(size_px), tuple(fill))
    img = _INDIC_TEXT_CACHE.get(key)
    if img is None:
        from hud_overlay.indic_render import render_text_image

        img = render_text_image(text, locale, size_px=int(size_px),
                                fill=tuple(fill))
        if len(_INDIC_TEXT_CACHE) >= 512:
            _INDIC_TEXT_CACHE.clear()
        _INDIC_TEXT_CACHE[key] = img
    return img


def _line_image(text: str, locale: str, size_px: float, fill, bold=False):
    """One card line as an image: Indic script via the shaper, pure
    Latin/digits (counters, AU) in Play, matching the house cards."""
    from hud_overlay.localize import text_locale

    if text_locale(text) is not None:
        return _indic_text_image(text, locale, max(10, int(round(size_px))),
                                 fill)
    from PIL import ImageDraw

    from hud_overlay.five_cards import _load_font

    font = _load_font(max(10, int(round(size_px))), bold=bold)
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    bbox = scratch.textbbox((0, 0), text, font=font)
    img = Image.new("RGBA", (max(2, bbox[2] - bbox[0] + 4),
                             max(2, bbox[3] - bbox[1] + 4)), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - bbox[0], 2 - bbox[1]), text,
                             font=font, fill=tuple(fill))
    return img


def _wrap_line(text: str, locale: str, size_px: float, max_w: float,
               fill, bold=False) -> list:
    """Greedy word wrap by rendered width; authored lines stay lines
    unless a line alone overflows the pill."""
    if _line_image(text, locale, size_px, fill, bold).width <= max_w:
        return [text]
    lines, cur = [], ""
    for word in str(text).split():
        trial = f"{cur} {word}".strip()
        if cur and _line_image(trial, locale, size_px, fill,
                               bold).width > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines or [str(text)]


def _localized_card_layer(card: dict, truth: dict, locale: str,
                          size=(1080, 1920), sparkline_height: float = 0.0):
    """Five-card pill with Indic text (Rig v6 Phase 5).

    Geometry starts from five_cards.card_box, so safe zones, the
    sparkline reserve, and Gate B2 boxes keep their meaning; the
    pill only grows wider for a longer translation, and line sizes
    shrink to fit the authored box height instead of pushing the
    pill into the subject. Colours and sizes mirror five_cards.
    """
    from PIL import ImageDraw

    from hud_overlay.five_cards import card_box, counter_text, row_text

    width, height = int(size[0]), int(size[1])
    scale = width / 1080.0
    white, gold = (244, 247, 250, 255), (255, 210, 125, 255)
    mint, cyan, muted = (168, 230, 207, 255), (76, 201, 240, 255), \
        (190, 202, 216, 255)
    preset = card.get("preset", "beat_card")
    x0, y0, x1, y1 = card_box(card, truth, size=size,
                              sparkline_height=sparkline_height)
    max_text_w = width - 2 * 64 * scale - 68 * scale

    # Visual lines: (segments, size_px, line_h) where a segment is
    # (text, fill, bold, align). Reference rows align value right.
    raw: list[tuple[list, float, float]] = []
    if preset == "hook_payoff_card":
        headline = card.get("headline") or card.get("header") or ""
        authored = [str(x) for x in headline] \
            if isinstance(headline, (list, tuple)) else [str(headline)]
        for line in authored:
            for wrapped in _wrap_line(line, locale, 54 * scale,
                                      max_text_w, white, bold=True):
                raw.append(([(wrapped, white, True, "left")],
                            54 * scale, 66 * scale))
        if card.get("counter_label"):
            raw.append(([(str(card["counter_label"]), mint, True, "left")],
                        24 * scale, 34 * scale))
        counter = counter_text(card, truth)
        if counter:
            raw.append(([(counter, gold, True, "left")],
                        58 * scale, 78 * scale))
    elif preset == "reference_end_card":
        if card.get("header"):
            for wrapped in _wrap_line(str(card["header"]), locale,
                                      30 * scale, max_text_w, mint,
                                      bold=True):
                raw.append(([(wrapped, mint, True, "left")],
                            30 * scale, 52 * scale))
        for row in (card.get("rows") or [])[:3]:
            label, value = row_text(row, truth)
            raw.append(([(label, muted, False, "left"),
                         (value, gold, True, "right")],
                        34 * scale, 58 * scale))
        for note in card.get("notes") or []:
            for wrapped in _wrap_line(str(note), locale,
                                      26 * scale, max_text_w, muted):
                raw.append(([(wrapped, muted, False, "left")],
                            26 * scale, 36 * scale))
        if card.get("counter_key"):
            counter = counter_text(card, truth)
            if counter:
                if card.get("counter_label"):
                    raw.append(([(str(card["counter_label"]), mint, True, "left")],
                                24 * scale, 34 * scale))
                raw.append(([(counter, gold, True, "left")],
                            38 * scale, 48 * scale))
        if card.get("takeaway"):
            raw.append(([(str(card["takeaway"]), cyan, True, "left")],
                        24 * scale, 52 * scale))
    else:
        header = str(card.get("header") or "")
        if not header and card.get("headline"):
            headline = card["headline"]
            header = " ".join(str(x) for x in headline) \
                if isinstance(headline, (list, tuple)) else str(headline)
        if header:
            for wrapped in _wrap_line(header, locale, 36 * scale,
                                      max_text_w, white, bold=True):
                raw.append(([(wrapped, white, True, "left")],
                            36 * scale, 48 * scale))
        for row in card.get("rows") or []:
            label, value = row_text(row, truth)
            text = f"{label}: {value}" if label and value else (label or value)
            if text:
                for wrapped in _wrap_line(text, locale, 34 * scale,
                                          max_text_w, gold):
                    raw.append(([(wrapped, gold, False, "left")],
                                34 * scale, 48 * scale))
        counter = counter_text(card, truth)
        if counter:
            if card.get("counter_label"):
                raw.append(([(str(card["counter_label"]), mint, True, "left")],
                            24 * scale, 34 * scale))
                raw.append(([(counter, gold, True, "left")],
                            38 * scale, 48 * scale))
            else:
                raw.append(([(counter, white, True, "left")],
                            36 * scale, 48 * scale))

    def render_lines(factor: float):
        rendered = []
        for segments, size_px, line_h in raw:
            imgs = []
            for text, fill, bold, align in segments:
                if not text:
                    continue
                img = _line_image(text, locale, size_px * factor,
                                  fill, bold)
                if img.width > max_text_w:
                    img = _line_image(
                        text, locale,
                        size_px * factor * max_text_w / img.width,
                        fill, bold)
                imgs.append((img, align))
            rendered.append((imgs, line_h * factor))
        return rendered

    text_budget = max(40 * scale,
                      (y1 - y0) - float(sparkline_height) - 44 * scale)
    lines_h = sum(line_h for _, _, line_h in raw)
    factor = min(1.0, text_budget / lines_h) if lines_h > 0 else 1.0
    # Safe right edge for the band the pill ends in (890 below the
    # icon split, 1016 above it): shrink lines to fit it instead
    # of growing the pill into the icon stack.
    cap_w = ((890.0 if y1 > 920 * scale else 1016.0) - 64.0) * scale
    for _ in range(3):
        rendered = render_lines(factor)
        widest = 0.0
        for imgs, _ in rendered:
            line_w = sum(img.width for img, _ in imgs)
            if len(imgs) > 1:
                line_w += 24 * scale
            widest = max(widest, line_w)
        if widest + 68 * scale <= cap_w:
            break
        factor *= cap_w / (widest + 68 * scale)
    box_w = min(cap_w, max(x1 - x0, widest + 68 * scale))
    box_h = y1 - y0

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h],
                           radius=28 * scale, fill=(8, 12, 20, 178),
                           outline=(76, 201, 240, 120),
                           width=max(1, int(2 * scale)))
    if preset == "hook_payoff_card":
        draw.rectangle([x0, y0 + 24 * scale, x0 + 8 * scale,
                        y0 + box_h - 24 * scale], fill=cyan)
    y = y0 + 24 * scale
    for imgs, line_h in rendered:
        for img, align in imgs:
            x = x0 + box_w - 34 * scale - img.width if align == "right" \
                else x0 + 34 * scale
            layer.alpha_composite(
                img, (int(round(x)),
                      int(round(y + max(0.0, (line_h - img.height) / 2)))))
        y += line_h
    return layer


def _composite_five_cards(args, spec) -> int:
    """Five-card sparse HUD path (Rig v3 Phase 1). Direct pipe, no PNGs."""
    from hud_overlay.five_cards import (
        active_card, active_rung_at, bind_active_rung_to_card, card_alpha,
        frame_truth, render_card_image, render_labels_image,
        resolved_card_box, sparkline_height_for_card, sparkline_layer,
        sync_ladder_card_windows, validate_card_truth,
    )

    width, height = spec.resolution
    cards = [c.model_dump() for c in spec.hud.cards]
    # Rig v6 Phase 5: locale cards / wordless awe arm from the same
    # bake. A variant spec already carrying Indic card text routes
    # by script detection with no flag at all.
    variant = _variant_options(args)
    wordless = variant["wordless"]
    card_locale = None
    if variant["locale"]:
        from hud_overlay.localize import localize_cards

        cards = localize_cards(cards, variant["locale"],
                               variant["translations"])
        for card in cards:
            for helper in ("locale", "untranslated_fields",
                           "shaping_required"):
                card.pop(helper, None)
        card_locale = variant["locale"]
    elif not wordless:
        from hud_overlay.localize import card_locale as _detect_locale

        detected = {_detect_locale(card) for card in cards} - {None}
        if len(detected) > 1:
            raise ValueError(
                f"cards mix Indic locales {sorted(detected)}; "
                "one locale per cut")
        card_locale = detected.pop() if detected else None
    if card_locale:
        # Preflight every card line through the shaper now, so a
        # missing font fails before frame 0 instead of mid-encode.
        for card in cards:
            _localized_card_layer(card, {}, card_locale,
                                  size=(width, height))
    truth_summary = {}
    summary_path = args.out / "truth_summary.json"
    if summary_path.exists():
        truth_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Dynamic ladder-card sync (Rig v8 W1.3): bind ladder beat card windows
    # to active-rung timestamps from truth_summary.json when present.
    cards = sync_ladder_card_windows(cards, truth_summary)
    ladder_home_ref = next(
        (str(getattr(a, "home_reference", "") or "")
         for a in (getattr(spec, "actors", None) or [])
         if getattr(a, "kind", "") == "scale_journey"
         and getattr(a, "home_reference", "")),
        "",
    )
    # Live counters: per-frame truth arrays overlay the summary.
    truth_arrays = {}
    truth_path = getattr(args, "truth", None) or (args.out / "truth_frames.npz")
    if truth_path is not None and Path(truth_path).exists():
        with _np.load(truth_path) as _z:
            for _k in _z.files:
                _a = _z[_k]
                if _a.ndim >= 1 and _a.shape[0] > 1 and _a.dtype.kind in "fiu":
                    truth_arrays[_k] = _a
    validate_card_truth(cards, truth_summary, arrays=truth_arrays)
    # Phase 4 sparkline: resolve/validate before rendering a frame.
    spark_cfg = _sparkline_config(spec, truth_summary, truth_arrays,
                                  n_cards=len(cards))
    # Sonification unit: Lissajous inset from the orbit-event
    # actor's baked alpha/phase arrays. Resolved up front so a
    # missing bake fails before frame 0, not mid-encode.
    from hud_overlay.lissajous import lissajous_config
    lissajous_cfg = lissajous_config(spec, truth_summary,
                                     truth_arrays)

    # Tracked labels and home pin from screen anchors.
    anchors_frames = []
    anchors_path = args.anchors if getattr(args, "anchors", None) else None
    if anchors_path is None or not Path(anchors_path).exists():
        fallback = args.out / "screen_anchors.json"
        anchors_path = fallback if fallback.exists() else None
    if anchors_path is not None and Path(anchors_path).exists():
        anchors_frames = load_screen_anchors(anchors_path).get("frames", [])
    phrases = (_load_phrases_for(spec, args)
               if getattr(spec, "mode", "silent_sim") == "narrated_sim"
               and not wordless else [])
    home_pin = dict(getattr(spec.hud, "home_pin", {}) or {})
    # Series look colours colour the pin (home_ghost_color is the
    # scale-journey name for the same home marker).
    _pin_color = (getattr(spec.look, "home_pin_color", None)
                  or getattr(spec.look, "home_ghost_color", None))
    if _pin_color and "color" not in home_pin:
        home_pin["color"] = _pin_color
    show_labels = bool(getattr(spec.hud, "show_labels", True))
    if wordless or card_locale:
        # Wordless: no text layers at all. Locale: labels and the
        # pin render in Play, which has no Indic glyphs.
        show_labels = False
        home_pin = {**home_pin, "enabled": False}
    if card_locale and phrases:
        raise ValueError(
            "locale cut with English phrase captions would ship "
            "mixed language; localize captions or drop the locale")
    max_labels = min(5, int(getattr(spec.hud, "max_visible_labels", 5)))

    # Scene-side vignette (look.vignette_strength in scene_runner)
    # already darkened the base; composite vignette is opt-in only.
    vignette_strength = float(getattr(
        getattr(spec, "look", None), "vignette_composite_strength",
        0.0) or 0.0)
    # Rig v6 Phase 2 star glare: awe films only, streaks the 3D base
    # before HUD layers blend. Schema enforces the awe declaration;
    # re-check here so a hand-built spec object cannot skip it.
    star_glare = None
    _look = getattr(spec, "look", None)
    if bool(getattr(_look, "star_glare", False)):
        if not bool(getattr(getattr(spec, "packaging", None),
                            "awe_film", False)):
            raise ValueError(
                "look.star_glare is awe films only: declare "
                "packaging.awe_film: true or turn star_glare off")
        star_glare = {
            "threshold": float(getattr(_look, "star_glare_threshold", 0.85)),
            "strength": float(getattr(_look, "star_glare_strength", 0.35)),
            "length_px": float(getattr(_look, "star_glare_length_px", 64.0)),
        }
    grade = _grade_from_spec(spec)

    # Static HUD slots (mission pill, Lissajous panel) resolved
    # once, laid out clear of every card box (hud_boxes BL-5).
    from hud_overlay.hud_boxes import resolve_frame_hud_boxes
    hud_boxes = resolve_frame_hud_boxes(spec, size=(width, height))

    _context_cache: dict = {}

    def frame_context(frame_idx, t_sec):
        """Per-frame card/phrase/avoid geometry, cached.

        The label placement sequence precomputes every frame's
        avoid boxes up front (BL-5 lookahead), and overlay_for
        reuses the same context when the frame renders.
        """
        if frame_idx in _context_cache:
            return _context_cache[frame_idx]
        truth = frame_truth(truth_summary, truth_arrays, frame_idx, cards)
        card = active_card(cards, t_sec, spec.duration_sec)
        card_idx = next((i for i, c in enumerate(cards) if c is card), None)
        if card is not None and (card.get("sync_active_rung") or card.get("header") == "{ACTIVE_RUNG}"):
            rung_now = active_rung_at(
                truth_summary, truth_arrays,
                frame_idx=frame_idx, t_sec=t_sec,
                duration_sec=float(spec.duration_sec),
            )
            card = bind_active_rung_to_card(
                card, rung_now, home_reference=ladder_home_ref
            )
        spark_h = sparkline_height_for_card(
            spark_cfg, card_idx, (width, height))
        card_box = (resolved_card_box(
            card, truth, size=(width, height),
            sparkline=spark_cfg, card_index=card_idx)
            if card is not None else None)
        # Phrase caption box first (card + static HUD avoided), so
        # labels/pin dodge the exact pill composite draws.
        phrase_box = None
        if phrases:
            from hud_overlay.phrase_captions import active_phrase
            if active_phrase(phrases, float(t_sec)) is not None:
                from hud_overlay.hud_boxes import phrase_caption_box
                _avoid_p = [card_box] if card_box is not None else []
                _avoid_p.extend(
                    b for k, b in hud_boxes.items()
                    if k != "phrase_caption")
                phrase_box = phrase_caption_box(
                    size=(width, height), avoid_boxes=_avoid_p)
        avoid = [card_box] if card_box is not None else []
        # Labels and the home pin dodge the Lissajous panel slot
        # for the whole film, not only while it is faded in:
        # reserving the slot keeps labels from flipping when the
        # panel appears (Gate B2 measures the same box).
        if lissajous_cfg is not None and not card_locale:
            if "lissajous" in hud_boxes:
                avoid.append(hud_boxes["lissajous"])
        if "mission_segment" in hud_boxes and not card_locale:
            avoid.append(hud_boxes["mission_segment"])
        if "star_clock" in hud_boxes and not card_locale:
            avoid.append(hud_boxes["star_clock"])
        if phrase_box is not None:
            avoid.append(phrase_box)
        ctx = {"truth": truth, "card": card, "card_idx": card_idx,
               "spark_h": spark_h, "phrase_box": phrase_box,
               "avoid": avoid}
        _context_cache[frame_idx] = ctx
        return ctx

    # BL-5: label/pin placement for the whole sequence up front,
    # hysteresis/slew smoothed with card lookahead. Gate B2 runs
    # the same sequence helper on the same avoid boxes.
    placements = None
    if (show_labels or home_pin.get("enabled")) and anchors_frames \
            and not wordless:
        from hud_overlay.five_cards import (
            label_and_pin_placement_sequence)
        fps = float(spec.fps)
        avoid_per_frame = [
            frame_context(idx, idx / fps)["avoid"]
            for idx in range(len(anchors_frames))]
        placements = label_and_pin_placement_sequence(
            anchors_frames, avoid_per_frame=avoid_per_frame,
            size=(width, height),
            max_labels=max_labels if show_labels else 0,
            home_pin=home_pin)

    _card_layer_cache: dict[tuple, _np.ndarray] = {}
    _seg_layer_cache: dict[tuple, _np.ndarray] = {}
    _layer_cache_lock = threading.Lock()

    def _cached_card_rgba(card, truth, spark_h):
        c_key = (
            card_locale,
            round(float(spark_h), 2),
            json.dumps(card, sort_keys=True, default=str),
            json.dumps(
                {k: truth.get(k) for k in (
                    card.get("counter_key"),
                    *(r.get("truth_key") for r in (card.get("rows") or [])
                      if isinstance(r, dict)),
                ) if k},
                sort_keys=True, default=str,
            ),
        )
        with _layer_cache_lock:
            cached = _card_layer_cache.get(c_key)
        if cached is not None:
            return cached
        img = (_localized_card_layer(
            card, truth, card_locale, size=(width, height),
            sparkline_height=spark_h) if card_locale else
            render_card_image(card, truth, size=(width, height),
                              sparkline_height=spark_h))
        arr = _np.asarray(img.convert("RGBA"), dtype=_np.uint8)
        with _layer_cache_lock:
            if len(_card_layer_cache) >= 64:
                _card_layer_cache.clear()
            _card_layer_cache[c_key] = arr
        return arr

    def overlay_for(frame_idx, t_sec):
        if wordless:
            return []
        ctx = frame_context(frame_idx, t_sec)
        truth, card = ctx["truth"], ctx["card"]
        card_idx, spark_h = ctx["card_idx"], ctx["spark_h"]
        phrase_box = ctx["phrase_box"]
        layers = []
        if show_labels or home_pin.get("enabled"):
            anchors_frame = anchors_frames[frame_idx] if frame_idx < len(anchors_frames) else None
            placement = (placements[frame_idx]
                         if placements is not None
                         and frame_idx < len(placements) else None)
            layers.append(render_labels_image(
                anchors_frame, size=(width, height),
                max_labels=max_labels if show_labels else 0,
                home_pin=home_pin, avoid_boxes=ctx["avoid"] or None,
                placement=placement))
        if card is not None:
            alpha = card_alpha(card, t_sec, spec.duration_sec)
            card_arr = _cached_card_rgba(card, truth, spark_h)
            if alpha < 1.0:
                scaled = card_arr.copy()
                scaled[..., 3] = _np.clip(
                    _np.round(scaled[..., 3].astype(_np.float32) * float(alpha)),
                    0, 255,
                ).astype(_np.uint8)
                layers.append(scaled)
            else:
                layers.append(card_arr)
            if spark_h:
                s_layer = sparkline_layer(
                    card, spark_cfg, truth_arrays, frame_idx,
                    size=(width, height),
                    total_frames=int(round(float(spec.duration_sec)
                                           * float(spec.fps))),
                    truth=truth)
                if alpha < 1.0:
                    a = s_layer.split()[3].point(lambda v: int(v * alpha))
                    s_layer.putalpha(a)
                layers.append(s_layer)
        if not card_locale:
            segs = list(getattr(spec, "mission_segments", []) or [])
            idx_arr = truth_arrays.get("mission_segment_index")
            if segs and idx_arr is not None and frame_idx < len(idx_arr):
                s_idx = min(int(idx_arr[frame_idx]), len(segs) - 1)
                s_key = (s_idx, hud_boxes.get("mission_segment"))
                with _layer_cache_lock:
                    seg_arr = _seg_layer_cache.get(s_key)
                if seg_arr is None:
                    seg_img = _mission_segment_layer(
                        spec, truth_arrays, frame_idx, width, height,
                        box=hud_boxes.get("mission_segment"))
                    if seg_img is not None:
                        seg_arr = _np.asarray(seg_img.convert("RGBA"), dtype=_np.uint8)
                        with _layer_cache_lock:
                            _seg_layer_cache[s_key] = seg_arr
                if seg_arr is not None:
                    layers.append(seg_arr)
        clock_layer = None if card_locale else _star_clock_layer(
            spec, truth_arrays, frame_idx, width, height,
            box=hud_boxes.get("star_clock"))
        if clock_layer is not None:
            layers.append(clock_layer)
        if lissajous_cfg is not None and not card_locale:
            from hud_overlay.lissajous import render_lissajous_layer
            lis_layer = render_lissajous_layer(
                lissajous_cfg, truth_arrays, frame_idx,
                size=(width, height), box=hud_boxes.get("lissajous"))
            if lis_layer is not None:
                layers.append(lis_layer)
        # Phrase captions: narrated exceptions only (Rig v5). Silent
        # films never reach this branch.
        if phrases:
            layers.extend(_phrase_caption_layers(
                phrases, spec, cards, t_sec, frame_idx, width, height,
                sparkline=spark_cfg, truth=truth,
                placed_box=phrase_box, hud_boxes=hud_boxes))
        return layers

    if args.preview:
        if not getattr(args, "base_frames", None):
            assert_preview_fresh(args.out, Path(args.truth))
        src_dir = _base_frames_dir(args, "preview_3d")
        dst_dir = args.out / "preview_comp"
        dst_dir.mkdir(parents=True, exist_ok=True)
        made = []
        for png in sorted(src_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if not m:
                continue
            frame_idx = int(m.group(1))
            t_sec = frame_idx / float(spec.fps)
            # Float32 base (16-bit PNG precision kept), HUD blended
            # in float over the scene-vignetted base. Preview PNGs stay
            # undithered so golden/SSIM compares are stable; dither
            # is an encode-step operation.
            base_f = _base_float(png, width, height)
            frame_f = composite_layers_float(
                base_f, overlay_for(frame_idx, t_sec),
                vignette_strength=vignette_strength,
                star_glare=star_glare, grade=grade)
            out_png = dst_dir / png.name
            Image.fromarray(_np.clip(_np.round(frame_f * 255.0), 0, 255)
                            .astype(_np.uint8)).save(out_png)
            made.append(out_png)
        if not made:
            raise FileNotFoundError(f"No preview frames found in {src_dir}")
        write_preview_stamp(args.out, getattr(args, "spec", None),
                            getattr(args, "truth", None), "preview")
        print(f"Wrote {len(made)} five-card preview frames into {dst_dir}")
        return 0

    frames_3d_dir = _base_frames_dir(args, "frames_3d")
    pngs = sorted(frames_3d_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No 3D frames found in {frames_3d_dir}")
    expected = int(round(float(spec.duration_sec) * float(spec.fps)))
    if len(pngs) != expected:
        raise ValueError(
            f"frame count mismatch in {frames_3d_dir}: {len(pngs)} PNGs, "
            f"expected {expected} ({spec.duration_sec:g}s at {spec.fps} fps); "
            "stale or partial render, re-render before compositing"
        )
    from blender_kit.render_stamp import (
        assert_frames_fresh, compute_render_stamp)
    _pkg = args.out / "scene_package.json"
    _manifest = args.out / "frame_manifest.json"
    # Hybrid restyled frames carry no render stamp; their gate is
    # verify_hybrid_restyle, run before this composite.
    if not getattr(args, "base_frames", None):
        assert_frames_fresh(frames_3d_dir, compute_render_stamp(
            truth_path=Path(args.truth) if getattr(args, "truth", None)
            else None,
            package_path=_pkg if _pkg.exists() else None,
            manifest_path=_manifest if _manifest.exists() else None,
            spec_path=Path(args.spec) if getattr(args, "spec", None)
            else None))
    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")

    # Same-build preview frames (frame 0 / mid / last, undithered)
    # so Gate C2 SSIM measures encode fidelity against this cut,
    # never a preview left over from an older spec.
    preview_dir = args.out / "preview_comp"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in preview_dir.glob("frame_*.png"):
        stale_png.unlink()
    preview_idx = {0, len(pngs) // 2, len(pngs) - 1}

    # Precompute all frame contexts before launching worker threads so
    # _context_cache is strictly read-only during parallel execution.
    for idx in range(len(pngs)):
        frame_context(idx, idx / float(spec.fps))

    amp = _spec_dither_amplitude(spec)
    enc = _encode_settings(args)

    def _render_five_card_rgb24(idx: int) -> bytes:
        t_sec = idx / float(spec.fps)
        base_f = _base_float(pngs[idx], width, height)
        frame_f = composite_layers_float(
            base_f, overlay_for(idx, t_sec),
            vignette_strength=vignette_strength,
            star_glare=star_glare, grade=grade)
        if idx in preview_idx:
            Image.fromarray(
                _np.clip(_np.round(frame_f * 255.0), 0, 255)
                .astype(_np.uint8)).save(
                    preview_dir / f"frame_{idx:04d}.png")
        return tpdf_dither_rgb24(frame_f, seed=idx, amplitude_lsb=amp).tobytes()

    master_mp4 = args.out / "master.mp4"
    _pipe_frames_parallel(
        len(pngs), _render_five_card_rgb24, audio_wav, master_mp4,
        fps=spec.fps, width=width, height=height,
        workers=int(args.workers), **enc,
    )
    ig_mp4 = args.out / "ig.mp4"
    _finalize_ig_mp4(master_mp4, ig_mp4, spec.duration_sec, enc)
    if phrases:
        from hud_overlay.phrase_captions import to_srt

        (args.out / "captions.srt").write_text(to_srt(phrases), encoding="utf-8")
    write_preview_stamp(args.out, getattr(args, "spec", None),
                        getattr(args, "truth", None), "build")
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0



def _composite_stacked(args, spec) -> int:
    """Stacked infographic HUD path (Rig v7 Phase 4).

    Nine persistent rows locked to screen anchors, highlight sweep
    top to bottom. Same preview/encode contract as five cards:
    float base, grade before HUD, TPDF dither at encode, ig copy.
    """
    from hud_overlay.stacked_infographic import (
        check_anchor_lock, render_stacked_image, validate_rows)

    width, height = spec.resolution
    rows = [r.model_dump() for r in spec.hud.stacked_rows]
    errors = validate_rows(rows)
    if errors:
        raise ValueError("stacked infographic rows: " + "; ".join(errors))
    anchors_path = args.anchors if getattr(args, "anchors", None) else None
    if anchors_path is None or not Path(anchors_path).exists():
        fallback = args.out / "screen_anchors.json"
        anchors_path = fallback if fallback.exists() else None
    anchors_frames = []
    if anchors_path is not None and Path(anchors_path).exists():
        anchors_frames = load_screen_anchors(anchors_path).get("frames", [])
    lock_errors = check_anchor_lock(anchors_frames, rows,
                                    size=(width, height))
    if lock_errors:
        raise ValueError(
            "stacked infographic anchor lock: " + "; ".join(lock_errors[:10]))
    grade = _grade_from_spec(spec)

    def overlay_for(frame_idx, t_sec):
        anchors = {}
        if frame_idx < len(anchors_frames):
            anchors = anchors_frames[frame_idx].get("anchors") or {}
        return [render_stacked_image(
            rows, anchors, t_sec, float(spec.duration_sec),
            size=(width, height))]

    if args.preview:
        assert_preview_fresh(args.out, Path(args.truth))
        src_dir = args.out / "preview_3d"
        dst_dir = args.out / "preview_comp"
        dst_dir.mkdir(parents=True, exist_ok=True)
        made = []
        for png in sorted(src_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if not m:
                continue
            frame_idx = int(m.group(1))
            t_sec = frame_idx / float(spec.fps)
            base_f = _base_float(png, width, height)
            frame_f = composite_layers_float(
                base_f, overlay_for(frame_idx, t_sec), grade=grade)
            out_png = dst_dir / png.name
            Image.fromarray(_np.clip(_np.round(frame_f * 255.0), 0, 255)
                            .astype(_np.uint8)).save(out_png)
            made.append(out_png)
        if not made:
            raise FileNotFoundError(f"No preview frames found in {src_dir}")
        write_preview_stamp(args.out, getattr(args, "spec", None),
                            getattr(args, "truth", None), "preview")
        print(f"Wrote {len(made)} stacked-infographic preview frames "
              f"into {dst_dir}")
        return 0

    frames_3d_dir = args.out / "frames_3d"
    pngs = sorted(frames_3d_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No 3D frames found in {frames_3d_dir}")
    expected = int(round(float(spec.duration_sec) * float(spec.fps)))
    if len(pngs) != expected:
        raise ValueError(
            f"frame count mismatch in {frames_3d_dir}: {len(pngs)} PNGs, "
            f"expected {expected}")
    from blender_kit.render_stamp import (
        assert_frames_fresh, compute_render_stamp)
    _pkg = args.out / "scene_package.json"
    _manifest = args.out / "frame_manifest.json"
    assert_frames_fresh(frames_3d_dir, compute_render_stamp(
        truth_path=Path(args.truth) if getattr(args, "truth", None) else None,
        package_path=_pkg if _pkg.exists() else None,
        manifest_path=_manifest if _manifest.exists() else None,
        spec_path=Path(args.spec) if getattr(args, "spec", None) else None))
    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")
    preview_dir = args.out / "preview_comp"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in preview_dir.glob("frame_*.png"):
        stale_png.unlink()
    preview_idx = {0, len(pngs) // 2, len(pngs) - 1}

    amp = _spec_dither_amplitude(spec)
    enc = _encode_settings(args)

    def _render_stacked_rgb24(idx: int) -> bytes:
        t_sec = idx / float(spec.fps)
        base_f = _base_float(pngs[idx], width, height)
        frame_f = composite_layers_float(
            base_f, overlay_for(idx, t_sec), grade=grade)
        if idx in preview_idx:
            Image.fromarray(
                _np.clip(_np.round(frame_f * 255.0), 0, 255)
                .astype(_np.uint8)).save(
                    preview_dir / f"frame_{idx:04d}.png")
        return tpdf_dither_rgb24(frame_f, seed=idx, amplitude_lsb=amp).tobytes()

    master_mp4 = args.out / "master.mp4"
    _pipe_frames_parallel(
        len(pngs), _render_stacked_rgb24, audio_wav, master_mp4,
        fps=spec.fps, width=width, height=height,
        workers=int(args.workers), **enc,
    )
    ig_mp4 = args.out / "ig.mp4"
    _finalize_ig_mp4(master_mp4, ig_mp4, spec.duration_sec, enc)
    write_preview_stamp(args.out, getattr(args, "spec", None),
                        getattr(args, "truth", None), "build")
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0


def _composite_minimal_narrated(args, spec) -> int:
    """Borderless narrated HUD path (hud.format: minimal_narrated_v1, Rig v8 W1.3).

    Renders borderless feathered typography (zero rounded-rect panels),
    optional bottom-left tabular live counter with label, and at most 3
    thin-tick object callouts. Consumes out/narration_beats.json when
    present or declared on spec.hud.narration_beats_path / spec.narration.beats_path.
    """
    from hud_overlay.minimal_narrated import (
        detect_rounded_rect_panels,
        render_minimal_frame,
        resolve_minimal_schedule,
    )

    width, height = spec.resolution
    truth_summary: dict = {}
    summary_path = args.out / "truth_summary.json"
    if summary_path.exists():
        truth_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    truth_arrays: dict = {}
    truth_path = getattr(args, "truth", None) or (args.out / "truth_frames.npz")
    if truth_path is not None and Path(truth_path).exists():
        with _np.load(truth_path) as _z:
            for _k in _z.files:
                _a = _z[_k]
                if _a.ndim >= 1 and _a.shape[0] > 1 and _a.dtype.kind in "fiu":
                    truth_arrays[_k] = _a

    anchors_frames = []
    anchors_path = args.anchors if getattr(args, "anchors", None) else None
    if anchors_path is None or not Path(anchors_path).exists():
        fallback = args.out / "screen_anchors.json"
        anchors_path = fallback if fallback.exists() else None
    if anchors_path is not None and Path(anchors_path).exists():
        anchors_frames = load_screen_anchors(anchors_path).get("frames", [])

    beats_payload = None
    beats_candidates = []
    if getattr(args, "narration_beats", None):
        beats_candidates.append(Path(args.narration_beats))
    if getattr(spec.hud, "narration_beats_path", None):
        p = Path(spec.hud.narration_beats_path)
        beats_candidates.append(p if p.is_absolute() else args.spec.parent / p)
    if getattr(spec, "narration", None) and getattr(spec.narration, "beats_path", None):
        p = Path(spec.narration.beats_path)
        beats_candidates.append(p if p.is_absolute() else args.spec.parent / p)
    beats_candidates.append(args.out / "narration_beats.json")
    for cand in beats_candidates:
        if cand.is_file():
            from audio_kit.narration_align import load_narration_beats
            beats_payload = load_narration_beats(cand)
            break

    schedule = resolve_minimal_schedule(
        spec, beats_payload=beats_payload, duration_sec=float(spec.duration_sec)
    )
    grade = _grade_from_spec(spec)
    vignette_strength = float(getattr(
        getattr(spec, "look", None), "vignette_composite_strength", 0.0
    ) or 0.0)

    def overlay_for(frame_idx: int, t_sec: float):
        a_frame = anchors_frames[frame_idx] if frame_idx < len(anchors_frames) else None
        layer = render_minimal_frame(
            spec,
            t_sec,
            frame_idx,
            truth_summary=truth_summary,
            truth_arrays=truth_arrays,
            anchors_frame=a_frame,
            beats_payload=beats_payload,
            schedule=schedule,
            size=(width, height),
        )
        return [layer]

    if args.preview:
        if not getattr(args, "base_frames", None):
            assert_preview_fresh(args.out, Path(args.truth))
        src_dir = _base_frames_dir(args, "preview_3d")
        dst_dir = args.out / "preview_comp"
        dst_dir.mkdir(parents=True, exist_ok=True)
        made = []
        for png in sorted(src_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if not m:
                continue
            frame_idx = int(m.group(1))
            t_sec = frame_idx / float(spec.fps)
            base_f = _base_float(png, width, height)
            layers = overlay_for(frame_idx, t_sec)
            frame_f = composite_layers_float(
                base_f, layers, vignette_strength=vignette_strength, grade=grade
            )
            out_png = dst_dir / png.name
            Image.fromarray(
                _np.clip(_np.round(frame_f * 255.0), 0, 255).astype(_np.uint8)
            ).save(out_png)
            made.append(out_png)
        if not made:
            raise FileNotFoundError(f"No preview frames found in {src_dir}")
        write_preview_stamp(args.out, getattr(args, "spec", None),
                            getattr(args, "truth", None), "preview")
        print(f"Wrote {len(made)} minimal-narrated preview frames into {dst_dir}")
        return 0

    frames_3d_dir = _base_frames_dir(args, "frames_3d")
    pngs = sorted(frames_3d_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No 3D frames found in {frames_3d_dir}")
    expected = int(round(float(spec.duration_sec) * float(spec.fps)))
    if len(pngs) != expected:
        raise ValueError(
            f"frame count mismatch in {frames_3d_dir}: {len(pngs)} PNGs, "
            f"expected {expected}"
        )
    from blender_kit.render_stamp import (
        assert_frames_fresh, compute_render_stamp)
    _pkg = args.out / "scene_package.json"
    _manifest = args.out / "frame_manifest.json"
    if not getattr(args, "base_frames", None):
        assert_frames_fresh(frames_3d_dir, compute_render_stamp(
            truth_path=Path(args.truth) if getattr(args, "truth", None) else None,
            package_path=_pkg if _pkg.exists() else None,
            manifest_path=_manifest if _manifest.exists() else None,
            spec_path=Path(args.spec) if getattr(args, "spec", None) else None))
    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Audio WAV not found: {audio_wav}")

    preview_dir = args.out / "preview_comp"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in preview_dir.glob("frame_*.png"):
        stale_png.unlink()
    hud_alpha_dir = args.out / "hud_alpha"
    hud_alpha_dir.mkdir(parents=True, exist_ok=True)
    reveal_idx = min(
        len(pngs) - 1,
        int(round(float(schedule["reveal_u"]) * (len(pngs) - 1))),
    )
    preview_idx = {0, len(pngs) // 2, reveal_idx, len(pngs) - 1}
    panel_checks: list[dict] = []
    panel_lock = threading.Lock()
    amp = _spec_dither_amplitude(spec)
    enc = _encode_settings(args)

    def _render_minimal_rgb24(idx: int) -> bytes:
        t_sec = idx / float(spec.fps)
        base_f = _base_float(pngs[idx], width, height)
        layers = overlay_for(idx, t_sec)
        if idx in preview_idx and layers:
            layers[0].save(hud_alpha_dir / f"hud_alpha_{idx:04d}.png")
            chk = detect_rounded_rect_panels(layers[0])
            with panel_lock:
                panel_checks.append({"frame": idx, "t_sec": round(t_sec, 3), **chk})
            if chk["panel_pixels"] > 0:
                raise RuntimeError(
                    f"minimal_narrated_v1 frame {idx} emitted "
                    f"{chk['panel_pixels']} rounded-rect panel pixels"
                )
        frame_f = composite_layers_float(
            base_f, layers, vignette_strength=vignette_strength, grade=grade
        )
        if idx in preview_idx:
            Image.fromarray(
                _np.clip(_np.round(frame_f * 255.0), 0, 255).astype(_np.uint8)
            ).save(preview_dir / f"frame_{idx:04d}.png")
        return tpdf_dither_rgb24(frame_f, seed=idx, amplitude_lsb=amp).tobytes()

    master_mp4 = args.out / "master.mp4"
    _pipe_frames_parallel(
        len(pngs), _render_minimal_rgb24, audio_wav, master_mp4,
        fps=spec.fps, width=width, height=height,
        workers=int(args.workers), **enc,
    )
    ig_mp4 = args.out / "ig.mp4"
    _finalize_ig_mp4(master_mp4, ig_mp4, spec.duration_sec, enc)
    panel_checks.sort(key=lambda r: r["frame"])
    (hud_alpha_dir / "panel_audit.json").write_text(
        json.dumps({"zero_panels_verified": True, "samples": panel_checks}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_preview_stamp(args.out, getattr(args, "spec", None),
                        getattr(args, "truth", None), "build")
    print(f"Encoded {master_mp4} and {ig_mp4} (minimal_narrated_v1, 0 panel px)")
    return 0


def main() -> int:
    from verify.verify_hud_bounds import verify_hud_bounds

    parser = argparse.ArgumentParser(description="Composite 2D HUD and encode MP4 deliverables.")
    parser.add_argument("--spec", type=Path, required=True, help="Path to spec.yaml")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--anchors", type=Path, required=True, help="Path to screen_anchors.json")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--audio", type=Path, default=None, help="Normalized score WAV path")
    parser.add_argument("--narration-beats", type=Path, default=None,
                        help="Optional narration_beats.json for minimal_narrated_v1")
    parser.add_argument("--preview", action="store_true", help="Composite preview_3d frames + 4-up sheet")
    parser.add_argument("--base-frames", type=Path, default=None,
                        help="base frame dir instead of frames_3d "
                             "(hybrid: out/frames_restyled, cards "
                             "composite after restyle)")
    parser.add_argument("--force", action="store_true", help="Drop stale preview_comp frames before compositing")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for HUD")
    parser.add_argument("--crf", type=int, default=None,
                        help="master x264 crf (default MASTER_CRF; "
                             "Makefile MASTER_CRF)")
    parser.add_argument("--x264-params", default=None,
                        help="master x264-params (default X264_PARAMS; "
                             "Makefile X264_PARAMS)")
    parser.add_argument("--preset", default=None,
                        help="master x264 preset (default MASTER_PRESET; "
                             "Makefile MASTER_PRESET)")
    parser.add_argument("--pix-fmt", choices=("yuv420p", "yuv420p10le"),
                        default=None,
                        help="master pixel format (default yuv420p10le 10-bit; "
                             "yuv420p for 8-bit)")
    parser.add_argument("--variant-config", type=Path, default=None,
                        help="films/<slug>/variants/<name>.yaml "
                             "(hi/te cards or the wordless awe arm)")
    parser.add_argument("--locale", choices=("hi", "te"), default=None,
                        help="localize five cards; needs "
                             "--variant-config translations")
    parser.add_argument("--wordless", action="store_true",
                        help="wordless export: no text layers at all "
                             "(awe A/B B arm, opt-in)")
    parser.add_argument("--awe-ab", choices=("carded", "wordless"),
                        default=None,
                        help="awe A/B arm: carded (A) or wordless (B)")
    args = parser.parse_args()
    variant = _variant_options(args)

    spec = load_spec(args.spec)
    if args.preview and getattr(args, "force", False):
        stale_dir = args.out / "preview_comp"
        if stale_dir.exists():
            for stale in stale_dir.glob("frame_*.png"):
                stale.unlink()
    if getattr(spec.hud, "format", "legacy") == "five_cards_v1":
        return _composite_five_cards(args, spec)
    if getattr(spec.hud, "format", "legacy") == "stacked_infographic_v1":
        return _composite_stacked(args, spec)
    if getattr(spec.hud, "format", "legacy") == "minimal_narrated_v1":
        return _composite_minimal_narrated(args, spec)
    if spec.hud.mode == "none":
        return _composite_no_hud(args, spec)
    if variant["wordless"] or variant["locale"]:
        raise ValueError(
            "--wordless / --locale apply to five-card and hud.mode "
            "none films; this spec uses the legacy HUD, whose hook "
            "and labels have no wordless or Indic route")
    anchors_data = load_screen_anchors(args.anchors)
    frames_anchors = anchors_data["frames"]
    width, height = spec.resolution

    manifest_path = args.out / "frame_manifest.json"
    if not manifest_path.exists():
        manifest_path = args.truth.parent / "frame_manifest.json"
    clock_texts, rate_labels = _load_clock_and_rates(
        frames_anchors, manifest_path,
        clock_format=str(getattr(spec.hud, "clock_format", "standard")))

    cards_per_frame = resolve_cards_for_sequence(
        spec=spec,
        truth_npz_path=args.truth,
        n_frames=len(frames_anchors),
        width=width,
        height=height,
    )

    solver = HudLayoutSolver(
        mode=spec.hud.star_label_mode,
        max_visible_labels=spec.hud.max_visible_labels,
        width=width,
        height=height,
    )
    layouts = solver.solve_sequence(
        frames_anchors=frames_anchors,
        hook_lines=list(spec.hook.lines),
        rate_labels=rate_labels,
        distance_unit=spec.hud.distance_unit,
        distance_decimals=spec.hud.distance_decimals,
        cards_per_frame=cards_per_frame,
    )

    gate = verify_hud_bounds(
        anchors_or_path=anchors_data,
        solved_layouts=layouts,
        truth_npz_path=args.truth,
        spec_or_path=spec,
        cards_per_frame=cards_per_frame,
    )
    if not gate.passed:
        raise RuntimeError(f"Gate B2 HUD bounds check failed: {gate.errors[:10]}")
    print("Gate B2 HUD bounds:", json.dumps(gate.metrics))

    if args.preview:
        if not getattr(args, "base_frames", None):
            assert_preview_fresh(args.out, Path(args.truth))
        prev_3d_dir = _base_frames_dir(args, "preview_3d")
        prev_comp_dir = args.out / "preview_comp"
        prev_comp_dir.mkdir(parents=True, exist_ok=True)
        matched: list[tuple[int, Path]] = []
        for png in sorted(prev_3d_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if m:
                matched.append((int(m.group(1)), png))
        if not matched:
            raise FileNotFoundError(f"No preview frames found in {prev_3d_dir}")

        sel_layouts = [layouts[idx] for idx, _ in matched]
        sel_rates = [rate_labels[idx] for idx, _ in matched]
        sel_clocks = [clock_texts[idx] for idx, _ in matched]
        out_pngs = composite_sequence(
            frames_3d_dir=prev_3d_dir,
            frames_comp_dir=prev_comp_dir,
            layouts=sel_layouts,
            hook_lines=list(spec.hook.lines),
            rate_labels=sel_rates,
            clock_texts=sel_clocks,
            hook_color=spec.hook.color,
            width=width,
            height=height,
            supersample=2,
            workers=min(int(args.workers), len(sel_layouts)),
            grade=_grade_from_spec(spec),
        )

        # Build 4-up contact sheet and annotated preview_sheet.png for rapid inspection.
        pw, ph = width // 2, height // 2
        sheet = Image.new("RGB", (pw * len(out_pngs), ph), (5, 7, 11))
        for i, p in enumerate(out_pngs):
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 0))
        sheet_path = prev_comp_dir / "preview_sheet_4up.png"
        sheet.save(sheet_path, format="PNG")
        m_frames = json.loads(manifest_path.read_text(encoding="utf-8")).get("frames", []) if manifest_path.exists() else []
        hero_map = _hero_px_from_truth(spec, Path(args.truth), manifest_path, [i for i, _ in matched], width, height)
        items = []
        for (idx, _), p in zip(matched, out_pngs):
            fr_m = m_frames[idx] if idx < len(m_frames) else {}
            r_vals = [float(v["r_px"]) for v in frames_anchors[idx].get("anchors", {}).values() if "r_px" in v] if idx < len(frames_anchors) else []
            items.append(
                {
                    "frame": idx,
                    "path": p,
                    "t_sec": fr_m.get("t_sec", idx / float(spec.fps)),
                    "cam_dist": fr_m.get("cam_dist", 0.0),
                    "cam_elev_deg": fr_m.get("cam_elev_deg", 0.0),
                    "cam_azim_deg": fr_m.get("cam_azim_deg", 0.0),
                    # Anchors win when they carry r_px (Fix 10 renders);
                    # otherwise fall back to the truth projection (Fix 16).
                    "hero_px": (2.0 * max(r_vals)) if r_vals else hero_map.get(idx),
                }
            )
        smart_sheet_path = prev_comp_dir / "preview_sheet.png"
        build_annotated_contact_sheet(items, smart_sheet_path)
        print(f"Wrote {len(out_pngs)} preview composite frames, {smart_sheet_path}, and {sheet_path}")
        return 0

    frames_3d_dir = _base_frames_dir(args, "frames_3d")
    frames_comp_dir = args.out / "frames_comp"
    composite_sequence(
        frames_3d_dir=frames_3d_dir,
        frames_comp_dir=frames_comp_dir,
        layouts=layouts,
        hook_lines=list(spec.hook.lines),
        rate_labels=rate_labels,
        clock_texts=clock_texts,
        hook_color=spec.hook.color,
        width=width,
        height=height,
        supersample=2,
        workers=int(args.workers),
        grade=_grade_from_spec(spec),
    )

    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")

    master_mp4 = args.out / "master.mp4"
    enc = _encode_settings(args)
    encode_frames_dir_dithered(
        frames_dir=frames_comp_dir,
        audio_wav=audio_wav,
        out_mp4=master_mp4,
        fps=spec.fps,
        width=width,
        height=height,
        dither_amplitude_lsb=_spec_dither_amplitude(spec),
        workers=int(args.workers),
        **enc,
    )
    ig_mp4 = args.out / "ig.mp4"
    _finalize_ig_mp4(master_mp4, ig_mp4, spec.duration_sec, enc)
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
