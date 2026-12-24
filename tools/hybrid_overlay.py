"""Clean Gen-Video + Rig-Counter Overlay Route (Rig v8 Phase 8 / M1.4).

Replaces the legacy ``tpad`` / crop / feathered-matte restyle workflow for
externally generated organic/surface/catastrophe video clips (Muse / Veo /
Flow) with a strict, lossless-aspect, borderless rig-counter compositor:

Hard contracts:
1. ZERO ``tpad`` frame cloning: short input clips fail loud with
   ``SHORT_CLIP_NO_TPAD``. Explicit trimming (``--trim-to-spec``) is allowed
   only when the base clip is *longer* than the requested spec duration.
2. ZERO aspect-ratio mask drift: probes input dimensions + SAR via ``ffprobe``
   and enforces aspect match within ``<= 0.5%`` (default). Never silently
   center-crops, pillarboxes, letterboxes, or stretches non-uniformly.
3. Cloned/frozen frame rejection: scans consecutive decoded frames for cloned
   or frozen pairs and runs ``verify.verify_motion`` (Farneback optical flow +
   RANSAC Ken-Burns detector) on the composited master.
4. Borderless rig-counter & calibrated scale-bar overlay only: float32 alpha
   compositing using ``minimal_narrated._draw_feathered_text_layer`` and
   tabular fixed-width digits inside dual-platform safe zones (zero
   ``five_cards_v1`` rounded-rect boxes).
5. Honest AI provenance: emits ``hybrid_overlay_report.json``
   (``hybrid_overlay_report/v1``) bound to SHA-256 of the base clip, master
   MP4, and optional spec, recording ``generation_route: "hybrid_overlay"``
   and ``instagram_ai_label: true``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None

from hud_overlay.composite import (
    DEFAULT_DITHER_AMPLITUDE_LSB,
    IG_CRF,
    MASTER_CRF,
    MASTER_PIX_FMT,
    MASTER_PRESET,
    X264_PARAMS,
    tpdf_dither_rgb24,
)
from hud_overlay.five_cards import _load_font
from hud_overlay.minimal_narrated import (
    _draw_feathered_text_layer,
    _tabular_text_width,
)
from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

HYBRID_OVERLAY_SCHEMA = "hybrid_overlay_report/v1"
DEFAULT_MAX_ASPECT_DRIFT_PCT = 0.5
DEFAULT_FPS_TOLERANCE = 0.25

_WHITE = (244, 247, 250, 255)
_CYAN = (104, 214, 248, 255)
_GOLD = (255, 208, 122, 255)
_MUTED = (196, 210, 224, 255)


class HybridOverlayError(RuntimeError):
    """Raised on aspect mismatch, short/cloned clip, or motion gate failure."""


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    width: int
    height: int
    sar_num: int
    sar_den: int
    fps: float
    nb_frames: int
    duration_sec: float
    codec_name: str
    pix_fmt: str

    @property
    def display_aspect(self) -> float:
        return (float(self.width) * float(self.sar_num)) / (
            float(self.height) * float(self.sar_den)
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_ratio(raw: str | None, default: tuple[int, int] = (1, 1)) -> tuple[int, int]:
    if not raw or raw in ("0:1", "0/1", "N/A"):
        return default
    sep = ":" if ":" in raw else ("/" if "/" in raw else None)
    if sep is None:
        try:
            v = int(round(float(raw)))
            return (v, 1) if v > 0 else default
        except ValueError:
            return default
    a, b = raw.split(sep, 1)
    try:
        num, den = int(a), int(b)
        return (num, den) if num > 0 and den > 0 else default
    except ValueError:
        return default


def probe_video_strict(mp4_path: Path | str) -> VideoProbe:
    """Probe MP4 metadata and exact frame count via ffprobe (zero guessing)."""
    path = Path(mp4_path)
    if not path.is_file():
        raise HybridOverlayError(f"BASE_MP4_MISSING: {path}")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        (
            "stream=width,height,sample_aspect_ratio,r_frame_rate,avg_frame_rate,"
            "nb_frames,nb_read_packets,codec_name,pix_fmt:format=duration"
        ),
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise HybridOverlayError(f"FFPROBE_FAILED for {path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise HybridOverlayError(f"NO_VIDEO_STREAM in {path}")
    st = streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise HybridOverlayError(f"INVALID_DIMENSIONS {w}x{h} in {path}")
    sar_num, sar_den = _parse_ratio(st.get("sample_aspect_ratio"), (1, 1))
    fps_num, fps_den = _parse_ratio(
        st.get("avg_frame_rate") or st.get("r_frame_rate"), (30, 1)
    )
    fps = float(fps_num) / float(fps_den)
    raw_nb = st.get("nb_frames")
    if raw_nb and str(raw_nb).isdigit():
        nb_frames = int(raw_nb)
    else:
        raw_pkts = st.get("nb_read_packets")
        nb_frames = int(raw_pkts) if (raw_pkts and str(raw_pkts).isdigit()) else 0
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    if nb_frames == 0 and dur > 0 and fps > 0:
        nb_frames = int(round(dur * fps))
    return VideoProbe(
        path=path,
        width=w,
        height=h,
        sar_num=sar_num,
        sar_den=sar_den,
        fps=fps,
        nb_frames=nb_frames,
        duration_sec=dur,
        codec_name=str(st.get("codec_name") or ""),
        pix_fmt=str(st.get("pix_fmt") or ""),
    )


def compute_aspect_and_mask_drift(
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
    *,
    sar_num: int = 1,
    sar_den: int = 1,
) -> dict[str, float]:
    """Compute exact aspect drift (%) and worst-case subject-mask drift (px).

    Under uniform isotropic scaling from source to target, a normalized subject
    mask point at (1, 1) shifts by ``abs(sx - sy) * min_dim`` if aspect ratios
    differ; when aspect matches exactly, both aspect_drift_pct and mask_drift_px
    are identically 0.0.
    """
    src_ar = (float(src_width) * float(sar_num)) / (
        float(src_height) * float(sar_den)
    )
    dst_ar = float(target_width) / float(target_height)
    drift_pct = abs(src_ar - dst_ar) / dst_ar * 100.0
    # Effective display width/height mapping into target canvas
    eff_src_w = float(src_width) * (float(sar_num) / float(sar_den))
    sx = float(target_width) / eff_src_w
    sy = float(target_height) / float(src_height)
    # Worst-case corner displacement (px) between isotropic scale vs forced fit
    iso = min(sx, sy)
    dx_px = abs(eff_src_w * sx - eff_src_w * iso) * 0.5
    dy_px = abs(float(src_height) * sy - float(src_height) * iso) * 0.5
    mask_drift_px = float(math.hypot(dx_px, dy_px))
    return {
        "aspect_in": round(src_ar, 6),
        "aspect_target": round(dst_ar, 6),
        "aspect_drift_pct": round(drift_pct, 6),
        "mask_drift_px": round(mask_drift_px, 4),
    }


def validate_base_clip(
    mp4_path: Path | str,
    *,
    target_width: int = 1080,
    target_height: int = 1920,
    expected_fps: float | None = 30.0,
    expected_frames: int | None = None,
    expected_duration_sec: float | None = None,
    max_aspect_drift_pct: float = DEFAULT_MAX_ASPECT_DRIFT_PCT,
    trim_to_spec: bool = False,
) -> dict[str, Any]:
    """Validate base clip aspect ratio, fps, and duration/frame count strictly.

    Never pads short clips (zero tpad); never crops mismatched aspect ratios.
    """
    probe = probe_video_strict(mp4_path)
    drift = compute_aspect_and_mask_drift(
        probe.width,
        probe.height,
        target_width,
        target_height,
        sar_num=probe.sar_num,
        sar_den=probe.sar_den,
    )
    if drift["aspect_drift_pct"] > float(max_aspect_drift_pct):
        raise HybridOverlayError(
            f"ASPECT_MISMATCH: base {probe.width}x{probe.height} "
            f"(SAR {probe.sar_num}:{probe.sar_den}, AR={drift['aspect_in']:.5f}) "
            f"vs target {target_width}x{target_height} (AR={drift['aspect_target']:.5f}); "
            f"drift={drift['aspect_drift_pct']:.4f}% > {max_aspect_drift_pct:.4f}% "
            f"(mask_drift={drift['mask_drift_px']:.2f}px). Refusing silent crop/stretch."
        )

    if expected_fps is not None and abs(probe.fps - float(expected_fps)) > DEFAULT_FPS_TOLERANCE:
        raise HybridOverlayError(
            f"FPS_MISMATCH: base fps={probe.fps:.3f}, expected {float(expected_fps):.3f} "
            "(refusing frame-duplicating fps resampling)"
        )

    req_frames = expected_frames
    if req_frames is None and expected_duration_sec is not None:
        use_fps = float(expected_fps if expected_fps is not None else probe.fps)
        req_frames = int(round(float(expected_duration_sec) * use_fps))

    trimmed = False
    use_frames = probe.nb_frames
    if req_frames is not None:
        if probe.nb_frames < int(req_frames):
            raise HybridOverlayError(
                f"SHORT_CLIP_NO_TPAD: base has {probe.nb_frames} frames "
                f"({probe.duration_sec:.3f}s), requires {int(req_frames)} frames. "
                "tpad frame cloning is forbidden."
            )
        if probe.nb_frames > int(req_frames):
            if not trim_to_spec:
                raise HybridOverlayError(
                    f"LONG_CLIP_NEEDS_TRIM: base has {probe.nb_frames} frames, "
                    f"spec expects {int(req_frames)} frames. Pass trim_to_spec=True "
                    "(--trim-to-spec) to trim excess tail frames."
                )
            use_frames = int(req_frames)
            trimmed = True

    return {
        "probe": probe,
        "frames_in": probe.nb_frames,
        "frames_out": use_frames,
        "trimmed": trimmed,
        "tpad_used": False,
        **drift,
    }


def _decode_rgb_frames(
    mp4_path: Path,
    *,
    width: int,
    height: int,
    max_frames: int,
    src_width: int,
    src_height: int,
) -> np.ndarray:
    """Decode exact frames to RGB uint8 (uniform scale only if same-aspect resize needed)."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
    ]
    if int(src_width) != int(width) or int(src_height) != int(height):
        # Aspect match was already enforced to <=0.5% before reaching here; never crop/pad/tpad.
        cmd += ["-vf", f"scale={int(width)}:{int(height)}:flags=lanczos"]
    cmd += [
        "-frames:v",
        str(int(max_frames)),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise HybridOverlayError(
            f"FFMPEG_DECODE_FAILED: {proc.stderr.decode('utf-8', 'replace')}"
        )
    frame_bytes = int(width) * int(height) * 3
    n_decoded = len(proc.stdout) // frame_bytes
    if n_decoded < int(max_frames):
        raise HybridOverlayError(
            f"SHORT_CLIP_NO_TPAD: decoded {n_decoded} frames, expected {int(max_frames)} "
            "(refusing tpad frame cloning)"
        )
    return np.frombuffer(
        proc.stdout[: int(max_frames) * frame_bytes], dtype=np.uint8
    ).reshape(int(max_frames), int(height), int(width), 3)


def detect_cloned_frames(
    frames_rgb: np.ndarray,
    *,
    mad_threshold: float = 0.05,
) -> dict[str, Any]:
    """Detect consecutive cloned/duplicate frames (catches accidental tpad)."""
    arr = np.asarray(frames_rgb)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return {"cloned_pairs": [], "cloned_count": 0, "min_pair_mad": 0.0}
    cloned_pairs: list[int] = []
    mads: list[float] = []
    # Subsample spatially by 4x for fast exact duplicate detection
    sub = arr[:, ::4, ::4, :].astype(np.float32)
    for i in range(sub.shape[0] - 1):
        mad = float(np.mean(np.abs(sub[i + 1] - sub[i])))
        mads.append(mad)
        if mad <= float(mad_threshold):
            cloned_pairs.append(i)
    return {
        "cloned_pairs": cloned_pairs,
        "cloned_count": len(cloned_pairs),
        "min_pair_mad": round(min(mads), 5) if mads else 0.0,
        "median_pair_mad": round(float(np.median(mads)), 5) if mads else 0.0,
    }


def default_overlay_telemetry(n_frames: int, fps: float = 30.0) -> dict[str, Any]:
    """Default physics telemetry series for overlay proof (Jupiter Great Red Spot storm shear)."""
    t = np.arange(n_frames, dtype=np.float64) / max(float(fps), 1.0)
    # Physical storm-band telemetry (non-constant, monotonic + dynamic readouts)
    wind_kmh = 432.0 + 38.0 * np.sin(0.85 * t) + 14.0 * (t / max(t[-1], 1.0))
    altitude_km = 1840.0 - 410.0 * (t / max(t[-1], 1.0))
    scale_km = 16350.0 - 2200.0 * (t / max(t[-1], 1.0))
    return {
        "title": "JOVIAN CYCLONIC SHEAR",
        "subtitle": "LAT 22° S · CLOUD-TOP TELEMETRY",
        "counter_label": "PEAK WIND SPEED",
        "counter_values": wind_kmh.tolist(),
        "counter_fmt": "{:,.1f}",
        "counter_unit": "km/h",
        "secondary_label": "ALTITUDE",
        "secondary_values": altitude_km.tolist(),
        "secondary_fmt": "{:,.0f}",
        "secondary_unit": "km",
        "scale_bar_values": scale_km.tolist(),
        "scale_bar_unit": "km",
        "t_sec": t.tolist(),
    }


def _load_telemetry_from_truth(
    truth_npz: Path,
    n_frames: int,
    fps: float,
    spec_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build telemetry dict from truth_frames.npz when provided."""
    base = default_overlay_telemetry(n_frames, fps)
    with np.load(truth_npz, allow_pickle=True) as z:
        keys = set(z.files)
        if "t_yr" in keys and len(z["t_yr"]) >= n_frames:
            base["counter_label"] = "ELAPSED TIME"
            base["counter_values"] = [float(v) for v in z["t_yr"][:n_frames]]
            base["counter_fmt"] = "{:,.2f}"
            base["counter_unit"] = "yr"
        elif "t_sec" in keys and len(z["t_sec"]) >= n_frames:
            base["counter_label"] = "ELAPSED TIME"
            base["counter_values"] = [float(v) for v in z["t_sec"][:n_frames]]
            base["counter_fmt"] = "{:,.2f}"
            base["counter_unit"] = "s"
    if spec_dict:
        title = (spec_dict.get("packaging") or {}).get("title") or spec_dict.get("title")
        if title:
            base["title"] = str(title).upper()[:34]
    return base


def render_borderless_counter_overlay(
    size: tuple[int, int],
    frame_idx: int,
    n_frames: int,
    fps: float,
    telemetry: dict[str, Any],
) -> tuple[Image.Image, list[tuple[str, tuple[float, float, float, float]]]]:
    """Render borderless tabular rig counters + calibrated scale bar inside safe zone.

    Strictly zero rounded-rect cards, boxes, or pills (Carbon 6A Rule 1).
    """
    w, h = int(size[0]), int(size[1])
    scale = w / 1080.0
    sy = h / 1920.0
    fi = min(max(0, int(frame_idx)), max(0, int(n_frames) - 1))

    title_font = _load_font(max(12, int(round(32 * scale))), bold=True)
    sub_font = _load_font(max(10, int(round(22 * scale))), bold=False)
    lbl_font = _load_font(max(11, int(round(22 * scale))), bold=True)
    val_font = _load_font(max(16, int(round(52 * scale))), bold=True)
    sec_font = _load_font(max(13, int(round(30 * scale))), bold=True)
    scratch = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

    margin_x = 72.0 * scale
    top_y = 204.0 * sy

    title = str(telemetry.get("title") or "LIVE TELEMETRY").upper()
    subtitle = str(telemetry.get("subtitle") or "")

    c_label = str(telemetry.get("counter_label") or "RATE").upper()
    c_vals = telemetry.get("counter_values") or [float(fi)]
    c_val = float(c_vals[min(fi, len(c_vals) - 1)])
    c_fmt = str(telemetry.get("counter_fmt") or "{:,.1f}")
    c_unit = str(telemetry.get("counter_unit") or "")
    c_text = f"{c_fmt.format(c_val)} {c_unit}".strip()

    s_label = str(telemetry.get("secondary_label") or "TIME").upper()
    s_vals = telemetry.get("secondary_values") or [fi / max(float(fps), 1.0)]
    s_val = float(s_vals[min(fi, len(s_vals) - 1)])
    s_fmt = str(telemetry.get("secondary_fmt") or "{:,.2f}")
    s_unit = str(telemetry.get("secondary_unit") or "s")
    s_text = f"{s_fmt.format(s_val)} {s_unit}".strip()

    # Bottom-left borderless counter + scale bar safely inside [68..890] x [180..1540]
    counter_y = 1318.0 * sy
    scale_y = 1482.0 * sy

    scale_vals = telemetry.get("scale_bar_values") or [10000.0]
    scale_val = float(scale_vals[min(fi, len(scale_vals) - 1)])
    scale_unit = str(telemetry.get("scale_bar_unit") or "km")
    scale_label = f"{scale_val:,.0f} {scale_unit}"
    bar_w = 240.0 * scale

    cmds: list[dict[str, Any]] = [
        {"xy": (margin_x, top_y), "text": title, "font": title_font, "fill": _WHITE, "tabular": False},
        {"xy": (margin_x, counter_y), "text": c_label, "font": lbl_font, "fill": _CYAN, "tabular": False},
        {"xy": (margin_x, counter_y + 28.0 * sy), "text": c_text, "font": val_font, "fill": _WHITE, "tabular": True},
        {
            "xy": (margin_x, counter_y + 92.0 * sy),
            "text": f"{s_label}  {s_text}",
            "font": sec_font,
            "fill": _GOLD,
            "tabular": True,
        },
        {
            "xy": (margin_x + bar_w + 18.0 * scale, scale_y - 12.0 * sy),
            "text": scale_label,
            "font": lbl_font,
            "fill": _WHITE,
            "tabular": True,
        },
    ]
    if subtitle:
        cmds.append(
            {"xy": (margin_x, top_y + 40.0 * sy), "text": subtitle, "font": sub_font, "fill": _MUTED, "tabular": False}
        )

    text_layer = _draw_feathered_text_layer((w, h), cmds, scale=scale, alpha_mult=1.0)

    # Calibrated borderless scale bar (thin ticks + crisp line + subtle drop shadow, zero box)
    bar_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(bar_layer)
    bx0 = margin_x
    bx1 = margin_x + bar_w
    by = scale_y
    tick = 9.0 * sy
    lw = max(2, int(round(3.0 * scale)))
    # Drop shadow
    bdraw.line([(bx0, by + 2), (bx1, by + 2)], fill=(4, 6, 10, 175), width=lw + 2)
    bdraw.line([(bx0, by), (bx1, by)], fill=_WHITE, width=lw)
    for tx in (bx0, 0.5 * (bx0 + bx1), bx1):
        bdraw.line([(tx, by - tick), (tx, by + tick)], fill=_CYAN if tx != bx0 and tx != bx1 else _WHITE, width=lw)

    combined = Image.alpha_composite(bar_layer, text_layer)

    title_w = max(
        scratch.textlength(title, font=title_font),
        scratch.textlength(subtitle, font=sub_font) if subtitle else 0.0,
    )
    cnt_w = max(
        scratch.textlength(c_label, font=lbl_font),
        _tabular_text_width(scratch, c_text, val_font),
        _tabular_text_width(scratch, f"{s_label}  {s_text}", sec_font),
    )
    sc_w = bar_w + 18.0 * scale + _tabular_text_width(scratch, scale_label, lbl_font)
    boxes = [
        ("header", (margin_x, top_y, margin_x + title_w, top_y + 72.0 * sy)),
        ("counter", (margin_x, counter_y, margin_x + cnt_w, counter_y + 132.0 * sy)),
        ("scale_bar", (margin_x, scale_y - 16.0 * sy, margin_x + sc_w, scale_y + 20.0 * sy)),
    ]
    return combined, boxes


def generate_synthetic_turbulent_base(
    out_mp4: Path | str,
    *,
    n_frames: int = 90,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generate a nonlinear evolving fluid-shear synthetic base MP4 for offline proofs.

    Explicitly NOT a still+pan/zoom (differential zonal jets + counter-rotating
    vortices + evolving baroclinic Rossby waves deform non-rigidly every frame)
    and strictly ZERO particle fields or sparkle crosses.
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(width), int(height)
    # Render nonlinear fluid field at half-res (540x960) and upscale smoothly with Lanczos
    # for crisp fluid clouds while keeping 90-frame proof generation under ~4 seconds.
    rw, rh = max(180, w // 2), max(320, h // 2)
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    x_n = (xx / float(rw)) * 2.0 - 1.0  # [-1, 1]
    y_n = (yy / float(rh)) * 2.0 - 1.0  # [-1, 1]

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
        f"{w}x{h}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-an",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(int(n_frames)):
            t = float(i) / max(float(fps), 1.0)
            # Differential zonal jets (alternating eastward/westward bands)
            jet_speed = np.sin(y_n * 5.2) * 1.45 + 0.55 * np.cos(y_n * 9.0)
            x_adv = x_n * 3.2 - jet_speed * t

            # Counter-rotating anticyclonic storm vortex (nonlinear swirl + evolving core)
            vx = x_n - 0.12 * math.cos(0.7 * t)
            vy = (y_n - 0.04) * (float(rh) / float(rw))
            r_v = np.hypot(vx, vy)
            theta_v = np.arctan2(vy, vx)
            swirl = np.exp(-(r_v / 0.42) ** 2) * (4.6 + 1.8 * t)
            spiral = np.sin(3.0 * (theta_v + swirl) - 2.6 * t) * np.exp(-(r_v / 0.52) ** 2)

            # Secondary shear eddy moving opposite to main vortex
            vx2 = x_n + 0.34 - 0.16 * t * 0.25
            vy2 = (y_n + 0.36) * (float(rh) / float(rw))
            r_v2 = np.hypot(vx2, vy2)
            theta_v2 = np.arctan2(vy2, vx2)
            swirl2 = np.exp(-(r_v2 / 0.28) ** 2) * (-5.4 - 2.1 * t)
            spiral2 = np.cos(2.0 * (theta_v2 + swirl2) + 3.1 * t) * np.exp(-(r_v2 / 0.34) ** 2)

            # Multi-scale Rossby wave interference + advected eddies
            w1 = np.sin(x_adv * 2.1 + 1.4 * np.sin(y_n * 6.5 - 1.3 * t))
            w2 = np.cos(x_adv * 3.7 - y_n * 7.8 + 1.9 * t + 0.85 * w1)
            w3 = np.sin(x_adv * 6.2 + y_n * 11.4 - 2.4 * t + 0.65 * w2)

            band = (
                0.50
                + 0.20 * np.cos(y_n * 6.8 + 0.45 * w1 + 0.35 * spiral)
                + 0.15 * w2
                + 0.09 * w3
                + 0.22 * spiral
                + 0.16 * spiral2
            )
            band = np.clip(band, 0.0, 1.0)

            # Warm Jovian ochre / rust / cream / slate atmospheric palette
            storm_mask = np.exp(-(r_v / 0.36) ** 2)
            r_ch = 0.14 + 0.68 * band + 0.22 * storm_mask * (0.6 + 0.4 * spiral)
            g_ch = 0.10 + 0.48 * band + 0.08 * w2 - 0.05 * storm_mask
            b_ch = 0.13 + 0.30 * (1.0 - band) + 0.12 * np.clip(w3, 0.0, 1.0)

            # Gentle planetary limb shading near top/bottom so frame feels grounded
            limb = np.clip(1.0 - 0.35 * (x_n * x_n + 0.45 * y_n * y_n), 0.38, 1.0)
            rgb = np.stack([r_ch * limb, g_ch * limb, b_ch * limb], axis=-1)
            rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
            if cv2 is not None:
                full_u8 = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_CUBIC)
            else:
                full_u8 = np.asarray(
                    Image.fromarray(rgb_u8, mode="RGB").resize((w, h), Image.Resampling.LANCZOS)
                )
            proc.stdin.write(np.ascontiguousarray(full_u8).tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise HybridOverlayError(f"Synthetic base encode failed (rc={rc}): {stderr}")
    return out_path


def _encode_10bit_master(
    frames_u8: Any,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    crf: int = MASTER_CRF,
    preset: str = MASTER_PRESET,
    pix_fmt: str = MASTER_PIX_FMT,
    x264_params: str = X264_PARAMS,
) -> Path:
    """Pipe composited RGB frames to 10-bit H.264 master (strictly zero tpad)."""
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
        f"{float(fps):.6g}",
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
        for fr in frames_u8:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise HybridOverlayError(f"Master 10-bit encode failed (rc={rc}): {stderr}")
    return out_mp4


def _encode_ig_8bit(
    master_mp4: Path,
    out_ig_mp4: Path,
    *,
    crf: int = IG_CRF,
    preset: str = MASTER_PRESET,
    x264_params: str = X264_PARAMS,
) -> Path:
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
        raise HybridOverlayError(f"IG 8-bit encode failed: {proc.stderr}")
    return out_ig_mp4


def _build_motion_exclude_boxes(
    width: int,
    height: int,
    overlay_boxes: Sequence[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[float, float, float, float]]:
    """Build explicit motion-gate exclude_boxes: default HUD bands + padded overlay boxes."""
    from verify.verify_motion import DEFAULT_HUD_EXCLUDE_FRACS

    w, h = float(width), float(height)
    boxes: list[tuple[float, float, float, float]] = [
        (fx0 * w, fy0 * h, fx1 * w, fy1 * h)
        for fx0, fy0, fx1, fy1 in DEFAULT_HUD_EXCLUDE_FRACS
    ]
    pad_x = max(6.0, 18.0 * (w / 1080.0))
    pad_y = max(6.0, 18.0 * (h / 1920.0))
    for _name, (x0, y0, x1, y1) in overlay_boxes:
        bx0 = max(0.0, float(x0) - pad_x)
        by0 = max(0.0, float(y0) - pad_y)
        bx1 = min(w, float(x1) + pad_x)
        by1 = min(h, float(y1) + pad_y)
        if bx1 > bx0 and by1 > by0:
            boxes.append((bx0, by0, bx1, by1))
    return boxes


def composite_hybrid_overlay(
    base_mp4: Path | str,
    out_dir: Path | str,
    *,
    target_width: int = 1080,
    target_height: int = 1920,
    expected_fps: float | None = 30.0,
    expected_frames: int | None = None,
    expected_duration_sec: float | None = None,
    max_aspect_drift_pct: float = DEFAULT_MAX_ASPECT_DRIFT_PCT,
    trim_to_spec: bool = False,
    telemetry: dict[str, Any] | None = None,
    truth_npz: Path | str | None = None,
    spec_path: Path | str | None = None,
    slug: str = "hybrid-overlay-proof",
    base_source_kind: str = "existing_generated_clip",
    fail_on_cloned: bool = True,
    run_motion_gate: bool = True,
    dither_amplitude_lsb: float = DEFAULT_DITHER_AMPLITUDE_LSB,
    master_name: str = "hybrid_overlay_master.mp4",
    ig_name: str = "hybrid_overlay_ig.mp4",
) -> dict[str, Any]:
    """Composite borderless rig counters + scale bar over a generated-video base MP4."""
    base_path = Path(base_mp4)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    spec_dict: dict[str, Any] | None = None
    spec_sha: str | None = None
    if spec_path is not None and Path(spec_path).is_file():
        import yaml

        sp = Path(spec_path)
        spec_sha = _sha256(sp)
        spec_dict = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}
        if spec_dict.get("slug"):
            slug = str(spec_dict["slug"])
        if spec_dict.get("resolution"):
            target_width, target_height = int(spec_dict["resolution"][0]), int(spec_dict["resolution"][1])
        if spec_dict.get("fps") and expected_fps is None:
            expected_fps = float(spec_dict["fps"])
        if spec_dict.get("duration_sec") and expected_duration_sec is None and expected_frames is None:
            expected_duration_sec = float(spec_dict["duration_sec"])

    val = validate_base_clip(
        base_path,
        target_width=target_width,
        target_height=target_height,
        expected_fps=expected_fps,
        expected_frames=expected_frames,
        expected_duration_sec=expected_duration_sec,
        max_aspect_drift_pct=max_aspect_drift_pct,
        trim_to_spec=trim_to_spec,
    )
    probe: VideoProbe = val["probe"]
    n_out = int(val["frames_out"])
    out_fps = float(expected_fps if expected_fps is not None else probe.fps)

    frames_rgb = _decode_rgb_frames(
        base_path,
        width=target_width,
        height=target_height,
        max_frames=n_out,
        src_width=probe.width,
        src_height=probe.height,
    )
    clone_info = detect_cloned_frames(frames_rgb)
    if fail_on_cloned and clone_info["cloned_count"] > 0:
        raise HybridOverlayError(
            f"CLONED_FRAMES_DETECTED: {clone_info['cloned_count']} duplicate/frozen frame "
            f"pairs at indices {clone_info['cloned_pairs'][:8]} (possible tpad or stalled gen)"
        )

    motion_base = None
    if run_motion_gate:
        from verify.verify_motion import verify_motion

        motion_base = verify_motion(base_path, exclude_boxes=())
        if not motion_base["passed"]:
            raise HybridOverlayError(
                f"MOTION_GATE_FAIL on base {base_path}: {'; '.join(motion_base['errors'])}"
            )

    if telemetry is None:
        if truth_npz is not None and Path(truth_npz).is_file():
            telemetry = _load_telemetry_from_truth(Path(truth_npz), n_out, out_fps, spec_dict)
        else:
            telemetry = default_overlay_telemetry(n_out, out_fps)

    master_mp4 = out_path / master_name
    ig_mp4 = out_path / ig_name
    key_indices = {0, n_out // 2, n_out - 1}
    safe_zone_violations: list[str] = []
    saved_keyframes: list[str] = []
    overlay_box_extents: dict[str, list[float]] = {}

    def _comp_gen():
        for i in range(n_out):
            base_f32 = frames_rgb[i].astype(np.float32) / 255.0
            ov_rgba, boxes = render_borderless_counter_overlay(
                (target_width, target_height), i, n_out, out_fps, telemetry
            )
            for name, box in boxes:
                cur = overlay_box_extents.get(name)
                if cur is None:
                    overlay_box_extents[name] = [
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
                for name, box in boxes:
                    bb = BBox(box[0], box[1], box[2], box[3], kind="overlay", label_id=name)
                    if not is_box_in_safe_zone(bb, width=target_width, height=target_height)[0]:
                        safe_zone_violations.append(f"{name}:{box}")
            ov_f32 = np.asarray(ov_rgba, dtype=np.float32) / 255.0
            a = ov_f32[..., 3:4]
            comp = np.clip(base_f32 * (1.0 - a) + ov_f32[..., :3] * a, 0.0, 1.0)
            u8 = tpdf_dither_rgb24(comp, seed=8000 + i, amplitude_lsb=dither_amplitude_lsb)
            if i in key_indices:
                kf = out_path / f"hybrid_overlay_keyframe_{i:04d}.png"
                Image.fromarray(u8, mode="RGB").save(kf)
                saved_keyframes.append(str(kf))
            yield u8

    _encode_10bit_master(
        _comp_gen(),
        master_mp4,
        width=target_width,
        height=target_height,
        fps=out_fps,
    )
    _encode_ig_8bit(master_mp4, ig_mp4)

    motion_master = None
    motion_ig = None
    motion_exclude_boxes: list[tuple[float, float, float, float]] | None = None
    if run_motion_gate:
        from verify.verify_motion import verify_motion

        union_boxes = [
            (name, (b[0], b[1], b[2], b[3]))
            for name, b in overlay_box_extents.items()
        ]
        motion_exclude_boxes = _build_motion_exclude_boxes(
            target_width, target_height, union_boxes
        )
        motion_master = verify_motion(master_mp4, exclude_boxes=motion_exclude_boxes)
        motion_ig = verify_motion(ig_mp4, exclude_boxes=motion_exclude_boxes)
        if not motion_master["passed"]:
            raise HybridOverlayError(
                f"MOTION_GATE_FAIL on {master_mp4}: {'; '.join(motion_master['errors'])}"
            )
        if not motion_ig["passed"]:
            raise HybridOverlayError(
                f"MOTION_GATE_FAIL on {ig_mp4}: {'; '.join(motion_ig['errors'])}"
            )

    master_probe = probe_video_strict(master_mp4)
    sync_drift_frames = abs(master_probe.nb_frames - n_out)
    sync_drift_sec = abs(master_probe.duration_sec - (n_out / max(out_fps, 1e-6)))

    report = {
        "schema": HYBRID_OVERLAY_SCHEMA,
        "slug": slug,
        "generation_route": "hybrid_overlay",
        "instagram_ai_label": True,
        "youtube_ai_synthetic_scene": True,
        "base_mp4": str(base_path),
        "base_mp4_sha256": _sha256(base_path),
        "base_source_kind": base_source_kind,
        "spec_sha256": spec_sha,
        "master_mp4": str(master_mp4),
        "master_bytes": master_mp4.stat().st_size,
        "master_sha256": _sha256(master_mp4),
        "ig_mp4": str(ig_mp4),
        "ig_bytes": ig_mp4.stat().st_size,
        "ig_sha256": _sha256(ig_mp4),
        "input_resolution": [probe.width, probe.height],
        "target_resolution": [target_width, target_height],
        "sar": f"{probe.sar_num}:{probe.sar_den}",
        "aspect_in": val["aspect_in"],
        "aspect_target": val["aspect_target"],
        "aspect_drift_pct": val["aspect_drift_pct"],
        "mask_drift_px": val["mask_drift_px"],
        "fps": round(out_fps, 4),
        "frames_in": val["frames_in"],
        "frames_out": n_out,
        "trimmed": val["trimmed"],
        "tpad_used": False,
        "cloned_frames": clone_info["cloned_count"],
        "clone_scan": clone_info,
        "sync_drift_frames": int(sync_drift_frames),
        "sync_drift_sec": round(float(sync_drift_sec), 6),
        "safe_zone_violations": safe_zone_violations,
        "keyframes": saved_keyframes,
        "motion_exclude_boxes": (
            [[round(v, 2) for v in b] for b in motion_exclude_boxes]
            if motion_exclude_boxes is not None
            else None
        ),
        "motion_gate_base": motion_base,
        "motion_gate_master": motion_master,
        "motion_gate_ig": motion_ig,
        "passed": (
            not safe_zone_violations
            and clone_info["cloned_count"] == 0
            and val["aspect_drift_pct"] <= float(max_aspect_drift_pct)
            and sync_drift_frames == 0
            and (motion_base is None or bool(motion_base["passed"]))
            and (motion_master is None or bool(motion_master["passed"]))
            and (motion_ig is None or bool(motion_ig["passed"]))
        ),
    }
    report_path = out_path / "hybrid_overlay_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=None, help="Generated base MP4")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--spec", type=Path, default=None, help="Optional film spec.yaml")
    ap.add_argument("--truth", type=Path, default=None, help="Optional truth_frames.npz")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--duration-sec", type=float, default=None)
    ap.add_argument("--trim-to-spec", action="store_true")
    ap.add_argument("--synthetic-base", action="store_true", help="Generate nonlinear synthetic base when no gen clip exists on disk")
    ap.add_argument("--skip-motion-gate", action="store_true")
    args = ap.parse_args(argv)

    try:
        base_mp4 = args.base
        source_kind = "existing_generated_clip"
        if base_mp4 is None:
            if not args.synthetic_base:
                raise HybridOverlayError("Provide --base <mp4> or --synthetic-base")
            n_syn = int(args.frames or 90)
            base_mp4 = args.out / "hybrid_overlay_synthetic_base.mp4"
            generate_synthetic_turbulent_base(
                base_mp4,
                n_frames=n_syn,
                fps=int(round(args.fps)),
                width=args.width,
                height=args.height,
            )
            source_kind = "synthetic_base_no_gen_clip_on_disk"

        rep = composite_hybrid_overlay(
            base_mp4,
            args.out,
            target_width=args.width,
            target_height=args.height,
            expected_fps=args.fps,
            expected_frames=args.frames,
            expected_duration_sec=args.duration_sec,
            trim_to_spec=args.trim_to_spec,
            truth_npz=args.truth,
            spec_path=args.spec,
            base_source_kind=source_kind,
            run_motion_gate=not args.skip_motion_gate,
        )
    except HybridOverlayError as exc:
        print(f"hybrid_overlay failed: {exc}", flush=True)
        return 1
    print(json.dumps(rep, indent=2, default=str)[:4000])
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
