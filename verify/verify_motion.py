"""Pixel-space motion verifier (Rig v8 W1.4 / Carbon P0-4).

Replaces the dither-defeated frame-diff freeze check in verify_film.py with a
real OpenCV pixel-space motion gate:

1. Decodes video frames at 360x640 grayscale and applies Gaussian denoise
   (sigma=2.0) so per-frame +/-6 LSB TPDF/two-scale dither averages out to
   <0.1 LSB.
2. Frozen-window check: computes Farneback dense optical flow on denoised
   frames and rejects any 0.5 s rolling window whose active non-HUD foreground
   mean flow magnitude falls below 0.4 px/frame (named error
   ``FROZEN_WINDOW``).
3. Ken-Burns still+pan/zoom check: over rolling 2.0 s windows (stride 1.0 s),
   tracks non-HUD foreground corners via ``goodFeaturesToTrack`` +
   ``calcOpticalFlowPyrLK`` and fits both a 2D similarity transform
   (``estimateAffinePartial2D`` RANSAC) and projective homography
   (``findHomography`` RANSAC). If the global 2D transform explains >96% of
   foreground pixel variance (>=90% of temporal change) with near-zero
   parallax/deformation residual while the scene translates/zooms, fails loud
   with named error ``KEN_BURNS_STILL_PAN_ZOOM``. HUD zones are masked out
   (caller ``exclude_boxes`` or default top/bottom HUD bands) so an animated
   counter overlay on a Ken-Burns still still fails.

``cv2`` (opencv-python-headless) is imported lazily so the rest of the test
suite can import or run without OpenCV, while invoking the motion gate without
OpenCV fails loud naming the exact install command (never skips or falls back).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

INSTALL_COMMAND = (
    "/opt/homebrew/bin/uv pip install --python .venv/bin/python "
    "opencv-python-headless"
)

SAMPLE_WIDTH = 360
SAMPLE_HEIGHT = 640
DENOISE_SIGMA = 2.0

FREEZE_WINDOW_SEC = 0.5
FREEZE_FLOW_THRESHOLD = 0.4  # px/frame on 360x640 denoised active foreground

KEN_BURNS_WINDOW_SEC = 2.0
KEN_BURNS_STRIDE_SEC = 1.0
KEN_BURNS_EXPLAINED_THRESHOLD = 0.96
KEN_BURNS_CHANGE_EXPLAINED_MIN = 0.90
KEN_BURNS_RESIDUAL_MAX = 6.0  # RMS luma (0..255) after global 2D warp
KEN_BURNS_MIN_DISPLACEMENT = 1.5  # px over 2 s at 360x640
KEN_BURNS_MIN_INLIER_RATIO = 0.70

# Default HUD exclusion bands in normalized (x0, y0, x1, y1) coordinates when
# exclude_boxes is None: top hook/title/clock band (0..16%) and bottom
# counter/caption/card band (78..100%). Pass exclude_boxes=() to disable.
DEFAULT_HUD_EXCLUDE_FRACS: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 1.0, 0.16),
    (0.0, 0.78, 1.0, 1.0),
)


def _require_cv2():
    """Import cv2 lazily; fail loud with install hint if missing."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "verify_motion requires opencv-python-headless (cv2) and will "
            f"not fall back or skip silently: {exc}. Install with: "
            f"{INSTALL_COMMAND}"
        ) from exc
    return cv2


def _probe_video_meta(mp4_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames:format=duration",
        "-of",
        "json",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {mp4_path}: {proc.stderr}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {mp4_path}")
    v = streams[0]
    rate = str(v.get("r_frame_rate") or "30/1")
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / float(den) if float(den) != 0 else 30.0
    else:
        fps = float(rate)
    return {
        "width": int(v.get("width") or 1080),
        "height": int(v.get("height") or 1920),
        "fps": fps if fps > 0 else 30.0,
        "duration_sec": float((data.get("format") or {}).get("duration") or 0.0),
    }


def _decode_gray_frames(
    mp4_path: Path,
    sample_width: int = SAMPLE_WIDTH,
    sample_height: int = SAMPLE_HEIGHT,
) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-vf",
        f"scale={int(sample_width)}:{int(sample_height)}",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Motion decode failed for {mp4_path}: "
            f"{proc.stderr.decode('utf-8', 'replace')}"
        )
    frame_bytes = int(sample_width) * int(sample_height)
    raw = proc.stdout
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return np.zeros((0, int(sample_height), int(sample_width)), dtype=np.uint8)
    return np.frombuffer(
        raw[: n_frames * frame_bytes], dtype=np.uint8
    ).reshape(n_frames, int(sample_height), int(sample_width))


def _build_non_hud_mask(
    height: int,
    width: int,
    *,
    src_width: int,
    src_height: int,
    exclude_boxes: Sequence[Sequence[float]] | None,
) -> tuple[np.ndarray, list[list[int]]]:
    """Return uint8 (H, W) mask (1 = scene, 0 = excluded HUD) and scaled boxes."""
    mask = np.ones((height, width), dtype=np.uint8)
    scaled_boxes: list[list[int]] = []
    if exclude_boxes is None:
        for fx0, fy0, fx1, fy1 in DEFAULT_HUD_EXCLUDE_FRACS:
            x0, y0 = int(round(fx0 * width)), int(round(fy0 * height))
            x1, y1 = int(round(fx1 * width)), int(round(fy1 * height))
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
                scaled_boxes.append([x0, y0, x1, y1])
    else:
        sx = float(width) / max(float(src_width), 1.0)
        sy = float(height) / max(float(src_height), 1.0)
        for box in exclude_boxes:
            x0 = int(max(0, min(width, np.floor(float(box[0]) * sx))))
            y0 = int(max(0, min(height, np.floor(float(box[1]) * sy))))
            x1 = int(max(0, min(width, np.ceil(float(box[2]) * sx))))
            y1 = int(max(0, min(height, np.ceil(float(box[3]) * sy))))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
                scaled_boxes.append([x0, y0, x1, y1])
    return mask, scaled_boxes


def analyze_motion_frames(
    frames_gray: np.ndarray,
    *,
    fps: float = 30.0,
    src_width: int = 1080,
    src_height: int = 1920,
    exclude_boxes: Sequence[Sequence[float]] | None = None,
    denoise_sigma: float = DENOISE_SIGMA,
    stride: int | None = None,
    freeze_window_sec: float = FREEZE_WINDOW_SEC,
    freeze_flow_threshold: float = FREEZE_FLOW_THRESHOLD,
    ken_burns_window_sec: float = KEN_BURNS_WINDOW_SEC,
    ken_burns_stride_sec: float = KEN_BURNS_STRIDE_SEC,
    ken_burns_explained_threshold: float = KEN_BURNS_EXPLAINED_THRESHOLD,
) -> dict[str, Any]:
    """Run Farneback optical flow + RANSAC Ken-Burns analysis on 360x640 gray frames."""
    cv2 = _require_cv2()
    arr = np.asarray(frames_gray, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[0] < 2:
        return {
            "passed": False,
            "errors": ["MOTION_UNMEASURABLE: fewer than 2 video frames decoded"],
            "warnings": [],
            "metrics": {"frames": int(arr.shape[0]) if arr.ndim == 3 else 0},
        }

    n_frames, h, w = arr.shape
    non_hud, scaled_boxes = _build_non_hud_mask(
        h, w, src_width=src_width, src_height=src_height, exclude_boxes=exclude_boxes
    )
    non_hud_bool = non_hud > 0
    if not non_hud_bool.any():
        non_hud = np.ones((h, w), dtype=np.uint8)
        non_hud_bool = np.ones((h, w), dtype=bool)

    # Stride 1 for short clips (<=180 frames), stride 2 for longer reels unless
    # overridden. Flow magnitude is normalized to px/frame (/ stride).
    if stride is None:
        used_stride = 1 if n_frames <= 180 else 2
    else:
        used_stride = max(1, int(stride))

    # Denoise sampled frames lazily into a cache indexed by frame number.
    blur_cache: dict[int, np.ndarray] = {}

    def _blur(idx: int) -> np.ndarray:
        img = blur_cache.get(idx)
        if img is None:
            img = cv2.GaussianBlur(arr[idx], (0, 0), float(denoise_sigma))
            blur_cache[idx] = img
        return img

    # 1) Farneback dense optical flow for frozen-window detection.
    pair_times: list[float] = []
    pair_all_means: list[float] = []
    pair_active_fg_means: list[float] = []

    sample_indices = list(range(0, n_frames, used_stride))
    if sample_indices[-1] != n_frames - 1:
        sample_indices.append(n_frames - 1)

    prev_idx = sample_indices[0]
    prev_img = _blur(prev_idx)
    for cur_idx in sample_indices[1:]:
        cur_img = _blur(cur_idx)
        dt_frames = max(1, cur_idx - prev_idx)
        flow = cv2.calcOpticalFlowFarneback(
            prev_img, cur_img, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag = np.hypot(flow[..., 0], flow[..., 1]) / float(dt_frames)
        roi_mag = mag[non_hud_bool]
        all_mean = float(roi_mag.mean())

        fg = non_hud_bool & ((prev_img > 16) | (cur_img > 16))
        if int(fg.sum()) >= 50:
            fg_vals = mag[fg]
            p95 = float(np.percentile(fg_vals, 95))
            active_vals = fg_vals[fg_vals >= p95]
            active_mean = float(active_vals.mean()) if active_vals.size else float(fg_vals.mean())
        else:
            p95 = float(np.percentile(roi_mag, 95))
            active_vals = roi_mag[roi_mag >= p95]
            active_mean = float(active_vals.mean()) if active_vals.size else all_mean

        pair_times.append(prev_idx / float(fps))
        pair_all_means.append(all_mean)
        pair_active_fg_means.append(active_mean)
        prev_idx, prev_img = cur_idx, cur_img

    # Rolling 0.5 s freeze windows.
    win_pairs = max(1, int(round(float(freeze_window_sec) * float(fps) / float(used_stride))))
    freeze_windows: list[dict[str, Any]] = []
    frozen_hits: list[dict[str, Any]] = []
    active_arr = np.asarray(pair_active_fg_means, dtype=np.float64)
    all_arr = np.asarray(pair_all_means, dtype=np.float64)

    n_pairs = len(pair_times)
    if n_pairs <= win_pairs:
        starts = [0]
    else:
        starts = list(range(0, n_pairs - win_pairs + 1))

    for s in starts:
        e = min(n_pairs, s + win_pairs)
        t0 = pair_times[s]
        t1 = min(n_frames / float(fps), t0 + float(freeze_window_sec))
        w_active = float(active_arr[s:e].mean())
        w_all = float(all_arr[s:e].mean())
        w_row = {
            "t_start": round(t0, 3),
            "t_end": round(t1, 3),
            "active_fg_flow": round(w_active, 4),
            "whole_frame_flow": round(w_all, 4),
        }
        freeze_windows.append(w_row)
        if w_active < float(freeze_flow_threshold):
            frozen_hits.append(w_row)

    errors: list[str] = []
    warnings: list[str] = []

    if frozen_hits:
        worst = min(frozen_hits, key=lambda r: r["active_fg_flow"])
        errors.append(
            f"FROZEN_WINDOW t={worst['t_start']:.2f}..{worst['t_end']:.2f}s "
            f"flow={worst['active_fg_flow']:.4f} px/frame "
            f"(< {freeze_flow_threshold:.2f} px/frame; "
            f"{len(frozen_hits)}/{len(freeze_windows)} windows frozen)"
        )

    # 2) Rolling 2.0 s Ken-Burns still+pan/zoom check (RANSAC similarity + homography).
    kb_step_frames = max(2, int(round(float(ken_burns_window_sec) * float(fps))))
    kb_stride_frames = max(1, int(round(float(ken_burns_stride_sec) * float(fps))))
    kb_windows: list[dict[str, Any]] = []
    kb_hits: list[dict[str, Any]] = []
    ones = np.ones((h, w), dtype=np.uint8)

    if n_frames > kb_step_frames:
        kb_starts = list(range(0, n_frames - kb_step_frames, kb_stride_frames))
        if not kb_starts:
            kb_starts = [0]
    elif n_frames >= int(round(1.0 * float(fps))):
        # Short clip between 1s and 2s: evaluate full span as one window.
        kb_starts = [0]
        kb_step_frames = n_frames - 1
    else:
        kb_starts = []

    for start_f in kb_starts:
        end_f = min(n_frames - 1, start_f + kb_step_frames)
        i0 = _blur(start_f)
        i1 = _blur(end_f)
        pts0 = cv2.goodFeaturesToTrack(
            i0, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=non_hud
        )
        if pts0 is None or len(pts0) < 8:
            continue

        # Multi-hop LK tracking (4 hops across the 2 s window) so fast pans/zooms
        # do not lose correspondence.
        n_hops = 4
        hop_indices = np.linspace(start_f, end_f, n_hops + 1).round().astype(int)
        cur_pts = pts0.copy()
        alive = np.ones(len(pts0), dtype=bool)
        hop_prev = i0
        for hf in hop_indices[1:]:
            hop_next = _blur(int(hf))
            nxt_pts, st, _ = cv2.calcOpticalFlowPyrLK(
                hop_prev, hop_next, cur_pts, None, winSize=(21, 21), maxLevel=3
            )
            if nxt_pts is None or st is None:
                alive[:] = False
                break
            st_ok = st.ravel() == 1
            in_bounds = (
                (nxt_pts[:, 0, 0] >= 0)
                & (nxt_pts[:, 0, 0] < w)
                & (nxt_pts[:, 0, 1] >= 0)
                & (nxt_pts[:, 0, 1] < h)
            )
            alive &= st_ok & in_bounds
            cur_pts = nxt_pts
            hop_prev = hop_next

        p0 = pts0[alive].reshape(-1, 2)
        p1 = cur_pts[alive].reshape(-1, 2)
        if len(p0) < 8:
            continue

        disp = float(np.median(np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])))
        m_aff, inl_a = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        h_mat, inl_h = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)

        f0 = i0.astype(np.float32)
        f1 = i1.astype(np.float32)
        best: dict[str, Any] | None = None
        for model_name, mat, inl in (
            ("similarity", m_aff, inl_a),
            ("homography", h_mat, inl_h),
        ):
            if mat is None or inl is None:
                continue
            inlier_ratio = float(np.asarray(inl).ravel().mean())
            if model_name == "similarity":
                w0 = cv2.warpAffine(f0, mat, (w, h), flags=cv2.INTER_LINEAR)
                valid = cv2.warpAffine(ones, mat, (w, h), flags=cv2.INTER_NEAREST) > 0
            else:
                w0 = cv2.warpPerspective(f0, mat, (w, h), flags=cv2.INTER_LINEAR)
                valid = cv2.warpPerspective(ones, mat, (w, h), flags=cv2.INTER_NEAREST) > 0
            fg = valid & non_hud_bool & ((f0 > 14.0) | (f1 > 14.0))
            if int(fg.sum()) < 200:
                continue
            v_fg = float(np.var(f1[fg]))
            v_raw = float(np.mean((f1[fg] - f0[fg]) ** 2))
            v_res = float(np.mean((f1[fg] - w0[fg]) ** 2))
            if v_fg < 1e-3 or v_raw < 1e-3:
                continue
            ev = 1.0 - v_res / v_fg
            echg = 1.0 - v_res / v_raw
            res_rms = float(np.sqrt(v_res))
            cand = {
                "t_start": round(start_f / float(fps), 3),
                "t_end": round(end_f / float(fps), 3),
                "model": model_name,
                "tracked_points": int(len(p0)),
                "inlier_ratio": round(inlier_ratio, 4),
                "displacement_px": round(disp, 3),
                "explained_variance": round(ev, 5),
                "explained_change": round(echg, 5),
                "residual_rms": round(res_rms, 3),
            }
            if best is None or cand["explained_variance"] > best["explained_variance"]:
                best = cand

        if best is None:
            continue
        kb_windows.append(best)
        if (
            best["displacement_px"] >= KEN_BURNS_MIN_DISPLACEMENT
            and best["explained_variance"] > float(ken_burns_explained_threshold)
            and best["explained_change"] >= KEN_BURNS_CHANGE_EXPLAINED_MIN
            and best["residual_rms"] <= KEN_BURNS_RESIDUAL_MAX
            and best["inlier_ratio"] >= KEN_BURNS_MIN_INLIER_RATIO
        ):
            kb_hits.append(best)

    if kb_hits:
        worst_kb = max(kb_hits, key=lambda r: r["explained_variance"])
        errors.append(
            f"KEN_BURNS_STILL_PAN_ZOOM t={worst_kb['t_start']:.2f}..{worst_kb['t_end']:.2f}s "
            f"explained={worst_kb['explained_variance']:.4f} "
            f"change_explained={worst_kb['explained_change']:.4f} "
            f"residual={worst_kb['residual_rms']:.2f} "
            f"disp={worst_kb['displacement_px']:.2f}px "
            f"model={worst_kb['model']} "
            f"({len(kb_hits)}/{len(kb_windows)} windows)"
        )

    metrics = {
        "cv2_version": str(cv2.__version__),
        "frames": int(n_frames),
        "fps": round(float(fps), 4),
        "sample_size": [int(w), int(h)],
        "denoise_sigma": float(denoise_sigma),
        "stride": int(used_stride),
        "hud_exclude_boxes_360x640": scaled_boxes,
        "freeze_threshold_px_per_frame": float(freeze_flow_threshold),
        "freeze_window_sec": float(freeze_window_sec),
        "freeze_windows_checked": len(freeze_windows),
        "frozen_windows": len(frozen_hits),
        "min_window_active_fg_flow": round(
            min(r["active_fg_flow"] for r in freeze_windows), 4
        )
        if freeze_windows
        else 0.0,
        "median_window_active_fg_flow": round(
            float(np.median([r["active_fg_flow"] for r in freeze_windows])), 4
        )
        if freeze_windows
        else 0.0,
        "min_window_whole_frame_flow": round(
            min(r["whole_frame_flow"] for r in freeze_windows), 4
        )
        if freeze_windows
        else 0.0,
        "ken_burns_explained_threshold": float(ken_burns_explained_threshold),
        "ken_burns_windows_checked": len(kb_windows),
        "ken_burns_hits": len(kb_hits),
        "max_explained_variance": round(
            max(r["explained_variance"] for r in kb_windows), 5
        )
        if kb_windows
        else None,
        "min_residual_rms": round(
            min(r["residual_rms"] for r in kb_windows), 3
        )
        if kb_windows
        else None,
        "worst_freeze_windows": sorted(
            freeze_windows, key=lambda r: r["active_fg_flow"]
        )[:5],
        "worst_ken_burns_windows": sorted(
            kb_windows, key=lambda r: r["explained_variance"], reverse=True
        )[:5],
        "verdict": "PASS" if not errors else "FAIL",
    }
    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def verify_motion(
    mp4_path: Path | str,
    *,
    exclude_boxes: Sequence[Sequence[float]] | None = None,
    stride: int | None = None,
    denoise_sigma: float = DENOISE_SIGMA,
    freeze_window_sec: float = FREEZE_WINDOW_SEC,
    freeze_flow_threshold: float = FREEZE_FLOW_THRESHOLD,
    ken_burns_window_sec: float = KEN_BURNS_WINDOW_SEC,
    ken_burns_explained_threshold: float = KEN_BURNS_EXPLAINED_THRESHOLD,
) -> dict[str, Any]:
    """Verify real pixel-space motion on an encoded MP4 file."""
    _require_cv2()
    path = Path(mp4_path)
    if not path.is_file():
        return {
            "passed": False,
            "errors": [f"MOTION_MISSING_FILE: {path}"],
            "warnings": [],
            "metrics": {"path": str(path), "verdict": "FAIL"},
        }
    meta = _probe_video_meta(path)
    frames = _decode_gray_frames(path, SAMPLE_WIDTH, SAMPLE_HEIGHT)
    result = analyze_motion_frames(
        frames,
        fps=meta["fps"],
        src_width=meta["width"],
        src_height=meta["height"],
        exclude_boxes=exclude_boxes,
        denoise_sigma=denoise_sigma,
        stride=stride,
        freeze_window_sec=freeze_window_sec,
        freeze_flow_threshold=freeze_flow_threshold,
        ken_burns_window_sec=ken_burns_window_sec,
        ken_burns_explained_threshold=ken_burns_explained_threshold,
    )
    result["metrics"]["path"] = str(path)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Real pixel-space motion gate (Farneback flow + RANSAC Ken-Burns)."
    )
    ap.add_argument("mp4", type=Path, help="Path to MP4 video (master.mp4 or ig.mp4)")
    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Frame stride for Farneback flow (default: 1 for <=180f, 2 otherwise)",
    )
    ap.add_argument(
        "--freeze-threshold",
        type=float,
        default=FREEZE_FLOW_THRESHOLD,
        help="Minimum active foreground flow (px/frame) per 0.5s window",
    )
    ap.add_argument(
        "--ken-burns-threshold",
        type=float,
        default=KEN_BURNS_EXPLAINED_THRESHOLD,
        help="Max global 2D transform explained variance before Ken-Burns fail",
    )
    ap.add_argument(
        "--no-default-hud-mask",
        action="store_true",
        help="Disable default top/bottom HUD exclusion bands",
    )
    args = ap.parse_args(argv)
    exclude = () if args.no_default_hud_mask else None
    try:
        res = verify_motion(
            args.mp4,
            exclude_boxes=exclude,
            stride=args.stride,
            freeze_flow_threshold=args.freeze_threshold,
            ken_burns_explained_threshold=args.ken_burns_threshold,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "passed": False,
                    "errors": [f"MOTION_GATE_ERROR: {exc}"],
                    "warnings": [],
                    "metrics": {"path": str(args.mp4), "verdict": "FAIL"},
                },
                indent=2,
            )
        )
        return 1
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
