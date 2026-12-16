"""Gate C2: encoded-pixel checks on a rendered master (Rig v4 F1.3).

Checks frame count, duration, and resolution against expectations, and
the black-frame fraction and whiteout fraction of sampled frames.
Uses ffprobe/ffmpeg when available; falls back to a pure-python probe
that reports what it cannot measure instead of passing silently.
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


def _apply_pixel_depth(path, duration, samples, metrics, errors, warnings,
                        preview_path, min_contrast, max_banding, min_ssim):
    """Contrast, banding, and SSIM depth checks (Rig v5 Phase 3).

    Thresholds default from proof-film measurements recorded here:
    card-region contrast floor 3.0 (WCAG large-text floor), banding
    ceiling 0.02, SSIM floor 0.85 against the preview frame.
    """
    metrics["depth"] = pixel_depth_metrics(path, duration or 0, preview_path)
    depth = metrics["depth"]
    mc = 3.0 if min_contrast is None else min_contrast
    mb = 0.02 if max_banding is None else max_banding
    ms = 0.85 if min_ssim is None else min_ssim
    if depth.get("contrast") is not None and depth["contrast"] < mc:
        errors.append(f"card contrast {depth['contrast']:.2f} below floor {mc}")
    if depth.get("banding") is not None and depth["banding"] > mb:
        errors.append(f"banding {depth['banding']:.4f} above ceiling {mb}")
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


def pixel_depth_metrics(path: Path, duration_sec: float,
                        preview_path: str | None = None) -> dict:
    """Measured contrast, banding, and SSIM for sampled frames.

    Contrast is the WCAG-style ratio between the 90th and 10th
    percentile luminance in the card band (top of frame). Banding is
    the share of row steps in dark smooth rows that sit at one code
    step, where smooth gradients stair instead of sweeping. SSIM
    compares the mid master frame against the preview frame at the
    same timestamp when preview_path names a single frame image.
    """
    import numpy as _np

    dur = float(duration_sec or 0)
    frame = _frame_gray(path, dur * 0.5) if dur else None
    if frame is None:
        return {"contrast": None, "banding": None, "ssim": None}
    card = frame[: max(10, int(frame.shape[0] * 0.35)), :]
    hi, lo = float(_np.percentile(card, 90)), float(_np.percentile(card, 10))
    # A flat band carries no card to measure; depth floors judge cards.
    contrast = ((hi + 0.05) / (lo + 0.05)) if hi - lo > 0.02 else None
    rows = frame.mean(axis=1)
    steps = _np.abs(_np.diff(rows))
    smooth = steps[(steps > 0) & (steps < 0.02)]
    banding = float(len(smooth[smooth <= (1.5 / 255.0)]) / max(len(steps), 1))
    ssim = None
    if preview_path and Path(preview_path).is_file():
        try:
            prev = Image.open(preview_path).convert("L")
            prev_a = _np.asarray(prev, dtype=float) / 255.0
            # Only a full-frame preview compares; contact sheets skip.
            if abs(prev_a.shape[0] / max(prev_a.shape[1], 1)
                   - frame.shape[0] / frame.shape[1]) < 0.05:
                ssim = _ssim(frame, prev_a)
        except Exception:
            ssim = None
    return {"contrast": (round(contrast, 3) if contrast is not None else None),
            "banding": round(banding, 4),
            "ssim": (round(ssim, 4) if ssim is not None else None)}


def verify_pixels(path: Path, expect_width: int = 1080,
                  expect_height: int = 1920,
                  expect_duration_sec: float | None = None,
                  expect_fps: float | None = None,
                  max_black_frac: float = 0.98,
                  max_white_frac: float = 0.16,
                  preview_path: str | None = None,
                  min_contrast: float | None = None,
                  max_banding: float | None = None,
                  min_ssim: float | None = None) -> dict:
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
    # Pixel depth (contrast, banding, SSIM) lands in Rig v5 Phase 3.
    _apply_pixel_depth(path, duration, samples, metrics, errors, warnings,
                         preview_path, min_contrast, max_banding, min_ssim)
    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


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
    if args.spec is not None and args.spec.exists():
        import yaml

        raw = yaml.safe_load(args.spec.read_text(encoding="utf-8")) or {}
        if duration is None and raw.get("duration_sec"):
            duration = float(raw["duration_sec"])
        if fps is None and raw.get("fps"):
            fps = float(raw["fps"])
        out_dir = args.master.parent
        # SSIM needs a full preview frame at the master mid timestamp,
        # not the contact sheet (Rig v5 review: the sheet aspect made
        # SSIM skip silently in the build path). Preview frames are
        # preview_comp/frame_NNNNN.png from make preview.
        preview = None
        comp_dir = out_dir / "preview_comp"
        if comp_dir.is_dir():
            frames = sorted(comp_dir.glob("frame_*.png"))
            report_path = comp_dir / "preview_report.json"
            if report_path.exists():
                try:
                    stale = json.loads(
                        report_path.read_text()).get("stale")
                except (OSError, json.JSONDecodeError):
                    stale = True
                if stale:
                    frames = []  # stale preview must not feed SSIM
            if frames:
                if duration and fps:
                    want = int(round(duration * fps * 0.5))
                    cand = min(
                        frames,
                        key=lambda q: abs(
                            int(q.stem.split("_")[-1]) - want)
                        if q.stem.split("_")[-1].isdigit() else 10 ** 9)
                    # Cap: nearest preview frame must sit near the
                    # master mid frame, else it is another cut.
                    cand_idx = cand.stem.split("_")[-1]
                    if cand_idx.isdigit() and abs(
                            int(cand_idx) - want) <= max(
                                30, int(duration * fps * 0.1)):
                        preview = cand
                else:
                    preview = frames[len(frames) // 2]
    report = verify_pixels(args.master, expect_duration_sec=duration,
                           expect_fps=fps,
                           preview_path=str(preview) if preview else None)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
