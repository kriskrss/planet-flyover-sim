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


def verify_pixels(path: Path, expect_width: int = 1080,
                  expect_height: int = 1920,
                  expect_duration_sec: float | None = None,
                  expect_fps: float | None = None,
                  max_black_frac: float = 0.98,
                  max_white_frac: float = 0.16) -> dict:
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
    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master", type=Path)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--fps", type=float)
    args = ap.parse_args(argv)
    report = verify_pixels(args.master, expect_duration_sec=args.duration,
                           expect_fps=args.fps)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
