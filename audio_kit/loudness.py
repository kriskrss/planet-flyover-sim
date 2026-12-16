"""EBU R128 loudness measurement, -1.2 dBTP limiting, and audio stem checks."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# House mastering target: -16 LUFS integrated, -1.2 dBTP true-peak
# ceiling before the AAC mux, so post-AAC peaks stay under -1.0 dBTP.
TARGET_LUFS = -16.0
TRUE_PEAK_CEILING_DBTP = -1.2


@dataclass(frozen=True)
class LoudnessMeasurement:
    """EBU R128 integrated loudness, loudness range, and true peak summary."""

    integrated_lufs: float
    lra_lu: float
    true_peak_dbtp: float


def measure_loudness(media_path: Path | str) -> LoudnessMeasurement:
    """Measure integrated LUFS, LRA, and true peak (dBTP) using FFmpeg ebur128."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg ebur128 failed ({proc.returncode}): {proc.stderr}")

    stderr = proc.stderr
    summary_idx = stderr.rfind("Integrated loudness:")
    tail = stderr[summary_idx:] if summary_idx != -1 else stderr

    i_match = re.search(r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", tail)
    lra_match = re.search(r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", tail)
    tp_match = re.search(r"True peak:\s*\n\s*Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", tail)

    if not (i_match and lra_match and tp_match):
        raise RuntimeError(f"Could not parse ebur128 summary from FFmpeg output:\n{tail}")

    return LoudnessMeasurement(
        integrated_lufs=float(i_match.group(1)),
        lra_lu=float(lra_match.group(1)),
        true_peak_dbtp=float(tp_match.group(1)),
    )


def normalize_audio(
    in_wav: Path | str,
    out_wav: Path | str,
    target_lufs: float = TARGET_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
    max_iters: int = 4,
) -> LoudnessMeasurement:
    """Normalize WAV to target LUFS with alimiter true-peak ceiling before AAC mux."""
    src = Path(in_wav)
    dst = Path(out_wav)
    if not src.exists():
        raise FileNotFoundError(f"Input WAV not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    limit_linear = max(0.0625, min(1.0, 10.0 ** (float(true_peak_ceiling_dbtp) / 20.0)))

    with tempfile.TemporaryDirectory() as tmp_dir:
        work_src = Path(tmp_dir) / "cur.wav"
        work_dst = Path(tmp_dir) / "next.wav"
        shutil.copy2(src, work_src)

        measured = measure_loudness(work_src)
        for _ in range(max_iters):
            gain_db = float(target_lufs) - measured.integrated_lufs
            # Apply gain and soft lookahead limiting with auto-level disabled.
            afilter = (
                f"volume={gain_db:+.3f}dB,"
                f"alimiter=level_in=1:level_out=1:limit={limit_linear:.6f}"
                f":attack=5:release=50:level=false"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(work_src),
                "-af",
                afilter,
                "-c:a",
                "pcm_s24le",
                "-ar",
                "48000",
                str(work_dst),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg normalize failed ({proc.returncode}): {proc.stderr}")

            measured = measure_loudness(work_dst)
            shutil.move(str(work_dst), str(work_src))
            if (
                abs(measured.integrated_lufs - float(target_lufs)) <= 0.35
                and measured.true_peak_dbtp <= float(true_peak_ceiling_dbtp) + 0.05
            ):
                break

        shutil.copy2(work_src, dst)

    return measure_loudness(dst)


def master_continuous_score(
    in_wav: Path | str,
    out_wav: Path | str,
    target_lufs: float = TARGET_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> LoudnessMeasurement:
    """Master one continuous score WAV to the house loudness target.

    A compilation carries a single score over its whole duration
    instead of per-episode stems, so the score is mastered once, as
    one piece, to -16 LUFS with the -1.2 dBTP pre-AAC ceiling. The
    measurement returned is of the mastered file, read back after
    the gain and limiter pass.
    """
    if not -30.0 <= float(target_lufs) <= -10.0:
        raise ValueError(f"target_lufs out of range: {target_lufs!r}")
    if not -6.0 <= float(true_peak_ceiling_dbtp) <= 0.0:
        raise ValueError(
            f"true_peak_ceiling_dbtp out of range: {true_peak_ceiling_dbtp!r}")
    if Path(in_wav).resolve() == Path(out_wav).resolve():
        raise ValueError("continuous score input and output must differ")
    return normalize_audio(
        in_wav,
        out_wav,
        target_lufs=float(target_lufs),
        true_peak_ceiling_dbtp=float(true_peak_ceiling_dbtp),
    )


def check_audio_stem(
    wav_path: Path | str,
    expected_duration_sec: float,
    duration_tol_sec: float = 0.04,
    max_silence_sec: float = 1.5,
    edge_click_threshold: float = 0.03,
) -> dict[str, Any]:
    """Validate WAV duration, finite samples, absence of silence gaps, and clean fades."""
    path = Path(wav_path)
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    duration_sec = float(len(audio)) / float(sr)
    errors: list[str] = []

    if not np.all(np.isfinite(audio)):
        errors.append("Audio contains non-finite (NaN or Inf) samples")

    if abs(duration_sec - float(expected_duration_sec)) > duration_tol_sec:
        errors.append(
            f"Audio duration {duration_sec:.4f} s differs from {expected_duration_sec:.4f} s"
        )

    # Measure longest interior silence gap (excluding 0.15 s fade boundaries).
    win = max(1, int(0.05 * sr))
    pad_edge = int(0.15 * sr)
    interior = audio[pad_edge : max(pad_edge, len(audio) - pad_edge)]
    max_silent_run_sec = 0.0
    if len(interior) >= win:
        n_win = len(interior) // win
        rms = np.sqrt(np.mean(interior[: n_win * win].reshape(n_win, win, -1) ** 2, axis=(1, 2)))
        silent = rms < 1e-4
        run = 0
        best_run = 0
        for flag in silent:
            run = run + 1 if flag else 0
            best_run = max(best_run, run)
        max_silent_run_sec = best_run * (win / float(sr))
        if max_silent_run_sec > max_silence_sec:
            errors.append(
                f"Interior silence gap {max_silent_run_sec:.2f} s exceeds {max_silence_sec:.2f} s"
            )

    edge_head = float(np.max(np.abs(audio[: min(8, len(audio))]))) if len(audio) else 0.0
    edge_tail = float(np.max(np.abs(audio[-min(8, len(audio)) :]))) if len(audio) else 0.0
    if edge_head > edge_click_threshold or edge_tail > edge_click_threshold:
        errors.append(
            f"Hard click at audio boundary (head={edge_head:.4f}, tail={edge_tail:.4f})"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "sample_rate": int(sr),
        "duration_sec": round(duration_sec, 4),
        "max_silent_run_sec": round(max_silent_run_sec, 4),
        "edge_head_peak": round(edge_head, 6),
        "edge_tail_peak": round(edge_tail, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize WAV loudness and true peak via FFmpeg.")
    parser.add_argument("input_wav", type=Path, help="Input WAV path")
    parser.add_argument("output_wav", type=Path, help="Normalized output WAV path")
    parser.add_argument("--target-lufs", type=float, default=TARGET_LUFS, help="Target integrated LUFS")
    parser.add_argument("--true-peak", type=float, default=TRUE_PEAK_CEILING_DBTP, help="Pre-AAC true peak ceiling (dBTP)")
    args = parser.parse_args()

    result = normalize_audio(
        args.input_wav,
        args.output_wav,
        target_lufs=args.target_lufs,
        true_peak_ceiling_dbtp=args.true_peak,
    )
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
