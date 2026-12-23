"""Gate C and D deterministic verifier: ffprobe, moov atom, motion scan, loudness, and PNG extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from audio_kit.loudness import measure_loudness
from sim_core.spec_schema import load_spec


@dataclass
class GateCDResult:
    """Structured output of Gate C and D film verification."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    extracted_frames: list[str] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_moov_before_mdat(mp4_path: Path | str) -> bool:
    """Inspect top-level MP4 boxes to confirm moov exists and precedes mdat (+faststart)."""
    path = Path(mp4_path)
    file_size = path.stat().st_size
    offset = 0
    moov_offset: int | None = None
    mdat_offset: int | None = None

    with path.open("rb") as fh:
        while offset + 8 <= file_size:
            fh.seek(offset)
            header = fh.read(8)
            if len(header) < 8:
                break
            box_size, box_type_raw = struct.unpack(">I4s", header)
            box_type = box_type_raw.decode("latin1")
            if box_size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
            elif box_size == 0:
                box_size = file_size - offset

            if box_type == "moov" and moov_offset is None:
                moov_offset = offset
            elif box_type == "mdat" and mdat_offset is None:
                mdat_offset = offset

            if box_size < 8:
                break
            offset += box_size

    return moov_offset is not None and mdat_offset is not None and moov_offset < mdat_offset


def _parse_fps(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f != 0.0 else 0.0
    return float(rate_str)


def probe_media(mp4_path: Path | str) -> dict[str, Any]:
    """Probe MP4 container and streams via ffprobe."""
    path = Path(mp4_path)
    if not path.exists():
        raise FileNotFoundError(f"MP4 not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr}")

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise RuntimeError(f"No video stream found in {path}")

    v_dur = float(video.get("duration") or fmt.get("duration") or 0.0)
    a_dur = float(audio.get("duration") or 0.0) if audio is not None else 0.0
    nb_frames = int(video.get("nb_frames") or 0)
    fps = _parse_fps(str(video.get("r_frame_rate", "0/1")))
    avg_fps = _parse_fps(str(video.get("avg_frame_rate", "0/1")))

    return {
        "bytes": path.stat().st_size,
        "mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "sha256": _sha256_file(path),
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "codec": str(video.get("codec_name", "")),
        "profile": str(video.get("profile", "")),
        "pix_fmt": str(video.get("pix_fmt", "")),
        "fps": round(fps, 4),
        "avg_fps": round(avg_fps, 4),
        "nb_frames": nb_frames,
        "video_duration_sec": round(v_dur, 4),
        "has_audio": audio is not None,
        "audio_codec": str(audio.get("codec_name", "")) if audio else "",
        "audio_duration_sec": round(a_dur, 4),
        "duration_delta_sec": round(abs(v_dur - a_dur), 4) if audio else 0.0,
        "moov_before_mdat": check_moov_before_mdat(path),
    }


def check_png_sequence(
    frames_dir: Path | str,
    expected_frames: int,
    pattern: str = "frame_{:04d}.png",
) -> list[str]:
    """Verify every PNG frame 0 .. N-1 exists, is non-empty, and decodes cleanly."""
    root = Path(frames_dir)
    errors: list[str] = []
    if not root.exists():
        return [f"Frames directory missing: {root}"]

    for idx in range(int(expected_frames)):
        frame_path = root / pattern.format(idx)
        if not frame_path.exists():
            errors.append(f"Missing PNG frame: {frame_path.name}")
            if len(errors) >= 15:
                break
            continue
        if frame_path.stat().st_size == 0:
            errors.append(f"Zero-byte PNG frame: {frame_path.name}")
            continue
        try:
            with Image.open(frame_path) as img:
                img.verify()
        except Exception as exc:
            errors.append(f"Corrupt PNG frame {frame_path.name}: {exc}")
            if len(errors) >= 15:
                break
    return errors


def extract_gate_frames(
    mp4_path: Path | str,
    out_dir: Path | str,
    num_frames: int = 15,
    margin_sec: float = 0.2,
) -> list[Path]:
    """Extract evenly spaced full-resolution PNG frames directly from a finished MP4."""
    src = Path(mp4_path)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    probe = probe_media(src)
    dur = max(0.5, float(probe["video_duration_sec"]))

    start_t = min(margin_sec, dur * 0.1)
    end_t = max(start_t + 0.1, dur - margin_sec)
    timestamps = np.linspace(start_t, end_t, int(num_frames))

    extracted: list[Path] = []
    for idx, ts in enumerate(timestamps):
        out_png = dest / f"gate_{idx:02d}.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{float(ts):.4f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            str(out_png),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_png.exists():
            raise RuntimeError(f"Failed extracting gate frame {idx} at {ts:.3f}s: {proc.stderr}")
        extracted.append(out_png)
    return extracted


def scan_motion_continuity(
    mp4_path: Path | str,
    sample_width: int = 180,
    sample_height: int = 320,
    freeze_diff_threshold: float = 1e-3,
    black_luma_threshold: float = 0.5,
) -> dict[str, Any]:
    """Scan every video frame for unintended frozen frame pairs or dropped black frames."""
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
        raise RuntimeError(f"Motion scan decode failed: {proc.stderr.decode('utf-8', 'replace')}")

    frame_bytes = int(sample_width) * int(sample_height)
    raw = proc.stdout
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return {"frames_scanned": 0, "frozen_pairs": 0, "black_frames": 0, "min_frame_diff": 0.0}

    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        n_frames, int(sample_height), int(sample_width)
    )
    arr_f = arr.astype(np.float32)

    mean_luma = arr_f.mean(axis=(1, 2))
    black_indices = [int(i) for i in np.where(mean_luma < black_luma_threshold)[0]]

    frozen_indices: list[int] = []
    min_diff = float("inf")
    if n_frames > 1:
        diffs = np.abs(arr_f[1:] - arr_f[:-1]).mean(axis=(1, 2))
        min_diff = float(np.min(diffs))
        frozen_indices = [int(i) for i in np.where(diffs < freeze_diff_threshold)[0]]
    else:
        min_diff = 0.0

    return {
        "frames_scanned": int(n_frames),
        "frozen_pairs": len(frozen_indices),
        "frozen_indices": frozen_indices[:10],
        "black_frames": len(black_indices),
        "black_indices": black_indices[:10],
        "min_frame_diff": round(min_diff, 5),
        "min_mean_luma": round(float(np.min(mean_luma)), 3),
    }


def verify_film(
    mp4_path: Path | str,
    spec_path: Path | str | None = None,
    expected_width: int = 1080,
    expected_height: int = 1920,
    expected_fps: int = 30,
    expected_frames: int | None = None,
    mode: str = "silent_sim",
    frames_dir: Path | str | None = None,
    ig_mp4_path: Path | str | None = None,
    gate_frames_dir: Path | str | None = None,
    num_extract: int = 15,
) -> GateCDResult:
    """Run deterministic Gate C and D verification on a finished master MP4."""
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}
    extracted_paths: list[str] = []

    if spec_path is not None:
        spec = load_spec(spec_path)
        expected_width, expected_height = spec.resolution
        expected_fps = spec.fps
        expected_frames = int(round(spec.duration_sec * spec.fps))
        mode = spec.mode

    mp4 = Path(mp4_path)
    if not mp4.exists():
        return GateCDResult(passed=False, errors=[f"Master MP4 not found: {mp4}"])

    if frames_dir is not None and expected_frames is not None:
        seq_errors = check_png_sequence(frames_dir, expected_frames)
        errors.extend(seq_errors)

    probe = probe_media(mp4)
    metrics["probe"] = probe

    if probe["width"] != expected_width or probe["height"] != expected_height:
        errors.append(
            f"Resolution {probe['width']}x{probe['height']} != {expected_width}x{expected_height}"
        )
    if probe["codec"] != "h264":
        errors.append(f"Video codec '{probe['codec']}' != 'h264'")
    if probe["pix_fmt"] not in ("yuv420p", "yuv420p10le"):
        errors.append(f"Pixel format '{probe['pix_fmt']}' not in ('yuv420p', 'yuv420p10le')")
    if "high" not in probe["profile"].lower():
        errors.append(f"H.264 profile '{probe['profile']}' is not High")
    if abs(probe["fps"] - float(expected_fps)) > 0.05:
        errors.append(f"FPS {probe['fps']} != {expected_fps}")
    if expected_frames is not None and probe["nb_frames"] != expected_frames:
        errors.append(f"Frame count {probe['nb_frames']} != {expected_frames}")
    if not probe["moov_before_mdat"]:
        errors.append("MP4 moov atom does not precede mdat (+faststart missing)")
    if not probe["has_audio"]:
        errors.append("MP4 is missing audio stream")
    elif probe["duration_delta_sec"] > 0.04:
        errors.append(
            f"Audio/video duration delta {probe['duration_delta_sec']:.4f} s > 0.04 s"
        )

    # Measure integrated LUFS and true peak directly on the encoded MP4 after AAC.
    if probe["has_audio"]:
        loud = measure_loudness(mp4)
        metrics["audio_loudness"] = {
            "integrated_lufs": loud.integrated_lufs,
            "lra_lu": loud.lra_lu,
            "true_peak_dbtp": loud.true_peak_dbtp,
        }
        lufs_min, lufs_max = (-17.0, -15.0) if mode == "narrated_sim" else (-18.0, -14.0)
        if not (lufs_min <= loud.integrated_lufs <= lufs_max):
            errors.append(
                f"Post-AAC loudness {loud.integrated_lufs:.2f} LUFS outside [{lufs_min}, {lufs_max}] LUFS"
            )
        if loud.true_peak_dbtp > -1.0:
            errors.append(
                f"Post-AAC true peak {loud.true_peak_dbtp:.2f} dBTP exceeds -1.0 dBTP"
            )
        elif loud.true_peak_dbtp > -1.1:
            warnings.append(
                f"True peak {loud.true_peak_dbtp:.2f} dBTP is within 0.1 dB of -1.0 dBTP ceiling"
            )

    # Black-frame scan stays via scan_motion_continuity; real motion/freeze +
    # Ken-Burns verdict is owned by verify_motion (OpenCV optical flow + RANSAC).
    motion = scan_motion_continuity(mp4)
    metrics["motion_scan"] = motion
    if motion["black_frames"] > 0:
        errors.append(
            f"Detected {motion['black_frames']} black frames (first indices: {motion['black_indices']})"
        )

    from verify.verify_motion import verify_motion as _verify_motion

    motion_gate = _verify_motion(mp4)
    metrics["motion_gate"] = motion_gate["metrics"]
    if not motion_gate["passed"]:
        errors.extend(motion_gate["errors"])

    if ig_mp4_path is not None:
        ig_path = Path(ig_mp4_path)
        if not ig_path.exists():
            errors.append(f"Instagram MP4 not found: {ig_path}")
        else:
            ig_probe = probe_media(ig_path)
            metrics["ig_probe"] = ig_probe
            if ig_probe["pix_fmt"] != "yuv420p":
                errors.append(
                    f"Instagram MP4 pixel format '{ig_probe['pix_fmt']}' != 'yuv420p'"
                )
            if ig_probe["mb"] > 95.0:
                errors.append(f"Instagram MP4 size {ig_probe['mb']:.2f} MB exceeds 95 MB cap")
            if ig_probe["duration_delta_sec"] > 0.04:
                errors.append(
                    f"Instagram MP4 audio/video delta {ig_probe['duration_delta_sec']:.4f} s > 0.04 s"
                )
            ig_motion = _verify_motion(ig_path)
            metrics["ig_motion_gate"] = ig_motion["metrics"]
            if not ig_motion["passed"]:
                errors.extend(f"ig.mp4: {e}" for e in ig_motion["errors"])

    if gate_frames_dir is not None:
        extracted = extract_gate_frames(mp4, gate_frames_dir, num_frames=num_extract)
        extracted_paths = [str(p) for p in extracted]

    return GateCDResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        extracted_frames=extracted_paths,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate C/D verification on master MP4.")
    parser.add_argument("mp4", type=Path, help="Path to finished master.mp4")
    parser.add_argument("--spec", type=Path, default=None, help="Optional spec.yaml")
    parser.add_argument("--fps", type=int, default=30, help="Expected constant FPS")
    parser.add_argument("--frames", type=int, default=None, help="Expected frame count")
    parser.add_argument("--mode", type=str, default="silent_sim", choices=["silent_sim", "narrated_sim"])
    parser.add_argument("--frames-dir", type=Path, default=None, help="Optional PNG sequence dir to verify")
    parser.add_argument("--ig-mp4", type=Path, default=None, help="Optional Instagram MP4 path")
    parser.add_argument("--extract-dir", type=Path, default=None, help="Optional dir for 15 extracted Gate D PNGs")
    parser.add_argument("--num-extract", type=int, default=15, help="Number of evenly spaced PNG frames to extract")
    args = parser.parse_args()

    res = verify_film(
        mp4_path=args.mp4,
        spec_path=args.spec,
        expected_fps=args.fps,
        expected_frames=args.frames,
        mode=args.mode,
        frames_dir=args.frames_dir,
        ig_mp4_path=args.ig_mp4,
        gate_frames_dir=args.extract_dir,
        num_extract=args.num_extract,
    )
    print(
        json.dumps(
            {
                "passed": res.passed,
                "errors": res.errors,
                "warnings": res.warnings,
                "metrics": res.metrics,
                "extracted_frames": res.extracted_frames,
            },
            indent=2,
        )
    )
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
