"""FFmpeg video compositing, master MP4 encoding, and Instagram copy creation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Sequence

from hud_overlay.draw_hud import composite_hud_over_3d, render_hud_frame
from hud_overlay.layout_solver import FrameLayout


def _run_checked(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr:\n{proc.stderr}"
        )
    return proc


def encode_master_mp4(
    frames_dir: Path | str,
    audio_wav: Path | str,
    out_mp4: Path | str,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
    crf: int = 18,
    preset: str = "medium",
    audio_bitrate: str = "192k",
    frame_pattern: str = "frame_%04d.png",
) -> Path:
    """Encode a PNG frame sequence and 48 kHz WAV into an H.264 High yuv420p master MP4."""
    frames_path = Path(frames_dir)
    audio_path = Path(audio_wav)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(int(fps)),
        "-i",
        str(frames_path / frame_pattern),
        "-i",
        str(audio_path),
        "-vf",
        f"scale={int(width)}:{int(height)}:flags=lanczos",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-preset",
        preset,
        "-r",
        str(int(fps)),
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
        "-shortest",
        str(out_path),
    ]
    _run_checked(cmd)
    return out_path


def encode_ig_mp4(
    master_mp4: Path | str,
    out_ig_mp4: Path | str,
    duration_sec: float,
    max_mb: float = 95.0,
    crf: int = 23,
    audio_bitrate: str = "160k",
) -> Path:
    """Create an Instagram-sized (<95 MB) MP4 using exact-duration apad=whole_dur."""
    src = Path(master_mp4)
    dst = Path(out_ig_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur_str = f"{float(duration_sec):.6f}"

    current_crf = int(crf)
    for attempt in range(3):
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(current_crf),
            "-preset",
            "slow",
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
        current_crf += 3

    raise RuntimeError(
        f"Instagram encode {dst} exceeded {max_mb} MB even at CRF {current_crf - 3}"
    )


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
) -> list[Path]:
    """Render 2x supersampled HUD frames and alpha-composite them over 3D PNGs."""
    src_dir = Path(frames_3d_dir)
    dst_dir = Path(frames_comp_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for idx, layout in enumerate(layouts):
        fname = frame_pattern.format(layout.frame)
        src_png = src_dir / fname
        if not src_png.exists():
            raise FileNotFoundError(f"Missing 3D render frame: {src_png}")
        hud_img = render_hud_frame(
            layout=layout,
            hook_lines=hook_lines,
            clock_text=str(clock_texts[idx]),
            rate_label=str(rate_labels[idx]),
            hook_color=hook_color,
            width=width,
            height=height,
            supersample=supersample,
        )
        out_png = composite_hud_over_3d(src_png, hud_img, dst_dir / fname)
        outputs.append(out_png)
    return outputs
