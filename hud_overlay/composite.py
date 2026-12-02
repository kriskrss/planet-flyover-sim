"""FFmpeg video compositing, master MP4 encoding, and Instagram copy creation."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from blender_kit.project_2d import load_screen_anchors
from hud_overlay.draw_hud import composite_hud_over_3d, format_star_clock, render_hud_frame
from hud_overlay.layout_solver import FrameLayout, HudLayoutSolver
from sim_core.spec_schema import load_spec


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
    for _attempt in range(3):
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
    out_png = composite_hud_over_3d(src_png_str, hud_img, dst_png_str)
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
) -> list[Path]:
    """Render 2x supersampled HUD frames and alpha-composite them over 3D PNGs."""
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
) -> tuple[list[str], list[str]]:
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_frames = manifest.get("frames", [])
        if len(m_frames) == len(frames_anchors):
            clock_texts = [
                str(m_frames[i].get("clock_text", format_star_clock(frames_anchors[i]["t_yr"])))
                for i in range(len(frames_anchors))
            ]
            rate_labels = [
                str(m_frames[i].get("rate_label", frames_anchors[i].get("rate_label", "")))
                for i in range(len(frames_anchors))
            ]
            return clock_texts, rate_labels

    clock_texts = [format_star_clock(f.get("t_yr", 0.0)) for f in frames_anchors]
    rate_labels = [str(f.get("rate_label", "")) for f in frames_anchors]
    return clock_texts, rate_labels


def _composite_no_hud(args: argparse.Namespace, spec: Any) -> int:
    """hud.mode 'none': no overlay. Preview copies frames and builds the
    contact sheet; the full path hardlinks frames_3d into frames_comp and
    encodes master + IG from them."""
    import os
    import shutil

    width, height = spec.resolution

    if args.preview:
        prev_3d_dir = args.out / "preview_3d"
        prev_comp_dir = args.out / "preview_comp"
        prev_comp_dir.mkdir(parents=True, exist_ok=True)
        matched: list[tuple[int, Path]] = []
        for png in sorted(prev_3d_dir.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if m:
                dst = prev_comp_dir / png.name
                shutil.copy2(png, dst)
                matched.append((int(m.group(1)), dst))
        if not matched:
            raise FileNotFoundError(f"No preview frames found in {prev_3d_dir}")
        pw, ph = width // 2, height // 2
        sheet = Image.new("RGB", (pw * len(matched), ph), (5, 7, 11))
        for i, (_, p) in enumerate(matched):
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 0))
        sheet_path = prev_comp_dir / "preview_sheet_4up.png"
        sheet.save(sheet_path, format="PNG")
        print(f"Wrote {len(matched)} preview frames and {sheet_path} (hud.mode none)")
        return 0

    frames_3d_dir = args.out / "frames_3d"
    frames_comp_dir = args.out / "frames_comp"
    frames_comp_dir.mkdir(parents=True, exist_ok=True)
    n_linked = 0
    for png in sorted(frames_3d_dir.glob("frame_*.png")):
        dst = frames_comp_dir / png.name
        if dst.exists():
            dst.unlink()
        try:
            os.link(png, dst)
        except OSError:
            shutil.copy2(png, dst)
        n_linked += 1
    if n_linked == 0:
        raise FileNotFoundError(f"No frames found in {frames_3d_dir}")
    print(f"Linked {n_linked} frames into {frames_comp_dir} (hud.mode none)")

    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")
    master_mp4 = args.out / "master.mp4"
    encode_master_mp4(
        frames_dir=frames_comp_dir,
        audio_wav=audio_wav,
        out_mp4=master_mp4,
        fps=spec.fps,
        width=width,
        height=height,
    )
    ig_mp4 = args.out / "ig.mp4"
    encode_ig_mp4(
        master_mp4=master_mp4,
        out_ig_mp4=ig_mp4,
        duration_sec=spec.duration_sec,
    )
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0


def main() -> int:
    from verify.verify_hud_bounds import verify_hud_bounds

    parser = argparse.ArgumentParser(description="Composite 2D HUD and encode MP4 deliverables.")
    parser.add_argument("--spec", type=Path, required=True, help="Path to spec.yaml")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--anchors", type=Path, required=True, help="Path to screen_anchors.json")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--audio", type=Path, default=None, help="Normalized score WAV path")
    parser.add_argument("--preview", action="store_true", help="Composite preview_3d frames + 4-up sheet")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for HUD")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if spec.hud.mode == "none":
        return _composite_no_hud(args, spec)
    anchors_data = load_screen_anchors(args.anchors)
    frames_anchors = anchors_data["frames"]
    width, height = spec.resolution

    manifest_path = args.out / "frame_manifest.json"
    if not manifest_path.exists():
        manifest_path = args.truth.parent / "frame_manifest.json"
    clock_texts, rate_labels = _load_clock_and_rates(frames_anchors, manifest_path)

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
    )

    gate = verify_hud_bounds(
        anchors_or_path=anchors_data,
        solved_layouts=layouts,
        truth_npz_path=args.truth,
        spec_or_path=spec,
    )
    if not gate.passed:
        raise RuntimeError(f"Gate B2 HUD bounds check failed: {gate.errors[:10]}")
    print("Gate B2 HUD bounds:", json.dumps(gate.metrics))

    if args.preview:
        prev_3d_dir = args.out / "preview_3d"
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
        )

        # Build 4-up contact sheet for rapid inspection.
        pw, ph = width // 2, height // 2
        sheet = Image.new("RGB", (pw * len(out_pngs), ph), (5, 7, 11))
        for i, p in enumerate(out_pngs):
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 0))
        sheet_path = prev_comp_dir / "preview_sheet_4up.png"
        sheet.save(sheet_path, format="PNG")
        print(f"Wrote {len(out_pngs)} preview composite frames and {sheet_path}")
        return 0

    frames_3d_dir = args.out / "frames_3d"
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
    )

    audio_wav = args.audio if args.audio is not None else (args.out / "score.wav")
    if not audio_wav.exists():
        raise FileNotFoundError(f"Score WAV not found: {audio_wav}")

    master_mp4 = args.out / "master.mp4"
    encode_master_mp4(
        frames_dir=frames_comp_dir,
        audio_wav=audio_wav,
        out_mp4=master_mp4,
        fps=spec.fps,
        width=width,
        height=height,
    )
    ig_mp4 = args.out / "ig.mp4"
    encode_ig_mp4(
        master_mp4=master_mp4,
        out_ig_mp4=ig_mp4,
        duration_sec=spec.duration_sec,
    )
    print(f"Encoded {master_mp4} and {ig_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
