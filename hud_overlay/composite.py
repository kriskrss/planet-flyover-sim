"""FFmpeg video compositing, single-pass 2x HUD overlay, and MP4 encoding."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as _np
from PIL import Image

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


# Rig v6 Phase 1 dark-space encode contract (Carbon plan 2.4): crf 16
# with stronger adaptive quantization and psy-rd so dithered dark
# gradients survive H.264 instead of re-banding into Mach terraces.
# Measured Dec 16, 2026 on a moving synthetic dark glow (90 frames,
# native res): +-2 LSB dither aq only scored Mach 0.45..0.47 and the
# real Cassini master 0.1179 (ceiling 0.02); +-4 LSB dither plus
# psy-rd=1.5,0.15 scored 0.0005..0.0011 at the same crf. Psy-rd
# keeps the encoder from smoothing the dither away temporally.
MASTER_CRF = 16
X264_PARAMS = "aq-mode=3:aq-strength=0.90:psy-rd=1.5,0.15"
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


def tpdf_dither_rgb24(rgb_f32, seed: int = 0, amplitude_lsb: float = 4.0):
    """Float32 frame in [0, 1] to uint8 rgb24 with TPDF dither.

    Triangular-PDF noise is added in float32 before rounding, so
    smooth dark gradients quantize to noise instead of visible
    1-LSB Mach terraces. Amplitude is +-4 LSB: measured Dec 16,
    2026 on a moving synthetic dark glow at crf 16 aq, +-2 scored
    Mach 0.45..0.47 decoded (real Cassini master 0.1179, ceiling
    0.02) because x264 temporally smooths weak dither back into
    terraces; +-4 with psy-rd in X264_PARAMS scored 0.0005..0.0011.
    Deterministic per seed; callers pass the frame index so dither
    does not repeat identically.
    """
    arr = _np.asarray(rgb_f32, dtype=_np.float32)
    rng = _np.random.default_rng(int(seed))
    noise = (rng.random(arr.shape, dtype=_np.float32)
             + rng.random(arr.shape, dtype=_np.float32) - 1.0) \
        * float(amplitude_lsb) / 255.0
    return _np.clip(_np.round((arr + noise) * 255.0), 0, 255).astype(_np.uint8)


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
                           star_glare: dict | None = None):
    """Vignette the 3D base, then alpha-blend RGBA HUD layers, float32.

    base_rgb_f32 is HxWx3 in [0, 1] (16-bit PNG precision preserved
    via read_png_float). layers are PIL RGBA images at frame size.
    Returns HxWx3 float32 in [0, 1]; dither happens at rgb24 encode.
    star_glare (awe films only) streaks the base before any HUD
    layer blends; None, the default, is byte-identical to before.
    """
    out = apply_vignette(base_rgb_f32, vignette_strength).astype(_np.float32)
    if star_glare:
        out = apply_star_glare(
            out,
            threshold=float(star_glare.get("threshold", 0.85)),
            strength=float(star_glare.get("strength", 0.35)),
            length_px=float(star_glare.get("length_px", 64.0)))
    for layer in layers:
        hud = _np.asarray(layer.convert("RGBA"), dtype=_np.float32) / 255.0
        alpha = hud[..., 3:4]
        out = hud[..., :3] * alpha + out * (1.0 - alpha)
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


def encode_master_mp4(
    frames_dir: Path | str,
    audio_wav: Path | str,
    out_mp4: Path | str,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
    crf: int = MASTER_CRF,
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
        "-x264-params",
        X264_PARAMS,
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
            "-x264-params",
            X264_PARAMS,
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


def _composite_cards_only_frame(task: tuple[Any, ...]) -> str:
    src_png_str, dst_png_str, cards, width, height, supersample = task
    src_p = Path(src_png_str)
    dst_p = Path(dst_png_str)
    if not cards:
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
    for card in cards:
        draw_card_2x(canvas, draw, card, ss=ss, width=width, height=height)
    hud_img = canvas.resize((int(width), int(height)), Image.Resampling.LANCZOS) if ss > 1 else canvas
    out_png = composite_hud_over_3d(src_p, hud_img, dst_p)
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
    """Render 2x supersampled HUD + declarative cards and alpha-composite over 3D PNGs."""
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
    """hud.mode 'none': composites any 2x cards/name_cards in parallel or hardlinks 3D frames."""
    from verify.verify_hud_bounds import verify_hud_bounds

    width, height = spec.resolution
    n_frames = int(round(float(spec.duration_sec) * float(spec.fps)))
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
        assert_preview_fresh(args.out, Path(args.truth))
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

        out_pngs: list[Path] = []
        for idx, png in matched:
            c_list = cards_per_frame[idx] if idx < len(cards_per_frame) else []
            out_pngs.append(
                Path(
                    _composite_cards_only_frame(
                        (str(png), str(prev_comp_dir / png.name), c_list, width, height, 2)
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

    frames_3d_dir = args.out / "frames_3d"
    frames_comp_dir = args.out / "frames_comp"
    frames_comp_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Any, ...]] = []
    for png in sorted(frames_3d_dir.glob("frame_*.png")):
        m = re.fullmatch(r"frame_(\d+)", png.stem)
        if not m:
            continue
        idx = int(m.group(1))
        c_list = cards_per_frame[idx] if idx < len(cards_per_frame) else []
        tasks.append((str(png), str(frames_comp_dir / png.name), c_list, width, height, 2))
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


def encode_master_pipe(frame_images, audio_wav, out_mp4, fps=30, width=1080,
                       height=1920, crf=MASTER_CRF, dither=True):
    """Direct-pipe compositor encode (Rig v3 F1.2, v6 Phase 1 depth).

    Streams RGB24 frames into ffmpeg stdin. No intermediate PNG
    writes. frame_images yields PIL Images, uint8 HxWx3 arrays, or
    float32 HxWx3 arrays in [0, 1]. Float frames are TPDF-dithered
    in float32 before rgb24 conversion (seed = frame index) so dark
    gradients do not band; PIL/uint8 frames are already quantized
    and pass through unchanged. Dark-space encode: crf 16,
    aq-mode=3:aq-strength=0.90 (MASTER_CRF / X264_PARAMS).
    """
    import subprocess

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{int(width)}x{int(height)}", "-r", str(int(fps)),
        "-i", "-", "-i", str(audio_wav),
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-crf", str(int(crf)), "-preset", "medium",
        "-x264-params", X264_PARAMS,
        "-r", str(int(fps)), "-c:a", "aac", "-b:a", "192k",
        "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
        "-shortest", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    try:
        for img in frame_images:
            if isinstance(img, _np.ndarray) and img.dtype == _np.float32:
                frame = (tpdf_dither_rgb24(img, seed=count) if dither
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
                           frame_idx: int, width: int, height: int) -> list:
    """Draw the active phrase pill, collision-solved against cards.

    Returns [] when no phrase is active or no clear slot exists (the
    phrase is dropped, never drawn over a card).
    """
    from hud_overlay.five_cards import active_card, card_box
    from hud_overlay.phrase_captions import active_phrase, place_caption

    if not phrases:
        return []
    active = active_phrase(phrases, float(t_sec))
    if active is None:
        return []
    boxes = []
    card = active_card(cards, float(t_sec), float(spec.duration_sec))
    if card is not None:
        boxes.append(card_box(card, {}, size=(width, height)))
    placed = place_caption(boxes, width=width, height=height)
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
                           width: int, height: int):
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
    x0, y0 = 34 * scale, 34 * scale
    x1, y1 = x0 + tw + 36 * scale, y0 + 52 * scale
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


def _base_float(png: Path, width: int, height: int):
    """3D render PNG as float32 HxWx3 in [0, 1] at frame size.

    read_png_float preserves 16-bit depth when the render is 16-bit.
    A size mismatch (preview renders) resizes through 8-bit PIL;
    full masters render at frame size and keep full depth.
    """
    base_f = read_png_float(png)
    if base_f.shape[0] != int(height) or base_f.shape[1] != int(width):
        img = Image.fromarray(
            _np.clip(_np.round(base_f * 255.0), 0, 255).astype(_np.uint8))
        base_f = (_np.asarray(img.resize((int(width), int(height))),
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


def _composite_five_cards(args, spec) -> int:
    """Five-card sparse HUD path (Rig v3 Phase 1). Direct pipe, no PNGs."""
    from hud_overlay.five_cards import (
        active_card, card_alpha, card_box, frame_truth, render_card_image,
        render_labels_image, sparkline_layer, sparkline_reserved_height,
        validate_card_truth,
    )

    width, height = spec.resolution
    cards = [c.model_dump() for c in spec.hud.cards]
    truth_summary = {}
    summary_path = args.out / "truth_summary.json"
    if summary_path.exists():
        truth_summary = json.loads(summary_path.read_text(encoding="utf-8"))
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

    # Tracked labels and home pin from screen anchors.
    anchors_frames = []
    anchors_path = args.anchors if getattr(args, "anchors", None) else None
    if anchors_path is None or not Path(anchors_path).exists():
        fallback = args.out / "screen_anchors.json"
        anchors_path = fallback if fallback.exists() else None
    if anchors_path is not None and Path(anchors_path).exists():
        anchors_frames = load_screen_anchors(anchors_path).get("frames", [])
    phrases = (_load_phrases_for(spec, args)
               if getattr(spec, "mode", "silent_sim") == "narrated_sim" else [])
    home_pin = dict(getattr(spec.hud, "home_pin", {}) or {})
    show_labels = bool(getattr(spec.hud, "show_labels", True))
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

    def overlay_for(frame_idx, t_sec):
        truth = frame_truth(truth_summary, truth_arrays, frame_idx, cards)
        layers = []
        card = active_card(cards, t_sec, spec.duration_sec)
        card_idx = next((i for i, c in enumerate(cards) if c is card), None)
        spark_h = (sparkline_reserved_height(spark_cfg, (width, height))
                   if spark_cfg is not None and card_idx == spark_cfg["card_index"]
                   else 0.0)
        if show_labels or home_pin.get("enabled"):
            # Rig v6: pin placed first, dodging the active card box
            # (grown for the in-card sparkline when this is its host);
            # labels then dodge the pin. Zero label/pin overlaps.
            avoid = [card_box(card, truth, size=(width, height),
                              sparkline_height=spark_h)] \
                if card is not None else None
            anchors_frame = anchors_frames[frame_idx] if frame_idx < len(anchors_frames) else None
            layers.append(render_labels_image(
                anchors_frame, size=(width, height),
                max_labels=max_labels if show_labels else 0,
                home_pin=home_pin, avoid_boxes=avoid))
        if card is not None:
            overlay = render_card_image(card, truth, size=(width, height),
                                        sparkline_height=spark_h)
            alpha = card_alpha(card, t_sec, spec.duration_sec)
            card_layers = [overlay]
            if spark_h:
                card_layers.append(sparkline_layer(
                    card, spark_cfg, truth_arrays, frame_idx,
                    size=(width, height),
                    total_frames=int(round(float(spec.duration_sec)
                                           * float(spec.fps))),
                    truth=truth))
            for layer in card_layers:
                if alpha < 1.0:
                    a = layer.split()[3].point(lambda v: int(v * alpha))
                    layer.putalpha(a)
                layers.append(layer)
        seg_layer = _mission_segment_layer(
            spec, truth_arrays, frame_idx, width, height)
        if seg_layer is not None:
            layers.append(seg_layer)
        # Phrase captions: narrated exceptions only (Rig v5). Silent
        # films never reach this branch.
        if phrases:
            layers.extend(_phrase_caption_layers(phrases, spec, cards, t_sec,
                                                 frame_idx, width, height))
        return layers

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
            # Float32 base (16-bit PNG precision kept), HUD blended
            # in float over the scene-vignetted base. Preview PNGs stay
            # undithered so golden/SSIM compares are stable; dither
            # is an encode-step operation.
            base_f = _base_float(png, width, height)
            frame_f = composite_layers_float(
                base_f, overlay_for(frame_idx, t_sec),
                vignette_strength=vignette_strength,
                star_glare=star_glare)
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

    frames_3d_dir = args.out / "frames_3d"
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

    def frame_iter():
        # Yield float32 frames: encode_master_pipe TPDF-dithers in
        # float32 before rgb24, so the 16-bit render depth reaches
        # the encoder instead of being quantized at PIL RGBA.
        for idx, png in enumerate(pngs):
            t_sec = idx / float(spec.fps)
            base_f = _base_float(png, width, height)
            frame_f = composite_layers_float(
                base_f, overlay_for(idx, t_sec),
                vignette_strength=vignette_strength,
                star_glare=star_glare)
            if idx in preview_idx:
                Image.fromarray(
                    _np.clip(_np.round(frame_f * 255.0), 0, 255)
                    .astype(_np.uint8)).save(
                        preview_dir / f"frame_{idx:04d}.png")
            yield frame_f

    master_mp4 = args.out / "master.mp4"
    encode_master_pipe(frame_iter(), audio_wav, master_mp4,
                       fps=spec.fps, width=width, height=height)
    ig_mp4 = args.out / "ig.mp4"
    if master_mp4.stat().st_size <= 80 * 1024 * 1024:
        import shutil
        shutil.copyfile(master_mp4, ig_mp4)
        print(f"Master under 80 MB. ig.mp4 is a copy, no re-encode.")
    else:
        encode_ig_mp4(master_mp4=master_mp4, out_ig_mp4=ig_mp4,
                      duration_sec=spec.duration_sec)
    if phrases:
        from hud_overlay.phrase_captions import to_srt

        (args.out / "captions.srt").write_text(to_srt(phrases), encoding="utf-8")
    write_preview_stamp(args.out, getattr(args, "spec", None),
                        getattr(args, "truth", None), "build")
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
    parser.add_argument("--force", action="store_true", help="Drop stale preview_comp frames before compositing")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for HUD")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.preview and getattr(args, "force", False):
        stale_dir = args.out / "preview_comp"
        if stale_dir.exists():
            for stale in stale_dir.glob("frame_*.png"):
                stale.unlink()
    if getattr(spec.hud, "format", "legacy") == "five_cards_v1":
        return _composite_five_cards(args, spec)
    if spec.hud.mode == "none":
        return _composite_no_hud(args, spec)
    anchors_data = load_screen_anchors(args.anchors)
    frames_anchors = anchors_data["frames"]
    width, height = spec.resolution

    manifest_path = args.out / "frame_manifest.json"
    if not manifest_path.exists():
        manifest_path = args.truth.parent / "frame_manifest.json"
    clock_texts, rate_labels = _load_clock_and_rates(frames_anchors, manifest_path)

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
        assert_preview_fresh(args.out, Path(args.truth))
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
