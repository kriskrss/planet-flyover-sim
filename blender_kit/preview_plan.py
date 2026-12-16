"""Keyframe-smart preview frame selector and annotated contact-sheet builder."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence


def _parse_keyframe_times_from_spec(spec_path: Path | None) -> list[tuple[float, str]]:
    if spec_path is None or not spec_path.exists():
        return []
    text = spec_path.read_text(encoding="utf-8")
    # Match inline `{t_sec: ..., target: ...}` or multiline YAML `- t_sec: ...` inside camera.keyframes
    cam_idx = text.find("camera:")
    if cam_idx < 0:
        return []
    cam_text = text[cam_idx:]
    out: list[tuple[float, str]] = []
    # Inline flow mapping
    for m in re.finditer(r"t_sec:\s*([\d.]+)[^\n}]*target:\s*([A-Za-z0-9_+* '\"]+)", cam_text):
        t_val = float(m.group(1))
        tgt = m.group(2).strip().strip("'\"").split("#")[0].strip()
        out.append((t_val, tgt))
    if out:
        return out
    # Multiline mapping
    blocks = re.split(r"\n\s*-\s+t_sec:\s*", cam_text)
    for blk in blocks[1:]:
        m_t = re.match(r"([\d.]+)", blk.strip())
        m_tgt = re.search(r"target:\s*([^\n#]+)", blk)
        if m_t and m_tgt:
            out.append((float(m_t.group(1)), m_tgt.group(1).strip().strip("'\"")))
    return out


def select_preview_frames(
    manifest: dict[str, Any],
    spec_path: Path | None = None,
    spec_keyframes: Sequence[tuple[float, str]] | None = None,
    max_frames: int = 12,
    min_frame_gap: int = 4,
) -> list[int]:
    """Select keyframe settle timestamps plus mid-transition midpoints cleanly capped at max_frames."""
    frames = manifest.get("frames", [])
    n_frames = len(frames)
    if n_frames == 0:
        return []
    if n_frames <= 4:
        return list(range(n_frames))

    fps = float(manifest.get("fps", 30.0))
    kfs: list[tuple[float, str]] = []
    if spec_keyframes is not None:
        kfs = [(float(t), str(tgt)) for t, tgt in spec_keyframes]
    elif "camera_keyframes" in manifest:
        kfs = [(float(k["t_sec"]), str(k.get("target", ""))) for k in manifest["camera_keyframes"]]
    else:
        kfs = _parse_keyframe_times_from_spec(spec_path)

    raw_indices: list[int] = [0]
    if len(kfs) >= 2:
        for i in range(len(kfs)):
            t_i, tgt_i = kfs[i]
            f_i = max(0, min(n_frames - 1, int(round(t_i * fps))))
            raw_indices.append(f_i)
            # Mid-transition midpoint when target changes between consecutive keyframes
            if i + 1 < len(kfs) and kfs[i + 1][1] != tgt_i:
                t_mid = 0.5 * (t_i + kfs[i + 1][0])
                raw_indices.append(max(0, min(n_frames - 1, int(round(t_mid * fps)))))
        raw_indices.append(n_frames - 1)
    else:
        for frac in (0.0, 0.25, 0.55, 0.78, 0.96):
            raw_indices.append(int(round(frac * (n_frames - 1))))

    # Deduplicate nearby frames while preserving chronological order.
    deduped: list[int] = []
    for idx in sorted(set(raw_indices)):
        if not deduped or (idx - deduped[-1]) >= min_frame_gap or idx == n_frames - 1:
            deduped.append(idx)

    if len(deduped) > max_frames:
        # Uniformly sample across keyframe list, always keeping first and last.
        sel = [deduped[int(round(i * (len(deduped) - 1) / (max_frames - 1)))] for i in range(max_frames)]
        deduped = sorted(set(sel))
    return deduped


def build_annotated_contact_sheet(
    frame_items: Sequence[dict[str, Any]],
    out_path: Path | str,
    cols: int = 4,
    tile_width: int = 540,
    tile_height: int = 960,
) -> Path:
    """Build an annotated multi-row preview_sheet.png stamped with frame/time/camera telemetry."""
    from PIL import Image, ImageDraw

    from hud_overlay.draw_hud import load_play_font

    items = list(frame_items)
    if not items:
        raise ValueError("build_annotated_contact_sheet requires at least 1 frame item")

    n_cols = max(1, min(int(cols), len(items)))
    n_rows = int(math.ceil(len(items) / n_cols))
    hdr_h = 44
    cell_h = tile_height + hdr_h
    sheet = Image.new("RGB", (n_cols * tile_width, n_rows * cell_h), (5, 7, 11))
    draw = ImageDraw.Draw(sheet)
    font = load_play_font("regular", 18)

    for i, item in enumerate(items):
        r = i // n_cols
        c = i % n_cols
        x0 = c * tile_width
        y0 = r * cell_h
        draw.rectangle([x0, y0, x0 + tile_width - 1, y0 + hdr_h - 1], fill=(12, 16, 26))

        f_idx = int(item.get("frame", i))
        t_sec = float(item.get("t_sec", 0.0))
        dist = float(item.get("cam_dist", 0.0))
        elev = float(item.get("cam_elev_deg", 0.0))
        azim = float(item.get("cam_azim_deg", 0.0))
        stamp = f"F{f_idx:04d} | {t_sec:.1f}s | d={dist:.1f} el={elev:.0f} az={azim:.0f}"
        if item.get("hero_px") is not None:
            stamp += f" | {float(item['hero_px']):.0f}px"
        draw.text((x0 + 10, y0 + 11), stamp, font=font, fill=(168, 230, 207))

        with Image.open(item["path"]) as im:
            tile = im.convert("RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0 + hdr_h))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, format="PNG")
    return dest
