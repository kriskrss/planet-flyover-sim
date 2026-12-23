"""Pre-Blender animatic (Rig v4 F1.1).

Projects baked scene positions (truth_frames.npz ``*_scene_xyz`` arrays)
through the frame-manifest camera with a pinhole model and draws orbit
trails, body dots, labels, and the active five-card overlay. No Blender.
Output: preview PNGs in out/animatic/ for shot and card checks in
seconds, before any GPU render.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BG = (5, 7, 11)  # Observatory Dark
TRAIL = (90, 140, 180)
BODY = (140, 220, 255)


def project(points: np.ndarray, cam_pos, cam_target, cam_up,
            width: int, height: int, fov_y_deg: float = 50.0):
    """Pinhole projection. Returns (uv Nx2, z_cam N); z<=0 is behind."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    fwd = np.asarray(cam_target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(cam_up, dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = np.asarray(points, dtype=np.float64).reshape(-1, 3) - pos
    z = rel @ fwd
    tan_hy = math.tan(math.radians(fov_y_deg) / 2.0)
    tan_hx = tan_hy * width / height
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2.0 + (rel @ right) / (z * tan_hx) * (width / 2.0)
        v = height / 2.0 - (rel @ up) / (z * tan_hy) * (height / 2.0)
    return np.column_stack([u, v]), z


def render_frame(film_dir: Path, frame_idx: int,
                 size: tuple[int, int] = (540, 960)) -> Image.Image:
    out = film_dir / "out"
    manifest = json.loads((out / "frame_manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    frame_idx = min(frame_idx, len(frames) - 1)
    pose = frames[frame_idx]
    width, height = size
    img = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(img)
    with np.load(out / "truth_frames.npz") as truth:
        keys = list(truth.files)
        for key in keys:
            if not key.endswith("_scene_xyz") or "ellipse" in key or "preroll" in key:
                continue
            arr = truth[key].astype(np.float64)
            if arr.ndim != 3:
                continue
            names_key = key.replace("_scene_xyz", "_names")
            names = ([str(n) for n in truth[names_key]]
                     if names_key in keys else [])
            # Trail: every 4th baked position up to this frame.
            step = max(1, frame_idx // 240)
            for body in range(arr.shape[1]):
                trail = arr[:frame_idx + 1:step, body]
                if len(trail) > 1:
                    uv, z = project(trail, pose["cam_pos"], pose["cam_target"],
                                    pose["cam_up"], width, height)
                    pts = [(float(u), float(v)) for (u, v), zz in zip(uv, z)
                           if zz > 0 and -50 <= u <= width + 50
                           and -50 <= v <= height + 50]
                    if len(pts) > 1:
                        draw.line(pts, fill=TRAIL, width=1)
                uv, z = project(arr[frame_idx, body], pose["cam_pos"],
                                pose["cam_target"], pose["cam_up"],
                                width, height)
                if z[0] > 0:
                    u, v = float(uv[0, 0]), float(uv[0, 1])
                    draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=BODY)
                    if body < len(names):
                        draw.text((u + 8, v - 6), names[body],
                                  fill=(220, 235, 245))
    # Active five-card overlay at half scale.
    try:
        import yaml
        from hud_overlay.five_cards import active_card, render_card_image
        spec = yaml.safe_load((film_dir / "spec.yaml").read_text(encoding="utf-8"))
        cards = (spec.get("hud") or {}).get("cards") or []
        duration = float(spec.get("duration_sec") or manifest["duration_sec"])
        summary = json.loads((out / "truth_summary.json").read_text(encoding="utf-8"))
        card = active_card(cards, pose["t_sec"], duration)
        if card is not None:
            overlay = render_card_image(card, summary, size=(width * 2, height * 2))
            overlay = overlay.resize(size)
            img.paste(overlay, (0, 0), overlay)
    except Exception:
        pass  # animatic still useful without cards; spec errors surface in Gate A
    return img


def write_animatic(film_dir: Path, count: int = 5,
                   out_dir: Path | None = None) -> list[Path]:
    manifest = json.loads(
        (film_dir / "out" / "frame_manifest.json").read_text(encoding="utf-8"))
    n = len(manifest["frames"])
    idxs = sorted({round(i * (n - 1) / max(count - 1, 1)) for i in range(count)})
    dest = (out_dir or film_dir / "out") / "animatic"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for idx in idxs:
        path = dest / f"frame_{idx:04d}.png"
        render_frame(film_dir, idx).save(path)
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", type=Path,
                    help="film directory or its spec.yaml")
    ap.add_argument("--out", type=Path,
                    help="write animatic/ here (default: <film>/out)")
    ap.add_argument("--frames", type=int, default=5)
    args = ap.parse_args(argv)
    film_dir = args.film.parent if args.film.is_file() else args.film
    for path in write_animatic(film_dir, args.frames, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
