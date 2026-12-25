"""Grab a reference reel: pictures every half second, plus its true pace and motion.

    python -m tools.grab_reel <video file> <new reel folder>

Writes frame-001-t0000.0s.jpg and so on, contact sheets, motion.json (cuts, pace and
camera, measured on the whole video) and motion-bursts.jpg (the fastest moments,
picture by picture). It never downloads anything and never changes the video.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tools.reel_reader import camera

WIDTH, STEP, CAM_RATE = 360, 0.5, 6     # camera is compared six times a second


def probe(video: Path) -> tuple[float, float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=avg_frame_rate:format=duration", "-of", "json", str(video)],
                       capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        a, b = map(int, d["streams"][0]["avg_frame_rate"].split("/"))
        return a / b, float(d["format"]["duration"])
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        raise SystemExit(f"Cannot read {video} as a video") from None


def grab_pictures(video: Path, out: Path) -> list[Path]:
    """One picture every half second, named by its time, all or nothing."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                        f"fps={1 / STEP:g}:round=up:start_time=0,scale=960:960:force_original_aspect_ratio=decrease",
                        "-q:v", "3", f"{tmp}/%04d.jpg"], check=True)
        return [p.rename(out / f"frame-{k + 1:03d}-t{k * STEP:06.1f}s.jpg")
                for k, p in enumerate(sorted(Path(tmp).glob("*.jpg")))]


def contact_sheets(pics: list[Path], out: Path) -> None:
    for s in range(0, len(pics), 36):
        tiles = []
        for k, p in enumerate(pics[s:s + 36]):
            im = Image.open(p).convert("RGB")
            im.thumbnail((300, 300))
            ImageDraw.Draw(im).text((5, 4), f"{(s + k) * STEP:.1f}s", fill="white", stroke_width=2, stroke_fill="black")
            tiles.append(im)
        w, h = tiles[0].size
        sheet = Image.new("RGB", (6 * w, -(-len(tiles) // 6) * h))
        for k, im in enumerate(tiles):
            sheet.paste(im, (k % 6 * w, k // 6 * h))
        sheet.save(out / f"contact-sheet-{s // 36 + 1}.jpg", quality=88)


def find_cuts(change: np.ndarray, later: np.ndarray, before: np.ndarray) -> list[int]:
    """A cut jumps in one frame and stays different. A flash jumps and comes back."""
    cuts = []
    for i in range(1, len(change)):
        near = np.r_[change[max(1, i - 6):i], change[i + 1:i + 7]]
        usual = float(np.median(near)) if len(near) else 0.0
        if change[i] > 6 and change[i] > 4 * max(usual, 0.8) and later[i] > 0.6 * change[i] and (
                before[i] < 0.6 * change[i]):
            if not cuts or i - cuts[-1] > 4:
                cuts.append(i)
    return cuts


def measure(video: Path, fps: float) -> dict:
    first = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-vf", f"scale={WIDTH}:-2",
                            "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    h = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_GRAYSCALE).shape[0]
    every = max(1, round(fps / CAM_RATE))
    change, later, before, dark, recent, jobs, held = [], [], [], [], deque(maxlen=5), [], None
    with ThreadPoolExecutor(4) as pool, subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={fps},scale={WIDTH}:{h},format=gray",
             "-f", "rawvideo", "-"], stdout=subprocess.PIPE) as p:
        i = 0
        while len(raw := p.stdout.read(WIDTH * h)) == WIDTH * h:
            g = np.frombuffer(raw, np.uint8).reshape(h, WIDTH)
            s = cv2.resize(g, (180, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
            change.append(float(np.abs(s - recent[-1]).mean()) if recent else 0.0)
            later.append(0.0)
            before.append(float(np.abs(recent[-1] - recent[0]).mean()) if recent else 0.0)
            if len(recent) == 5:             # the picture before frame i-4, against now
                later[i - 4] = float(np.abs(s - recent[0]).mean())
            dark.append(float((s < 20).mean() * 100))
            recent.append(s)
            if i % every == 0:
                if held is not None:
                    jobs.append((i, pool.submit(camera, held, g, every / fps)))
                held = g
            i += 1
        cams = [(i, j.result()) for i, j in jobs]
    if len(change) < fps:
        raise SystemExit("The video is shorter than a second, or could not be read")
    change, later = np.array(change), np.array(later)
    later[-4:] = change[-4:]
    cuts = find_cuts(change, later, np.array(before))
    clean = change.copy()
    clean[cuts] = np.nan                     # a cut is not movement
    half = []
    for k in range(int(len(change) / fps / STEP)):
        a, b = round(k * STEP * fps), round((k + 1) * STEP * fps)
        c = [m for i, m in cams if a < i <= b and m and not any(i - every < x <= i for x in cuts)]
        part = clean[max(a, 1):b]
        half.append({"t": k * STEP, "pace": round(float(np.nanmean(part)) * fps, 1) if np.isfinite(part).any() else None,
                     "dark": round(float(np.mean(dark[a:b]))),
                     "grow": round(float(np.median([m[0] for m in c])), 3) if c else None,
                     "slide": round(float(np.median([m[1] for m in c])), 3) if c else None,
                     "roll": round(float(np.median([m[2] for m in c])), 1) if c else None})
    return {"fps": round(fps, 2), "seconds": round(len(change) / fps, 2), "cuts": [round(i / fps, 2) for i in cuts],
            "still_share": round(float((change[1:] < 0.05).mean()), 2), "half_seconds": half,
            "units": {"pace": "picture change a second", "grow": "size after one second, 1.2 is 20% bigger",
                      "slide": "frame widths a second", "roll": "degrees a second"}}


def bursts(video: Path, m: dict, out: Path) -> None:
    """The three fastest moments, six pictures each across half a second."""
    ranked = sorted((h for h in m["half_seconds"] if h["pace"] is not None), key=lambda h: -h["pace"])
    picked = []
    for h in ranked:
        if all(abs(h["t"] - x) >= 2 for x in picked):
            picked.append(h["t"])
    rows = []
    for t in sorted(picked[:3]):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video), "-t", "0.55", "-vf",
                              "fps=10,scale=300:-2,tile=6x1", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
                             capture_output=True, check=True).stdout
        if raw:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            ImageDraw.Draw(im).text((8, 8), f"from {t:.1f}s, 0.1s apart", fill="white", stroke_width=2, stroke_fill="black")
            rows.append(np.array(im))
    if rows:
        Image.fromarray(np.vstack(rows)).save(out / "motion-bursts.jpg", quality=88)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    video, out = Path(sys.argv[1]), Path(sys.argv[2])
    if not video.is_file():
        raise SystemExit(f"No video at {video}")
    if any(out.glob("frame-*.jpg")):
        raise SystemExit(f"{out} already has grabs. Use a new folder, so nothing is overwritten.")
    fps, seconds = probe(video)
    if seconds > 600:
        raise SystemExit("The video is longer than ten minutes. Cut out the part we need first.")
    out.mkdir(parents=True, exist_ok=True)
    m = measure(video, fps)
    pics = grab_pictures(video, out)
    contact_sheets(pics, out)
    bursts(video, m, out)
    (out / "motion.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    pace = [h["pace"] for h in m["half_seconds"] if h["pace"] is not None]
    print(f"{len(pics)} pictures, {len(m['cuts'])} cuts, usual pace {np.median(pace):.0f}, fastest {max(pace):.0f}\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
