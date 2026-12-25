"""Will people keep watching? Check a finished film's opening, stillness and ending.

    python -m tools.watch_check <slug>       also runs inside make review

It gives advice, not a pass or fail: look at the moment, then decide.
Writes out/review/watch.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 270, 480


def frame_stats(frames, fps: float) -> dict:
    """Movement, fine detail and darkness for each frame of grey pictures."""
    move, detail, dark, prev = [], [], [], None
    for g in frames:
        g = np.asarray(g, np.float32)
        move.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        detail.append(float(np.abs(lap).mean()))
        dark.append(float((g < 12).mean() * 100))
        prev = g
    if len(move) < 2 * fps:
        raise ValueError("the film is shorter than two seconds")
    return {"fps": fps, "move": np.array(move), "detail": np.array(detail), "dark": np.array(dark)}


def advice(s: dict) -> list[str]:
    fps, move, detail, dark = s["fps"], s["move"], s["detail"], s["dark"]
    n, half = len(move), max(2, round(fps / 2))
    normal = float(np.median(move[1:]))
    first = float(move[1:half + 1].mean())
    notes = []
    if first < 0.35 * normal:
        notes.append(f"Slow start: the first half second moves at {100 * first / normal:.0f}% "
                     "of the film's normal movement. Start the camera or the action earlier.")
    run = 0
    for i in range(1, n):
        run = run + 1 if move[i] < 0.02 else 0
        if run == half:
            notes.append(f"Still picture from {(i - run + 1) / fps:.1f} s.")
    last = slice(n - round(fps), n)
    best = float(np.percentile(detail, 75))
    if detail[last].mean() < 0.5 * best:
        notes.append(f"Plain ending: the last second has {100 * detail[last].mean() / best:.0f}% "
                     "of the film's best detail. The best picture should come last.")
    if dark[last].mean() > 95:
        notes.append(f"Dark ending: {dark[last].mean():.0f}% of the last second is almost black.")
    return notes


def read_grey(video: Path):
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "json", str(video)],
        capture_output=True, text=True, check=True).stdout)
    a, b = map(int, info["streams"][0]["r_frame_rate"].split("/"))

    def frames():
        with subprocess.Popen(
                ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                 f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"],
                stdout=subprocess.PIPE) as p:
            while len(raw := p.stdout.read(W * H)) == W * H:
                yield np.frombuffer(raw, np.uint8).reshape(H, W)
        if p.returncode:
            raise RuntimeError(f"ffmpeg could not read {video}")

    return frames(), a / b


def check(video: Path, out: Path) -> list[str]:
    s = frame_stats(*read_grey(video))
    notes, fps = advice(s), s["fps"]
    lines = ["# Will people keep watching?", "", "Advice only: look at each moment, then decide.", ""]
    lines += [f"- {x}" for x in notes] or ["- Nothing to flag in the opening, the movement or the ending."]
    lines += ["", "| Second | Movement | Detail | Almost black |", "|---|---|---|---|"]
    for k in range(int(len(s["move"]) / fps)):
        c = slice(round(k * fps), round((k + 1) * fps))
        lines.append(f"| {k} | {s['move'][c].mean():.2f} | {s['detail'][c].mean():.2f} "
                     f"| {s['dark'][c].mean():.0f}% |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "watch.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return notes


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path("films") / sys.argv[1] / "out"
    if not (folder / "master.mp4").is_file():
        raise SystemExit(f"no finished film at {folder / 'master.mp4'}")
    for x in check(folder / "master.mp4", folder / "review") or ["Nothing to flag."]:
        print("-", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
