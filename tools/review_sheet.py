"""Put a finished film next to the approved ones, with a scorecard.

    make review SLUG=<slug>             sheet and scorecard in out/review/
    python -m tools.review_sheet <slug> --approve    save its strip as a reference
                                        (only after the user approves the film)
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.watch_check import check

STRIPS = Path("references/approved")
COUNT, TILE = 8, (216, 384)

SCORECARD = """# Scorecard: {slug}

Open `sheet.jpg`. The top row is this film; the rows below are approved films.
Watch the film once at full size too. Score each line 1 to 5 against the
approved films: 3 means as good, 5 means clearly better, 1 means clearly worse.

| # | Question | Score | What you saw, with times |
|---|---|---|---|
| 1 | First second: does the first frame make you want to know more, and does it move at once? See `watch.md` | | |
| 2 | Light: do the bodies glow and have rich surfaces, with real black around them? | | |
| 3 | Motion: does something real move all the time, with a smooth camera? | | |
| 4 | Surprise: is each new body or event hidden until its moment? | | |
| 5 | Depth: are there near, middle and far layers? | | |
| 6 | Text: short, easy to read, never on top of a body? | | |
| 7 | Ending: does the last quarter answer the question with the best picture? | | |
| 8 | Truth: does every number have a source, and is every change of scale stated? | | |

**Pass:** no score under 3, and an average of 3.5 or more. If a line scores
under 3, fix the shot and review again. Do not raise the score instead.

- Reviewer:
- Average:
- Weakest moment:
- Best moment:

The user gives the final yes. A good score never replaces it.
"""


def strip(video: Path) -> Image.Image:
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(video)], capture_output=True, text=True, check=True).stdout)
    tiles = []
    for t in np.linspace(0.0, dur - 0.3, COUNT):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
             "-vf", f"scale={TILE[0]}:{TILE[1]}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True).stdout
        tiles.append(np.frombuffer(raw, np.uint8).reshape(TILE[1], TILE[0], 3))
    return Image.fromarray(np.hstack(tiles))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--approve", action="store_true")
    a = ap.parse_args()
    master = Path("films") / a.slug / "out" / "master.mp4"
    if not master.is_file():
        raise SystemExit(f"no finished film at {master}: run make build SLUG={a.slug}")
    mine = strip(master)
    if a.approve:
        STRIPS.mkdir(parents=True, exist_ok=True)
        mine.save(STRIPS / f"{a.slug}.jpg", quality=88)
        print(STRIPS / f"{a.slug}.jpg")
        return 0
    rows = [(f"THIS FILM: {a.slug}", mine)] + [
        (f"approved: {p.stem}", Image.open(p).convert("RGB"))
        for p in sorted(STRIPS.glob("*.jpg")) if p.stem != a.slug]
    bar = 26
    sheet = Image.new("RGB", (mine.width, (TILE[1] + bar) * len(rows)), (24, 26, 32))
    for i, (label, img) in enumerate(rows):
        y = i * (TILE[1] + bar)
        ImageDraw.Draw(sheet).text((8, y + 7), label, fill=(255, 220, 90))
        sheet.paste(img, (0, y + bar))
    out = master.parent / "review"
    out.mkdir(exist_ok=True)
    sheet.save(out / "sheet.jpg", quality=90)
    card = out / "SCORECARD.md"
    if not card.exists():
        card.write_text(SCORECARD.format(slug=a.slug), encoding="utf-8")
    print(f"{out / 'sheet.jpg'}\n{card}\n{out / 'watch.md'}")
    for note in check(master, out) or ["Nothing to flag in the opening, the movement or the ending."]:
        print("-", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
