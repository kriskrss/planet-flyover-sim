"""Fly from space down to the real ground of another world, computed by our own rig.

    .venv/bin/python -m tools.ground_flight mars-canyon --stills         a page of ten small stills
    .venv/bin/python -m tools.ground_flight mars-canyon --quick          a small, fast video
    bash tools/with_chip.sh .venv/bin/python -m tools.ground_flight mars-canyon      the full film

Flights are in data/flights/. Real ground is fetched once with tools/fetch_ground.py.
Everything lands in out/flights/. The path is checked first: a flight that would touch the ground is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from sim_core.ground_flight_render import WORLDS, Flight, GroundFlightRenderer

ROOT = Path(__file__).resolve().parent.parent
FLIGHTS, OUT, FPS = ROOT / "data" / "flights", ROOT / "out" / "flights", 30


def clearance(world: GroundFlightRenderer, path: Flight, step: float = 1 / 60) -> tuple[float, float]:
    """The least room between camera and ground, in km, and when. Looks a little to each side too."""
    worst, when, radius = math.inf, 0.0, world.world["radius"]
    for t in np.arange(path.t[0], path.t[-1] + step, step):
        x, y, z = path.values(t)[:3]
        room = math.hypot(math.hypot(x, y), z + radius) - radius - max(
            world.height(x + a, y + b) for a, b in ((0, 0), (0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05)))
        if room < worst:
            worst, when = room, float(t)
    return worst, when


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("flight")
    a.add_argument("--stills", action="store_true")
    a.add_argument("--quick", action="store_true")
    a = a.parse_args()
    file = FLIGHTS / f"{a.flight}.json"
    if not file.exists():
        raise SystemExit("No such flight. There are: " + ", ".join(sorted(f.stem for f in FLIGHTS.glob("*.json"))))
    plan = json.loads(file.read_text())
    small = a.stills or a.quick
    w, h = (540, 960) if small else (1080, 1920)
    world = GroundFlightRenderer(WORLDS[plan["world"]], tuple(plan["sun"]), w, h, samples=8 if small else 20, exposure=plan["exposure"])
    path = Flight(plan["keys"], plan["anchor"])
    room, when = clearance(world, path)
    print(f"closest to the ground: {room * 1000:.0f} m, at {when:.1f} s")
    if room < 0.05:
        raise SystemExit("The camera would touch the ground there. Raise the path and try again")
    OUT.mkdir(parents=True, exist_ok=True)
    end, start = path.t[-1], path.t[0]

    def draw(t: float, seed: int) -> np.ndarray:
        return world.frame(lambda q: path.camera(q, w), t, 1 / 110, seed)

    if a.stills:
        got = [draw(t, 3) for t in np.linspace(start + 0.05, end - 0.05, 10)]
        page = Image.fromarray(np.vstack([np.hstack(got[:5]), np.hstack(got[5:])]))
        page.resize((2000, 1422)).save(OUT / f"{a.flight}.jpg", quality=90)
        print(OUT / f"{a.flight}.jpg")
        return 0
    out = OUT / f"{a.flight}{'-quick' if a.quick else ''}.mp4"
    part = out.with_name(out.stem + ".part.mp4")
    pipe = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-crf", "15", "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                             "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    for i in range(int(round((end - start) * FPS))):
        pipe.stdin.write(draw(start + i / FPS, i + 1).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("The video could not be written")
    part.replace(out)
    files = [f"dem/ground/{world.world['site']}.npz", f"textures/{world.world['globe']}"]
    rules = json.loads((ROOT / "data" / "credits.json").read_text())["rules"]
    credits = [next(r["credit"] for r in rules if re.search(r["files"], name)) for name in files]
    out.with_suffix(".txt").write_text(f"{plan['about']}\nSay on screen or in the post: {plan['note_on_screen']}\nCredits:\n" + "\n".join(credits) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
