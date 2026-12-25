"""Read a reference reel's screen grabs: speed, cuts, camera, light, words, and rig gaps.

    python -m tools.reel_reader <reel folder> [<reel folder> ...]

Writes strategy/reel-briefs/<reel>/brief.md and speed.png. That folder is private:
the pictures belong to other creators. Learn the pace and the camera, never copy.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

OUT = Path("strategy/reel-briefs")
ABILITIES = Path(__file__).resolve().parent.parent / "data" / "rig_abilities.json"
WIDTH = 360
DENSE = 0.6      # cuts and camera moves can only be read from grabs this close together


def load(folder: Path):
    found = []
    for p in folder.glob("*.jpg"):
        if m := re.search(r"frame-\d+-t(\d+(?:\.\d+)?)s$", p.stem):
            found.append((float(m[1]), p))
    found.sort()

    def grey(p):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"cannot read {p}")
        return cv2.resize(g, (WIDTH, round(g.shape[0] * WIDTH / g.shape[1])), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(4) as pool:
        return [t for t, _ in found], list(pool.map(grey, [p for _, p in found]))


def camera(a, b, dt: float):
    """(growth per second, slide in widths per second, roll in degrees per second), or None."""
    orb = cv2.ORB_create(1200, fastThreshold=8)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or min(len(ka), len(kb)) < 20:
        return None
    hits = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(hits) < 20:
        return None
    src = np.float32([ka[h.queryIdx].pt for h in hits])
    dst = np.float32([kb[h.trainIdx].pt for h in hits])
    moved = np.hypot(*(dst - src).T) > 0.7          # words and credits stay put: leave them out
    if moved.sum() < 20:
        return (1.0, 0.0, 0.0) if (~moved).sum() >= 40 else None
    src, dst = src[moved], dst[moved]
    m, ok = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.5)
    if m is None or ok.sum() < 15 or ok.mean() < 0.35:
        return None
    grow = float(np.hypot(m[0, 0], m[1, 0]))
    mid = np.array([a.shape[1] / 2, a.shape[0] / 2])
    slide = float(np.hypot(*(m[:, :2] @ mid + m[:, 2] - mid))) / a.shape[1]
    return grow ** (1 / dt), slide / dt, float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))) / dt


def measure(times, pics) -> dict:
    gap = float(np.median(np.diff(times)))
    small = [cv2.resize(p, (180, round(p.shape[0] / 2)), interpolation=cv2.INTER_AREA).astype(np.float32) for p in pics]
    change = np.array([np.abs(b - a).mean() for a, b in zip(small, small[1:])])
    pairs = list(zip(pics, pics[1:], np.diff(times)))
    if gap <= DENSE:
        with ThreadPoolExecutor(4) as pool:
            cam = list(pool.map(lambda p: camera(*p), pairs))
    else:
        cam = [None] * len(pairs)
    cuts = []
    if gap <= DENSE:
        for i, c in enumerate(change):
            near = np.r_[change[max(0, i - 3):i], change[i + 1:i + 4]]
            if cam[i] is None and c > 12 and c > 2.2 * max(float(np.median(near)), 2.0):
                cuts.append(times[i + 1])
    return {"times": times, "gap": gap, "change": change, "cam": cam, "cuts": cuts,
            "dark": np.array([(s < 20).mean() * 100 for s in small])}


def from_motion(m: dict) -> dict:
    """Use motion.json, measured on the whole video by tools/grab_reel.py."""
    halves = m["half_seconds"]
    return {"times": [0.0] + [h["t"] + 0.5 for h in halves], "gap": 0.5, "whole": m,
            "change": np.array([h["pace"] or 0.0 for h in halves]), "cuts": m["cuts"],
            "cam": [None if h["grow"] is None else (h["grow"], h["slide"], h["roll"]) for h in halves],
            "dark": np.array([h["dark"] for h in halves])}


def section(notes: str, start: str) -> str:
    """One top-level bullet of NOTES.md, with the lines under it."""
    m = re.search(rf"^- {start}.*?(?=^- |\Z)", notes, re.M | re.S | re.I)
    return m[0].strip() if m else ""


def words(notes: str) -> list[tuple[float, str]]:
    found = []
    for line in section(notes, "On-screen text").splitlines()[1:]:
        if m := re.match(r"\s*\d+\.\s+(.*)", line):
            t = re.search(r"(\d+(?:\.\d+)?)(?:\s*-\s*\d+(?:\.\d+)?)?\s*s\b", m[1])
            if t:
                found.append((float(t[1]), m[1]))
    return sorted(found)


def rig_check(notes: str, abilities: list[dict]) -> list[tuple[dict, str]]:
    text = "\n".join(section(notes, s) for s in ("On-screen text", "Shot", "Speed"))
    lines = re.split(r"\n\s*|(?<=[.;])\s+", text)
    found = []
    for a in abilities:
        pattern = re.compile(rf"(?<!\bno )\b(?:{'|'.join(a['words'])})(?!\w)", re.I)
        if hit := next((x for x in lines if pattern.search(x)), None):
            found.append((a, hit.strip(" -")))
    return found


def chart(m: dict, path: Path) -> None:
    w, h, left, base = 1000, 260, 50, 220
    im = Image.new("RGB", (w, h), (16, 18, 24))
    d = ImageDraw.Draw(im)
    end, top = m["times"][-1] or 1, max(20.0, float(np.percentile(m["change"], 98)))
    x = lambda t: left + (w - left - 20) * t / end
    for c in m["cuts"]:
        d.line([(x(c), 30), (x(c), base)], fill=(200, 90, 90))
    pts = [(x(t), base - 180 * min(1, v / top)) for t, v in zip(m["times"][1:], m["change"])]
    d.line(pts, fill=(255, 205, 90), width=2)
    for k in range(0, 11):
        d.text((x(end * k / 10) - 8, base + 8), f"{end * k / 10:.0f}s", fill=(190, 195, 205))
    d.text((left, 8), "How much the picture changes. Red lines: likely cuts", fill=(230, 230, 230))
    im.save(path)


def brief(name: str, m: dict, notes: str, abilities: list[dict]) -> str:
    t, change, end = m["times"], m["change"], m["times"][-1]
    dense = m["gap"] <= DENSE
    out = [f"# Reel brief: {name}", "", "Private study notes. Learn the pace and the camera. Never copy words, pictures or claims.", "",
           "## Pace", "", f"- Measured on the whole video: {end:.1f} s at {m['whole']['fps']:g} pictures a second." if m.get("whole")
           else f"- Measured on {len(t)} grabs, one every {m['gap']:.1f} s, over {end:.1f} s. Fast reels need the whole video: see tools/grab_reel.py.",
           f"- Usual change {'a second' if m.get('whole') else 'between grabs'}: {np.median(change):.1f}. Largest: {change.max():.1f} at {t[int(change.argmax()) + 1]:.1f} s."]
    if dense:
        shots = np.diff([t[0], *m["cuts"], end])
        out.append(f"- Likely cuts: {len(m['cuts'])}" + (f", at {', '.join(f'{c:.1f}' for c in m['cuts'])} s. Usual shot: {np.median(shots):.1f} s, longest {shots.max():.1f} s."
                                                       if m["cuts"] else ". None found."))
        if not m.get("whole"):
            out.append("- A flash or a very fast move can look like a cut: check those moments in the pictures.")
    else:
        out.append("- The grabs are too far apart to find cuts or measure the camera. Ask Muse to grab it again with tools/grab_reel.py.")
    first = np.array(t[1:]) <= max(2.0, 2 * m["gap"])
    out.append(f"- Opening against the whole reel: {change[first].mean() / max(np.median(change), 0.1):.1f} times the usual change.")
    out += ["", "## Light", "", f"- Almost black: {np.median(m['dark']):.0f}% of the usual picture, "
            f"{m['dark'][0]:.0f}% of the first, {m['dark'][-1]:.0f}% of the last."]
    if dense:
        read = [c for c in m["cam"] if c]
        out += ["", "## Camera", ""]
        if len(read) < 0.25 * len(m["cam"]):
            out.append(f"- Could be measured in only {len(read)} of {len(m['cam'])} steps, so judge the camera by eye.")
        else:
            g, s, r = (np.array([c[k] for c in read]) for k in range(3))
            out += [f"- Measured in {len(read)} of {len(m['cam'])} steps. Text and credits are left out, but large moving objects can still confuse it.",
                    f"- Moving in: {np.mean(g > 1.03) * 100:.0f}% of those steps. Pulling back: {np.mean(g < 0.97) * 100:.0f}%. Holding size: {np.mean(abs(g - 1) <= 0.03) * 100:.0f}%.",
                    f"- Strongest usual moves (top tenth): size changes by {(np.percentile(np.maximum(g, 1 / g), 90) - 1) * 100:.0f}% a second, "
                    f"slides {np.percentile(s, 90) * 100:.0f}% of the width a second, turns {np.percentile(abs(r), 90):.0f} degrees a second (the camera, or a spinning subject)."]
    w = words(notes)
    out += ["", "## Words on screen (times from Muse's notes)", ""]
    if w:
        waits = np.diff([x for x, _ in w])
        waits = waits[waits > 0]
        out.append(f"- First words at {w[0][0]:.1f} s." + (f" New words about every {np.median(waits):.1f} s." if len(waits) else ""))
        out += [f"- {x:.1f} s: {re.sub(r'\s+', ' ', s)[:110]}" for x, s in w]
    else:
        out.append("- No timed list in the notes.")
    found = rig_check(notes, abilities)
    out += ["", "## Can our rig do this?", "",
            "Found by matching words in Muse's notes, so it can miss things or be wrong. Look at the pictures before you add work.", ""]
    if found:
        out += ["| Seen in the reel | Our rig | Where | From the notes |", "|---|---|---|---|"]
        order = {"no": 0, "partly": 1, "yes": 2}
        for a, line in sorted(found, key=lambda f: order[f[0]["can"]]):
            out.append(f"| {a['name']} | {a['can']} | {a['how']} | {line[:120].replace('|', '/')} |")
    else:
        out.append("- Nothing matched. Compare the pictures with VISUAL-KIT.md yourself.")
    out += ["", "## Decide by eye", "", "- What makes someone stop at the first frame?", "- What is the one idea worth learning?",
            "- Which gap above is real, and which film of ours needs it?", ""]
    return "\n".join(out)


def read_reel(folder: Path, out_root: Path = OUT) -> Path:
    times, pics = load(folder)
    if len(times) < 3:
        raise ValueError(f"{folder.name}: needs at least three timed grabs (frame-001-t0000.5s.jpg)")
    notes = (folder / "NOTES.md").read_text(encoding="utf-8") if (folder / "NOTES.md").exists() else ""
    motion = folder / "motion.json"
    m = from_motion(json.loads(motion.read_text())) if motion.exists() else measure(times, pics)
    out = out_root / folder.name
    out.mkdir(parents=True, exist_ok=True)
    chart(m, out / "speed.png")
    (out / "brief.md").write_text(brief(folder.name, m, notes, json.loads(ABILITIES.read_text())["abilities"]), encoding="utf-8")
    return out / "brief.md"


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    bad = 0
    for arg in sys.argv[1:]:
        try:
            print(read_reel(Path(arg)))
        except ValueError as e:
            bad += 1
            print("Skipped:", e)
    return 1 if bad == len(sys.argv) - 1 else 0


if __name__ == "__main__":
    raise SystemExit(main())
