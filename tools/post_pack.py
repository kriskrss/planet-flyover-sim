"""Everything Muse needs to post a finished film, in out/post-pack/.

    make postpack SLUG=<slug>
    python tools/post_pack.py <slug> --rig <another rig folder> --to <folder>

Finds the credits by drawing a few small frames and noting every data file the scene
really opens, so a needed credit can't be forgotten. Also gathers the music moments,
a caption draft and cover pictures. It never changes the film.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CREDITS = Path(__file__).resolve().parent.parent / "data" / "credits.json"
PROBE = r"""
import os, sys
from pathlib import Path
root, seen = Path.cwd().resolve(), set()
def watch(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.path.abspath(os.fsdecode(args[0])))
    for base in (root, *DATA_HOMES):
        if path.is_relative_to(base):
            name = path.relative_to(base).as_posix()
            if name.startswith("films/") and (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                raise PermissionError("post_pack only reads finished films: " + name)
            seen.add(name)
DATA_HOMES = [(root / "data").resolve().parent]
sys.addaudithook(watch)
from sim_core.spec_schema import load_spec
from tools.preflight import open_scene
slug = sys.argv[1]
spec = load_spec(Path("films") / slug / "spec.yaml")
frame, _ = open_scene(spec, Path("films") / slug / "out", 270, 480, 1, {})
end = float(spec.duration_sec)
for k in range(8):
    frame(end * (k + 0.5) / 8)
Path(sys.argv[2]).write_text("\n".join(sorted(n for n in seen if n.startswith("data/") or "hyg" in n)))
"""


def files_used(rig: Path, slug: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        answer = Path(tmp) / "files.txt"
        r = subprocess.run([sys.executable, "-B", "-c", PROBE, slug, str(answer)], cwd=rig,
                           env={**os.environ, "PYTHONPATH": str(rig)}, capture_output=True, text=True)
        if r.returncode or not answer.exists():
            raise SystemExit(f"Could not draw {slug} to find its credits:\n{r.stderr.strip()[-900:]}")
        return answer.read_text().split("\n") if answer.read_text() else []


def credits_for(files: list[str], rules: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """(credits we must give, credits that are good manners, files nobody has a rule for)."""
    must, thanks, unknown = [], [], []
    for f in files:
        rule = next((r for r in rules if re.search(r["files"], f)), None)
        if rule is None:
            unknown.append(f)
        elif rule["need"] != "none":
            where = must if rule["need"] == "must" else thanks
            if rule["credit"] not in where:
                where.append(rule["credit"])
    return must, thanks, unknown


def missing(credits: list[str], notes: str) -> list[str]:
    flat = re.sub(r"\s+", " ", notes).lower()
    return [c for c in credits if c.lower() not in flat]


def music_rows(notes: str) -> list[str]:
    part = re.search(r"^## Music.*?(?=^## |\Z)", notes, re.M | re.S)
    return [x for x in part[0].splitlines() if x.startswith("|")] if part else []


def caption(spec: dict, must: list[str], thanks: list[str]) -> str:
    hook = spec.get("hook_opening") or {}
    ask = " ".join((hook.get("question") or spec["packaging"]["title"]).split())
    lines = [" ".join(b["text"].split()) for b in (spec.get("hud") or {}).get("minimal_beats") or []]
    facts = [x if x[-1:] in ".!?" else x + "." for x in lines]
    return "\n".join([ask, "", " ".join(facts), "", "A simulation. Sizes, light and colours are changed so you can see it.",
                      "", *must, *thanks]) + "\n"


def covers(video: Path, out: Path, start: float, end: float) -> list[tuple[str, float]]:
    """The three strongest pictures between two times, at least three seconds apart and not alike."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step, scored, i = max(1, round(fps / 2)), [], 0
    while cap.grab():
        if i % step == 0 and i < n - 2:
            g = cv2.cvtColor(cv2.resize(cap.retrieve()[1], (135, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
            mid, lit = g[30:210], (g[30:210, :, 2] > 60).mean()
            small_v = cv2.resize(mid[..., 2], (9, 12), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            scored.append((mid[..., 2].std() + 0.25 * (mid[..., 1] * (mid[..., 2] > 60)).mean() - 60 * max(0, lit - 0.6), i, small_v))
        i += 1
    picked = []
    for _, k, look in sorted(scored, key=lambda x: -x[0]):
        if start < k / fps < end and all(abs(k - p) >= 3 * fps and np.corrcoef(look, q)[0, 1] < 0.93 for p, q in picked):
            picked.append((k, look))
        if len(picked) == 3:
            break
    found, small = [], []
    for j, (k, _) in enumerate(picked):
        name = f"cover-{j + 1}.jpg"
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if ok:
            cv2.imwrite(str(out / name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            h, w = im.shape[:2]
            top = (h - w * 4 // 3) // 2
            small.append(cv2.resize(im[top:h - top], (270, 360), interpolation=cv2.INTER_AREA))
            found.append((name, k / fps))
    if small:
        cv2.imwrite(str(out / "covers-in-the-grid.jpg"), np.hstack(small), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug")
    ap.add_argument("--rig", type=Path, default=Path.cwd(), help="rig folder that made the film")
    ap.add_argument("--to", type=Path, help="write the pack here instead of the film's out folder")
    ap.add_argument("--credits-only", action="store_true", help="print the credits and write nothing")
    a = ap.parse_args()
    import yaml

    rig = a.rig.resolve()
    film = rig / "films" / a.slug
    video, notes_file = film / "out" / f"{a.slug}-for-muse.mp4", film / "out" / "MUSE-EDIT-NOTES.md"
    if not (film / "spec.yaml").is_file():
        raise SystemExit(f"No film at {film}")
    notes = notes_file.read_text(encoding="utf-8") if notes_file.exists() else ""
    files = files_used(rig, a.slug)
    must, thanks, unknown = credits_for(files, json.loads(CREDITS.read_text())["rules"])
    forgot = missing(must, notes)
    print(f"{a.slug}\n  must credit: {must or 'nothing'}\n  thanks: {thanks or 'nothing'}")
    if forgot:
        print(f"  NOT IN THE NOTES YET: {forgot}")
    if unknown:
        print(f"  NO CREDIT RULE, check data/SOURCES.md: {unknown}")
    if a.credits_only:
        return 1 if unknown else 0
    if not video.is_file():
        raise SystemExit(f"No {video.name}: run make handoff first")
    spec = yaml.safe_load((film / "spec.yaml").read_text())
    out = a.to.resolve() / a.slug if a.to else film / "out" / "post-pack"
    out.mkdir(parents=True, exist_ok=True)
    reveal = (spec.get("hook_opening") or {}).get("reveal_u")
    beats = (spec.get("hud") or {}).get("minimal_beats") or []
    first = min((b["u_start"] for b in beats), default=0.12) * spec["duration_sec"]
    # never give the answer away on the cover
    pictures = covers(video, out, first, (reveal or 1.0) * spec["duration_sec"])
    (out / "caption-draft.txt").write_text(caption(spec, must, thanks), encoding="utf-8")
    rows = music_rows(notes)
    text = [f"# Post pack: {spec['packaging']['title']}", "", f"- Video: `{video}`", f"- Notes: `{notes_file}`",
            f"- Length: {spec['duration_sec']:g} s", "", "## Credits", ""]
    text += [f"- **Must be in the post:** {c}" for c in must] or ["- Nothing has to be credited."]
    text += [f"- Good manners: {c}" for c in thanks]
    text += [f"- **Stop and ask Claude:** no credit rule for `{f}`" for f in unknown]
    text += ["", "## Music moments", ""]
    if reveal:
        text.append(f"- The answer appears at {reveal * spec['duration_sec']:.1f} s.")
    text += ["", *rows] if rows else ["- No music table in the notes."]
    text += ["", "## Cover pictures", "", "`covers-in-the-grid.jpg` shows them as small as on the profile page. None gives the answer away. Text near the top edge is cut off there.", ""]
    text += [f"- `{name}`, from {t:.1f} s" for name, t in pictures]
    text += ["", "## Caption draft", "", "In `caption-draft.txt`, made only from words already in the film. Make it sound human, keep every fact and credit.", ""]
    (out / "POST-PACK.md").write_text("\n".join(text), encoding="utf-8")
    print(f"  {out / 'POST-PACK.md'}")
    return 1 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
