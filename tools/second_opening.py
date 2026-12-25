"""A second opening for a finished film, without drawing the rest again.

    bash tools/with_chip.sh .venv/bin/python -m tools.second_opening <slug> --stills   look first
    bash tools/with_chip.sh .venv/bin/python -m tools.second_opening <slug>            make it

films/<slug>/opening-b.yaml says what is different:

    why: What we want to learn
    keep_from: 3.5          # the first camera point of the film that stays
    keyframes:              # these replace every camera point before keep_from
    - {t_sec: 0.0, target: Home, dist: 0.3, elev_deg: 30, azim_deg: 350, screen_uv: [0.5, 0.6]}
    question: "Only if the first words change"

Change the camera or the question, not both, or we can't tell which one worked.
Only the opening is drawn. The rest is copied from the approved film, bit for bit.
The film itself, its settings and its approval are never touched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from hud_overlay.composite import (
    IG_CRF, MASTER_PRESET, X264_PARAMS, _base_float, _grade_from_spec, _spec_dither_amplitude,
    composite_layers_float, tpdf_dither_rgb24)
from hud_overlay.minimal_narrated import render_minimal_frame, resolve_minimal_schedule
from sim_core.spec_schema import load_spec
from tools.preflight import SCENES, open_scene

SIZE_MAX_MB = 95
SEAM_MAX = 3.0  # mean difference, of 255, between the two films where they meet
ALLOWED = {"why", "keep_from", "keyframes", "question"}


def second_spec(spec: Any, plan: dict) -> Any:
    """The film's settings with the new opening."""
    extra = set(plan) - ALLOWED
    if extra:
        raise SystemExit(f"opening-b.yaml has unknown lines: {', '.join(sorted(extra))}")
    if bool(plan.get("keyframes")) == bool(plan.get("question")):
        raise SystemExit("Change the camera or the question: exactly one of them, so we learn which one worked")
    kind = next((a.kind for a in spec.actors if a.kind in SCENES), None)
    if kind is None or str(spec.hud.format) != "minimal_narrated_v1":
        raise SystemExit("This works only for films drawn on the GPU rig with the short text style")
    data = spec.model_dump(mode="json", exclude_unset=True)
    if plan.get("question"):
        data["hook_opening"]["question"] = plan["question"]
    else:
        if kind == "zoom_ladder":
            raise SystemExit("The zoom ladder's camera is worked out earlier, so only its question can change")
        keep, old = float(plan["keep_from"]), data["camera"]["keyframes"]
        new = plan["keyframes"]
        if not any(abs(k["t_sec"] - keep) < 1e-6 for k in old):
            raise SystemExit(f"keep_from must be the time of one of the film's camera points: {[k['t_sec'] for k in old]}")
        if new[0]["t_sec"] != 0 or new[-1]["t_sec"] >= keep:
            raise SystemExit("The new camera points must start at 0 and end before keep_from")
        data["camera"]["keyframes"] = [*new, *(k for k in old if k["t_sec"] >= keep - 1e-6)]
    return type(spec).model_validate(data)


def meeting_frame(a: Any, b: Any) -> int:
    """First frame from which both films are the same: camera path and words."""
    from blender_kit.camera_rigs import ContinuousOrbitRig, _eval_pchip

    n, fps = round(a.duration_sec * a.fps), float(a.fps)
    ra, rb = (ContinuousOrbitRig.from_spec_camera(s.camera) for s in (a, b))

    def state(r, t):
        return (*r.evaluate_spherical(t), r.evaluate_fov_x_deg(t), _eval_pchip(r._t, r._suv_u, r._d_suv_u, t),
                _eval_pchip(r._t, r._suv_v, r._d_suv_v, t), _eval_pchip(r._t, r._roll, r._d_roll, t))

    last = -1
    for i in range(n):
        x, y = np.array(state(ra, i / fps)), np.array(state(rb, i / fps))
        x[2] = x[2] + 360 * round((y[2] - x[2]) / 360)
        if np.abs(x - y).max() > 1e-7:
            last = i
    if a.hook_opening.question != b.hook_opening.question:
        ends = min(k.u_start for k in b.hud.minimal_beats) * a.duration_sec
        last = max(last, round(ends * fps))
    # one more frame, because the shutter of the last changed frame is still open
    return last + 2


def dress(spec: Any, out: Path, anchors: list[dict]):
    """Puts the words on a drawn frame exactly as the build does."""
    summary = json.loads((out / "truth_summary.json").read_text())
    with np.load(out / "truth_frames.npz") as z:
        truth = {k: z[k] for k in z.files if z[k].ndim >= 1 and z[k].shape[0] > 1 and z[k].dtype.kind in "fiu"}
    size = (int(spec.resolution[0]), int(spec.resolution[1]))
    schedule = resolve_minimal_schedule(spec, beats_payload=None, duration_sec=float(spec.duration_sec))
    grade, amp = _grade_from_spec(spec), _spec_dither_amplitude(spec)
    vignette = float(getattr(spec.look, "vignette_composite_strength", 0.0) or 0.0)

    def one(base: np.ndarray, i: int) -> np.ndarray:
        layer = render_minimal_frame(spec, i / float(spec.fps), i, truth_summary=summary, truth_arrays=truth,
                                     anchors_frame=anchors[i] if i < len(anchors) else None, schedule=schedule, size=size)
        return tpdf_dither_rgb24(composite_layers_float(base, [layer], vignette_strength=vignette, grade=grade),
                                 seed=i, amplitude_lsb=amp)
    return one


def decode(video: Path, start: int, count: int, fps: float, size=(1080, 1920)) -> np.ndarray:
    w, h = size
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, start - 0.5) / fps:.6f}", "-i", str(video), "-frames:v", str(count),
                          "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def splice(first: Path, film: Path, at: float, out: Path) -> None:
    """The new first part, then the film from its keyframe at `at`, copied without encoding."""
    rest, listing = out.with_name("rest.ts"), out.with_name("join.txt")
    head = out.with_name("first.ts")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(first), "-c", "copy", "-bsf:v", "h264_mp4toannexb", str(head)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{at + 0.001:.6f}", "-i", str(film), "-map", "0:v", "-c", "copy",
                    "-bsf:v", "h264_mp4toannexb", str(rest)], check=True)
    listing.write_text(f"file '{head.name}'\nfile '{rest.name}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    for p in (rest, head, listing):
        p.unlink()


def picture_md5(video: Path) -> list[str]:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v", "-f", "framemd5", "-"],
                       capture_output=True, text=True, check=True)
    return [x.rsplit(",", 1)[1].strip() for x in r.stdout.splitlines() if x and x[0] != "#"]


def keyframes(video: Path) -> list[float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-skip_frame", "nokey", "-show_entries",
                        "frame=pts_time", "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return [float(x.strip(",")) for x in r.stdout.split()]


def side_by_side(a: list[np.ndarray], b: list[np.ndarray], path: Path) -> None:
    rows = [np.hstack([np.asarray(Image.fromarray(f).resize((270, 480), Image.LANCZOS)) for f in r]) for r in (a, b)]
    Image.fromarray(np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 128, np.uint8), rows[1]])).save(path, quality=92)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug")
    ap.add_argument("--stills", action="store_true", help="only draw eight small pictures")
    a = ap.parse_args()
    film = Path("films") / a.slug
    src, plan_file = film / "out", film / "opening-b.yaml"
    master, posted = src / "master.mp4", src / f"{a.slug}-for-muse.mp4"
    for need in (plan_file, master, posted):
        if not need.exists():
            raise SystemExit(f"Missing {need}")
    plan = yaml.safe_load(plan_file.read_text())
    spec = load_spec(film / "spec.yaml")
    new, fps = second_spec(spec, plan), float(spec.fps)
    meet = meeting_frame(spec, new)
    out = src / "opening-b"
    out.mkdir(exist_ok=True)
    times = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.5, round((meet - 1) / fps, 2)]
    shown = [decode(master, round(t * fps), 1, fps)[0] for t in times]
    if a.stills:
        size = (540, 960)
        frame, anchors = open_scene(new, src, *size, 6, {})
        small = []
        for t in times:
            words = dress(new, src, [])
            base = np.asarray(Image.fromarray(frame(t)).resize((1080, 1920), Image.LANCZOS), np.float32) / 255
            small.append(words(base, round(t * fps)))
        side_by_side(shown, small, out / "stills.jpg")
        print(f"The two films are the same from {meet / fps:.2f} s.\n{out / 'stills.jpg'}  (top: now, bottom: new)")
        return 0

    joins = [k for k in keyframes(posted) if round(k * fps) >= meet]
    total = round(spec.duration_sec * fps)
    end = round(joins[0] * fps) if joins else total
    print(f"Drawing {meet} of {total} frames. Same film from {meet / fps:.2f} s.", flush=True)
    from sim_core.kerr_raytracer_mlx import render_spec_frames
    new_spec, part = out / "spec.yaml", out / "frame_manifest.json"
    new_spec.write_text(yaml.safe_dump(new.model_dump(mode="json", exclude_unset=True), sort_keys=False, allow_unicode=True))
    manifest = json.loads((src / "frame_manifest.json").read_text())
    manifest["frames"] = manifest["frames"][:meet + 1]  # one extra, to compare where the films meet
    part.write_text(json.dumps(manifest))
    render_spec_frames(new_spec, src / "truth_frames.npz", out, manifest_path=part, force=True)
    anchors = json.loads((out / "screen_anchors.json").read_text())["frames"]
    words = dress(new, src, anchors)
    w, h = (int(v) for v in spec.resolution)
    drawn = lambda i: words(_base_float(out / "frames_3d" / f"frame_{i:04d}.png", w, h), i)

    old = decode(master, meet, 1, fps)[0]
    seam = float(np.abs(drawn(meet).astype(np.float32) - old).mean())
    if seam > SEAM_MAX:
        raise SystemExit(f"The two films don't match where they meet (difference {seam:.1f} of 255). Nothing was made.")
    rough, first, final = out / "rough.mkv", out / "first.mp4", out / f"{a.slug}-opening-b-for-muse.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                            "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", str(rough)], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, meet, 24):
            for picture in pool.map(drawn, range(i, min(i + 24, meet))):
                enc.stdin.write(picture.tobytes())
    for i in range(meet, end, 30):  # the short bridge to the film's next keyframe
        enc.stdin.write(decode(master, i, min(30, end - i), fps).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("Could not save the new opening")
    for crf in range(IG_CRF, IG_CRF + 5):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(rough), "-sws_flags", "accurate_rnd+full_chroma_int",
                        "-sws_dither", "ed", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", str(crf),
                        "-preset", MASTER_PRESET, "-x264-params", X264_PARAMS, "-video_track_timescale", "15360", str(first)], check=True)
        if joins:
            splice(first, posted, end / fps, final)
        else:
            shutil.copyfile(first, final)
        if final.stat().st_size <= SIZE_MAX_MB * 1048576:
            break
    else:
        raise SystemExit(f"The film stays over {SIZE_MAX_MB} MB with this opening")
    rough.unlink()
    first.unlink()
    was, now = picture_md5(posted), picture_md5(final)
    if len(now) != total or was[end:] != now[end:]:
        final.unlink()
        raise SystemExit("The joined film is not the same after the opening. Nothing was made.")
    side_by_side(shown, [drawn(round(t * fps)) for t in times], out / "compare.jpg")
    for p in (out / "frames_3d").glob("frame_*.png"):
        p.unlink()
    (out / "frames_3d").rmdir()
    from tools.watch_check import frame_stats, read_grey
    pace = []
    for v in (posted, final):
        s = frame_stats(*read_grey(v))
        pace.append(100 * float(s["move"][1:round(fps / 2) + 1].mean()) / float(np.median(s["move"][1:])))
    (out / "OPENING-B.md").write_text("\n".join([
        f"# Second opening: {spec.packaging.title}", "", f"- What we want to learn: {plan.get('why', 'not written down')}",
        f"- Video, no sound: `{final.resolve()}`", f"- Different until {meet / fps:.1f} s. From {end / fps:.1f} s it is the approved film, bit for bit.",
        f"- Movement in the first half second, against the film's normal: {pace[0]:.0f}% now, {pace[1]:.0f}% with the new opening.",
        "- Music, credits, words and length stay the same.", "- Needs its own approval before it is posted.", ""]))
    print((out / "OPENING-B.md").read_text() + f"Seam difference {seam:.2f} of 255")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
