"""Look at a film before the long render: about a minute instead of fifteen.

    make preflight SLUG=<slug>

Renders ten stills with their text, then measures the things that have failed
full renders before: brightness, slideshow-like motion, file size and text
sitting on a body. Writes out/preflight/stills.png and report.md.

FAIL means the full build would fail too, so fix the shot first. LOOK means a
person or a strong model should check that moment on the stills.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from hud_overlay.composite import IG_CRF, MASTER_PRESET, X264_PARAMS
from hud_overlay.minimal_narrated import minimal_frame_layout, render_minimal_frame
from sim_core.spec_schema import load_spec
from tools.hook_report import _span_frac
from verify.verify_hook_and_loop import GROUP_SPAN_MIN_FRAC, HERO_MIN_PX
from verify.verify_motion import FREEZE_FLOW_THRESHOLD, analyze_motion_frames
from verify.verify_visual_craft import (
    OCCUPANCY_MAX,
    OCCUPANCY_MIN,
    SKY_SPREAD_MIN,
    THUMBNAIL_CONTRAST_MIN,
    scene_occupancy,
    sky_metrics,
    sky_problems,
    thumbnail_metrics,
    under_bright_sky,
)

SCENES = ("kit_scene", "well_grid", "sun_voyage", "galaxy_merger", "star_orbits", "zoom_ladder",
          "torn_star", "repeat_bites", "saturn_rain", "neutron_stars",
          "star_river", "gas_stripping", "far_future", "santa_sled",
          "earth_laps", "ground_flight", "ring_flight", "jupiter_fall", "lava_flight", "storm_flight",
          "trojan_swarms", "cosmic_web",
          "planet_birth")
SIZE_LIMIT_MB = 95.0
SLOW = 2.5                # look closer where movement is under this many times the limit
# The encoder squeezes a big film up to twice, to about 0.6 of this estimate,
# so only a film that would still be too big fails.
SIZE_FAIL_MB = 155.0
SIZE_LOOK_MB = 95.0
CROWDED = 0.70
EMPTY = 0.012  # less lit than this reads as a blank screen
BODY_PX = (12.0, 330.0)  # smaller is a speck, larger is a backdrop


def open_scene(spec: Any, out: Path, width: int, height: int, samples: int, shared: dict
               ) -> tuple[Callable[[float], np.ndarray], Callable[[float], dict]]:
    """(frame at a time, anchors at a time) for any scene drawn by the GPU rig."""
    actor = next((a for a in spec.actors if a.kind in SCENES), None)
    if actor is None:
        raise SystemExit("preflight covers GPU scenes only (" + ", ".join(SCENES)
                         + "). For Blender films use: make preview SLUG=<slug>")
    from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX

    if "rt" not in shared and actor.kind not in (
            "sun_voyage", "galaxy_merger", "planet_birth", "saturn_rain", "neutron_stars",
            "star_river", "gas_stripping", "far_future", "santa_sled",
            "earth_laps", "ground_flight", "ring_flight", "jupiter_fall", "lava_flight", "storm_flight",
          "trojan_swarms", "cosmic_web"):
        big = {"sky_width": 8192, "sky_height": 4096} if actor.kind == "zoom_ladder" else {}
        shared["rt"] = KerrRaytracerMLX(**big)
    rt, fps = shared.get("rt"), float(spec.fps)
    actor = actor.model_copy(update={"samples": min(samples, int(actor.samples))})
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    if actor.kind == "zoom_ladder":
        return _open_ladder(spec, actor, out, width, height, rt, dither)
    if actor.kind == "kit_scene":
        from sim_core.kit_scene_render import KitRenderer
        r = KitRenderer(spec, actor, width, height, rt)
    elif actor.kind == "well_grid":
        from sim_core.well_grid_render import WellGridRenderer
        r = WellGridRenderer(spec, actor, width, height, rt)
    elif actor.kind == "star_orbits":
        from sim_core.star_orbits_render import StarOrbitRenderer
        r = StarOrbitRenderer(spec, actor, width, height, rt)
    elif actor.kind == "torn_star":
        from sim_core.torn_star_render import TornStarRenderer
        r = TornStarRenderer(spec, actor, width, height, rt)
    elif actor.kind == "cosmic_web":
        from sim_core.cosmic_web_render import CosmicWebRenderer
        r = CosmicWebRenderer(spec, actor, width, height)
    elif actor.kind == "far_future":
        from sim_core.far_future_render import FarFutureRenderer
        r = FarFutureRenderer(spec, actor, width, height, out / "galaxy_sim")
    elif actor.kind == "trojan_swarms":
        from sim_core.trojans_render import TrojanRenderer
        r = TrojanRenderer(spec, actor, width, height)
    elif actor.kind == "star_river":
        from sim_core.star_river_render import StarRiverRenderer
        r = StarRiverRenderer(spec, actor, width, height)
    elif actor.kind == "gas_stripping":
        from sim_core.norma_render import NormaRenderer
        r = NormaRenderer(spec, actor, width, height)
    elif actor.kind == "earth_laps":
        from sim_core.earth_laps_render import EarthLapsRenderer
        r = EarthLapsRenderer(spec, actor, width, height)
    elif actor.kind == "ground_flight":
        from sim_core.ground_film import GroundFilmRenderer
        r = GroundFilmRenderer(spec, actor, width, height)
    elif actor.kind == "ring_flight":
        from sim_core.ring_film import RingFilmRenderer
        r = RingFilmRenderer(spec, actor, width, height)
    elif actor.kind == "jupiter_fall":
        from sim_core.jupiter_film import JupiterFilmRenderer
        r = JupiterFilmRenderer(spec, actor, width, height)
    elif actor.kind == "storm_flight":
        from sim_core.storm_film import StormFilmRenderer
        r = StormFilmRenderer(spec, actor, width, height)
    elif actor.kind == "lava_flight":
        from sim_core.lava_film import LavaFilmRenderer
        r = LavaFilmRenderer(spec, actor, width, height)
    elif actor.kind == "saturn_rain":
        from sim_core.saturn_rain_render import SaturnRainRenderer
        r = SaturnRainRenderer(spec, actor, width, height)
    elif actor.kind == "neutron_stars":
        from sim_core.neutron_stars_render import NeutronStarsRenderer
        r = NeutronStarsRenderer(spec, actor, width, height)
    elif actor.kind == "repeat_bites":
        from sim_core.repeat_bites_render import RepeatBitesRenderer
        r = RepeatBitesRenderer(spec, actor, width, height, rt)
    elif actor.kind == "planet_birth":
        from sim_core.planet_birth_render import PlanetBirthRenderer
        r = PlanetBirthRenderer(spec, actor, width, height)
    elif actor.kind == "santa_sled":
        from sim_core.santa_sled_render import SantaRenderer
        r = SantaRenderer(spec, actor, width, height)
    elif actor.kind == "sun_voyage":
        from sim_core.sun_voyage_render import VoyageRenderer
        r = VoyageRenderer(spec, actor, width, height)
    else:
        from sim_core.galaxy_merger_render import MergerRenderer
        r = MergerRenderer(spec, actor, width, height, out / "galaxy_sim")
    return (lambda t: np.array(r.frame(t, float(actor.shutter) / fps, int(t * fps) + 1, dither)),
            r.anchors)


def _open_ladder(spec, actor, out, width, height, rt, dither):
    from sim_core.kerr_raytracer_mlx import iris_exposure
    from sim_core.zoom_ladder_render import LadderRenderer

    truth, fps = np.load(out / "truth_frames.npz"), float(spec.fps)
    keys = ("screen_width_km", "elev_deg", "azim_deg", "uv_x", "uv_y")
    track = {k: np.asarray(truth[f"zoom_{k}"], dtype=np.float64) for k in keys}
    n = len(track["uv_x"])
    lr = LadderRenderer(actor, float(truth["zoom_rg_km"]), width, height, rt)

    def state(x: float):
        x = min(max(x, 0.0), n - 1.0)
        s = {k: float(np.interp(x, np.arange(n), np.log(a) if k == keys[0] else a))
             for k, a in track.items()}
        s[keys[0]] = math.exp(s[keys[0]])
        return s, float(actor.disk_m_per_sec) * x / fps

    at = np.arange(0, n, 6)
    some = np.array([rt.meter(lr.kerr_config(*state(i))) if lr.needs_kerr(state(i)[0]) else 0.0
                     for i in at])
    lit = some > 0.05
    if lit.any():
        some[: int(np.argmax(lit))] = some[int(np.argmax(lit))]
    exposure = iris_exposure(np.interp(np.arange(n), at, some), fps)

    def frame(t: float) -> np.ndarray:
        i = min(int(round(t * fps)), n - 1)
        return np.array(lr.frame(lambda f: state(i + f * float(actor.shutter)),
                                 float(exposure[i]), i + 1, dither))
    return frame, lambda t: lr.anchors(state(t * fps)[0])


def spans(times: list[float], step: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for t in times:
        if out and t - out[-1][1] <= step * 1.5:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b + step) for a, b in out]


def text_hits(spec, truth, summary, anchors, grey, step: float = 0.25) -> list[str]:
    """Moments when a caption or the counter sits on a body."""
    if str(getattr(spec.hud, "format", "")) != "minimal_narrated_v1":
        return ["Text positions are only checked for minimal_narrated_v1 films."]
    hits: dict[tuple[str, str], list[float]] = {}
    # A body still hidden in the dark cannot clash with the text.
    gy, gx = np.mgrid[0:grey.shape[1], 0:grey.shape[2]]
    k = float(spec.resolution[0]) / grey.shape[2]

    def shows(a: dict, t: float) -> bool:
        disc = np.hypot((gx + 0.5) * k - a["u"], (gy + 0.5) * k - a["v"]) < 0.8 * a["r_px"]
        now = grey[min(int(round(t * 2)), len(grey) - 1)]
        return bool(disc.any() and now[disc].mean() > 40.0)

    size, fps = (int(spec.resolution[0]), int(spec.resolution[1])), float(spec.fps)
    for t in np.arange(0.0, float(spec.duration_sec), step):
        layout = minimal_frame_layout(spec, float(t), int(t * fps), truth_summary=summary,
                                      truth_arrays=truth, size=size)
        now = grey[min(int(round(t * 2)), len(grey) - 1)]
        for label, (x0, y0, x1, y1) in layout["boxes"]:
            under = now[int(y0 / k):int(y1 / k) + 1, int(x0 / k):int(x1 / k) + 1]
            if under.size and (under > 110).mean() > 0.12:
                hits.setdefault((label.split(":")[0], "something bright"), []).append(float(t))
            for name, a in anchors(float(t)).items():
                r = float(a["r_px"])
                if not a["in_frame"] or not BODY_PX[0] <= r <= BODY_PX[1]:
                    continue
                dx = max(x0 - a["u"], 0.0, a["u"] - x1)
                dy = max(y0 - a["v"], 0.0, a["v"] - y1)
                if math.hypot(dx, dy) < r and shows(a, float(t)):
                    hits.setdefault((label.split(":")[0], name), []).append(float(t))
    out = []
    for (label, name), times in hits.items():
        out += [f"{'The counter' if label == 'counter' else 'A caption'} sits on {name} "
                f"from {a:.1f} to {b:.1f} s" for a, b in spans(times, step) if b - a >= 0.5]
    return out


def size_mb(frame, spec, clips: int = 9, count: int = 6) -> float:
    """Expected ig.mp4 size, from a few short clips encoded the same way."""
    fps, dur = float(spec.fps), float(spec.duration_sec)
    first, later = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for c in range(clips):
            t0 = (c + 0.5) / clips * dur
            raw = b"".join(frame(t0 + i / fps).tobytes() for i in range(count))
            path = f"{tmp}/{c}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                f"{spec.resolution[0]}x{spec.resolution[1]}", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(IG_CRF), "-preset",
                MASTER_PRESET, "-x264-params", X264_PARAMS, path], input=raw, check=True)
            sizes = [int(v) for v in subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "packet=size", "-of", "csv=p=0",
                path], capture_output=True, text=True, check=True).stdout.replace(",", "").split()]
            first.append(max(sizes))
            later.append((sum(sizes) - max(sizes)) / (len(sizes) - 1))
    n = fps * dur
    return (np.mean(later) * n + np.mean(first) * n / 250.0) / 1024 ** 2


def to_grey(frames: list[np.ndarray]) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(f).convert("L").resize(
        (360, 640), Image.Resampling.BOX)) for f in frames])


def still_moments(small, spec, w: int, h: int) -> dict[float, float]:
    """Movement in each half second, in the freeze gate's own unit (pixels a frame).

    One look per half second. Slow ones get the gate's own measure: the average
    over the half second, here and a quarter second later.
    """
    fps, end = float(spec.fps), float(spec.duration_sec) - 2.0 / float(spec.fps)
    seen: dict[float, float] = {}

    def moved(t: float) -> float:
        t = round(min(max(t, 0.0), end), 4)
        if t not in seen:
            pair = to_grey([small(t), small(t + 2.0 / fps)])
            m = analyze_motion_frames(pair, fps=fps / 2, stride=1, src_width=w, src_height=h,
                                      freeze_window_sec=2.0 / fps)["metrics"]
            seen[t] = float(m["min_window_active_fg_flow"]) / 2.0
        return seen[t]

    out = {float(t): moved(float(t)) for t in np.arange(0.25, end, 0.5)}
    for t in [t for t, v in out.items() if v < SLOW * FREEZE_FLOW_THRESHOLD]:
        for mid in (t, t + 0.25):
            if mid + 0.25 <= end:
                out[mid] = float(np.mean([moved(mid + d) for d in (-0.1875, -0.0625, 0.0625, 0.1875)]))
    return dict(sorted(out.items()))


def tag_blinks(anchors, dur: float, step: float = 0.1) -> list[str]:
    """Name tags that go away and come straight back."""
    from sim_core.kit_tags import blinks

    n = int(dur / step)
    seen: dict[str, np.ndarray] = {}
    for i in range(n):
        for rec in anchors(round(i * step, 4)).values():
            if rec.get("tag"):
                seen.setdefault(rec["tag"]["text"], np.zeros(n))[i] = float(rec.get("label_alpha", 0.0))
    return [f"The name tag \"{name}\" blinks out from {a:.1f} to {b:.1f} s: something gets in its way. "
            "Change its start or end, or the camera."
            for name, alpha in seen.items() for a, b in blinks(alpha, 1.0 / step)]


def with_text(img: np.ndarray, spec, t: float, truth, summary, anchors=None) -> np.ndarray:
    if str(getattr(spec.hud, "format", "")) != "minimal_narrated_v1":
        return img
    base = Image.fromarray(img).convert("RGBA")
    base.alpha_composite(render_minimal_frame(
        spec, t, int(t * float(spec.fps)), truth_summary=summary, truth_arrays=truth,
        anchors_frame={"anchors": anchors} if anchors else None, size=base.size))
    return np.asarray(base.convert("RGB"))


def run(slug: str, out_dir: Path | None = None) -> int:
    t0 = time.perf_counter()
    film = Path("films") / slug
    out = out_dir or film / "out"
    spec = load_spec(film / "spec.yaml")
    if not (out / "truth_frames.npz").exists():
        raise SystemExit(f"bake first: make bake SLUG={slug}")
    with np.load(out / "truth_frames.npz") as z:
        truth = {k: z[k] for k in z.files}
    summary = json.loads((out / "truth_summary.json").read_text(encoding="utf-8"))
    dest = out / "preflight"
    dest.mkdir(parents=True, exist_ok=True)
    dur, fps, shared = float(spec.duration_sec), float(spec.fps), {}
    w, h = int(spec.resolution[0]), int(spec.resolution[1])
    fail, look, good = [], [], []

    # Half size, twice a second: motion, empty moments and the stills.
    small, small_at = open_scene(spec, out, w // 2, h // 2, 3, shared)
    times = np.arange(0.0, dur, 0.5)
    frames = [small(float(t)) for t in times]
    grey = to_grey(frames)
    motion = analyze_motion_frames(grey, fps=2.0, stride=1, src_width=w, src_height=h)
    trial = getattr(spec, "format_trial", None)
    slides = [e for e in motion.get("errors", []) if e.startswith("KEN_BURNS")]
    if slides and not getattr(trial, "near_still", False):
        fail.append("The picture moves like a photo being panned: "
                    + slides[0].split(" explained")[0].split(" ", 1)[1]
                    + ". Swing the camera more there, or let something move.")
    else:
        good.append("Motion: no slideshow-like moments")
    flow = still_moments(small, spec, w, h)
    if getattr(trial, "near_still", False):
        good.append("Movement: a near-still film, not checked for stillness")
    else:
        frozen = spans([t for t, v in flow.items() if v < FREEZE_FLOW_THRESHOLD], 0.5)
        for a, b in frozen:
            low = min(v for t, v in flow.items() if a <= t < b)
            fail.append(f"Almost nothing moves from {a - 0.25:.1f} to {b - 0.25:.1f} s ({low:.2f} "
                        f"pixels a frame, need {FREEZE_FLOW_THRESHOLD:g}). Swing or pull the "
                        "camera faster there, or keep the hero off centre.")
        if not frozen:
            good.append(f"Movement: at least {min(flow.values()):.2f} pixels a frame "
                        f"(need {FREEZE_FLOW_THRESHOLD:g})")
    lit = np.array([scene_occupancy(f) for f in frames])
    for a, b in spans([float(t) for t in times[lit < EMPTY]], 0.5):
        look.append(f"The screen is nearly empty from {a:.1f} to {b:.1f} s")
    sky = under_bright_sky(spec.actors)
    if sky:
        hazy = np.array([v > OCCUPANCY_MAX and sky_metrics(f)["spread"] < SKY_SPREAD_MIN for f, v in zip(frames, lit)])
        for a, b in spans([float(t) for t in times[hazy]], 0.5):
            look.append(f"The picture looks flat and hazy from {a:.1f} to {b:.1f} s")
    else:
        for a, b in spans([float(t) for t in times[lit > CROWDED]], 0.5):
            look.append(f"Very little black is left from {a:.1f} to {b:.1f} s")

    # Full size: what the brightness gate reads, then the encoder.
    full, anchors = open_scene(spec, out, w, h, 8, shared)
    n = int(round(dur * fps))
    first = [a for a in anchors(0.0).values()
             if a.get("in_frame", True) and float(a.get("z_cam", 1.0)) > 0]
    size = 2.0 * max((float(a.get("r_px") or 0.0) for a in first), default=0.0)
    spread = _span_frac(np.array([[a["u"], a["v"]] for a in first]), w, h) if first else 0.0
    if size < HERO_MIN_PX and spread < GROUP_SPAN_MIN_FRAC:
        fail.append(f"The first frame has no clear subject ({size:.0f} pixels wide, need "
                    f"{HERO_MIN_PX:g}). Show one, or have the scene report it in anchors().")
    still = {t: with_text(full(t), spec, t, truth, summary, anchors(t))
             for t in (0.0, (n // 2) / fps)}
    thumb = thumbnail_metrics(still[0.0])
    if thumb["contrast_p98_p50"] < THUMBNAIL_CONTRAST_MIN:
        fail.append("The first frame looks flat at feed size: make its subject brighter")
    for label, v in (("first frame", scene_occupancy(still[0.0])),
                     ("first frame at feed size", thumb["occupancy"]),
                     ("middle frame", scene_occupancy(still[(n // 2) / fps]))):
        text = f"{label}: {v:.0%} of the picture is lit"
        if sky and label == "middle frame" and v > OCCUPANCY_MAX:
            bad = sky_problems(sky_metrics(still[(n // 2) / fps]))
            fail += [f"middle frame, under a bright sky: {p}" for p in bad]
            if not bad:
                good.append("Middle frame: bright sky, with strong light and dark")
        elif not OCCUPANCY_MIN <= v <= OCCUPANCY_MAX:
            fail.append(f"{text} (must be {OCCUPANCY_MIN:.1%} to {OCCUPANCY_MAX:.0%})")
        elif v > OCCUPANCY_MAX - 0.04 or v < OCCUPANCY_MIN + 0.01:
            look.append(f"{text}, close to the limit")
        else:
            good.append(text.capitalize())
    mb = size_mb(full, spec)
    text = f"Instagram copy: roughly {mb:.0f} MB before any extra squeezing"
    if mb > SIZE_FAIL_MB:
        fail.append(f"{text}, too big for the {SIZE_LIMIT_MB:.0f} MB limit. "
                    "Use fewer or softer small stars.")
    else:
        (look if mb > SIZE_LOOK_MB else good).append(
            text + (", so fine detail will soften" if mb > SIZE_LOOK_MB else ""))
    hits = text_hits(spec, truth, summary, anchors, grey)
    look += hits
    look += tag_blinks(small_at, dur)
    if not hits:
        good.append("Text never sits on a body for long")

    # Ten stills with their text, in reading order.
    tiles = []
    for t in np.linspace(0.0, dur - 0.5, 10):
        i = int(round(float(t) * 2))
        img = Image.fromarray(with_text(
            frames[i], spec, i / 2.0, truth, summary, small_at(i / 2.0))).resize(
            (360, 640), Image.Resampling.LANCZOS)
        ImageDraw.Draw(img).text((8, 618), f"{i / 2.0:.1f} s", fill=(255, 220, 90))
        tiles.append(np.asarray(img))
    Image.fromarray(np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])).save(
        dest / "stills.png")
    verdict = "FAIL" if fail else "LOOK" if look else "READY"
    lines = [f"# Preflight: {slug}", "", f"**{verdict}**", ""]
    for title, items in (("Fix before building", fail), ("Check these by eye", look),
                         ("Fine", good)):
        if items:
            lines += [f"## {title}", "", *[f"- {x}" for x in items], ""]
    lines += ["Now open `stills.png` and compare it with an approved film. "
              "Passing here does not mean it looks good."]
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (dest / "report.json").write_text(json.dumps({
        "verdict": verdict, "fail": fail, "look": look, "ig_mb": round(float(mb), 1),
        "sec": round(time.perf_counter() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n{dest / 'stills.png'}  ({time.perf_counter() - t0:.0f} s)")
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    return run(a.slug, a.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
