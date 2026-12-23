"""90-180s franchise compilation assembler (Rig v4 F7.3, Rig v6 Phase 5).

Plans a compilation from 3-4 verified episode masters with 1.2s chapter
bridge cards between episodes, total 90-180s. Dry-run is the default:
it prints the plan, writes the bridge card PNGs beside the output, and
shows the exact ffmpeg command an execute run would use, but it does
not build a score and does not concat.

With execute=True the bridge stills join the concat as 1.2s video
segments in plan order. Episode audio is muted. One continuous score
covers the whole compilation, with sync accents on each episode
climax (episode end minus 2s), mastered to -16 LUFS with a -1.2 dBTP
true-peak ceiling before the AAC mux. Zero Blender cost.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

# Run as a script (make compilation / python tools/build_compilation.py)
# the repo root is not on sys.path, so hud_overlay and audio_kit
# imports fail. Add it; importing as a module is unaffected.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Slugs name bridge-card files (bridge_to_<slug>.png), so they must
# be plain file-safe names: no path separators, no traversal, and
# unique within a compilation or one bridge card overwrites another.
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

BRIDGE_SEC = 1.2
MIN_TOTAL, MAX_TOTAL = 90.0, 180.0
TARGET_LUFS = -16.0
TRUE_PEAK_CEILING_DBTP = -1.2
DEFAULT_FPS = 30
# Dark-space master encode, mirroring hud_overlay.composite
# MASTER_CRF / MASTER_PRESET / X264_PARAMS without importing the
# compositor. Keep in sync (Rig v8 W1.4 / Carbon P0-7); a test pins
# equality with composite.
MASTER_CRF = 19
MASTER_PRESET = "medium"
X264_PARAMS = (
    "aq-mode=3:aq-strength=1.25:psy-rd=1.5,1.00:"
    "deblock=-1,-1:no-dct-decimate=1:trellis=2:subme=8:qcomp=0.70"
)
_ASPECT_SIZE = {"9:16": (1080, 1920), "16:9": (1920, 1080)}


def probe_duration(path: str | Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def plan_compilation(episodes: list[dict], aspect: str = "9:16") -> dict:
    """episodes: [{slug, master, duration_sec, title?}]. Returns the plan.

    Raises ValueError outside 3-4 episodes or 90-180s total. The plan
    total counts the 1.2s bridge segments, and the execute concat
    carries those same segments, so plan and output durations match.
    """
    if not 3 <= len(episodes) <= 4:
        raise ValueError(f"compilation needs 3-4 episodes, got {len(episodes)}")
    if aspect not in _ASPECT_SIZE:
        raise ValueError(f"aspect must be 9:16 or 16:9, got {aspect!r}")
    width, height = _ASPECT_SIZE[aspect]
    segments, t = [], 0.0
    seen_slugs: set[str] = set()
    for i, ep in enumerate(episodes):
        if not isinstance(ep, dict):
            raise ValueError(f"episode {i} must be an object, got {ep!r}")
        slug = ep.get("slug")
        master = ep.get("master")
        if not slug or not master:
            raise ValueError(f"episode {i} needs slug and master, got {ep!r}")
        if not _SLUG_RE.match(str(slug)):
            raise ValueError(
                f"episode slug {slug!r} is not file-safe "
                "(letters, digits, '-' and '_' only; it names the "
                "bridge card file)")
        if slug in seen_slugs:
            raise ValueError(
                f"duplicate episode slug {slug!r}: bridge cards are "
                "named per slug and would overwrite each other")
        seen_slugs.add(slug)
        dur = float(ep.get("duration_sec") or 0.0)
        if not math.isfinite(dur) or dur <= 0:
            raise ValueError(f"episode {slug} has no duration")
        segments.append({"kind": "episode", "slug": slug,
                         "title": str(ep.get("title") or ""),
                         "master": str(master),
                         "start_sec": round(t, 3), "duration_sec": dur,
                         "climax_sec": round(t + max(dur - 2.0, 0.0), 3)})
        t += dur
        if i < len(episodes) - 1:
            segments.append({"kind": "bridge", "duration_sec": BRIDGE_SEC,
                             "start_sec": round(t, 3),
                             "next_slug": episodes[i + 1].get("slug"),
                             "next_title": str(
                                 episodes[i + 1].get("title") or "")})
            t += BRIDGE_SEC
    if not MIN_TOTAL <= t <= MAX_TOTAL:
        raise ValueError(
            f"compilation total {t:.1f}s outside {MIN_TOTAL:.0f}-{MAX_TOTAL:.0f}s")
    total = round(t, 3)
    climaxes = [s["climax_sec"] for s in segments if s["kind"] == "episode"]
    return {"aspect": aspect, "width": width, "height": height,
            "total_sec": total,
            "bridge_sec": BRIDGE_SEC, "segments": segments,
            "climax_timestamps_sec": climaxes,
            "audio": "single continuous -16 LUFS score over climax "
                     "timestamps; episode audio stems muted in concat",
            "score": {"kind": "continuous", "duration_sec": total,
                      "target_lufs": TARGET_LUFS,
                      "true_peak_ceiling_dbtp": TRUE_PEAK_CEILING_DBTP,
                      "climax_timestamps_sec": climaxes,
                      "segment_times_sec": [
                          s["start_sec"] for s in segments
                          if s["kind"] == "episode"],
                      "episode_audio": "muted"}}


def render_bridge_card(next_slug: str, next_title: str = "",
                       size: tuple[int, int] = (1080, 1920)):
    """Bridge card image in the five-card house style (Rig v5).

    Rendered with hud_overlay/five_cards so a compilation bridge has
    the same pill, palette, and safe zone as a single film's cards.
    Returns an opaque PIL RGB image at size: the card layer is
    alpha-composited onto black here, because the execute concat
    encodes yuv420p and an RGBA still would drop alpha without
    compositing (semi-transparent pill pixels would encode at
    their unpremultiplied RGB, brighter than drawn).
    """
    from PIL import Image

    from hud_overlay.five_cards import render_card_image

    title = (next_title or next_slug).strip()
    card = {
        "id": "bridge", "preset": "beat_card",
        "header": f"NEXT: {title.upper()}",
        "rows": [{"label": "Up next", "value": next_slug}],
        "u_start": 0.0, "u_end": 1.0,
    }
    layer = render_card_image(card, {}, size=size)
    background = Image.new("RGB", size, (0, 0, 0))
    background.paste(layer, (0, 0), layer)
    return background


def write_bridge_cards(plan: dict, out_dir: str | Path) -> list[str]:
    """Write one bridge PNG per bridge segment. Returns paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    size = (int(plan.get("width") or 1080), int(plan.get("height") or 1920))
    written = []
    for seg in plan["segments"]:
        if seg["kind"] != "bridge":
            continue
        img = render_bridge_card(seg["next_slug"],
                                 seg.get("next_title") or "", size=size)
        path = out / f"bridge_to_{seg['next_slug']}.png"
        img.convert("RGB").save(path)
        seg["card_path"] = str(path)
        written.append(str(path))
    return written


def ffmpeg_command(plan: dict, out_path: str | Path,
                   score_path: str | Path,
                   fps: int = DEFAULT_FPS) -> list[str]:
    """Pure ffmpeg command construction for the execute concat.

    Inputs are the plan segments in order (episode masters, bridge
    stills looped for exactly their segment duration), then the one
    continuous mastered score last. Each video segment is trimmed to
    its plan duration and normalized to the plan size, fps, SAR, and
    yuv420p, then joined with the concat filter. Episode audio is
    never mapped; the only audio is the score, trimmed and padded
    with apad=whole_dur to the plan total. No file is read or run
    here, so tests can pin the command exactly.
    """
    if int(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    if not score_path:
        raise ValueError("compilation concat needs a continuous score path")
    segments = plan["segments"]
    width = int(plan.get("width") or _ASPECT_SIZE[plan["aspect"]][0])
    height = int(plan.get("height") or _ASPECT_SIZE[plan["aspect"]][1])
    total = float(plan["total_sec"])

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    filters = []
    for i, seg in enumerate(segments):
        dur = float(seg["duration_sec"])
        if not math.isfinite(dur) or dur <= 0:
            raise ValueError(f"segment {i} has no duration")
        if seg["kind"] == "episode":
            if not seg.get("master"):
                raise ValueError(f"episode segment {i} has no master")
            cmd += ["-i", str(seg["master"])]
        elif seg["kind"] == "bridge":
            if not seg.get("card_path"):
                raise ValueError(
                    f"bridge segment {i} has no card_path; "
                    "write_bridge_cards must run before the concat")
            cmd += ["-loop", "1", "-framerate", str(int(fps)),
                    "-t", f"{dur:.3f}", "-i", str(seg["card_path"])]
        else:
            raise ValueError(f"unknown segment kind {seg['kind']!r}")
        filters.append(
            f"[{i}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            # Sky grain before re-encode: masters' dither does not
            # survive a second x264 pass over dark gradients.
            f"setsar=1,fps={int(fps)},noise=alls=5:allf=t,"
            f"format=yuv420p[v{i}]")
    score_idx = len(segments)
    cmd += ["-i", str(score_path)]
    concat_inputs = "".join(f"[v{i}]" for i in range(len(segments)))
    filters.append(f"{concat_inputs}concat=n={len(segments)}:v=1:a=0[vout]")
    filters.append(
        f"[{score_idx}:a]atrim=0:{total:.3f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,apad=whole_dur={total:.3f},"
        f"atrim=0:{total:.3f}[aout]")
    cmd += ["-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-crf", str(MASTER_CRF),
            "-preset", MASTER_PRESET, "-x264-params", X264_PARAMS,
            "-r", str(int(fps)),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-t", f"{total:.3f}",
            str(out_path)]
    return cmd


def build_continuous_score(plan: dict, score_path: str | Path,
                           source_score: str | Path | None = None,
                           key: str = "D_minor", bpm: int = 72,
                           seed: int | None = None) -> dict:
    """Build the one continuous score and master it to -16 LUFS.

    With source_score, that WAV is the continuous score and only the
    mastering pass runs. Without it, a score is generated for the
    full compilation duration with sync accents on the climax
    timestamps and an intensity build across episode starts, then
    mastered. The mastered WAV lands at score_path; the raw generated
    WAV is removed once mastering succeeds. Returns the measured
    loudness of the mastered score. This is the execute seam tests
    mock, so no FluidSynth or loudness ffmpeg runs in unit tests.
    """
    from audio_kit.loudness import master_continuous_score

    out = Path(score_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    score = plan["score"]
    raw_path: Path | None = None
    if source_score is not None:
        src = Path(source_score)
        if not src.exists():
            raise FileNotFoundError(f"continuous score not found: {src}")
    else:
        from audio_kit.score_gen import generate_continuous_score

        raw_path = out.with_suffix(".raw.wav")
        generate_continuous_score(
            raw_path, duration_sec=float(score["duration_sec"]),
            climax_timestamps_sec=list(score["climax_timestamps_sec"]),
            segment_times_sec=list(score["segment_times_sec"]),
            key=key, bpm=int(bpm), seed=seed)
        src = raw_path
    measured = master_continuous_score(
        src, out, target_lufs=TARGET_LUFS,
        true_peak_ceiling_dbtp=TRUE_PEAK_CEILING_DBTP)
    if raw_path is not None:
        raw_path.unlink(missing_ok=True)
    return {"path": str(out), "target_lufs": TARGET_LUFS,
            "integrated_lufs": float(measured.integrated_lufs),
            "lra_lu": float(measured.lra_lu),
            "true_peak_dbtp": float(measured.true_peak_dbtp)}


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"compilation ffmpeg failed ({proc.returncode}): "
            f"{(proc.stderr or '')[-2000:]}")


def verify_compilation(out_path: str | Path, plan: dict) -> dict:
    """Post-encode duration, loudness and banding verification."""
    from audio_kit.loudness import measure_loudness
    from verify.verify_pixel_gate import (
        HARD_BANDING, _frame_gray_native, mach_banding_score)

    out = Path(out_path)
    duration = probe_duration(out)
    total = float(plan["total_sec"])
    if abs(duration - total) > 0.5:
        raise RuntimeError(
            f"compilation duration {duration:.2f}s != plan "
            f"{total:.2f}s")
    loud = measure_loudness(out)
    if abs(float(loud.integrated_lufs) - TARGET_LUFS) > 1.0:
        raise RuntimeError(
            f"compilation loudness {loud.integrated_lufs:.2f} LUFS "
            f"outside {TARGET_LUFS} +/- 1.0")
    if float(loud.true_peak_dbtp) > TRUE_PEAK_CEILING_DBTP + 0.3:
        raise RuntimeError(
            f"compilation true peak {loud.true_peak_dbtp:.2f} dBTP "
            f"above ceiling {TRUE_PEAK_CEILING_DBTP}")
    width = int(plan.get("width") or 1080)
    height = int(plan.get("height") or 1920)
    frame = _frame_gray_native(out, total / 2.0, width, height)
    if frame is None:
        raise RuntimeError("compilation banding frame unreadable")
    band = mach_banding_score(frame)
    if band["score"] is not None and band["score"] > HARD_BANDING:
        raise RuntimeError(
            f"compilation Mach banding {band['score']:.4f} above "
            f"ceiling {HARD_BANDING}")
    return {"duration_sec": duration,
            "integrated_lufs": float(loud.integrated_lufs),
            "true_peak_dbtp": float(loud.true_peak_dbtp),
            "banding": band}


def build(episodes: list[dict], out_path: str | Path, aspect: str = "9:16",
          execute: bool = False, *, fps: int = DEFAULT_FPS,
          score_path: str | Path | None = None,
          score_key: str = "D_minor", score_bpm: int = 72,
          score_seed: int | None = None) -> dict:
    """Plan a compilation; concat only when execute=True.

    Dry-run (the default) writes the bridge cards and records the
    exact ffmpeg command, but builds no score and runs no ffmpeg.
    Execute checks the masters exist first, builds and masters the
    one continuous -16 LUFS score beside the output, then runs the
    recorded command. score_path, when given, is a caller-supplied
    continuous score WAV to master instead of generating one.
    """
    plan = plan_compilation(episodes, aspect)
    out = Path(out_path)
    # Bridge cards are part of the plan build, not a standalone
    # helper (Rig v5 review): render them beside the output and
    # record each path on its segment.
    plan["bridge_cards"] = write_bridge_cards(plan, out.parent / "bridges")
    mastered_score = out.parent / f"{out.stem}.score.wav"
    plan["score_path"] = str(mastered_score)
    plan["score_source"] = str(score_path) if score_path else "generated"
    plan["fps"] = int(fps)
    plan["output"] = str(out)
    plan["ffmpeg_command"] = ffmpeg_command(plan, out, mastered_score,
                                            fps=fps)
    plan["executed"] = False
    if not execute:
        return plan
    missing = [s["master"] for s in plan["segments"]
               if s["kind"] == "episode" and not Path(s["master"]).exists()]
    if score_path and not Path(score_path).exists():
        missing.append(str(score_path))
    if missing:
        raise FileNotFoundError(
            "compilation execute inputs missing: " + ", ".join(missing))
    plan["score_measurement"] = build_continuous_score(
        plan, mastered_score, source_score=score_path,
        key=score_key, bpm=score_bpm, seed=score_seed)
    _run_ffmpeg(plan["ffmpeg_command"])
    plan["verification"] = verify_compilation(out, plan)
    plan["executed"] = True
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", required=True,
                    help="JSON list of {slug, master, duration_sec?, title?}")
    ap.add_argument("--out", default="out/compilation/master.mp4")
    ap.add_argument("--aspect", default="9:16", choices=["9:16", "16:9"])
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)
    ap.add_argument("--score", default=None,
                    help="continuous score WAV to master to -16 LUFS "
                         "instead of generating one (execute only)")
    ap.add_argument("--execute", action="store_true",
                    help="concat episodes and 1.2s bridge cards under "
                         "one continuous -16 LUFS score; default is "
                         "dry-run (plan and bridge cards only)")
    args = ap.parse_args(argv)
    episodes = json.loads(Path(args.episodes).read_text(encoding="utf-8"))
    if not isinstance(episodes, list):
        ap.error("--episodes JSON must be a list of "
                 "{slug, master, duration_sec?, title?} objects")
    for ep in episodes:
        if not ep.get("duration_sec"):
            ep["duration_sec"] = probe_duration(ep["master"])
    plan = build(episodes, args.out, args.aspect, execute=args.execute,
                 fps=args.fps, score_path=args.score)
    print(json.dumps(plan, indent=2))
    if not args.execute:
        print("dry-run: bridge cards written, no score, no concat; "
              "pass --execute to build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
