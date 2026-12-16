"""90-180s franchise compilation assembler (Rig v4 F7.3).

Plans a compilation from 3-4 verified episode masters with 1.2s chapter
bridge cards between episodes, total 90-180s, then (only with --execute)
concatenates with ffmpeg. Dry-run is the default: it prints the plan,
writes the bridge card PNGs beside the output, and does not concat.
Zero Blender cost.

Plan rules: episodes keep their own audio stems in the concat plan; the
plan records climax timestamps (episode end minus 2s) so a single
continuous swell score can be laid over the whole compilation in Edits
instead of chopping unrelated MP4 audio together (plan F7.3).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

BRIDGE_SEC = 1.2
MIN_TOTAL, MAX_TOTAL = 90.0, 180.0


def probe_duration(path: str | Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def plan_compilation(episodes: list[dict], aspect: str = "9:16") -> dict:
    """episodes: [{slug, master, duration_sec}]. Returns the plan dict.

    Raises ValueError outside 3-4 episodes or 90-180s total.
    """
    if not 3 <= len(episodes) <= 4:
        raise ValueError(f"compilation needs 3-4 episodes, got {len(episodes)}")
    if aspect not in ("9:16", "16:9"):
        raise ValueError(f"aspect must be 9:16 or 16:9, got {aspect!r}")
    segments, t = [], 0.0
    for i, ep in enumerate(episodes):
        dur = float(ep["duration_sec"])
        if dur <= 0:
            raise ValueError(f"episode {ep.get('slug')} has no duration")
        segments.append({"kind": "episode", "slug": ep["slug"],
                         "master": str(ep["master"]),
                         "start_sec": round(t, 3), "duration_sec": dur,
                         "climax_sec": round(t + max(dur - 2.0, 0.0), 3)})
        t += dur
        if i < len(episodes) - 1:
            segments.append({"kind": "bridge", "duration_sec": BRIDGE_SEC,
                             "start_sec": round(t, 3),
                             "next_slug": episodes[i + 1]["slug"]})
            t += BRIDGE_SEC
    if not MIN_TOTAL <= t <= MAX_TOTAL:
        raise ValueError(
            f"compilation total {t:.1f}s outside {MIN_TOTAL:.0f}-{MAX_TOTAL:.0f}s")
    return {"aspect": aspect, "total_sec": round(t, 3),
            "bridge_sec": BRIDGE_SEC, "segments": segments,
            "climax_timestamps_sec": [s["climax_sec"] for s in segments
                                      if s["kind"] == "episode"],
            "audio": "single continuous -16 LUFS swell score over climax "
                     "timestamps; episode audio stems muted in concat"}


def render_bridge_card(next_slug: str, next_title: str = "",
                       size: tuple[int, int] = (1080, 1920)):
    """Bridge card image in the five-card house style (Rig v5).

    Rendered with hud_overlay/five_cards so a compilation bridge has
    the same pill, palette, and safe zone as a single film's cards.
    Returns a PIL RGBA image at size.
    """
    from hud_overlay.five_cards import render_card_image

    title = (next_title or next_slug).strip()
    card = {
        "id": "bridge", "preset": "beat_card",
        "header": f"NEXT: {title.upper()}",
        "rows": [{"label": "Up next", "value": next_slug}],
        "u_start": 0.0, "u_end": 1.0,
    }
    return render_card_image(card, {}, size=size)


def write_bridge_cards(plan: dict, out_dir: str | Path) -> list[str]:
    """Write one bridge PNG per bridge segment. Returns paths."""
    from pathlib import Path as _P

    out = _P(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for seg in plan["segments"]:
        if seg["kind"] != "bridge":
            continue
        img = render_bridge_card(seg["next_slug"])
        path = out / f"bridge_to_{seg['next_slug']}.png"
        img.convert("RGBA").save(path)
        seg["card_path"] = str(path)
        written.append(str(path))
    return written


def ffmpeg_command(plan: dict, out_path: str | Path):
    """Concat-demuxer command for episode masters (bridges are title
    cards rendered by the caller; dry-run lists them in the plan)."""
    masters = [s["master"] for s in plan["segments"] if s["kind"] == "episode"]
    list_file = str(Path(out_path).with_suffix(".concat.txt"))
    scale = "1080:1920" if plan["aspect"] == "9:16" else "1920:1080"
    return ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
            "-vf", f"scale={scale}:force_original_aspect_ratio=decrease,"
                   f"pad={scale}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264", "-c:a", "aac", str(out_path)], masters, list_file


def build(episodes: list[dict], out_path: str | Path, aspect: str = "9:16",
          execute: bool = False) -> dict:
    plan = plan_compilation(episodes, aspect)
    # Bridge cards are part of the plan build, not a standalone
    # helper (Rig v5 review): render them beside the output and
    # record each path on its segment.
    bridge_dir = Path(out_path).parent / "bridges"
    plan["bridge_cards"] = write_bridge_cards(plan, bridge_dir)
    cmd, masters, list_file = ffmpeg_command(plan, out_path)
    plan["ffmpeg_command"] = cmd
    plan["executed"] = False
    if execute:
        # The concat list holds episode masters only; executing now
        # would ship a compilation without its bridge segments while
        # the plan total counts them. Fail loud until bridge stills
        # join the concat (deferred execute path, RIG-V5.md).
        raise RuntimeError(
            "compilation --execute is deferred: bridge card segments "
            "are not in the ffmpeg concat yet, so executing would "
            "drop them silently. Plan and bridge cards are written; "
            "assemble in Edits or land the bridge concat first.")
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", required=True,
                    help="JSON list of {slug, master, duration_sec?}")
    ap.add_argument("--out", default="out/compilation/master.mp4")
    ap.add_argument("--aspect", default="9:16", choices=["9:16", "16:9"])
    ap.add_argument("--execute", action="store_true",
                    help="deferred: fails loud until bridge segments join the concat")
    args = ap.parse_args(argv)
    episodes = json.loads(Path(args.episodes).read_text(encoding="utf-8"))
    for ep in episodes:
        if not ep.get("duration_sec"):
            ep["duration_sec"] = probe_duration(ep["master"])
    plan = build(episodes, args.out, args.aspect, execute=args.execute)
    print(json.dumps(plan, indent=2))
    if not args.execute:
        print("dry-run: bridge cards written, no concat; "
              "pass --execute to build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
