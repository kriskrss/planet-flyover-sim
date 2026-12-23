#!/usr/bin/env python3
"""Build the deterministic 8192x4096 HYG v4.4 equirectangular starfield EXR sky.

Usage:
  PATH="/opt/homebrew/bin:$PATH" .venv/bin/python tools/build_starfield_exr.py
  PATH="/opt/homebrew/bin:$PATH" blender -b --python-use-system-env --python tools/build_starfield_exr.py -- --force
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_kit.starfield_sky import (
    STARFIELD_EXR_HEIGHT,
    STARFIELD_EXR_WIDTH,
    STARFIELD_MAG_LIMIT,
    build_hyg_starfield_array,
    default_hyg_csv_path,
    default_starfield_exr_path,
    resolve_starfield_exr,
    starfield_meta_path,
    write_starfield_exr_bpy,
)


def _find_blender() -> str:
    found = shutil.which("blender")
    if found:
        return found
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.exists():
        return str(mac_app)
    raise FileNotFoundError(
        "Blender executable not found on PATH or at /Applications/Blender.app/Contents/MacOS/Blender"
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cached 8K HYG v4.4 equirectangular starfield EXR via Blender."
    )
    parser.add_argument("--hyg", type=Path, default=default_hyg_csv_path(), help="Path to hyg_v44.csv.gz")
    parser.add_argument("--out", type=Path, default=default_starfield_exr_path(), help="Output EXR path")
    parser.add_argument("--width", type=int, default=STARFIELD_EXR_WIDTH, help="Equirectangular width")
    parser.add_argument("--height", type=int, default=STARFIELD_EXR_HEIGHT, help="Equirectangular height")
    parser.add_argument("--mag-limit", type=float, default=STARFIELD_MAG_LIMIT, help="Visual magnitude cutoff")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cached EXR is fresh")
    return parser.parse_args(argv)


def main() -> int:
    raw_argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = _parse_args(raw_argv)

    if not args.force and args.width == STARFIELD_EXR_WIDTH and args.height == STARFIELD_EXR_HEIGHT and abs(args.mag_limit - STARFIELD_MAG_LIMIT) < 1e-6:
        try:
            existing = resolve_starfield_exr(args.out, hyg_path=args.hyg, check_freshness=True)
            meta_p = starfield_meta_path(existing)
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            print(f"Fresh HYG starfield EXR already cached: {existing} ({existing.stat().st_size} bytes, stars={meta.get('star_count', '?')})")
            return 0
        except (FileNotFoundError, RuntimeError):
            pass

    try:
        import bpy  # noqa: F401
        in_blender = True
    except ImportError:
        in_blender = False

    if not in_blender:
        blender_bin = _find_blender()
        cmd = [
            blender_bin,
            "-b",
            "--python-exit-code",
            "1",
            "--python-use-system-env",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--hyg",
            str(args.hyg),
            "--out",
            str(args.out),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--mag-limit",
            str(args.mag_limit),
        ]
        if args.force:
            cmd.append("--force")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.run(cmd, env=env, check=False)
        return int(proc.returncode)

    img, meta = build_hyg_starfield_array(
        args.hyg,
        width=int(args.width),
        height=int(args.height),
        mag_limit=float(args.mag_limit),
    )
    out_path = write_starfield_exr_bpy(img, args.out, meta=meta)
    meta_out = json.loads(starfield_meta_path(out_path).read_text(encoding="utf-8"))
    print(
        f"Built HYG starfield EXR: {out_path} "
        f"({meta_out['width']}x{meta_out['height']}, "
        f"{meta_out['exr_bytes']} bytes, "
        f"mag_limit={meta_out['mag_limit']}, "
        f"stars={meta_out['star_count']}, "
        f"sha256={meta_out['exr_sha256']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
