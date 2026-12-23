"""Launch parallel Blender 5.3 headless Metal workers across frame shards and merge anchors."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def _supports_sharding(template_path: Path) -> bool:
    if not template_path.exists():
        return False
    text = template_path.read_text(encoding="utf-8")
    return ("--frame-start" in text) or ("add_shard_args" in text)


def run_sharded_render(
    template: str,
    spec_path: Path,
    truth_path: Path,
    out_dir: Path,
    jobs: int = 1,
    samples: int = 16,
    lens_mm: float = 30.0,
    force: bool = False,
    manifest_path: Path | None = None,
    blender_bin: str = "blender",
) -> dict[str, float | int]:
    """Run 1 or more concurrent Blender Metal workers and merge screen_anchors.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path if manifest_path is not None else (out_dir / "frame_manifest.json")
    if not m_path.exists():
        m_path = truth_path.parent / "frame_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    n_frames = len(manifest["frames"])
    # Fix 5/6: a manifest camera block carries the bake-resolved effective
    # lens; it wins over the CLI --lens default so sharded workers render
    # with the same projection the bake used. Legacy manifests (no camera
    # block) keep the CLI lens exactly as before.
    _cam_block = manifest.get("camera") or {}
    if _cam_block.get("lens_mm") is not None:
        lens_mm = float(_cam_block["lens_mm"])

    repo_kit = Path(__file__).resolve().parent.parent / "blender_kit"
    if template in ("composable", "scene_runner") or (out_dir / "scene_package.json").exists() or (truth_path.parent / "scene_package.json").exists():
        tpl_path = repo_kit / "scene_runner.py"
    else:
        raise FileNotFoundError(
            f"Legacy v1 template {template!r} was archived in git tag "
            "v1-archive-2026-12-22; use schema_version >= 2 composable actors."
        )
    eff_jobs = max(1, int(jobs))
    if not _supports_sharding(tpl_path) or n_frames < eff_jobs * 2:
        eff_jobs = 1

    # ARCH-01: purge frames_3d once, before any worker launches,
    # when truth/package/manifest/spec/blender_kit changed.
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from blender_kit.render_stamp import (
        compute_render_stamp, ensure_frames_fresh)
    _pkg = out_dir / "scene_package.json"
    if not _pkg.exists():
        _pkg = truth_path.parent / "scene_package.json"
    if ensure_frames_fresh(out_dir / "frames_3d",
                           compute_render_stamp(
                               truth_path=truth_path,
                               package_path=_pkg if _pkg.exists() else None,
                               manifest_path=m_path,
                               spec_path=spec_path)):
        print("frames_3d cache invalidated: render stamp changed")

    # Rig v8 Phase 5 (M1.1): dispatch opt-in Kerr MLX specs directly to GPU raytracer.
    from sim_core.spec_schema import load_spec as _load_spec
    if _load_spec(spec_path).look.kerr_raytracer == "mlx":
        from sim_core.kerr_raytracer_mlx import render_spec_frames
        return render_spec_frames(
            spec_path=spec_path,
            truth_path=truth_path,
            out_dir=out_dir,
            manifest_path=manifest_path,
            force=force,
        )

    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parent.parent)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{pp}" if pp else repo_root

    t0 = time.perf_counter()
    if eff_jobs == 1:
        cmd = [
            blender_bin, "-b", "--python-use-system-env", "--python", str(tpl_path), "--",
            "--spec", str(spec_path), "--truth", str(truth_path), "--out", str(out_dir),
            "--samples", str(int(samples)), "--lens", str(float(lens_mm)),
        ]
        if manifest_path is not None:
            cmd.extend(["--manifest", str(manifest_path)])
        if force:
            cmd.append("--force")
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender render failed (exit {proc.returncode})")
        wall = time.perf_counter() - t0
        return {"jobs": 1, "frames": n_frames, "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, n_frames), 4)}

    # Partition [0, n_frames) into eff_jobs contiguous ranges
    base, rem = divmod(n_frames, eff_jobs)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for k in range(eff_jobs):
        cnt = base + (1 if k < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt

    procs: list[tuple[int, Path, subprocess.Popen[bytes]]] = []
    for k, (fs, fe) in enumerate(ranges):
        shard_anchors = out_dir / f"screen_anchors_shard_{k}.json"
        cmd = [
            blender_bin, "-b", "--python-use-system-env", "--python", str(tpl_path), "--",
            "--spec", str(spec_path), "--truth", str(truth_path), "--out", str(out_dir),
            "--samples", str(int(samples)), "--lens", str(float(lens_mm)),
            "--frame-start", str(fs), "--frame-end", str(fe),
            "--anchors-out", str(shard_anchors),
        ]
        if manifest_path is not None:
            cmd.extend(["--manifest", str(manifest_path)])
        if force:
            cmd.append("--force")
        procs.append((k, shard_anchors, subprocess.Popen(cmd, env=env)))

    failures: list[str] = []
    pending = {k: p for k, _, p in procs}
    try:
        while pending and not failures:
            for k, p in list(pending.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del pending[k]
                if rc != 0:
                    failures.append(f"shard {k} exited with code {rc}")
            if pending and not failures:
                time.sleep(0.1)
    finally:
        # One shard failed (or we were interrupted): the film cannot
        # complete, so stop the siblings instead of burning GPU time.
        for p in pending.values():
            p.terminate()
        for p in pending.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    if failures:
        raise RuntimeError("Sharded Blender render failed: " + "; ".join(failures))

    # Merge shard screen_anchors JSONs in exact frame order
    merged_frames: list[dict] = []
    width, height, fps = int(manifest["width"]), int(manifest["height"]), int(manifest["fps"])
    for _, shard_anchors, _ in procs:
        payload = json.loads(shard_anchors.read_text(encoding="utf-8"))
        width = int(payload.get("width", width))
        height = int(payload.get("height", height))
        fps = int(payload.get("fps", fps))
        merged_frames.extend(payload.get("frames", []))
        shard_anchors.unlink(missing_ok=True)

    merged_frames.sort(key=lambda fr: int(fr["frame"]))
    final_anchors = out_dir / "screen_anchors.json"
    final_anchors.write_text(
        json.dumps(
            {"width": width, "height": height, "fps": fps, "num_frames": len(merged_frames), "frames": merged_frames},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    wall = time.perf_counter() - t0
    return {"jobs": eff_jobs, "frames": n_frames, "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, n_frames), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sharded Blender Metal render.")
    parser.add_argument("--template", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--lens", type=float, default=30.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    stats = run_sharded_render(
        template=args.template,
        spec_path=args.spec,
        truth_path=args.truth,
        out_dir=args.out,
        jobs=args.jobs,
        samples=args.samples,
        lens_mm=args.lens,
        force=args.force,
        manifest_path=args.manifest,
        blender_bin=args.blender,
    )
    print("SHARDED_RENDER_JSON:" + json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
