"""Rig v7 Phase 2 generation hybrid pipeline.

The rig owns 3D structure and motion. Generation restyles only the
wordless 3D pass. ``hud_overlay`` composites crisp cards and live
counters afterward, and ``upload_pack.json`` sets the AI label on.

Stages (Makefile ``hybrid-base`` / ``hybrid-restyle`` /
``hybrid-ingest`` / ``hybrid-build``):

1. ``base``: encode wordless ``out/base_3d.mp4`` from
   ``out/frames_3d/`` (never ``frames_comp/``: no text, cards, or
   pins), optionally guide-boost faint translucent structure, and
   export ``out/subject_masks.npz`` from ``screen_anchors.json``.
2. ``restyle``: write the shot-only prompt. ``flow_pack`` writes a
   sanctioned Flow Shot-Pack (no browser scraping) for manual Flow
   export. ``veo_api`` checks the budget ledger and writes a
   request pack; it never spends from the CLI. A Python caller may
   inject an executor, and only then is the ledger debited.
3. ``ingest``: normalize Flow ``exports/*.mp4`` into
   ``out/frames_restyled/`` at exact size, fps, and frame count.
4. ``build``: Neptune Guard + envelope + lobe verification, feathered
   anchor-restore matte where a protected anchor fails, re-verify,
   then composite cards after restyle and compile upload_pack.json
   with ``instagram_ai_label: true``.

No stage posts anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

STYLE_MATERIALS = {
    "relativistic_plasma": (
        "glowing accretion plasma, lensed photon ring, hot gas strands"),
    "volumetric_gas": (
        "volumetric ionized gas, soft synchrotron glow, filament ribs"),
    "planetary_cinema": (
        "textured planetary surfaces, atmosphere rims, moon swarms"),
}
NEGATIVE_PROMPT = (
    "No text, no letters, no numbers, no captions, no watermark, "
    "no logo, no extra bodies, no extra planets, no camera cut, "
    "no scene change.")
DEFAULT_LEDGER = Path("budget_ledger.json")


class HybridError(RuntimeError):
    pass


def parse_hybrid(spec: dict) -> dict:
    """Validate the spec hybrid block through the typed schema."""
    from sim_core.spec_schema import HybridSpec

    return HybridSpec.model_validate(spec.get("hybrid") or {}).model_dump()


def require_enabled(spec: dict) -> dict:
    hybrid = parse_hybrid(spec)
    if not hybrid["enabled"]:
        raise HybridError(
            "hybrid.enabled is false in spec.yaml; this film is "
            "rig_only and has no restyle stage")
    return hybrid


def prompt(spec: dict) -> str:
    """Shot-only physical texture prompt, one motion verb."""
    hybrid = parse_hybrid(spec)
    materials = STYLE_MATERIALS[hybrid["style_preset"]]
    protected = hybrid["protected_anchors"]
    keep = ""
    if protected:
        keep = (" Keep every named body visible and distinct: "
                + ", ".join(protected) + ".")
    return (
        f"Restyle this wordless simulation shot as {materials}. "
        "Preserve the exact geometry, camera move, timing, and body "
        f"positions; the subject drifts exactly as rendered.{keep} "
        "Photoreal surface texture and volumetric light only. "
        + NEGATIVE_PROMPT)


def negative_prompt(spec: dict | None = None) -> str:
    return NEGATIVE_PROMPT


def load_spec_dict(film_dir: Path) -> dict:
    spec_path = Path(film_dir) / "spec.yaml"
    if not spec_path.exists():
        raise HybridError(f"no spec.yaml in {film_dir}")
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    if not isinstance(spec, dict):
        raise HybridError(f"{spec_path} did not parse to a mapping")
    return spec


def frame_paths(directory: Path) -> list[Path]:
    return [p for p in sorted(Path(directory).glob("frame_*.png"))
            if re.fullmatch(r"frame_\d+", p.stem)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HybridError(
            f"command failed: {' '.join(cmd)}\n{proc.stderr[-2000:]}")


# ---------------------------------------------------------------- masks

def export_subject_masks(anchors_path: Path, out_npz: Path) -> dict:
    """screen_anchors.json -> subject_masks.npz (x_px, y_px, r_px).

    Arrays are (frames, names); absent or out-of-frame anchors carry
    NaN position and in_frame False, never a guessed position.
    """
    payload = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    names = sorted({name for fr in frames
                    for name in (fr.get("anchors") or {})})
    x = np.full((len(frames), len(names)), np.nan)
    y = np.full_like(x, np.nan)
    r = np.full_like(x, np.nan)
    in_frame = np.zeros((len(frames), len(names)), dtype=bool)
    for i, fr in enumerate(frames):
        for j, name in enumerate(names):
            entry = (fr.get("anchors") or {}).get(name)
            if not entry:
                continue
            x[i, j] = float(entry["u"])
            y[i, j] = float(entry["v"])
            if entry.get("r_px") is not None:
                r[i, j] = float(entry["r_px"])
            in_frame[i, j] = bool(entry.get("in_frame", True))
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz, names=np.array(names), x_px=x, y_px=y, r_px=r,
        in_frame=in_frame,
        width=np.int64(payload.get("width", 0)),
        height=np.int64(payload.get("height", 0)),
        fps=np.int64(payload.get("fps", 0)))
    return {"names": names, "frames": len(frames),
            "path": str(out_npz)}


# ---------------------------------------------------------------- base

def guide_boost_frame(frame: np.ndarray,
                      occupancy_target: float = 0.12) -> np.ndarray:
    """Lift faint translucent structure above the luma-10 floor.

    Only pixels already carrying signal (luma 3..64) are lifted, by
    a gamma curve; true black stays black. Applied only when lit
    occupancy is under target, so a healthy base is untouched. This
    gives a restyle model interior signal on Fermi-style shells
    instead of a 1.5 percent outline; it invents no new area beyond
    pixels the rig already drew faintly.
    """
    arr = np.asarray(frame)
    luma = arr[..., :3].astype(float).max(axis=2) if arr.ndim == 3 \
        else arr.astype(float)
    if float((luma > 10).mean()) >= occupancy_target:
        return arr.astype(np.uint8)
    f = arr.astype(float) / 255.0
    boosted = np.where(f > 2.0 / 255.0, np.power(f, 0.55), f)
    return np.clip(np.round(boosted * 255.0), 0, 255).astype(np.uint8)


def export_wordless_base(film_dir: Path, *, frames_dir: Path | None = None,
                         anchors_path: Path | None = None,
                         fps: int | None = None,
                         guide_boost: bool | None = None) -> dict:
    """Encode out/base_3d.mp4 from wordless frames_3d + masks."""
    film_dir = Path(film_dir)
    spec = load_spec_dict(film_dir)
    hybrid = require_enabled(spec)
    out = film_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    src = Path(frames_dir) if frames_dir else out / "frames_3d"
    if src.name == "frames_comp":
        raise HybridError(
            "frames_comp carries HUD cards; the hybrid base must be "
            "the wordless frames_3d pass")
    frames = frame_paths(src)
    if not frames:
        raise HybridError(
            f"no frame_*.png in {src}; render the 3D pass first "
            "(make build renders frames_3d before compositing)")
    boost = hybrid["guide_boost"] if guide_boost is None else guide_boost
    encode_dir = src
    boosted = 0
    if boost:
        encode_dir = out / "frames_hybrid_base"
        encode_dir.mkdir(parents=True, exist_ok=True)
        for png in frames:
            with Image.open(png) as img:
                arr = np.asarray(img.convert("RGB"))
            lifted = guide_boost_frame(arr)
            if not np.array_equal(lifted, arr):
                boosted += 1
            Image.fromarray(lifted).save(encode_dir / png.name)
    fps = int(fps or spec.get("fps") or 30)
    base_mp4 = out / "base_3d.mp4"
    pattern = str(encode_dir / "frame_%04d.png")
    first_idx = int(re.search(r"(\d+)", frames[0].stem).group(1))
    _run(["ffmpeg", "-y", "-framerate", str(fps),
          "-start_number", str(first_idx), "-i", pattern,
          "-frames:v", str(len(frames)),
          "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
          "-an", str(base_mp4)])
    # First/last keyframes lock generator start and end (plan risk 1).
    shutil.copyfile(frames[0], out / "keyframe_first.png")
    shutil.copyfile(frames[-1], out / "keyframe_last.png")
    anchors = Path(anchors_path) if anchors_path else \
        out / "screen_anchors.json"
    masks = None
    if anchors.exists():
        masks = export_subject_masks(anchors, out / "subject_masks.npz")
    record = {
        "slug": spec.get("slug") or film_dir.name,
        "stage": "base",
        "wordless": True,
        "source_frames": str(src),
        "frames": len(frames),
        "fps": fps,
        "guide_boost": bool(boost),
        "guide_boosted_frames": boosted,
        "base_3d": str(base_mp4),
        "base_3d_sha256": _sha256(base_mp4),
        "subject_masks": masks,
        "hybrid": hybrid,
        "instagram_ai_label": True,
    }
    (out / "hybrid_pack.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# ---------------------------------------------------------------- flow

def write_flow_pack(film_dir: Path) -> dict:
    """Sanctioned Flow Shot-Pack: upload base, export, drop in exports/."""
    film_dir = Path(film_dir)
    spec = load_spec_dict(film_dir)
    hybrid = require_enabled(spec)
    if hybrid["transport"] != "flow_pack":
        raise HybridError("hybrid.transport is not flow_pack")
    out = film_dir / "out"
    base_mp4 = out / "base_3d.mp4"
    if not base_mp4.exists():
        raise HybridError("out/base_3d.mp4 missing; run hybrid-base first")
    pack = out / "flow_pack"
    (pack / "exports").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_mp4, pack / "base_3d.mp4")
    for name in ("keyframe_first.png", "keyframe_last.png",
                 "subject_masks.npz"):
        if (out / name).exists():
            shutil.copyfile(out / name, pack / name)
    (pack / "prompt.txt").write_text(prompt(spec) + "\n", encoding="utf-8")
    (pack / "negative_prompt.txt").write_text(
        NEGATIVE_PROMPT + "\n", encoding="utf-8")
    manifest = {
        "slug": spec.get("slug") or film_dir.name,
        "transport": "flow_pack",
        "style_preset": hybrid["style_preset"],
        "protected_anchors": hybrid["protected_anchors"],
        "prompt": prompt(spec),
        "negative_prompt": NEGATIVE_PROMPT,
        "instructions": [
            "Upload base_3d.mp4 to Flow as the shot input.",
            "Set first frame keyframe_first.png and last frame "
            "keyframe_last.png when the tool accepts keyframes.",
            "Paste prompt.txt; keep duration and 9:16 framing.",
            "Export the restyled clip into exports/ in this pack.",
            "Run make hybrid-ingest, then make hybrid-build.",
        ],
        "files": {},
    }
    for path in sorted(pack.iterdir()):
        if path.is_file():
            manifest["files"][path.name] = _sha256(path)
    (pack / "shot_pack.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pack / "exports" / "README.txt").write_text(
        "Drop the Flow export mp4 here, then run hybrid-ingest.\n",
        encoding="utf-8")
    zip_path = out / "flow_pack.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(pack.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(out))
    manifest["pack_dir"] = str(pack)
    manifest["pack_zip"] = str(zip_path)
    return manifest


def flow_ingest(film_dir: Path, *, exports_dir: Path | None = None,
                width: int | None = None, height: int | None = None,
                fps: int | None = None,
                expected_count: int | None = None) -> dict:
    """Normalize Flow exports into out/frames_restyled/ exactly."""
    film_dir = Path(film_dir)
    spec = load_spec_dict(film_dir)
    require_enabled(spec)
    out = film_dir / "out"
    exports = Path(exports_dir) if exports_dir else \
        out / "flow_pack" / "exports"
    clips = sorted(exports.glob("*.mp4"))
    if not clips:
        raise HybridError(
            f"no export mp4 in {exports}; finish the Flow export first")
    res = spec.get("resolution") or [1080, 1920]
    width = int(width or res[0])
    height = int(height or res[1])
    fps = int(fps or spec.get("fps") or 30)
    if expected_count is None:
        expected_count = int(round(
            float(spec.get("duration_sec") or 0) * fps)) or None
    restyled = out / "frames_restyled"
    restyled.mkdir(parents=True, exist_ok=True)
    for stale in frame_paths(restyled):
        stale.unlink()
    # Scale to cover, center-crop, lock fps; tpad clones the last
    # frame and -frames:v trims, so count is exact either way.
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
          f"crop={width}:{height},fps={fps},"
          f"tpad=stop_mode=clone:stop_duration=10")
    inputs: list[str] = []
    for clip in clips:
        inputs += ["-i", str(clip)]
    if len(clips) == 1:
        filt = f"[0:v]{vf}[v]"
    else:
        joined = "".join(f"[{i}:v]" for i in range(len(clips)))
        filt = (f"{joined}concat=n={len(clips)}:v=1:a=0[c];"
                f"[c]{vf}[v]")
    cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", filt,
           "-map", "[v]", "-an", "-start_number", "0"]
    if expected_count:
        cmd += ["-frames:v", str(expected_count)]
    cmd.append(str(restyled / "frame_%04d.png"))
    _run(cmd)
    frames = frame_paths(restyled)
    if expected_count and len(frames) != expected_count:
        raise HybridError(
            f"ingest produced {len(frames)} frames, "
            f"expected {expected_count}")
    record = {
        "slug": spec.get("slug") or film_dir.name,
        "stage": "ingest",
        "clips": [str(c) for c in clips],
        "frames_restyled": str(restyled),
        "frames": len(frames),
        "width": width, "height": height, "fps": fps,
    }
    (out / "hybrid_ingest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# ---------------------------------------------------------------- veo

def load_ledger(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"budget_credits": 0.0, "spent_credits": 0.0,
                "entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("budget_credits", 0.0)
    data.setdefault("spent_credits", 0.0)
    data.setdefault("entries", [])
    return data


def check_veo_budget(spec: dict, ledger_path: Path) -> dict:
    """Hard credit check. Reads only; never debits, never calls."""
    hybrid = require_enabled(spec)
    if hybrid["transport"] != "veo_api":
        raise HybridError("hybrid.transport is not veo_api")
    ledger = load_ledger(ledger_path)
    per_clip = float(hybrid["veo_credits_per_clip"])
    run_budget = float(hybrid["veo_credit_budget"])
    remaining_ledger = float(ledger["budget_credits"]) - \
        float(ledger["spent_credits"])
    allowed = min(run_budget, remaining_ledger)
    result = {
        "per_clip_credits": per_clip,
        "run_budget_credits": run_budget,
        "ledger_budget_credits": float(ledger["budget_credits"]),
        "ledger_spent_credits": float(ledger["spent_credits"]),
        "ledger_remaining_credits": remaining_ledger,
        "affordable": per_clip <= allowed,
    }
    if not result["affordable"]:
        raise HybridError(
            f"Veo budget check failed: clip costs {per_clip} credits, "
            f"allowed {allowed} (run budget {run_budget}, ledger "
            f"remaining {remaining_ledger}); no call made")
    return result


def debit_ledger(ledger_path: Path, *, slug: str, credits: float,
                 status: str) -> dict:
    """Record a completed Veo spend. Only an executor path calls this."""
    ledger_path = Path(ledger_path)
    lock = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        ledger = load_ledger(ledger_path)
        if float(ledger["spent_credits"]) + credits > \
                float(ledger["budget_credits"]):
            raise HybridError("ledger debit would exceed budget_credits")
        ledger["spent_credits"] = float(ledger["spent_credits"]) + credits
        ledger["entries"].append({
            "slug": slug, "credits": credits, "status": status,
            "ts": int(time.time())})
        tmp = ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ledger, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(ledger_path)
        return ledger
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def veo_request_pack(film_dir: Path, *, ledger_path: Path | None = None,
                     executor=None) -> dict:
    """Budget-check and pack a Veo request. No spend without executor.

    The CLI passes no executor, so ``hybrid-restyle`` on a veo_api
    film only proves the budget and writes the request. A caller
    that injects ``executor(request) -> Path`` owns the actual API
    call; the ledger is debited only after it returns a clip.
    """
    film_dir = Path(film_dir)
    spec = load_spec_dict(film_dir)
    hybrid = require_enabled(spec)
    out = film_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(ledger_path) if ledger_path else \
        out / DEFAULT_LEDGER
    budget = check_veo_budget(spec, ledger_path)
    request = {
        "slug": spec.get("slug") or film_dir.name,
        "transport": "veo_api",
        "style_preset": hybrid["style_preset"],
        "prompt": prompt(spec),
        "negative_prompt": NEGATIVE_PROMPT,
        "base_3d": str(out / "base_3d.mp4"),
        "budget": budget,
        "status": "awaiting_execution_no_spend",
    }
    if executor is not None:
        clip = executor(request)
        debit_ledger(ledger_path, slug=request["slug"],
                     credits=budget["per_clip_credits"],
                     status="executed")
        request["status"] = "executed"
        request["clip"] = str(clip)
    (out / "veo_request.json").write_text(
        json.dumps(request, indent=2) + "\n", encoding="utf-8")
    return request


# ---------------------------------------------------------------- build

def _restore_failed_anchors(film_dir: Path, hybrid: dict,
                            report: dict) -> list[str]:
    """Blend rig globes back where Neptune Guard failed. Returns names."""
    from verify.verify_hybrid_restyle import (
        anchors_for_frame, restore_anchor_matte)

    out = film_dir / "out"
    anchors_path = out / "screen_anchors.json"
    if not anchors_path.exists() or hybrid["anchor_restore_alpha"] <= 0:
        return []
    payload = json.loads(anchors_path.read_text(encoding="utf-8"))
    failed = {name for name, vals in
              report["metrics"].get("anchor_contrast", {}).items()
              if vals and min(vals) < hybrid["anchor_contrast_min"]}
    if not failed:
        return []
    base_frames = frame_paths(out / "frames_3d")
    restyled_frames = frame_paths(out / "frames_restyled")
    for idx, (base_png, restyled_png) in enumerate(
            zip(base_frames, restyled_frames)):
        anchors = [a for a in anchors_for_frame(
            payload, idx, hybrid["protected_anchors"])
            if a["name"] in failed]
        if not anchors:
            continue
        with Image.open(base_png) as img:
            base = np.asarray(img.convert("RGB"))
        with Image.open(restyled_png) as img:
            restyled = np.asarray(img.convert("RGB"))
        fixed = restore_anchor_matte(
            base, restyled, anchors,
            alpha=hybrid["anchor_restore_alpha"])
        Image.fromarray(fixed).save(restyled_png)
    return sorted(failed)


def build_hybrid(film_dir: Path, *, skip_composite: bool = False,
                 sample_every: int = 15) -> dict:
    """Verify restyle, restore anchors if needed, composite cards after."""
    from verify.verify_hybrid_restyle import check_sequence

    film_dir = Path(film_dir)
    spec = load_spec_dict(film_dir)
    hybrid = require_enabled(spec)
    out = film_dir / "out"
    res = spec.get("resolution") or [1080, 1920]
    fps = int(spec.get("fps") or 30)
    expected = int(round(float(spec.get("duration_sec") or 0) * fps)) or None
    anchors_path = out / "screen_anchors.json"
    payload = json.loads(anchors_path.read_text(encoding="utf-8")) \
        if anchors_path.exists() else None

    def verify() -> dict:
        return check_sequence(
            out / "frames_3d", out / "frames_restyled",
            anchors_payload=payload,
            protected_anchors=hybrid["protected_anchors"] or None,
            expected_size=(int(res[0]), int(res[1])),
            expected_count=expected,
            anchor_contrast_min=hybrid["anchor_contrast_min"],
            correlation_min=hybrid["envelope_correlation_min"],
            lobe_occupancy_min=hybrid["lobe_occupancy_min"],
            sample_every=sample_every)

    report = verify()
    restored: list[str] = []
    if not report["passed"]:
        restored = _restore_failed_anchors(film_dir, hybrid, report)
        if restored:
            report = verify()
    from tools.gate_results import HYBRID_SCHEMA, sha256_file

    record = {
        "schema": HYBRID_SCHEMA,
        "slug": spec.get("slug") or film_dir.name,
        "stage": "build",
        "hybrid": hybrid,
        "restored_anchors": restored,
        "verification": report,
        "instagram_ai_label": True,
        "generation_route": "hybrid_restyle",
        # Bound to the spec now; master_sha256 is set only after the
        # composite below writes the master this restyle went into.
        # A skip_composite build leaves it null, so compile_pack can
        # never treat an uncomposited restyle (or a stale master
        # from an earlier build) as verified for publish.
        "spec_sha256": sha256_file(film_dir / "spec.yaml"),
        "master_sha256": None,
    }
    (out / "hybrid_report.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n",
        encoding="utf-8")
    if not report["passed"]:
        raise HybridError(
            "hybrid verification failed; cards not composited. "
            + "; ".join(report["errors"][:6]))
    if not skip_composite:
        # Cards after restyle: composite reads frames_restyled as
        # its base, never the other way round.
        missing = [name for name in
                   ("truth_frames.npz", "screen_anchors.json",
                    "score.wav") if not (out / name).exists()]
        if missing:
            raise HybridError(
                f"cannot composite cards after restyle; missing "
                f"{missing} in {out}")
        _run([sys.executable, "-m", "hud_overlay.composite",
              "--spec", str(film_dir / "spec.yaml"),
              "--truth", str(out / "truth_frames.npz"),
              "--anchors", str(out / "screen_anchors.json"),
              "--audio", str(out / "score.wav"),
              "--base-frames", str(out / "frames_restyled"),
              "--out", str(out)])
        record["composite"] = "cards_after_restyle"
        record["master_sha256"] = sha256_file(out / "master.mp4")
        record["spec_sha256"] = sha256_file(film_dir / "spec.yaml")
    # Write the bound report before compiling the pack so
    # compile_pack validates this exact report; the pack is then
    # embedded and the report rewritten with hashes unchanged.
    # Publish still needs make verify: the composite changed the
    # master, so any earlier gate_results record is stale by hash.
    (out / "hybrid_report.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n",
        encoding="utf-8")
    from tools.gate_record import write_gate_record

    record["upload_pack"] = write_gate_record(film_dir)
    (out / "hybrid_report.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n",
        encoding="utf-8")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",
                    choices=["base", "restyle", "ingest", "build"])
    ap.add_argument("film", type=Path)
    ap.add_argument("--ledger", type=Path, default=None,
                    help="Veo budget_ledger.json (veo_api only)")
    ap.add_argument("--exports", type=Path, default=None,
                    help="Flow exports dir (ingest only)")
    ap.add_argument("--skip-composite", action="store_true",
                    help="build: verify + upload pack, no card composite")
    args = ap.parse_args(argv)
    try:
        if args.command == "base":
            record = export_wordless_base(args.film)
        elif args.command == "restyle":
            spec = load_spec_dict(args.film)
            hybrid = require_enabled(spec)
            if hybrid["transport"] == "flow_pack":
                record = write_flow_pack(args.film)
            else:
                record = veo_request_pack(args.film,
                                          ledger_path=args.ledger)
        elif args.command == "ingest":
            record = flow_ingest(args.film, exports_dir=args.exports)
        else:
            record = build_hybrid(args.film,
                                  skip_composite=args.skip_composite)
    except HybridError as exc:
        print(f"hybrid {args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
