"""Frame-0 / mid-film visual craft gate + golden stills (Rig v6 Phase 1).

Carbon plan 2.4 item 3. Two checks that need no bake truth:

1. Scene occupancy: share of non-HUD pixels with luma > 10/255 at
   frame 0 and mid-film must sit inside 4.5%..58%. Below the floor
   is the empty-speck render (99% black space proofs); above the
   ceiling is an opaque-shell blowout. HUD card boxes are excluded
   when the caller passes them.
2. Golden reference stills: approved 270x480 frame_0000 / frame_mid
   PNGs under tests/golden_frames/<slug>/ plus metrics.json. A later
   preview or master frame, downscaled to 270x480 gray, must hold
   SSIM >= 0.88 against its golden. Goldens are created on the Mac
   from approved masters (--update-golden) and reviewed in git;
   this module never writes a golden unless asked. Missing goldens
   report as a warning, not a failure: infra lands before the Mac
   proof stills exist.

Shading/bloom richness helpers (surface std inside a hero disc,
halo excess just outside it) are pure functions for callers that
have anchor geometry; they are not gated here because this module
has no anchor input. Wiring into make preview / make verify is a
follow-up once Mac proof goldens exist, so existing masters do not
all fail occupancy before the Phase 1 re-shoots land.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

OCCUPANCY_MIN = 0.045
OCCUPANCY_MAX = 0.58
OCCUPANCY_LUMA = 10  # luma > 10/255 counts as scene, per Carbon 2.4
GOLDEN_SIZE = (270, 480)  # (width, height)
GOLDEN_SSIM_MIN = 0.88
GOLDEN_MAX_BYTES_EACH = 30 * 1024
GOLDEN_MAX_BYTES_TOTAL = 900 * 1024
GOLDEN_NAMES = ("frame_0000", "frame_mid")
DEFAULT_GOLDEN_ROOT = Path(__file__).resolve().parent.parent / "tests" / "golden_frames"


def _as_luma(frame) -> np.ndarray:
    """PIL image, path, or array to uint8 gray HxW."""
    if isinstance(frame, (str, Path)):
        with Image.open(frame) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("L"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., :3].astype(float)
        arr = arr @ np.array([0.2126, 0.7152, 0.0722])
        if arr.max() <= 1.0:
            arr = arr * 255.0
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.dtype != np.uint8:
        arr = arr.astype(float)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return arr


def scene_occupancy(frame, exclude_boxes=()) -> float:
    """Share of non-excluded pixels with luma > 10/255."""
    luma = _as_luma(frame)
    keep = np.ones(luma.shape, dtype=bool)
    h, w = luma.shape
    for box in exclude_boxes or ():
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(w, box[2])), int(min(h, box[3]))
        if x1 > x0 and y1 > y0:
            keep[y0:y1, x0:x1] = False
    if not keep.any():
        return 0.0
    return float((luma[keep] > OCCUPANCY_LUMA).mean())


def surface_std(frame, center_xy, r_px) -> float:
    """Luma std inside a hero disc, in [0, 1] units.

    Carbon floor for non-emissive observatory_physical heroes:
    > 0.045. A flat unlit fill scores near 0.
    """
    luma = _as_luma(frame).astype(float) / 255.0
    h, w = luma.shape
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2 <= float(r_px) ** 2
    if disc.sum() < 16:
        return 0.0
    return float(luma[disc].std())


def halo_excess(frame, center_xy, r_px) -> float:
    """Mean luma in the 1.05r..1.6r annulus minus far background.

    Carbon floor for emissive stars / active black holes: >= 0.03,
    verifying a real compositor glow halo instead of a hard disc.
    Background is the frame median outside 2.5r.
    """
    luma = _as_luma(frame).astype(float) / 255.0
    h, w = luma.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2)
    annulus = (dist >= 1.05 * r_px) & (dist <= 1.6 * r_px)
    far = dist > 2.5 * r_px
    if annulus.sum() < 16 or far.sum() < 16:
        return 0.0
    return float(luma[annulus].mean() - np.median(luma[far]))


def golden_still(frame) -> Image.Image:
    """Frame downscaled to the 270x480 golden gray still."""
    luma = _as_luma(frame)
    img = Image.fromarray(luma, mode="L")
    if img.size != GOLDEN_SIZE:
        img = img.resize(GOLDEN_SIZE, Image.Resampling.LANCZOS)
    return img


def ssim_gray(a, b) -> float:
    """Global SSIM between two gray frames at golden size."""
    from verify.verify_pixel_gate import _ssim

    ga = np.asarray(golden_still(a), dtype=float) / 255.0
    gb = np.asarray(golden_still(b), dtype=float) / 255.0
    return float(_ssim(ga, gb))


def golden_dir_for(slug: str, root: Path | str | None = None) -> Path:
    return Path(root or DEFAULT_GOLDEN_ROOT) / slug


def update_golden(slug: str, frame_0, frame_mid,
                  root: Path | str | None = None,
                  exclude_boxes_0=(), exclude_boxes_mid=()) -> dict:
    """Write golden stills + metrics.json for a slug. Explicit only.

    Run on the Mac from an approved master/preview, then review the
    stills in git before committing. Returns the metrics dict.
    """
    out = golden_dir_for(slug, root)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"slug": slug, "size": list(GOLDEN_SIZE), "frames": {}}
    for name, frame, boxes in (
            ("frame_0000", frame_0, exclude_boxes_0),
            ("frame_mid", frame_mid, exclude_boxes_mid)):
        path = out / f"{name}.png"
        golden_still(frame).save(path, format="PNG", optimize=True)
        metrics["frames"][name] = {
            "occupancy": round(scene_occupancy(frame, boxes), 4),
            "bytes": path.stat().st_size,
        }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def golden_budget(root: Path | str | None = None) -> dict:
    """Golden stills size budget: <30 KB each, <900 KB total."""
    base = Path(root or DEFAULT_GOLDEN_ROOT)
    files = sorted(base.rglob("*.png")) if base.is_dir() else []
    sizes = {str(p.relative_to(base)): p.stat().st_size for p in files}
    oversized = {k: v for k, v in sizes.items()
                 if v > GOLDEN_MAX_BYTES_EACH}
    total = sum(sizes.values())
    return {"files": sizes, "total_bytes": total,
            "oversized": oversized,
            "within_budget": not oversized
            and total <= GOLDEN_MAX_BYTES_TOTAL}


def check_visual_craft(frame_0, frame_mid, slug: str | None = None,
                       golden_root: Path | str | None = None,
                       exclude_boxes_0=(), exclude_boxes_mid=(),
                       occupancy_bounds=(OCCUPANCY_MIN, OCCUPANCY_MAX),
                       ssim_min: float = GOLDEN_SSIM_MIN) -> dict:
    """Occupancy + golden SSIM report for frame 0 and mid-film.

    Returns {passed, errors, warnings, metrics}. Occupancy outside
    bounds and golden SSIM below floor are errors. Missing goldens
    are a warning (Mac proof stills not created yet), never a
    silent pass: metrics say golden_status per frame.
    """
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {"frames": {}}
    lo, hi = occupancy_bounds
    for name, frame, boxes in (
            ("frame_0000", frame_0, exclude_boxes_0),
            ("frame_mid", frame_mid, exclude_boxes_mid)):
        occ = scene_occupancy(frame, boxes)
        row = {"occupancy": round(occ, 4), "golden_status": "not_checked",
               "ssim": None}
        if not (lo <= occ <= hi):
            errors.append(
                f"{name} scene occupancy {occ:.1%} outside "
                f"{lo:.1%}..{hi:.0%} (empty speck or opaque blowout)")
        if slug:
            golden = golden_dir_for(slug, golden_root) / f"{name}.png"
            if golden.is_file():
                row["golden_status"] = "compared"
                row["ssim"] = round(ssim_gray(frame, golden), 4)
                if row["ssim"] < ssim_min:
                    errors.append(
                        f"{name} SSIM {row['ssim']:.3f} below golden "
                        f"floor {ssim_min} ({golden}); re-approve the "
                        "look with --update-golden or fix the render")
            else:
                row["golden_status"] = "missing"
                warnings.append(
                    f"{name} golden still missing ({golden}); create "
                    "it on the Mac from an approved master with "
                    "--update-golden and review it in git")
        metrics["frames"][name] = row
    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frame_0", type=Path, help="frame 0 image (preview_comp or extracted master frame)")
    ap.add_argument("frame_mid", type=Path, help="mid-film image")
    ap.add_argument("--slug", default=None, help="film slug for golden stills")
    ap.add_argument("--golden-root", type=Path, default=None)
    ap.add_argument("--update-golden", action="store_true",
                    help="write golden stills from these frames (Mac, approved look only)")
    args = ap.parse_args(argv)
    if args.update_golden:
        if not args.slug:
            ap.error("--update-golden needs --slug")
        metrics = update_golden(args.slug, args.frame_0, args.frame_mid,
                                root=args.golden_root)
        print(json.dumps({"updated_golden": metrics,
                          "budget": golden_budget(args.golden_root)},
                         indent=2))
        return 0
    report = check_visual_craft(args.frame_0, args.frame_mid,
                                slug=args.slug,
                                golden_root=args.golden_root)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
