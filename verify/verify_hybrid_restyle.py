"""Neptune Guard and envelope checks for hybrid restyle frames.

Rig v7 Phase 2 hard gates, run on ``frames_restyled/`` before any
HUD card is composited:

1. Frame and timing lock: exact count, exact size, no frozen frame
   where the wordless base moved.
2. Neptune Guard: every featured protected anchor keeps disc-to-
   annulus luminance contrast >= 0.12 (the Dec 17 Four Moons defect
   was a restyle that hid Neptune).
3. Structural envelope: downscaled luma correlation against the
   wordless base >= 0.65, and diffuse-lobe occupancy >= 0.10 so a
   Fermi Bubble restyle cannot collapse to a faint outline.
4. Card-zone clean slate: top and bottom card bands must not gain
   sharp text-like edges the base did not have. Cards are drawn by
   hud_overlay after restyle, so generator text there is a defect.

Pure NumPy/PIL. ``check`` is the single-frame entry kept for the
original scaffold tests; ``check_sequence`` is the pipeline gate.
``restore_anchor_matte`` is the plan D3 recovery: blend the rig's
own globe back inside a feathered 1.15 * r_px disc, then re-verify.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from verify.verify_visual_craft import _as_luma
from verify.visual_bar_v7 import anchor_contrast

ANCHOR_CONTRAST_MIN = 0.12
ENVELOPE_CORRELATION_MIN = 0.65
LOBE_OCCUPANCY_MIN = 0.10
RESTORE_RADIUS_FACTOR = 1.15
CARD_BANDS = ((0.0, 0.14), (0.78, 1.0))
CARD_ZONE_EDGE_GAIN_MAX = 0.02


def _anchor_center(anchor: dict) -> tuple[float, float] | None:
    if anchor.get("center") is not None:
        c = anchor["center"]
        return float(c[0]), float(c[1])
    if anchor.get("u") is not None and anchor.get("v") is not None:
        return float(anchor["u"]), float(anchor["v"])
    if anchor.get("x_px") is not None and anchor.get("y_px") is not None:
        return float(anchor["x_px"]), float(anchor["y_px"])
    return None


def lobe_occupancy(frame, mask: np.ndarray | None = None) -> float:
    """Share of the whole frame lit (luma > 10) inside the lobe mask.

    Denominator stays the full frame, so the number reads like the
    V1 occupancy band: a Fermi lobe pair must cover at least 10
    percent of the portrait frame with lit structure.
    """
    luma = _as_luma(frame)
    lit = luma > 10
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != luma.shape:
            raise ValueError(
                f"lobe mask shape {m.shape} != frame shape {luma.shape}")
        lit = lit & m
    return float(lit.mean())


def envelope_correlation(base, restyled) -> float:
    """64x114 downscaled luma correlation (plan structural envelope)."""
    def small(frame) -> np.ndarray:
        img = Image.fromarray(_as_luma(frame))
        return np.asarray(
            img.resize((64, 114), Image.Resampling.BILINEAR),
            dtype=float).ravel()

    a, b = small(base), small(restyled)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _edge_density(luma: np.ndarray) -> float:
    gx = np.abs(np.diff(luma.astype(float), axis=1)) > 48
    gy = np.abs(np.diff(luma.astype(float), axis=0)) > 48
    return float((gx.mean() + gy.mean()) / 2.0)


def card_zone_edge_gain(base, restyled) -> dict:
    """Per-band sharp-edge density gain of restyled over base."""
    a, b = _as_luma(base), _as_luma(restyled)
    h = a.shape[0]
    bands = {}
    for i, (lo, hi) in enumerate(CARD_BANDS):
        y0, y1 = int(lo * h), max(int(hi * h), int(lo * h) + 1)
        bands[f"band_{i}"] = _edge_density(b[y0:y1]) - _edge_density(a[y0:y1])
    return bands


def check(base, restyled, anchors=(), *,
          anchor_contrast_min: float = ANCHOR_CONTRAST_MIN,
          correlation_min: float = ENVELOPE_CORRELATION_MIN,
          lobe_occupancy_min: float = LOBE_OCCUPANCY_MIN,
          lobe_mask: np.ndarray | None = None,
          check_card_zones: bool = True) -> dict:
    """Single-frame hybrid gate. Returns passed/errors/metrics."""
    errors: list[str] = []
    metrics: dict = {}
    if _as_luma(base).shape != _as_luma(restyled).shape:
        errors.append("frame shape mismatch")
        return {"passed": False, "errors": errors, "metrics": metrics}
    corr = envelope_correlation(base, restyled)
    metrics["correlation"] = corr
    if corr < correlation_min:
        errors.append(f"envelope correlation {corr:.3f} < {correlation_min}")
    metrics["anchors"] = {}
    for anchor in anchors:
        center = _anchor_center(anchor)
        r = float(anchor.get("r_px") or 0)
        name = anchor.get("name", "?")
        if center is None or r <= 0:
            errors.append(f"Neptune Guard {name}: no center/r_px to check")
            continue
        c = anchor_contrast(restyled, center, r)
        metrics["anchors"][name] = c
        metrics[name] = c
        if c < anchor_contrast_min:
            errors.append(
                f"Neptune Guard {name} contrast {c:.3f} "
                f"< {anchor_contrast_min}")
    occ = lobe_occupancy(restyled, lobe_mask)
    metrics["lobe_occupancy"] = occ
    if lobe_occupancy_min > 0 and occ < lobe_occupancy_min:
        errors.append(f"lobe occupancy {occ:.3f} < {lobe_occupancy_min}")
    if check_card_zones:
        gains = card_zone_edge_gain(base, restyled)
        metrics["card_zone_edge_gain"] = gains
        for band, gain in gains.items():
            if gain > CARD_ZONE_EDGE_GAIN_MAX:
                errors.append(
                    f"card-zone {band} gained text-like edges "
                    f"(gain {gain:.3f}); generator text or watermark "
                    "suspected before HUD composite")
    return {"passed": not errors, "errors": errors, "metrics": metrics}


def restore_anchor_matte(base, restyled, anchors, *,
                         alpha: float = 0.85,
                         radius_factor: float = RESTORE_RADIUS_FACTOR):
    """Blend rig globes back over restyled frames (plan D3).

    Feathered disc: full ``alpha`` inside 0.85 * radius_factor * r,
    cosine falloff to zero at radius_factor * r (1.15 * r_px).
    Returns a uint8 ndarray of the restyled frame's shape.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"anchor_restore_alpha {alpha} outside 0..1")

    def arr(frame) -> np.ndarray:
        if isinstance(frame, (str, Path)):
            with Image.open(frame) as img:
                return np.asarray(img.convert("RGB"), dtype=float)
        return np.asarray(frame, dtype=float)

    src, dst = arr(base), arr(restyled)
    if src.shape != dst.shape:
        raise ValueError(
            f"restore shape mismatch base {src.shape} restyled {dst.shape}")
    h, w = dst.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    weight = np.zeros((h, w), dtype=float)
    for anchor in anchors:
        center = _anchor_center(anchor)
        r = float(anchor.get("r_px") or 0)
        if center is None or r <= 0:
            continue
        outer = radius_factor * r
        inner = 0.85 * outer
        d = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
        feather = np.clip((outer - d) / max(outer - inner, 1e-6), 0.0, 1.0)
        feather = 0.5 - 0.5 * np.cos(np.pi * feather)
        weight = np.maximum(weight, alpha * feather)
    if dst.ndim == 3:
        weight = weight[..., None]
    out = src * weight + dst * (1.0 - weight)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def anchors_for_frame(anchors_payload: dict, frame_idx: int,
                      protected: list[str] | None = None) -> list[dict]:
    """Featured protected anchors for one frame of screen_anchors.json."""
    frames = anchors_payload.get("frames", [])
    if frame_idx >= len(frames):
        return []
    raw = frames[frame_idx].get("anchors", {}) or {}
    wanted = None if protected is None else set(protected)
    out = []
    for name, entry in raw.items():
        if wanted is not None and name not in wanted:
            continue
        if not entry.get("in_frame", True):
            continue
        if not entry.get("r_px"):
            continue
        out.append({"name": name, "center": (entry["u"], entry["v"]),
                    "r_px": float(entry["r_px"])})
    return out


def _frame_paths(directory: Path) -> list[Path]:
    return [p for p in sorted(Path(directory).glob("frame_*.png"))
            if re.fullmatch(r"frame_\d+", p.stem)]


def check_sequence(base_dir, restyled_dir, *,
                   anchors_payload: dict | None = None,
                   protected_anchors: list[str] | None = None,
                   expected_size: tuple[int, int] | None = None,
                   expected_count: int | None = None,
                   anchor_contrast_min: float = ANCHOR_CONTRAST_MIN,
                   correlation_min: float = ENVELOPE_CORRELATION_MIN,
                   lobe_occupancy_min: float = LOBE_OCCUPANCY_MIN,
                   sample_every: int = 1) -> dict:
    """Directory gate over frames_3d/ vs frames_restyled/."""
    base_paths = _frame_paths(Path(base_dir))
    restyled_paths = _frame_paths(Path(restyled_dir))
    errors: list[str] = []
    metrics: dict = {
        "base_frames": len(base_paths),
        "restyled_frames": len(restyled_paths),
        "anchor_contrast": {},
        "correlation_min_seen": None,
        "lobe_occupancy_min_seen": None,
        "frozen_frames": [],
    }
    if not restyled_paths:
        errors.append(f"no restyled frames in {restyled_dir}")
        return {"passed": False, "errors": errors, "metrics": metrics}
    if expected_count is not None and len(restyled_paths) != expected_count:
        errors.append(
            f"frame count {len(restyled_paths)} != expected {expected_count}")
    if base_paths and len(base_paths) != len(restyled_paths):
        errors.append(
            f"frame count mismatch base {len(base_paths)} "
            f"restyled {len(restyled_paths)}")
    n = min(len(base_paths), len(restyled_paths)) or len(restyled_paths)
    sample = sorted(set(range(0, n, max(1, sample_every))) | {n - 1})
    correlations, occupancies = [], []
    prev_restyled = prev_base = None
    for idx in range(n):
        with Image.open(restyled_paths[idx]) as img:
            restyled = np.asarray(img.convert("RGB"))
        if expected_size is not None and \
                (restyled.shape[1], restyled.shape[0]) != tuple(expected_size):
            errors.append(
                f"frame {idx} size {restyled.shape[1]}x{restyled.shape[0]} "
                f"!= {expected_size[0]}x{expected_size[1]}")
            break
        base = None
        if base_paths:
            with Image.open(base_paths[idx]) as img:
                base = np.asarray(img.convert("RGB"))
        if prev_restyled is not None and base is not None \
                and np.array_equal(restyled, prev_restyled) \
                and not np.array_equal(base, prev_base):
            metrics["frozen_frames"].append(idx)
        prev_restyled, prev_base = restyled, base
        if idx not in sample or base is None:
            continue
        anchors = []
        if anchors_payload is not None:
            anchors = anchors_for_frame(anchors_payload, idx,
                                        protected_anchors)
        result = check(
            base, restyled, anchors,
            anchor_contrast_min=anchor_contrast_min,
            correlation_min=correlation_min,
            lobe_occupancy_min=lobe_occupancy_min)
        correlations.append(result["metrics"]["correlation"])
        occupancies.append(result["metrics"]["lobe_occupancy"])
        for name, c in result["metrics"]["anchors"].items():
            metrics["anchor_contrast"].setdefault(name, []).append(c)
        for err in result["errors"]:
            errors.append(f"frame {idx}: {err}")
    if metrics["frozen_frames"]:
        errors.append(
            f"frozen restyled frames where base moved: "
            f"{metrics['frozen_frames'][:8]}")
    if correlations:
        metrics["correlation_min_seen"] = min(correlations)
    if occupancies:
        metrics["lobe_occupancy_min_seen"] = min(occupancies)
    metrics["anchor_contrast_min_seen"] = {
        name: min(vals) for name, vals in metrics["anchor_contrast"].items()
    }
    if protected_anchors and anchors_payload is not None:
        for name in protected_anchors:
            if name not in metrics["anchor_contrast"]:
                errors.append(
                    f"Neptune Guard {name}: never featured with r_px in "
                    "screen_anchors.json; cannot verify visibility")
    return {"passed": not errors, "errors": errors, "metrics": metrics}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--restyled-dir", type=Path, required=True)
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--protected", default="",
                    help="comma-separated protected anchor names")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--expected-count", type=int, default=None)
    ap.add_argument("--lobe-occupancy-min", type=float,
                    default=LOBE_OCCUPANCY_MIN)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    payload = None
    if args.anchors and args.anchors.exists():
        payload = json.loads(args.anchors.read_text(encoding="utf-8"))
    protected = [p.strip() for p in args.protected.split(",") if p.strip()]
    report = check_sequence(
        args.base_dir, args.restyled_dir,
        anchors_payload=payload,
        protected_anchors=protected or None,
        expected_size=(args.width, args.height),
        expected_count=args.expected_count,
        lobe_occupancy_min=args.lobe_occupancy_min,
        sample_every=15)
    text = json.dumps(report, indent=2, default=float)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
