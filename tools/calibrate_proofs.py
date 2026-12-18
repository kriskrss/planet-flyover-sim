"""Preview-first batch calibration for Rig v6 proof films.

Root problem this replaces: a full Mac rebuild (1-2 h) used as the
measuring instrument for one gate value, one film at a time. Preview
and gate frames already carry every pixel metric the hard gates use.
Measure all films first, solve every spec change in one batch against
targets with margin inside the unchanged gate bands, apply once, then
run ONE Mac validation stream.

Gate bands (unchanged): occupancy 4.5%..58%, thumbnail contrast
>= 0.15, Mach banding <= 0.02. Calibration targets sit inside them:
occupancy 7%..50%, contrast >= 0.20, banding <= 0.012, so preview
to master drift does not re-fail the film.

Inputs, either:
  --metrics FILE.json   {slug: {frame0_occupancy, mid_occupancy,
                        thumbnail_contrast, banding, black_frac,
                        white_frac}} harvested from preview/gate logs
  --frames-root DIR     DIR/<slug>/frame_0000.png + frame_mid.png
                        (preview_comp or gate_frames copies)

--apply rewrites fill_frac / zoom_ratio / vignette_strength /
dither_amplitude_lsb in each film spec.yaml in place, preserving
comments. Without --apply it prints the table and writes nothing.

Solver model (empirical, from Dec 17 2026 Mac cycles):
  occupancy area scales with fill_frac^2 at every u;
  mid-film occupancy scales with 1/zoom_ratio (hyperbolic skim:
  mid distance grows near-linearly in zoom, disc area near 1/zoom;
  TON 618 comment in spec: zoom 7->9 scales mid area by 7/9).
Frame 0 distance is fill-set, so zoom moves mid only. That gives
two independent knobs for the two gated frames: fill for frame 0,
zoom for mid. Banding near ceiling: vignette down first (radial
gradient terraces), dither up to the 4.0 schema cap second.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OCC_LO, OCC_HI = 0.07, 0.50          # target band, gate 0.045..0.58
OCC_TARGET_HI = 0.42                 # aim point when pulling down
OCC_TARGET_LO = 0.12                 # aim point when pushing up
CONTRAST_TARGET = 0.20               # gate floor 0.15
BANDING_TARGET = 0.012               # gate ceiling 0.02
FILL_MIN, FILL_MAX = 0.20, 0.72
ZOOM_MIN, ZOOM_MAX = 1.2, 16.0
DITHER_MAX = 4.0                     # schema cap
VIGNETTE_MIN = 0.0


def solve(m: dict, spec: dict) -> dict:
    """One film: metrics + current spec values -> proposed changes.

    Returns {changes: {key: new}, predicted: {...}, notes: [...]}.
    Pure function; no IO. Missing metrics produce notes, not guesses.
    """
    changes: dict[str, float] = {}
    notes: list[str] = []
    fill = spec.get("fill_frac")
    zoom = spec.get("zoom_ratio")
    occ0 = m.get("frame0_occupancy")
    occm = m.get("mid_occupancy")

    # Fill knob: frame 0 (and everything, area ~ fill^2).
    fill_scale = 1.0
    if occ0 is not None and fill:
        if occ0 > OCC_HI:
            fill_scale = math.sqrt(OCC_TARGET_HI / occ0)
        elif occ0 < OCC_LO:
            fill_scale = math.sqrt(OCC_TARGET_LO / max(occ0, 1e-4))
        if fill_scale != 1.0:
            new_fill = min(FILL_MAX, max(FILL_MIN, fill * fill_scale))
            if new_fill in (FILL_MIN, FILL_MAX) and fill_scale != new_fill / fill:
                notes.append("fill capped; predicted occupancy may "
                             "stay outside target, shot redesign needed")
            if abs(new_fill - fill) > 0.005:
                changes["fill_frac"] = round(new_fill, 3)
                fill_scale = new_fill / fill
            else:
                fill_scale = 1.0
    elif occ0 is not None and not fill:
        notes.append("frame0 occupancy out of target but no fill_frac "
                     "in spec; author shot fill before calibrating")

    # Zoom knob: mid only, area ~ 1/zoom, after fill scaling.
    pred_mid = occm * fill_scale ** 2 if occm is not None else None
    if pred_mid is not None and zoom:
        if pred_mid > OCC_HI:
            new_zoom = zoom * pred_mid / OCC_TARGET_HI
        elif pred_mid < OCC_LO:
            new_zoom = zoom * pred_mid / OCC_TARGET_LO
        else:
            new_zoom = zoom
        new_zoom = min(ZOOM_MAX, max(ZOOM_MIN, new_zoom))
        if abs(new_zoom - zoom) > 0.05:
            changes["zoom_ratio"] = round(new_zoom, 2)
            pred_mid = pred_mid * zoom / new_zoom
    elif pred_mid is not None and not zoom and not (
            OCC_LO <= pred_mid <= OCC_HI):
        notes.append("mid occupancy out of target but no zoom_ratio "
                     "in spec; author shot zoom before calibrating")

    # Banding: vignette down, then dither up to cap. Never both blind:
    # vignette is the terrace source, dither is the mask.
    banding = m.get("banding")
    if banding is not None and banding > BANDING_TARGET:
        vig = spec.get("vignette_strength", 0.15)
        if vig and vig > 0.05:
            changes["vignette_strength"] = round(max(0.05, vig / 3), 3)
        dith = spec.get("dither_amplitude_lsb", 4.0)
        if dith is not None and dith < DITHER_MAX:
            changes["dither_amplitude_lsb"] = DITHER_MAX
        if not changes:
            notes.append(f"banding {banding} over target with vignette "
                         "and dither already at limits; needs look "
                         "change, not calibration")

    contrast = m.get("thumbnail_contrast")
    if contrast is not None and contrast < CONTRAST_TARGET:
        notes.append(f"thumbnail contrast {contrast} under target "
                     f"{CONTRAST_TARGET} (gate 0.15): occupancy fix "
                     "usually lifts it; re-measure after batch, do "
                     "not raise ambient past the lighting contract")
    for key in ("black_frac", "white_frac"):
        v = m.get(key)
        if v is not None and v > 0.02:
            notes.append(f"{key} {v}: check elevation/disc-plane "
                         "crossing or bloom blowout in preview frames")

    predicted = {}
    if occ0 is not None:
        predicted["frame0_occupancy"] = round(occ0 * fill_scale ** 2, 4)
    if pred_mid is not None:
        predicted["mid_occupancy"] = round(pred_mid, 4)
    return {"changes": changes, "predicted": predicted, "notes": notes}


def read_spec_values(spec_path: Path) -> dict:
    text = spec_path.read_text(encoding="utf-8")
    out = {}
    for key in ("fill_frac", "zoom_ratio", "vignette_strength",
                "dither_amplitude_lsb"):
        hit = re.search(rf"^\s*{key}:\s*([0-9.]+)", text, re.M)
        if hit:
            out[key] = float(hit.group(1))
    return out


def apply_changes(spec_path: Path, changes: dict) -> None:
    text = spec_path.read_text(encoding="utf-8")
    for key, value in changes.items():
        pattern = re.compile(rf"^(\s*{key}:\s*)[0-9.]+", re.M)
        if pattern.search(text):
            text = pattern.sub(rf"\g<1>{value}", text, count=1)
        elif key in ("vignette_strength", "dither_amplitude_lsb"):
            # Insert under look: so the value is explicit in git.
            text = re.sub(r"^look:\n", f"look:\n  {key}: {value}\n",
                          text, count=1, flags=re.M)
        else:
            raise ValueError(f"{spec_path}: no {key} line to calibrate")
    spec_path.write_text(text, encoding="utf-8")


def measure_frames(frame0: Path, frame_mid: Path, exclude_boxes=()) -> dict:
    """Pixel metrics from preview/gate frames, gate-identical math."""
    import numpy as np
    from PIL import Image

    from verify.verify_pixel_gate import mach_banding_score
    from verify.verify_visual_craft import scene_occupancy, thumbnail_metrics

    def luma(p: Path):
        with Image.open(p) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)

    l0, lm = luma(frame0), luma(frame_mid)
    band = mach_banding_score(lm)
    return {
        "frame0_occupancy": round(scene_occupancy(l0, exclude_boxes), 4),
        "mid_occupancy": round(scene_occupancy(lm, exclude_boxes), 4),
        "thumbnail_contrast": thumbnail_metrics(l0, exclude_boxes)["contrast_p98_p50"],
        "banding": band.get("score") if isinstance(band, dict) else band,
        "black_frac": round(float((lm <= 8).mean()), 4),
        "white_frac": round(float((lm >= 250).mean()), 4),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", type=Path)
    ap.add_argument("--frames-root", type=Path)
    ap.add_argument("--films-root", type=Path, default=ROOT / "films")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", type=Path, help="write full report JSON")
    args = ap.parse_args(argv)
    if not args.metrics and not args.frames_root:
        ap.error("give --metrics or --frames-root")

    metrics: dict[str, dict] = {}
    if args.metrics:
        metrics.update(json.loads(args.metrics.read_text()))
    if args.frames_root:
        for slug_dir in sorted(args.frames_root.iterdir()):
            f0 = slug_dir / "frame_0000.png"
            fm = slug_dir / "frame_mid.png"
            if f0.exists() and fm.exists():
                metrics[slug_dir.name] = measure_frames(f0, fm)

    report = {}
    print(f"{'film':44} {'occ0':>7} {'occmid':>7} {'band':>7}  changes")
    for slug in sorted(metrics):
        spec_path = args.films_root / slug / "spec.yaml"
        if not spec_path.exists():
            print(f"{slug:44} no spec.yaml, skipped")
            continue
        spec = read_spec_values(spec_path)
        # Metrics are only valid against the spec values they were
        # measured at. A metrics entry may carry measured_spec to
        # pin them; without it, current spec is assumed. This stops
        # double-counting a fix already applied after measurement
        # (TON 618 zoom 7 measured, 9 already in spec Dec 17).
        measured = metrics[slug].pop("measured_spec", None)
        if measured:
            spec = {**spec, **measured}
        result = solve(metrics[slug], spec)
        report[slug] = {"metrics": metrics[slug], "spec": spec, **result}
        m = metrics[slug]
        print(f"{slug:44} {m.get('frame0_occupancy', float('nan')):7.3f} "
              f"{m.get('mid_occupancy', float('nan')):7.3f} "
              f"{(m.get('banding') or float('nan')):7.4f}  "
              f"{result['changes'] or '-'}")
        for note in result["notes"]:
            print(f"{'':44} note: {note}")
        if args.apply and result["changes"]:
            apply_changes(spec_path, result["changes"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    changed = sum(1 for r in report.values() if r["changes"])
    print(f"\n{len(report)} films measured, {changed} need changes"
          + (" (applied)" if args.apply else " (dry run, --apply writes)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
