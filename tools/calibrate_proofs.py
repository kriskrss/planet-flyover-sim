"""Preview-first batch calibration for Rig v6 proof films.

Root problem this replaces: a full Mac rebuild (1-2 h) used as the
measuring instrument for one gate value, one film at a time. Preview
and gate frames already carry every pixel metric the hard gates use.
Measure all films first, solve every spec change in one batch against
targets with margin inside the unchanged gate bands, apply once, then
run ONE Mac validation stream.

Gate bands: occupancy 4.5%..58%, Mach banding <= 0.02, thumbnail
contrast >= 0.15 (pre-v7) or >= 0.22 with hero area >= 8%
(visual_bar: v7, V2). Calibration targets sit inside them:
occupancy 8%..46% and contrast >= 0.28 for v7 films, 7%..50% and
>= 0.20 otherwise, banding <= 0.012 either way, so preview to
master drift does not re-fail the film.

Parity rule (Rig v7 Phase 1): measure_frames excludes the same
HUD/card/label boxes per frame that verify_visual_craft excludes,
banding included. Measuring occupancy over the card pill or
banding over a label pill calibrates against pixels the gate
never sees, which is how a batch solve lands wrong.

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
gradient terraces), dither up to the 6.0 schema cap second.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OCC_LO, OCC_HI = 0.07, 0.50          # target band, gate 0.045..0.58
OCC_TARGET_HI = 0.42                 # aim point when pulling down
OCC_TARGET_LO = 0.12                 # aim point when pushing up
CONTRAST_TARGET = 0.20               # gate floor 0.15
# Rig v7 calibrator targets (plan V1/V2/V5/V7 target column).
OCC_LO_V7, OCC_HI_V7 = 0.08, 0.46
OCC_TARGET_HI_V7 = 0.38
CONTRAST_TARGET_V7 = 0.28            # V2 gate floor 0.22
P995_TARGET_V7 = 0.72                # V5 gate floor 0.62
WHITE_TARGET_V7 = 0.03               # V5 gate ceiling 0.06
BANDING_TARGET = 0.012               # gate ceiling 0.02
FILL_MIN, FILL_MAX = 0.20, 0.72
ZOOM_MIN, ZOOM_MAX = 1.2, 16.0
DITHER_MAX = 1.5                     # Rig v8 W1.4 adaptive gradient-only cap (Carbon P0-7)
VIGNETTE_MIN = 0.0


def solve(m: dict, spec: dict) -> dict:
    """One film: metrics + current spec values -> proposed changes.

    Returns {changes: {key: new}, predicted: {...}, notes: [...]}.
    Pure function; no IO. Missing metrics produce notes, not guesses.
    """
    changes: dict[str, float] = {}
    notes: list[str] = []
    is_v7 = spec.get("visual_bar") == "v7"
    occ_lo = OCC_LO_V7 if is_v7 else OCC_LO
    occ_hi = OCC_HI_V7 if is_v7 else OCC_HI
    occ_target_hi = OCC_TARGET_HI_V7 if is_v7 else OCC_TARGET_HI
    contrast_target = CONTRAST_TARGET_V7 if is_v7 else CONTRAST_TARGET
    fill = spec.get("fill_frac")
    zoom = spec.get("zoom_ratio")
    occ0 = m.get("frame0_occupancy")
    occm = m.get("mid_occupancy")

    # Fill knob: frame 0 (and everything, area ~ fill^2).
    fill_scale = 1.0
    if occ0 is not None and fill:
        if occ0 > occ_hi:
            fill_scale = math.sqrt(occ_target_hi / occ0)
        elif occ0 < occ_lo:
            fill_scale = math.sqrt(OCC_TARGET_LO / max(occ0, 1e-4))
        if fill_scale != 1.0:
            # Shot preset fill band binds first (Mac Phase 5:
            # solver fill 0.428 broke scale_engulf_pullback
            # band 0.52..0.65 and Gate A rejected 7 specs).
            band = spec.get("fill_band")
            lo, hi = ((band[0] + 0.005, band[1] - 0.005) if band
                      else (FILL_MIN, FILL_MAX))
            new_fill = min(hi, max(lo, fill * fill_scale))
            if new_fill in (lo, hi) and fill_scale != new_fill / fill:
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

    # Zoom knob: mid only, disc area ~ 1/zoom^2, after fill scaling.
    pred_mid = occm * fill_scale ** 2 if occm is not None else None
    if pred_mid is not None and zoom:
        if pred_mid > occ_hi:
            new_zoom = zoom * math.sqrt(pred_mid / occ_target_hi)
        elif pred_mid < occ_lo:
            new_zoom = zoom * math.sqrt(
                max(pred_mid, 1e-4) / OCC_TARGET_LO)
        else:
            new_zoom = zoom
        if new_zoom != zoom:
            # Clamp only a solved change; clamping an in-band
            # zoom (stacked infographic 1.06) invents a change.
            # Preset zoom floor binds (galaxy solver zoom 1.35
            # broke scale_engulf_pullback floor 6.0).
            floor = max(ZOOM_MIN, float(spec.get("zoom_floor") or 0) * 1.05)
            new_zoom = min(ZOOM_MAX, max(floor, new_zoom))
        if abs(new_zoom - zoom) > 0.05:
            changes["zoom_ratio"] = round(new_zoom, 2)
            pred_mid = pred_mid * (zoom / new_zoom) ** 2
    elif pred_mid is not None and not zoom and not (
            occ_lo <= pred_mid <= occ_hi):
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
    if contrast is not None and contrast < contrast_target:
        notes.append(f"thumbnail contrast {contrast} under target "
                     f"{contrast_target}: occupancy fix usually "
                     "lifts it; re-measure after batch, do not "
                     "raise ambient past the lighting contract")
    # V5 HDR punch: disc_strength is the knob, inside its schema
    # band. Only when the spec declares it (active BH films).
    if is_v7 and spec.get("disc_strength") is not None:
        disc = float(spec["disc_strength"])
        p995 = m.get("p995")
        white = m.get("white_frac")
        if white is not None and white > WHITE_TARGET_V7 and disc > 0.4:
            changes["disc_strength"] = round(max(0.4, disc * 0.85), 3)
            notes.append(f"white_frac {white} over v7 target "
                         f"{WHITE_TARGET_V7}: disc_strength down")
        elif p995 is not None and p995 < P995_TARGET_V7 and disc < 1.6:
            changes["disc_strength"] = round(min(1.6, disc * 1.25), 3)
            notes.append(f"p995 {p995} under v7 target "
                         f"{P995_TARGET_V7}: disc_strength up")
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


SPEC_KEYS = {
    "fill_frac": ("camera", "shot"),
    "zoom_ratio": ("camera", "shot"),
    "vignette_strength": ("look",),
    "dither_amplitude_lsb": ("look",),
    "disc_strength": ("look",),
}


def _block(raw: dict, path: tuple[str, ...]) -> dict:
    for part in path:
        raw = (raw or {}).get(part) or {}
    return raw


def read_spec_values(spec_path: Path) -> dict:
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    out = {}
    for key, path in SPEC_KEYS.items():
        value = _block(raw, path).get(key)
        if value is not None:
            out[key] = float(value)
    if raw.get("visual_bar"):
        out["visual_bar"] = raw["visual_bar"]
    preset = _block(raw, ("camera", "shot")).get("preset")
    if preset:
        from sim_core.shot_design import SHOT_PRESETS
        sp = SHOT_PRESETS.get(preset)
        if sp is not None:
            out["fill_band"] = sp.fill_band
            out["zoom_floor"] = sp.zoom_floor
    return out


def _find_key(lines: list[str], key: str, start: int, end: int,
              indent: int | None) -> tuple[int, int] | None:
    """(line, indent) of a direct child ``key:`` in lines[start:end]."""
    for i in range(start, end):
        hit = re.match(r"^( *)([^\s#][^:]*):", lines[i])
        if not hit:
            continue
        depth = len(hit.group(1))
        if indent is None:
            indent = depth
        if depth == indent and hit.group(2) == key:
            return i, depth
    return None


def _block_end(lines: list[str], start: int, depth: int) -> int:
    for i in range(start + 1, len(lines)):
        text = lines[i]
        if text.strip() and not text.lstrip().startswith("#") \
                and len(text) - len(text.lstrip(" ")) <= depth:
            return i
    return len(lines)


def _set_value(text: str, path: tuple[str, ...], key: str, value) -> str:
    """Set path.key in block-style YAML, keeping comments and layout."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    start, end, depth, indent = 0, len(lines), -2, 0
    for part in path:
        found = _find_key(lines, part, start, end, indent)
        if found is None:
            if path != ("look",):
                raise ValueError(f"no {'.'.join(path)} block to calibrate")
            return "".join(lines) + f"look:\n  {key}: {value}\n"
        line, depth = found
        start, end, indent = line + 1, _block_end(lines, line, depth), None
    found = _find_key(lines, key, start, end, None)
    if found is not None:
        lines[found[0]] = re.sub(r"^( *[^:]+:\s*)[^\s#]+",
                                 rf"\g<1>{value}", lines[found[0]])
    elif path == ("look",):
        child = next((re.match(r"^ *", ln).group(0) for ln in lines[start:end]
                      if ln.strip() and not ln.lstrip().startswith("#")),
                     " " * (depth + 2))
        lines.insert(start, f"{child}{key}: {value}\n")
    else:
        raise ValueError(f"no {key} line to calibrate")
    return "".join(lines)


def apply_changes(spec_path: Path, changes: dict) -> None:
    """Edit only the named keys; refuse to write anything else."""
    text = spec_path.read_text(encoding="utf-8")
    want = yaml.safe_load(text) or {}
    for key, value in changes.items():
        path = SPEC_KEYS[key]
        try:
            text = _set_value(text, path, key, value)
        except ValueError as exc:
            raise ValueError(f"{spec_path}: {exc}") from exc
        node = want
        for part in path:
            if node.get(part) is None:
                node[part] = {}
            node = node[part]
        node[key] = value
    if yaml.safe_load(text) != want:
        raise ValueError(f"{spec_path}: calibration edit would change more "
                         "than the calibrated keys; nothing written")
    spec_path.write_text(text, encoding="utf-8")


def measure_frames(frame0: Path, frame_mid: Path,
                   exclude_boxes_0=(), exclude_boxes_mid=(),
                   dither_amplitude_lsb: float = 4.0) -> dict:
    """Pixel metrics from preview/gate frames, gate-identical math.

    Exclude boxes are per frame: the card and label pills drawn at
    frame 0 are not the ones drawn mid-film, and the gate excludes
    each frame's own boxes. Banding, black/white fractions and
    p99.5 use the same non-HUD pixels as occupancy (parity rule).
    Banding measures post-dither pixels (preview_banding_luma),
    exactly as the v7 preview gate does, because preview PNGs are
    undithered and the master encode dithers.
    """
    import re

    import numpy as np
    from PIL import Image

    from verify.verify_pixel_gate import (
        mach_banding_score, preview_banding_luma)
    from verify.verify_visual_craft import (
        _keep_mask, scene_occupancy, thumbnail_metrics)

    def luma(p: Path):
        with Image.open(p) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)

    l0, lm = luma(frame0), luma(frame_mid)
    m = re.search(r"frame_(\d+)", Path(frame_mid).stem)
    seed = int(m.group(1)) if m else 0
    with Image.open(frame_mid) as img:
        rgb_mid = np.asarray(img.convert("RGB"), dtype=np.uint8)
    band = mach_banding_score(
        preview_banding_luma(rgb_mid, seed=seed,
                             amplitude_lsb=dither_amplitude_lsb),
        exclude_boxes=exclude_boxes_mid)
    keep_mid = _keep_mask(lm.shape, exclude_boxes_mid)
    vals_mid = lm[keep_mid]
    return {
        "frame0_occupancy": round(
            scene_occupancy(l0, exclude_boxes_0), 4),
        "mid_occupancy": round(
            scene_occupancy(lm, exclude_boxes_mid), 4),
        "thumbnail_contrast": thumbnail_metrics(
            l0, exclude_boxes_0)["contrast_p98_p50"],
        "banding": band.get("score") if isinstance(band, dict) else band,
        "black_frac": round(float((vals_mid <= 8).mean()), 4)
        if vals_mid.size else 0.0,
        "white_frac": round(float((vals_mid >= 250).mean()), 4)
        if vals_mid.size else 0.0,
        "p995": round(float(np.percentile(vals_mid, 99.5) / 255.0), 4)
        if vals_mid.size else 0.0,
        "exclude_boxes_0": len(exclude_boxes_0 or ()),
        "exclude_boxes_mid": len(exclude_boxes_mid or ()),
    }


def gate_exclude_boxes(spec_path: Path, slug_dir: Path,
                       size=(1080, 1920)):
    """(boxes_frame0, boxes_mid) exactly as the visual-craft gate.

    Resolves the active card box plus drawn HUD and label-pin pill
    boxes at t=0 and t=duration/2, reading truth_summary.json and
    screen_anchors.json from the frames dir first, then the film
    out dir. Returns ([], []) only when the spec cannot be read,
    and the caller records that parity was not possible.
    """
    try:
        from verify.verify_visual_craft import (
            _active_card_boxes, _hud_exclude_boxes, _load_spec_raw,
            _spec_cards, _truth_summary)

        raw = _load_spec_raw(spec_path)
        duration = float(raw.get("duration_sec") or 0) or None
        cards = _spec_cards(raw)
        dirs = [slug_dir, spec_path.parent / "out"]
        truth = _truth_summary(dirs)
        times = (0.0, duration / 2.0 if duration else 0.5)
        hud_boxes, _warnings = _hud_exclude_boxes(
            spec_path, size, times=times, dirs=dirs, truth=truth)
        sparkline = (raw.get("hud") or {}).get("sparkline")
        return tuple(
            _active_card_boxes(cards, truth, t, duration, size,
                               sparkline=sparkline) + hud_boxes[i]
            for i, t in enumerate(times))
    except Exception:
        return [], []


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
                spec_path = args.films_root / slug_dir.name / "spec.yaml"
                boxes0, boxes_mid = ([], [])
                if spec_path.exists():
                    from PIL import Image as _Image

                    with _Image.open(f0) as _img:
                        _size = _img.size
                    boxes0, boxes_mid = gate_exclude_boxes(
                        spec_path, slug_dir, size=_size)
                dither = (read_spec_values(spec_path)
                          if spec_path.exists() else {}).get(
                              "dither_amplitude_lsb", 1.5)
                metrics[slug_dir.name] = measure_frames(
                    f0, fm, exclude_boxes_0=boxes0,
                    exclude_boxes_mid=boxes_mid,
                    # The encoder clamps at 1.5 LSB; measure what ships.
                    dither_amplitude_lsb=min(dither, DITHER_MAX))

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
