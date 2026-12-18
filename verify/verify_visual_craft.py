"""Frame-0 / mid-film visual craft gate + golden stills (Rig v6 Phase 1).

Carbon plan 2.4 item 3. Three checks that need no bake truth:

1. Scene occupancy: share of non-HUD pixels with luma > 10/255 at
   frame 0 and mid-film must sit inside 4.5%..58%. Below the floor
   is the empty-speck render (99% black space proofs); above the
   ceiling is an opaque-shell blowout. The active five-card box is
   excluded when the spec carries cards (see CLI modes below).
2. Frame-0 thumbnail legibility: frame 0 downscaled to 270x480
   (card 1 box excluded) must hold occupancy inside the same
   bounds and luma contrast p98-p50 >= 0.15. A hero disc passes;
   an empty speck or a flat field fails. This is the size a viewer
   first sees in a feed, so a frame that only reads at full res
   does not pass.
3. Golden reference stills: approved 270x480 frame_0000 / frame_mid
   PNGs under tests/golden_frames/<slug>/ plus metrics.json. A later
   preview or master frame, downscaled to 270x480 gray, must hold
   SSIM >= 0.88 against its golden. Goldens are created on the Mac
   from approved masters (--update-golden) and reviewed in git;
   this module never writes a golden unless asked.

Wiring has landed: make preview runs this gate after the composite
preview (--out-dir/--spec, frames resolved from preview_comp), and
make build / make verify run it on the master (--master, frames
ffmpeg-extracted at 0 and duration/2). Occupancy and thumbnail are
hard failures in every mode. Missing goldens stay a warning, not a
failure and not a silent pass: the Mac proof stills are still
pending creation, and metrics report golden_status per frame until
they land. SSIM is a hard failure whenever a golden exists.

CLI modes: two positional frame paths, or --out-dir with --spec
(preview_comp/frame_*.png nearest frame 0 / mid-film, falling back
to ffmpeg extraction from <out-dir>/master.mp4), or --master
[PATH] with --spec (always extract from the master; PATH defaults
to <out-dir>/master.mp4). Slug, duration, fps and five-card boxes
come from the spec; card text geometry uses truth_summary.json
from the out dir when present.

Shading/bloom richness helpers (surface std inside a hero disc,
halo excess just outside it) are pure functions for callers that
have anchor geometry; they are not gated here because this module
has no anchor input.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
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
THUMBNAIL_SIZE = GOLDEN_SIZE  # 270x480 feed-thumbnail legibility size
THUMBNAIL_CONTRAST_MIN = 0.15  # luma (p98 - p50) / 255 floor at thumbnail size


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


def _keep_mask(shape, exclude_boxes=()) -> np.ndarray:
    """True where a pixel counts, False inside any exclude box."""
    keep = np.ones(shape, dtype=bool)
    h, w = shape
    for box in exclude_boxes or ():
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(w, box[2])), int(min(h, box[3]))
        if x1 > x0 and y1 > y0:
            keep[y0:y1, x0:x1] = False
    return keep


def scene_occupancy(frame, exclude_boxes=()) -> float:
    """Share of non-excluded pixels with luma > 10/255."""
    luma = _as_luma(frame)
    keep = _keep_mask(luma.shape, exclude_boxes)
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


def thumbnail_metrics(frame, exclude_boxes=()) -> dict:
    """270x480 thumbnail occupancy + contrast for one frame.

    Exclude boxes are in the source frame's pixel coordinates (the
    card 1 box at native res) and are scaled into thumbnail space.
    Contrast is (p98 - p50) / 255 over non-excluded thumbnail
    pixels: a hero disc on dark space scores ~0.45, an empty speck
    or flat field scores ~0.
    """
    luma = _as_luma(frame)
    src_h, src_w = luma.shape
    thumb = np.asarray(golden_still(luma), dtype=np.uint8)
    dst_w, dst_h = THUMBNAIL_SIZE
    # Pad 1 thumbnail px: Lanczos downscale bleeds a bright card
    # edge just outside its scaled box, and that bleed is HUD, not
    # scene.
    scaled = [
        (box[0] * dst_w / src_w - 1, box[1] * dst_h / src_h - 1,
         box[2] * dst_w / src_w + 1, box[3] * dst_h / src_h + 1)
        for box in (exclude_boxes or ())
    ]
    keep = _keep_mask(thumb.shape, scaled)
    if not keep.any():
        return {"size": list(THUMBNAIL_SIZE), "occupancy": 0.0,
                "contrast_p98_p50": 0.0}
    vals = thumb[keep].astype(float)
    contrast = (float(np.percentile(vals, 98))
                - float(np.percentile(vals, 50))) / 255.0
    return {"size": list(THUMBNAIL_SIZE),
            "occupancy": round(float((vals > OCCUPANCY_LUMA).mean()), 4),
            "contrast_p98_p50": round(contrast, 4)}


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
                       ssim_min: float = GOLDEN_SSIM_MIN,
                       thumbnail_contrast_min: float = THUMBNAIL_CONTRAST_MIN,
                       pre_grade_frame_0=None,
                       pre_grade_frame_mid=None) -> dict:
    """Occupancy + thumbnail + golden SSIM report, frame 0 and mid.

    Returns {passed, errors, warnings, metrics}. Occupancy outside
    bounds, a frame-0 thumbnail outside the occupancy bounds or
    below the contrast floor, and golden SSIM below floor are
    errors. Missing goldens are a warning (Mac proof stills not
    created yet), never a silent pass: metrics say golden_status
    per frame. metrics["thumbnail"] carries the 270x480 frame-0
    occupancy and contrast_p98_p50, card 1 box excluded.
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
    # Pre-grade occupancy: when the spec declares a final grade
    # and base (pre-grade) frames are available, the floor must
    # be earned before the grade. A grade that lifts
    # near-threshold scene pixels over 10/255 cannot buy the
    # occupancy floor the geometry did not earn. The schema cap
    # (grade_guard) already stops the background crossing.
    for name, pre, boxes in (
            ("frame_0000", pre_grade_frame_0, exclude_boxes_0),
            ("frame_mid", pre_grade_frame_mid, exclude_boxes_mid)):
        if pre is None:
            continue
        pre_occ = scene_occupancy(pre, boxes)
        metrics["frames"][name]["pre_grade_occupancy"] = round(
            pre_occ, 4)
        graded_occ = metrics["frames"][name]["occupancy"]
        if pre_occ < lo <= graded_occ:
            errors.append(
                f"{name} pre-grade scene occupancy {pre_occ:.1%} "
                f"under floor {lo:.1%} but graded occupancy "
                f"{graded_occ:.1%} passes; occupancy is not "
                "bought with grade")
    thumb = thumbnail_metrics(frame_0, exclude_boxes_0)
    metrics["thumbnail"] = thumb
    if not (lo <= thumb["occupancy"] <= hi):
        errors.append(
            f"frame_0000 thumbnail occupancy {thumb['occupancy']:.1%} "
            f"outside {lo:.1%}..{hi:.0%} at "
            f"{THUMBNAIL_SIZE[0]}x{THUMBNAIL_SIZE[1]} "
            "(empty speck or opaque blowout at feed size)")
    if thumb["contrast_p98_p50"] < thumbnail_contrast_min:
        errors.append(
            f"frame_0000 thumbnail contrast p98-p50 "
            f"{thumb['contrast_p98_p50']:.3f} below "
            f"{thumbnail_contrast_min} at "
            f"{THUMBNAIL_SIZE[0]}x{THUMBNAIL_SIZE[1]} "
            "(hero does not read at feed size)")
    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


# --- CLI frame resolution (make preview / build / verify wiring) ---

_MASTER_SENTINEL = "__out_dir_master__"


def _load_spec_raw(spec_path: Path | None) -> dict:
    """Raw spec.yaml dict (no schema validation; gate reads 4 fields)."""
    if spec_path is None:
        return {}
    import yaml

    raw = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"spec {spec_path} is not a mapping")
    return raw


def _spec_cards(raw: dict) -> list[dict]:
    hud = raw.get("hud") or {}
    cards = hud.get("cards") or []
    if hud.get("format") not in (None, "five_cards_v1"):
        return []
    return [c for c in cards if isinstance(c, dict)]


def _truth_summary(dirs) -> dict:
    """First truth_summary.json found in dirs, {} when absent."""
    seen = set()
    for d in dirs:
        if d is None:
            continue
        path = Path(d) / "truth_summary.json"
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
            if isinstance(data, dict):
                inner = data.get("truth_summary")
                return inner if isinstance(inner, dict) else data
            return {}
    return {}


def _active_card_boxes(cards, truth, t_sec, duration_sec, size,
                       sparkline=None) -> list:
    """Exclude box for the five-card on screen at t_sec, [] if none."""
    if not cards:
        return []
    from hud_overlay.five_cards import active_card, resolved_card_box

    card = None
    if duration_sec:
        card = active_card(cards, t_sec, duration_sec)
    else:
        # No duration known: plain window containment in u space.
        u = 0.0 if t_sec == 0 else 0.5
        for cand in cards:
            if float(cand.get("u_start", 0.0)) <= u < float(
                    cand.get("u_end", 0.0)):
                card = cand
                break
    if card is None:
        return []
    # Resolved box: counter and sparkline host growth included,
    # so occupancy never counts card pill as scene.
    card_index = next((i for i, c in enumerate(cards) if c is card), None)
    return [resolved_card_box(card, truth or {}, size=size,
                              sparkline=sparkline,
                              card_index=card_index)]


def _preview_frames(out_dir: Path):
    """[(frame_idx, path)] from preview_comp/frame_*.png, sorted."""
    comp = Path(out_dir) / "preview_comp"
    found = []
    if comp.is_dir():
        for png in sorted(comp.glob("frame_*.png")):
            m = re.fullmatch(r"frame_(\d+)", png.stem)
            if m:
                found.append((int(m.group(1)), png))
    return sorted(found)


def _extract_master_frame(master: Path, t_sec: float, dest: Path) -> Path:
    if not Path(master).is_file():
        raise FileNotFoundError(
            f"no preview_comp frames and no master at {master}; "
            "run make preview or make build first")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found; cannot extract master frames")
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t_sec:.3f}",
         "-i", str(master), "-frames:v", "1", "-y", str(dest)],
        capture_output=True, text=True, timeout=120)
    if out.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        tail = (out.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError(
            f"ffmpeg frame extract failed at {t_sec:.3f}s from "
            f"{master}: {' | '.join(tail) or 'no frame written'}")
    return dest


def _probe_duration(master: Path) -> float | None:
    if not shutil.which("ffprobe") or not Path(master).is_file():
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(master)],
        capture_output=True, text=True, timeout=60)
    try:
        return float(out.stdout.strip()) or None
    except ValueError:
        return None


def _frame_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def _hud_exclude_boxes(spec_path, size, times=(), dirs=(),
                       truth=None) -> tuple[list[list], list[str]]:
    """HUD boxes excluded from occupancy, per sampled time.

    Mission/Lissajous/phrase boxes are the boxes drawn at that
    time, through hud_boxes.drawn_hud_boxes_at: the Lissajous
    panel only once its fade passes the composite draw
    threshold, the phrase pill only while a phrase is active
    and at its per-frame card-avoiding slot. Excluding the
    static layout set at every time measured undrawn geometry
    (Spark closure Dec 17, 2026: Jupiter panel excluded at
    t=0/22.5 before its 25-32 s fade; phrase band excluded
    where no pill draws). Earlier, a spec stub without hud
    placed boxes at legacy slots the render never uses
    (Dec 16, 2026: Cassini pill y180 vs drawn y377).

    Label/home-pin pills at each sampled frame are excluded too,
    from label_pin_boxes_by_frame over screen_anchors.json found
    in dirs, padded 8px like the pixel gate. Labels on with no
    anchors, or a sampled frame past the anchors, is a loud
    warning, never silence.
    """
    times = list(times)
    if not spec_path:
        return [[] for _ in times], []
    from hud_overlay.hud_boxes import (
        drawn_hud_boxes_at, label_pin_boxes_by_frame)
    from sim_core.spec_schema import load_spec

    spec = load_spec(spec_path)
    phrases = []
    captions = Path(spec_path).parent / "captions.json"
    if (str(getattr(spec, "mode", "")) == "narrated_sim"
            and captions.exists()):
        from hud_overlay.phrase_captions import load_phrases

        phrases = load_phrases(captions)
    per_time = [
        list(drawn_hud_boxes_at(spec, float(t), size=size,
                                phrases=phrases,
                                truth=truth).values())
        for t in times]
    warnings: list[str] = []
    hud = getattr(spec, "hud", None)
    labels_on = (
        getattr(hud, "format", "legacy") == "five_cards_v1"
        and (bool(getattr(hud, "show_labels", True))
             or bool((getattr(hud, "home_pin", None)
                      or {}).get("enabled"))))
    if not labels_on or not times:
        return per_time, warnings
    anchors = None
    for d in dirs:
        if d is None:
            continue
        path = Path(d) / "screen_anchors.json"
        if path.is_file():
            from blender_kit.project_2d import load_screen_anchors

            anchors = load_screen_anchors(path)
            break
    frames = (anchors or {}).get("frames", []) or []
    if not frames:
        warnings.append(
            "label/home-pin pill boxes not excluded from occupancy: "
            "no screen_anchors.json with frames beside the master; "
            "drawn pills count as scene")
        return per_time, warnings
    by_frame = label_pin_boxes_by_frame(
        spec, frames, truth=truth or {},
        size=(int(anchors.get("width", size[0])),
              int(anchors.get("height", size[1]))),
        phrases=phrases)
    fps = float(getattr(spec, "fps", 30) or 30)
    for i, t_sec in enumerate(times):
        f_idx = int(round(t_sec * fps))
        # Past the anchors, composite draws no labels; clamping to
        # the last frame would exclude scene actually shown. Warn:
        # pills near the end may still be in the sampled frame.
        if 0 <= f_idx < len(by_frame):
            per_time[i] += [
                (b[0] - 8.0, b[1] - 8.0, b[2] + 8.0, b[3] + 8.0)
                for b in by_frame[f_idx]]
        else:
            warnings.append(
                f"label/home-pin pill boxes not excluded at "
                f"t={t_sec:.2f}s: frame {f_idx} past "
                f"screen_anchors.json ({len(by_frame)} frames); "
                f"drawn pills count as scene")
    return per_time, warnings


def _pre_grade_base_frames(raw: dict, search_dirs, idx_0, idx_mid):
    """(frame_0, frame_mid, grade_declared) pre-grade base frames.

    Only when the spec declares a non-identity final grade.
    Base frames live in preview_3d/ (preview) or frames_3d/
    (build) beside the composited frames; either may be None
    when the base render is not on disk (master-only verify),
    in which case the schema grade cap is the guard and the
    caller warns.
    """
    look = raw.get("look") or {}

    def _val(name, default):
        value = look.get(name)
        return float(default) if value is None else float(value)

    grade = (_val("grade_shadow_lift", 0.0), _val("grade_gamma", 1.0),
             _val("grade_gain", 1.0), _val("grade_saturation", 1.0))
    if grade == (0.0, 1.0, 1.0, 1.0):
        return None, None, False
    found = []
    for idx in (idx_0, idx_mid):
        hit = None
        if idx is not None:
            for base in search_dirs:
                if base is None:
                    continue
                for sub in ("preview_3d", "frames_3d"):
                    cand = Path(base) / sub / f"frame_{int(idx):04d}.png"
                    if cand.is_file():
                        hit = cand
                        break
                if hit is not None:
                    break
        found.append(hit)
    return found[0], found[1], True


def resolve_frames(frame_0=None, frame_mid=None, out_dir=None,
                   spec_path=None, master=None, slug=None,
                   tmp_dir=None) -> dict:
    """Resolve frame 0 / mid-film paths plus card exclude boxes.

    Modes: explicit frame paths; --master (extract at 0 and
    duration/2, duration from the spec, ffprobe fallback);
    --out-dir (preview_comp frames nearest 0 / mid, else extract
    from <out-dir>/master.mp4). Returns mode, slug (spec slug
    unless overridden), times, paths and exclude boxes per frame.
    Extracted frames land in tmp_dir, which the caller owns.
    """
    raw = _load_spec_raw(spec_path)
    duration = float(raw["duration_sec"]) if raw.get("duration_sec") else None
    fps = float(raw["fps"]) if raw.get("fps") else None
    cards = _spec_cards(raw)
    out_dir = Path(out_dir) if out_dir else None

    if master is not None and str(master) == _MASTER_SENTINEL:
        if out_dir is None:
            raise ValueError("--master without a path needs --out-dir")
        master = out_dir / "master.mp4"
    master = Path(master) if master else None

    mode = None
    t_0, t_mid = 0.0, (duration / 2.0 if duration else None)
    if frame_0 is not None and frame_mid is not None:
        mode = "frames"
        frame_0, frame_mid = Path(frame_0), Path(frame_mid)
    elif master is not None or out_dir is not None:
        preview = _preview_frames(out_dir) if (
            out_dir is not None and master is None) else []
        if preview:
            mode = "preview_comp"
            mid_target = (duration * fps / 2.0 if duration and fps
                          else preview[-1][0] / 2.0)
            idx_0, frame_0 = min(preview, key=lambda p: abs(p[0] - 0))
            idx_mid, frame_mid = min(
                preview, key=lambda p: abs(p[0] - mid_target))
            if fps:
                t_0, t_mid = idx_0 / fps, idx_mid / fps
        else:
            mode = "master"
            master = master or (out_dir / "master.mp4")
            if duration is None:
                duration = _probe_duration(master)
            if not duration:
                raise ValueError(
                    f"no duration_sec in spec and ffprobe found none "
                    f"for {master}; pass --spec with duration_sec")
            t_0, t_mid = 0.0, duration / 2.0
            if tmp_dir is None:
                raise ValueError("master mode needs a tmp_dir for extracts")
            tmp_dir = Path(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            frame_0 = _extract_master_frame(
                master, t_0, tmp_dir / "visual_craft_frame_0000.png")
            frame_mid = _extract_master_frame(
                master, t_mid, tmp_dir / "visual_craft_frame_mid.png")
    else:
        raise ValueError(
            "give two frame paths, --out-dir, or --master")

    for path in (frame_0, frame_mid):
        if not Path(path).is_file():
            raise FileNotFoundError(f"frame not found: {path}")
    if t_mid is None:
        t_mid = duration / 2.0 if duration else 0.5

    search_dirs = [
        out_dir,
        master.parent if master else None,
        Path(frame_0).parent, Path(frame_0).parent.parent,
    ]
    truth = _truth_summary(search_dirs)
    hud_boxes, hud_warnings = _hud_exclude_boxes(
        spec_path, _frame_size(frame_0), times=(t_0, t_mid),
        dirs=search_dirs, truth=truth)
    idx_0 = int(round(t_0 * fps)) if fps else 0
    idx_mid = int(round(t_mid * fps)) if fps else None
    pre_0, pre_mid, grade_declared = _pre_grade_base_frames(
        raw, search_dirs, idx_0, idx_mid)
    if grade_declared and (pre_0 is None or pre_mid is None):
        hud_warnings.append(
            "final grade declared but pre-grade base frames not "
            "found beside the composited frames; pre-grade "
            "occupancy not measured (schema grade cap still "
            "applies)")
    return {
        "pre_grade_frame_0": pre_0,
        "pre_grade_frame_mid": pre_mid,
        "grade_declared": grade_declared,
        "mode": mode,
        "warnings": hud_warnings,
        "occupancy_waiver_reason": (
            (raw.get("look") or {}).get("occupancy_waiver_reason")),
        "slug": slug or raw.get("slug"),
        "duration_sec": duration,
        "frame_0": Path(frame_0), "frame_mid": Path(frame_mid),
        "t_0": t_0, "t_mid": t_mid,
        "exclude_boxes_0": _active_card_boxes(
            cards, truth, t_0, duration, _frame_size(frame_0),
            sparkline=(raw.get("hud") or {}).get("sparkline"))
        + hud_boxes[0],
        "exclude_boxes_mid": _active_card_boxes(
            cards, truth, t_mid, duration, _frame_size(frame_mid),
            sparkline=(raw.get("hud") or {}).get("sparkline"))
        + hud_boxes[1],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frame_0", nargs="?", type=Path, default=None,
                    help="frame 0 image (preview_comp or extracted master frame)")
    ap.add_argument("frame_mid", nargs="?", type=Path, default=None,
                    help="mid-film image")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="film out dir: preview_comp frames nearest 0/mid, "
                         "else extract from <out-dir>/master.mp4")
    ap.add_argument("--spec", type=Path, default=None,
                    help="spec.yaml for slug, duration_sec, fps and card boxes")
    ap.add_argument("--master", nargs="?", const=_MASTER_SENTINEL,
                    default=None, type=Path,
                    help="extract frames from this master mp4 at 0 and "
                         "duration/2 (default path: <out-dir>/master.mp4)")
    ap.add_argument("--slug", default=None,
                    help="film slug for golden stills (default: spec slug)")
    ap.add_argument("--golden-root", type=Path, default=None)
    ap.add_argument("--update-golden", action="store_true",
                    help="write golden stills from the resolved frames "
                         "(Mac, approved look only)")
    args = ap.parse_args(argv)
    if (args.frame_0 is None) != (args.frame_mid is None):
        ap.error("frame_0 and frame_mid come as a pair")
    if args.frame_0 is None and args.out_dir is None and args.master is None:
        ap.error("give two frame paths, --out-dir, or --master")
    if args.frame_0 is not None and args.master is not None:
        ap.error("positional frames and --master are mutually exclusive")

    with tempfile.TemporaryDirectory(prefix="visual-craft-") as tmp:
        try:
            resolved = resolve_frames(
                frame_0=args.frame_0, frame_mid=args.frame_mid,
                out_dir=args.out_dir, spec_path=args.spec,
                master=args.master, slug=args.slug, tmp_dir=tmp)
        except Exception as exc:  # gate failure, not a traceback
            print(json.dumps(
                {"passed": False,
                 "errors": [f"visual craft frame resolution failed: "
                            f"{type(exc).__name__}: {exc}"],
                 "warnings": [], "metrics": {}}, indent=2))
            return 1
        source = {"mode": resolved["mode"], "slug": resolved["slug"],
                  "frame_0": str(resolved["frame_0"]),
                  "frame_mid": str(resolved["frame_mid"]),
                  "t_0": resolved["t_0"], "t_mid": resolved["t_mid"]}
        if args.update_golden:
            if not resolved["slug"]:
                ap.error("--update-golden needs --slug or a spec slug")
            metrics = update_golden(
                resolved["slug"], resolved["frame_0"],
                resolved["frame_mid"], root=args.golden_root,
                exclude_boxes_0=resolved["exclude_boxes_0"],
                exclude_boxes_mid=resolved["exclude_boxes_mid"])
            print(json.dumps({"updated_golden": metrics,
                              "budget": golden_budget(args.golden_root),
                              "source": source}, indent=2))
            return 0
        waiver = resolved.get("occupancy_waiver_reason")
        report = check_visual_craft(
            resolved["frame_0"], resolved["frame_mid"],
            slug=resolved["slug"], golden_root=args.golden_root,
            exclude_boxes_0=resolved["exclude_boxes_0"],
            exclude_boxes_mid=resolved["exclude_boxes_mid"],
            occupancy_bounds=(0.008, OCCUPANCY_MAX) if waiver
            else (OCCUPANCY_MIN, OCCUPANCY_MAX),
            pre_grade_frame_0=resolved.get("pre_grade_frame_0"),
            pre_grade_frame_mid=resolved.get("pre_grade_frame_mid"))
        report["warnings"].extend(resolved.get("warnings") or [])
        if waiver:
            # Explicit spec waiver, counted in metrics, never silent:
            # line-art orbit systems cannot meet a hero-disc floor.
            report["metrics"]["occupancy_waiver_reason"] = waiver
            report["warnings"].append(
                f"occupancy floor waived by spec: {waiver}")
        report["source"] = source
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
