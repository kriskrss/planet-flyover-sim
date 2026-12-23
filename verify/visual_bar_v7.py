"""Rig v7 visual quality bar V1-V7 (Phase 1, plan doc 101).

Pure pixel metrics over sampled frames plus ``screen_anchors.json``
anchor records. This module measures; the wiring lives in
``verify_visual_craft`` (preview + master) and ``verify_pixel_gate``
(master), which resolve frames, HUD exclude boxes, banding and WCAG
contrast identically and hand them here. A check that cannot be
measured on a ``visual_bar: v7`` film is an error naming the missing
input, never a silent pass: the Dec 17 defect was a dim disc and a
hidden Neptune passing gates that never looked at them.

Bands (hard gate / batch-calibrator target):
  V1 occupancy at u=0, .25, .50, .85   4.5..58%   / 8..46%
  V2 thumbnail contrast, hero area     >=0.22, >=8% / >=0.28
  V3 hero internal structure           worlds >=0.055, plasma/shell >=0.065
  V4 emissive halo falloff             0.035..0.220, monotonic decay
  V5 HDR highlight punch (awe/emissive) p99.5 >=0.62, white <=6%
  V6 anchor clarity (Neptune Guard)    disc contrast >=0.12,
                                       swarm tint separation >=0.10
  V7 banding / WCAG / temporal jump    Mach <=0.02, WCAG >=4.5,
                                       adjacent occupancy jump <=0.08

Anchor records come from screen_anchors.json: ``{name, u, v, r_px,
in_frame, visual_kind, emissive, featured, visual_radius_scale,
swarm_color_hex}``. ``visual_radius_scale`` converts the label
radius to the drawn hero radius (a black-hole rung anchors on its
shadow radius; the disc draws to 1.73x that). Anchors without the
v7 metadata (pre-v7 renders) are classified by name so an old
anchors file still measures something honest instead of nothing.
"""
from __future__ import annotations

import math

import numpy as np

from verify.verify_visual_craft import (
    OCCUPANCY_LUMA,
    _as_luma,
    _keep_mask,
    halo_excess,
    scene_occupancy,
    surface_std,
    thumbnail_metrics,
)

SAMPLE_US = (0.0, 0.25, 0.50, 0.85)
OCC_MIN, OCC_MAX = 0.045, 0.58
THUMB_CONTRAST_MIN = 0.22
HERO_AREA_MIN = 0.08
SURFACE_STD_WORLD_MIN = 0.055
GRADIENT_STD_PLASMA_MIN = 0.065
HALO_MIN, HALO_MAX = 0.035, 0.220
P995_MIN = 0.62
WHITE_FRAC_MAX = 0.06
ANCHOR_CONTRAST_MIN = 0.12
SWARM_SEPARATION_MIN = 0.10
BANDING_MAX = 0.02
WCAG_MIN = 4.5
TEMPORAL_JUMP_MAX = 0.08

_WORLD_NAMES = {
    "mercury", "venus", "earth", "mars", "jupiter", "saturn",
    "uranus", "neptune", "moon", "io", "europa", "ganymede",
    "callisto", "titan", "enceladus", "phobos", "pluto", "charon",
    "ceres",
}
_EMISSIVE_HINTS = ("sun", "star", "pulsar", "ton 618", "sagittarius",
                   "m87", "black hole", "milky way", "fermi")


def classify_anchor(anchor: dict) -> dict:
    """Normalise one anchor record to the v7 measurement shape."""
    name = str(anchor.get("name") or "")
    low = name.strip().lower()
    kind = anchor.get("visual_kind")
    if kind not in ("world", "plasma", "shell"):
        if low in _WORLD_NAMES:
            kind = "world"
        elif any(h in low for h in _EMISSIVE_HINTS):
            kind = "plasma"
        else:
            kind = "shell"
    emissive = anchor.get("emissive")
    if emissive is None:
        emissive = kind in ("plasma", "shell")
    scale = float(anchor.get("visual_radius_scale") or 1.0)
    r_px = float(anchor.get("r_px") or 0.0) * scale
    center = anchor.get("center")
    if center is None and anchor.get("u") is not None:
        center = (float(anchor["u"]), float(anchor["v"]))
    return {
        "name": name,
        "center": center,
        "r_px": r_px,
        "visual_kind": kind,
        "emissive": bool(emissive),
        "featured": bool(anchor.get("featured", True)),
        "in_frame": bool(anchor.get("in_frame", True)),
        "swarm_color_hex": anchor.get("swarm_color_hex"),
    }


def _dist(shape, center):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)


def annulus_fraction(shape, center, r, lo, hi) -> float:
    """Share of the lo*r..hi*r annulus that lies inside the frame.

    A hero disc larger than the frame (TON 618 frame 0: anchor
    r_px 2057 on a 1080x1920 frame, camera inside the disc) has
    no measurable halo or contrast annulus; scoring it 0.000
    fails V4/V6 on geometry, not on pixels. Below 25% in-frame
    the sample is skipped for that anchor and the bar must be
    measured at another sampled u, or V4/V6 report unmeasurable.
    """
    if r <= 0:
        return 0.0
    dist = _dist(shape, center)
    ann = (dist >= lo * r) & (dist <= hi * r)
    full = math.pi * ((hi * r) ** 2 - (lo * r) ** 2)
    return float(ann.sum() / full) if full > 0 else 0.0


def anchor_contrast(frame, center, r, exclude_boxes=()) -> float:
    """How strongly a featured disc reads as a body (V6).

    Max of disc-mean vs 1.5r..2.5r annulus median (absolute) and
    half the disc internal luma range (p90-p10). The annulus term
    alone fails two readable cases measured Dec 18 2026: Neptune
    at crescent phase (disc mean 0.114, annulus 0.035, contrast
    0.081, but a bright lit limb and textured disc) and Earth in
    front of the bright cosmic shells (disc 0.737, annulus
    0.757). A hidden flat disc scores near 0 on both terms;
    same-tint swarm camouflage is caught by swarm separation.
    """
    luma = _as_luma(frame).astype(float) / 255.0
    dist = _dist(luma.shape, center)
    keep = _keep_mask(luma.shape, exclude_boxes)
    disc = (dist <= r) & keep
    ann = (dist >= 1.5 * r) & (dist <= 2.5 * r) & keep
    if disc.sum() < 16 or ann.sum() < 16:
        return 0.0
    vs_annulus = abs(luma[disc].mean() - np.median(luma[ann]))
    internal = 0.5 * (np.percentile(luma[disc], 90)
                      - np.percentile(luma[disc], 10))
    return float(max(vs_annulus, internal))


def gradient_std(frame, center, r, exclude_boxes=()) -> float:
    """Std of luma gradient magnitude inside 0.85r interior (plasma/shell V3).

    Restricted to the disc interior (dist <= 0.85r, matching surface_std) so
    the sharp outer rim jump against black space does not pass a flat untextured
    cutout circle. Filamented plasma and nested volumetric shells spread
    gradients across the interior; a flat white/colored circle scores ~0.
    """
    luma = _as_luma(frame).astype(float) / 255.0
    gy, gx = np.gradient(luma)
    grad = np.hypot(gx, gy)
    dist = _dist(luma.shape, center)
    region = (dist <= 0.85 * r) & _keep_mask(luma.shape, exclude_boxes)
    if region.sum() < 16:
        return 0.0
    return float(grad[region].std() * 8.0)


def halo_profile(frame, center, r, exclude_boxes=()) -> list[float]:
    """Mean luma in halo annuli minus far background, inner first."""
    luma = _as_luma(frame).astype(float) / 255.0
    dist = _dist(luma.shape, center)
    keep = _keep_mask(luma.shape, exclude_boxes)
    far = (dist > 2.5 * r) & keep
    bg = float(np.median(luma[far])) if far.sum() >= 16 else 0.0
    out = []
    for lo, hi in ((1.05, 1.30), (1.30, 1.60), (1.60, 2.20)):
        ann = (dist >= lo * r) & (dist <= hi * r) & keep
        out.append(float(luma[ann].mean() - bg) if ann.sum() >= 16 else 0.0)
    return out


def _hex_rgb(hex_color: str):
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return None
    try:
        return np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)],
                        dtype=float) / 255.0
    except ValueError:
        return None


def swarm_separation(frame_rgb, center, r, swarm_hex, exclude_boxes=()):
    """Distance between disc mean colour and moon-swarm tint.

    Neptune camouflaged in same-hex moon dots scores near 0; a
    textured blue disc against pale desaturated dots scores high.
    Needs an RGB frame; returns None on luma-only input.
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    tint = _hex_rgb(swarm_hex)
    if tint is None:
        return None
    if np.issubdtype(arr.dtype, np.floating):
        rgb = arr[..., :3].astype(float)
        if rgb.size and float(rgb.max()) > 1.0:
            rgb = rgb / 255.0
    else:
        rgb = arr[..., :3].astype(float) / 255.0
    dist = _dist(rgb.shape[:2], center)
    disc = (dist <= 0.85 * r) & _keep_mask(rgb.shape[:2], exclude_boxes)
    if disc.sum() < 16:
        return None
    mean = rgb[disc].mean(axis=0)
    return float(np.linalg.norm(mean - tint) / math.sqrt(3.0))


def check_v7(samples, *, banding=None, wcag=None,
             adjacent_occupancies=None, awe=False,
             require_temporal=True, has_cards=True,
             text_contrast=None) -> dict:
    """Run V1-V7 over sampled frames.

    ``samples`` is a list of dicts, one per sampled u:
    ``{u, frame, exclude_boxes, anchors}`` where frame is an RGB or
    luma array / PIL image / path and anchors are raw
    screen_anchors records for that frame. ``banding`` and ``wcag``
    are the worst measured Mach score and card contrast across the
    samples (None banding means no qualifying tiles; None wcag is
    an error). ``adjacent_occupancies`` is a list of
    (occ, occ_next_frame) pairs from consecutive frames; sparse
    preview samples are not adjacent and must not be passed as if
    they were.
    """
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {"samples": []}
    if not samples:
        return {"passed": False,
                "errors": ["V1-V7: no sampled frames supplied"],
                "warnings": [], "metrics": metrics}

    v3_measured = v4_measured = v6_measured = 0
    emissive_seen = False

    for sample in samples:
        u = float(sample.get("u", 0.0))
        frame = sample["frame"]
        boxes = sample.get("exclude_boxes") or ()
        anchors = [classify_anchor(a) for a in sample.get("anchors") or ()]
        row: dict = {"u": u, "anchors": []}

        occ = scene_occupancy(frame, boxes)
        row["occupancy"] = round(occ, 4)
        if not OCC_MIN <= occ <= OCC_MAX:
            errors.append(
                f"V1 occupancy {occ:.1%} at u={u:.2f} outside "
                f"{OCC_MIN:.1%}..{OCC_MAX:.0%}")

        luma = _as_luma(frame)
        keep = _keep_mask(luma.shape, boxes)
        vals = luma[keep]
        p995 = float(np.percentile(vals, 99.5) / 255.0) if vals.size else 0.0
        white = float((vals >= 250).mean()) if vals.size else 0.0
        row["p995"] = round(p995, 4)
        row["white_frac"] = round(white, 4)

        for anchor in anchors:
            if not anchor["featured"] or not anchor["in_frame"]:
                continue
            center, r = anchor["center"], anchor["r_px"]
            if center is None or r <= 0:
                continue
            if anchor["emissive"]:
                emissive_seen = True
            arow = {"name": anchor["name"], "r_px": round(r, 1),
                    "visual_kind": anchor["visual_kind"]}
            # Disc mostly behind a HUD card or off-frame: the
            # visible sliver cannot judge internal structure
            # (Neptune behind the beat card at u=0.25, surface_std
            # 0.019 on the cap above the card). Skip the sample;
            # V3 must measure at another u.
            _disc = _dist(luma.shape, center) <= r
            _disc_frac = float((_disc & keep).sum()
                               / max(1.0, math.pi * r * r))
            if r >= 28 and _disc_frac < 0.35:
                arow["v3_skipped"] = "disc mostly HUD-covered/off-frame"
            elif r >= 28:
                if anchor["visual_kind"] == "world":
                    value = surface_std(frame, center, 0.85 * r, boxes)
                    floor = SURFACE_STD_WORLD_MIN
                    arow["surface_std"] = round(value, 4)
                else:
                    value = gradient_std(frame, center, r, boxes)
                    floor = GRADIENT_STD_PLASMA_MIN
                    arow["gradient_std"] = round(value, 4)
                v3_measured += 1
                if value < floor:
                    errors.append(
                        f"V3 {anchor['name']} internal structure "
                        f"{value:.3f} below {floor} at u={u:.2f} "
                        "(flat fill, dim uniform ring, or empty shell)")
            if anchor["emissive"] and r >= 20 and (
                    annulus_fraction(luma.shape, center, r, 1.05, 1.60)
                    < 0.25
                    or float((_dist(luma.shape, center) > 2.5 * r).mean())
                    < 0.01):
                # Annulus off-frame, or no far background left in
                # frame to subtract (TON u=0.50: r_px 497, far
                # region under 1% of frame, halo_excess returned
                # a fake 0.000 while the profile read 0.16).
                arow["v4_skipped"] = "halo annulus/background off-frame"
            elif anchor["emissive"] and r >= 20:
                halo = halo_excess(frame, center, r, boxes)
                profile = halo_profile(frame, center, r, boxes)
                arow["halo_excess"] = round(halo, 4)
                arow["halo_profile"] = [round(p, 4) for p in profile]
                v4_measured += 1
                if not HALO_MIN <= halo <= HALO_MAX:
                    errors.append(
                        f"V4 {anchor['name']} halo_excess {halo:.3f} "
                        f"outside {HALO_MIN}..{HALO_MAX} at u={u:.2f} "
                        "(hard-edged cutout or runaway glare)")
                if profile[1] > profile[0] + 0.02 or \
                        profile[2] > profile[1] + 0.02:
                    errors.append(
                        f"V4 {anchor['name']} halo does not decay "
                        f"monotonically at u={u:.2f}: "
                        f"{[round(p, 3) for p in profile]}")
            if r >= 20 and (annulus_fraction(
                    luma.shape, center, r, 1.5, 2.5) < 0.25
                    or _disc_frac < 0.35):
                arow["v6_skipped"] = (
                    "contrast annulus off-frame or disc HUD-covered")
            elif r >= 20:
                contrast = anchor_contrast(frame, center, r, boxes)
                arow["contrast"] = round(contrast, 4)
                v6_measured += 1
                if contrast < ANCHOR_CONTRAST_MIN:
                    errors.append(
                        f"V6 {anchor['name']} disc contrast "
                        f"{contrast:.3f} below {ANCHOR_CONTRAST_MIN} "
                        f"at u={u:.2f} (featured body hidden or "
                        "camouflaged)")
                if anchor["swarm_color_hex"]:
                    sep = swarm_separation(
                        frame, center, r, anchor["swarm_color_hex"], boxes)
                    arow["swarm_separation"] = (
                        round(sep, 4) if sep is not None else None)
                    if sep is None:
                        errors.append(
                            f"V6 {anchor['name']} swarm separation "
                            "unmeasurable: RGB frame required")
                    elif sep < SWARM_SEPARATION_MIN:
                        errors.append(
                            f"V6 {anchor['name']} swarm tint "
                            f"separation {sep:.3f} below "
                            f"{SWARM_SEPARATION_MIN} at u={u:.2f} "
                            "(planet and moon dots share a fill)")
            row["anchors"].append(arow)
        metrics["samples"].append(row)

    first = samples[0]
    thumb = thumbnail_metrics(first["frame"],
                              first.get("exclude_boxes") or ())
    metrics["thumbnail"] = thumb
    if thumb["contrast_p98_p50"] < THUMB_CONTRAST_MIN:
        errors.append(
            f"V2 thumbnail contrast {thumb['contrast_p98_p50']:.3f} "
            f"below {THUMB_CONTRAST_MIN} at 270x480")
    frame0 = _as_luma(first["frame"])
    frame_px = float(frame0.shape[0] * frame0.shape[1])
    hero_area = 0.0
    featured0 = []
    for raw in first.get("anchors") or ():
        anchor = classify_anchor(raw)
        if anchor["featured"] and anchor["in_frame"] and anchor["r_px"]:
            featured0.append(anchor)
            hero_area = max(
                hero_area,
                min(1.0, math.pi * anchor["r_px"] ** 2 / frame_px))
    # Group heroes (four moon systems, nested cosmic shells) read
    # at feed size as a group, not as one disc: the largest single
    # disc was 1.6% on four-moons frame 0 while the four systems
    # fill the middle of the frame. Footprint = occupied pixels
    # (luma > 10/255, the occupancy threshold) inside the featured
    # anchors' bounding box, over frame area. Two tiny dots in
    # opposite corners cannot game it: empty bbox pixels do not
    # count.
    footprint = 0.0
    if len(featured0) >= 2:
        h0, w0 = frame0.shape
        x_lo = max(0, int(min(a["center"][0] - a["r_px"]
                              for a in featured0)))
        x_hi = min(w0, int(max(a["center"][0] + a["r_px"]
                               for a in featured0)) + 1)
        y_lo = max(0, int(min(a["center"][1] - a["r_px"]
                              for a in featured0)))
        y_hi = min(h0, int(max(a["center"][1] + a["r_px"]
                               for a in featured0)) + 1)
        if x_hi > x_lo and y_hi > y_lo:
            keep0 = _keep_mask(frame0.shape,
                               first.get("exclude_boxes") or ())
            region = frame0[y_lo:y_hi, x_lo:x_hi]
            keep_region = keep0[y_lo:y_hi, x_lo:x_hi]
            footprint = float(
                ((region > OCCUPANCY_LUMA) & keep_region).sum() / frame_px)
    metrics["hero_footprint_frac"] = round(footprint, 4)
    hero_area = max(hero_area, footprint)
    metrics["hero_area_frac"] = round(hero_area, 4)
    if hero_area < HERO_AREA_MIN:
        errors.append(
            f"V2 hero area {hero_area:.1%} below {HERO_AREA_MIN:.0%} "
            "at frame 0 (no featured anchor reads at feed size)")

    if awe or emissive_seen:
        v5_per_u = []
        for row in metrics["samples"]:
            u_val = float(row["u"])
            p995_ok = row["p995"] >= P995_MIN
            white_ok = row["white_frac"] <= WHITE_FRAC_MAX
            v5_per_u.append({
                "u": u_val,
                "p995": row["p995"],
                "white_frac": row["white_frac"],
                "passed": bool(p995_ok and white_ok),
            })
            if not p995_ok:
                errors.append(
                    f"V5 p99.5 {row['p995']:.3f} below {P995_MIN} "
                    f"at u={u_val:.2f} (under-exposed emissive hero)")
            if not white_ok:
                errors.append(
                    f"V5 white_frac {row['white_frac']:.1%} above "
                    f"{WHITE_FRAC_MAX:.0%} at u={u_val:.2f} "
                    "(clipped whiteout)")
        metrics["v5_per_u"] = v5_per_u
    else:
        metrics["v5_status"] = "not_gated_no_awe_or_emissive_anchor"

    if v3_measured == 0:
        errors.append(
            "V3 unmeasurable: no featured anchor with r_px >= 28 "
            "in sampled frames (screen_anchors.json missing or "
            "hero never large enough to judge)")
    if emissive_seen and v4_measured == 0:
        errors.append(
            "V4 unmeasurable: emissive anchor present but none "
            "with r_px >= 20 in sampled frames")
    if v6_measured == 0:
        errors.append(
            "V6 unmeasurable: no featured anchor with r_px >= 20 "
            "in sampled frames (Neptune Guard cannot run)")

    metrics["banding"] = banding
    metrics["wcag"] = wcag
    metrics["has_cards"] = bool(has_cards)
    if banding is None:
        warnings.append(
            "V7 banding not scored: no qualifying dark-gradient "
            "tiles in sampled frames")
    elif banding > BANDING_MAX:
        errors.append(f"V7 Mach banding {banding:.4f} above {BANDING_MAX}")
    if has_cards:
        if wcag is None:
            errors.append(
                "V7 WCAG unmeasurable: no card contrast measured on "
                "sampled frames")
        elif wcag < WCAG_MIN:
            errors.append(f"V7 WCAG contrast {wcag:.2f} below {WCAG_MIN}")
    else:
        metrics["wcag_status"] = "card_free_opt_out"
        if text_contrast is not None:
            metrics["text_contrast"] = round(float(text_contrast), 3)
            if float(text_contrast) < WCAG_MIN:
                errors.append(
                    f"V7 borderless text contrast {float(text_contrast):.2f} "
                    f"below {WCAG_MIN}")
        elif wcag is not None and wcag < WCAG_MIN:
            errors.append(f"V7 WCAG contrast {wcag:.2f} below {WCAG_MIN}")
    if adjacent_occupancies:
        jumps = [abs(b - a) for a, b in adjacent_occupancies]
        metrics["temporal_jumps"] = [round(j, 4) for j in jumps]
        if max(jumps) > TEMPORAL_JUMP_MAX:
            errors.append(
                f"V7 adjacent-frame occupancy jump {max(jumps):.3f} "
                f"above {TEMPORAL_JUMP_MAX} (pop-in or Euler wobble)")
    elif require_temporal:
        errors.append(
            "V7 temporal continuity unmeasurable: no adjacent-frame "
            "occupancy pairs supplied")
    else:
        metrics["temporal_status"] = "not_measured_this_mode"

    return {"passed": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}
