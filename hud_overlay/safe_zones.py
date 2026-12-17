"""Dual-platform 1080x1920 Shorts and Reels safe-zone geometry."""

from __future__ import annotations

from dataclasses import dataclass

# Reference 1080x1920 dual-platform safe boundaries from SIMULATION-RUBRIC.md.
REF_WIDTH = 1080.0
REF_HEIGHT = 1920.0
LEFT_X = 64.0
TOP_Y = 180.0
BOTTOM_Y = 1540.0
RIGHT_X_UPPER = 1016.0
RIGHT_X_LOWER = 890.0
ICON_SPLIT_Y = 920.0

# Reserved vertical layout bands at 1080x1920 (minimum 16 px separation).
HOOK_BAND_Y = (188.0, 336.0)
LABEL_BAND_Y = (352.0, 1372.0)
CLOCK_BAND_Y = (1388.0, 1532.0)


@dataclass(frozen=True)
class BBox:
    """Axis-aligned pixel bounding box (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = ""
    label_id: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def intersects(self, other: BBox, margin: float = 0.0) -> bool:
        """Return True if this box overlaps or comes closer than margin px to other."""
        return not (
            (self.x1 + margin) <= other.x0
            or (other.x1 + margin) <= self.x0
            or (self.y1 + margin) <= other.y0
            or (other.y1 + margin) <= self.y0
        )

    def iou(self, other: BBox) -> float:
        """Compute intersection-over-union between two bounding boxes."""
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        iw = max(0.0, ix1 - ix0)
        ih = max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = self.width * self.height
        area_b = other.width * other.height
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def min_distance(self, other: BBox) -> float:
        """Return Euclidean gap between two boxes (0.0 if overlapping)."""
        dx = max(0.0, other.x0 - self.x1, self.x0 - other.x1)
        dy = max(0.0, other.y0 - self.y1, self.y0 - other.y1)
        return (dx * dx + dy * dy) ** 0.5


def safe_bounds_for_resolution(width: int = 1080, height: int = 1920) -> dict[str, float]:
    """Scale dual-platform safe-zone margins proportionally for the given resolution."""
    sx = float(width) / REF_WIDTH
    sy = float(height) / REF_HEIGHT
    return {
        "left_x": LEFT_X * sx,
        "top_y": TOP_Y * sy,
        "bottom_y": BOTTOM_Y * sy,
        "right_x_upper": RIGHT_X_UPPER * sx,
        "right_x_lower": RIGHT_X_LOWER * sx,
        "icon_split_y": ICON_SPLIT_Y * sy,
    }


def max_right_x_for_band(
    y0: float,
    y1: float,
    width: int = 1080,
    height: int = 1920,
) -> float:
    """Return maximum allowed x1 for a box spanning [y0, y1] without touching icon stack."""
    b = safe_bounds_for_resolution(width=width, height=height)
    if float(y1) > b["icon_split_y"]:
        return b["right_x_lower"]
    return b["right_x_upper"]


def is_box_in_safe_zone(
    box: BBox,
    width: int = 1080,
    height: int = 1920,
    tol: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Check whether box fits inside the Shorts + Reels dual-platform safe polygon."""
    b = safe_bounds_for_resolution(width=width, height=height)
    violations: list[str] = []

    if box.x0 < b["left_x"] - tol:
        violations.append(f"x0={box.x0:.1f} < left_x={b['left_x']:.1f}")
    if box.y0 < b["top_y"] - tol:
        violations.append(f"y0={box.y0:.1f} < top_y={b['top_y']:.1f}")
    if box.y1 > b["bottom_y"] + tol:
        violations.append(f"y1={box.y1:.1f} > bottom_y={b['bottom_y']:.1f}")

    max_right = max_right_x_for_band(box.y0, box.y1, width=width, height=height)
    if box.x1 > max_right + tol:
        violations.append(
            f"x1={box.x1:.1f} > right_x={max_right:.1f} for y=[{box.y0:.1f}, {box.y1:.1f}]"
        )
    return (len(violations) == 0, violations)


def clamp_box_to_safe_zone(
    box: BBox,
    width: int = 1080,
    height: int = 1920,
    padding: float = 0.0,
) -> BBox:
    """Shift a box minimally so it stays inside the dual-platform safe zone."""
    b = safe_bounds_for_resolution(width=width, height=height)
    bw = box.width
    bh = box.height

    y0 = max(b["top_y"] + padding, min(box.y0, b["bottom_y"] - padding - bh))
    y1 = y0 + bh
    max_right = max_right_x_for_band(y0, y1, width=width, height=height) - padding
    x0 = max(b["left_x"] + padding, min(box.x0, max_right - bw))
    x1 = x0 + bw
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1, kind=box.kind, label_id=box.label_id)


def place_box_avoiding(
    box_w: float,
    box_h: float,
    preferred: tuple[float, float],
    avoid_boxes=(),
    width: int = 1080,
    height: int = 1920,
    margin: float = 10.0,
) -> tuple[float, float, float, float] | None:
    """Place a box near preferred (x0, y0), clear of avoid boxes.

    Candidate origins are the preferred point plus slots just past
    each avoid box edge; every candidate is clamped into the safe
    zone (right edge depends on the band the box ends in) and must
    clear every avoid box by margin. The clean candidate with the
    smallest displacement from preferred wins, so a static HUD
    element (mission pill, Lissajous panel) keeps one fixed slot
    for the whole film instead of colliding with the hook card at
    its legacy top position. None when no candidate fits clean.
    """
    b = safe_bounds_for_resolution(width=width, height=height)
    avoids = [tuple(float(v) for v in box) for box in avoid_boxes or ()]
    xs = {float(preferred[0])}
    ys = {float(preferred[1])}
    for ax0, ay0, ax1, ay1 in avoids:
        xs.add(ax1 + margin)
        xs.add(ax0 - margin - box_w)
        ys.add(ay1 + margin)
        ys.add(ay0 - margin - box_h)
    best = None
    for cand_y in ys:
        y0 = max(b["top_y"], min(cand_y, b["bottom_y"] - box_h))
        y1 = y0 + box_h
        right = max_right_x_for_band(y0, y1, width=width, height=height)
        for cand_x in xs:
            x0 = max(b["left_x"], min(cand_x, right - box_w))
            x1 = x0 + box_w
            if x1 > right + 1e-6 or y1 > b["bottom_y"] + 1e-6:
                continue
            box = (x0, y0, x1, y1)
            if any(not (x1 + margin <= a[0] or a[2] + margin <= x0
                        or y1 + margin <= a[1] or a[3] + margin <= y0)
                   for a in avoids):
                continue
            disp = (abs(x0 - preferred[0]) + abs(y0 - preferred[1]),
                    abs(y0 - preferred[1]), abs(x0 - preferred[0]))
            if best is None or disp < best[0]:
                best = (disp, box)
    return best[1] if best is not None else None
