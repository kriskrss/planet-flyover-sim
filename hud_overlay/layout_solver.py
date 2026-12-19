"""Temporal-smoothed HUD label layout solver preventing overlaps and frame jumps."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from hud_overlay.draw_hud import (
    format_distance,
    format_star_clock,
    measure_clock_box,
    measure_hook_box,
    measure_label_size,
)
from hud_overlay.safe_zones import (
    CLOCK_BAND_Y,
    HOOK_BAND_Y,
    LABEL_BAND_Y,
    LEFT_X,
    RIGHT_X_LOWER,
    BBox,
    clamp_box_to_safe_zone,
    max_right_x_for_band,
)

if TYPE_CHECKING:
    from hud_overlay.cards import ResolvedCard


@dataclass(frozen=True)
class AnchorInput:
    """Projected 2D anchor point and physical readout for one tracked body."""

    name: str
    u: float
    v: float
    z_cam: float
    in_frame: bool
    value_text: str
    priority: float = 0.0
    r_px: float = 0.0


@dataclass(frozen=True)
class SolvedLabel:
    """Resolved 2D HUD label box and leader line geometry for one body on one frame."""

    name: str
    anchor_u: float
    anchor_v: float
    text: str
    value_text: str
    box: BBox
    elbow_xy: tuple[float, float]
    attach_xy: tuple[float, float]
    alpha: float = 1.0


@dataclass(frozen=True)
class FrameLayout:
    """Complete non-overlapping HUD layout for one frame."""

    frame: int
    t_sec: float
    t_yr: float
    hook_box: BBox
    clock_box: BBox
    labels: list[SolvedLabel] = field(default_factory=list)
    cards: list[ResolvedCard] = field(default_factory=list)


def _isotonic_space_1d(
    desired_centers: list[float],
    heights: list[float],
    min_gap: float,
    y_min: float,
    y_max: float,
) -> list[float]:
    """Project ordered 1D centers onto non-overlapping intervals within [y_min, y_max].

    Uses Pool-Adjacent-Violators (L2-optimal monotone spacing projection).
    """
    n = len(desired_centers)
    if n == 0:
        return []

    half_h = [h * 0.5 for h in heights]
    # Cumulative minimum center offsets s[i] so cy[i] - s[i] is non-decreasing.
    offsets = [0.0] * n
    for i in range(1, n):
        offsets[i] = offsets[i - 1] + half_h[i - 1] + min_gap + half_h[i]

    lo = y_min + half_h[0]
    hi = y_max - half_h[-1] - offsets[-1]
    if hi < lo:
        # Fallback if column capacity is saturated: pack uniformly inside [y_min, y_max].
        total_h = sum(heights)
        avail = max(0.0, (y_max - y_min) - total_h)
        gap = avail / max(1, n - 1) if n > 1 else 0.0
        out: list[float] = []
        cursor = y_min
        for h in heights:
            out.append(cursor + h * 0.5)
            cursor += h + gap
        return out

    shifted = [max(lo, min(hi, desired_centers[i] - offsets[i])) for i in range(n)]

    # PAV blocks: [sum_val, count]
    blocks: list[list[float]] = []
    for val in shifted:
        blocks.append([val, 1.0])
        while len(blocks) >= 2:
            mean_prev = blocks[-2][0] / blocks[-2][1]
            mean_curr = blocks[-1][0] / blocks[-1][1]
            if mean_prev > mean_curr:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break

    z_sol: list[float] = []
    for total, count in blocks:
        mean = max(lo, min(hi, total / count))
        z_sol.extend([mean] * int(count))

    return [z_sol[i] + offsets[i] for i in range(n)]


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if open line segments p1-p2 and q1-q2 cross properly."""
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    return (o1 * o2 < -1e-6) and (o3 * o4 < -1e-6)


def _count_leader_crossings(
    anchors: Sequence[AnchorInput],
    boxes: Sequence[BBox],
) -> int:
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for a, b in zip(anchors, boxes):
        elbow, attach = _right_column_elbow(a.u, a.v, b)
        segs.append(((a.u, a.v), elbow))
        segs.append((elbow, attach))
    crossings = 0
    for i in range(len(anchors)):
        for j in range(i + 1, len(anchors)):
            for s1 in (segs[2 * i], segs[2 * i + 1]):
                for s2 in (segs[2 * j], segs[2 * j + 1]):
                    if _segments_intersect(s1[0], s1[1], s2[0], s2[1]):
                        crossings += 1
    return crossings


def _uncross_docked_2opt(
    ord_anchors: Sequence[AnchorInput],
    ord_sizes: Sequence[tuple[float, float]],
    solved_y: list[float],
    right_col_x1: float,
    width: int,
    height: int,
    prev: Mapping[str, tuple[float, float]],
    max_slew_px: float,
    min_gap_px: float,
    y_min: float,
    y_max: float,
) -> tuple[list[AnchorInput], list[tuple[float, float]], list[float]]:
    """Run bounded 2-opt pairwise swaps on docked slots to eliminate leader-line crossings."""
    n = len(ord_anchors)
    if n < 2:
        return list(ord_anchors), list(ord_sizes), list(solved_y)

    anchors_cur = list(ord_anchors)
    sizes_cur = list(ord_sizes)
    ys_cur = list(solved_y)

    def _make_boxes(szs: Sequence[tuple[float, float]], ys: Sequence[float]) -> list[BBox]:
        out: list[BBox] = []
        for (bw, bh), cy in zip(szs, ys):
            x1 = min(right_col_x1, max_right_x_for_band(cy - bh * 0.5, cy + bh * 0.5, width, height))
            out.append(BBox(x1 - bw, cy - bh * 0.5, x1, cy + bh * 0.5, kind="label"))
        return out

    best_cross = _count_leader_crossings(anchors_cur, _make_boxes(sizes_cur, ys_cur))
    if best_cross == 0:
        return anchors_cur, sizes_cur, ys_cur

    for _ in range(n * 2):
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                # Respect slew limit if both labels were already visible on previous frame.
                yi, yj = ys_cur[i], ys_cur[j]
                if anchors_cur[i].name in prev and abs(yj - prev[anchors_cur[i].name][1]) > max_slew_px:
                    continue
                if anchors_cur[j].name in prev and abs(yi - prev[anchors_cur[j].name][1]) > max_slew_px:
                    continue
                cand_a = list(anchors_cur)
                cand_s = list(sizes_cur)
                cand_a[i], cand_a[j] = cand_a[j], cand_a[i]
                cand_s[i], cand_s[j] = cand_s[j], cand_s[i]
                cand_ys = _isotonic_space_1d(
                    ys_cur,
                    [s[1] for s in cand_s],
                    min_gap=min_gap_px,
                    y_min=y_min,
                    y_max=y_max,
                )
                c = _count_leader_crossings(cand_a, _make_boxes(cand_s, cand_ys))
                if c < best_cross:
                    anchors_cur, sizes_cur, ys_cur = cand_a, cand_s, cand_ys
                    best_cross = c
                    improved = True
                    break
            if improved or best_cross == 0:
                break
        if not improved or best_cross == 0:
            break
    return anchors_cur, sizes_cur, ys_cur


def _right_column_elbow(
    anchor_u: float,
    anchor_v: float,
    box: BBox,
    r_px: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute a clean two-segment leader line from (anchor_u, anchor_v) to box left edge."""
    attach = (box.x0 - 4.0, (box.y0 + box.y1) * 0.5)
    start_u, start_v = anchor_u, anchor_v
    if r_px > 4.0:
        du = attach[0] - anchor_u
        dv = attach[1] - anchor_v
        dist = math.hypot(du, dv)
        if dist > r_px + 6.0:
            start_u = anchor_u + (du / dist) * (r_px + 3.0)
            start_v = anchor_v + (dv / dist) * (r_px + 3.0)
    dx = attach[0] - start_u
    dy = attach[1] - start_v
    if dx >= 24.0:
        elbow_x = start_u + min(abs(dy) * 0.75 + 14.0, dx * 0.55)
    elif dx >= 0.0:
        elbow_x = start_u + dx * 0.5
    else:
        # Anchor lies to the right of the docked box; attach at right edge if safer.
        attach = (box.x1 + 4.0, (box.y0 + box.y1) * 0.5)
        elbow_x = start_u + (attach[0] - start_u) * 0.5
    return (elbow_x, attach[1]), attach


def _radial_elbow(
    anchor_u: float,
    anchor_v: float,
    box: BBox,
) -> tuple[tuple[float, float], tuple[float, float]]:
    cx, cy = box.center
    if cx >= anchor_u:
        attach = (box.x0 - 4.0, cy)
    else:
        attach = (box.x1 + 4.0, cy)
    elbow = ((anchor_u + attach[0]) * 0.5, attach[1])
    return elbow, attach


def _resolve_2d_collisions(
    boxes: list[BBox],
    reserved: list[BBox],
    min_gap: float,
    width: int,
    height: int,
    prev_centers: Mapping[str, tuple[float, float]] | None = None,
    max_slew_px: float | None = None,
    max_iters: int = 160,
) -> list[BBox]:
    """Iteratively separate 2D callout boxes from each other and from reserved bands."""
    current = list(boxes)
    sy = float(height) / 1920.0
    sx = float(width) / 1080.0
    y_min = LABEL_BAND_Y[0] * sy
    y_max = LABEL_BAND_Y[1] * sy
    prev = prev_centers or {}

    def _clamp_label(b: BBox) -> BBox:
        bw, bh = b.width, b.height
        ny0 = max(y_min, min(b.y0, y_max - bh))
        if max_slew_px is not None and b.label_id in prev:
            py = prev[b.label_id][1]
            cy = max(py - max_slew_px, min(py + max_slew_px, ny0 + bh * 0.5))
            ny0 = max(y_min, min(cy - bh * 0.5, y_max - bh))
        ny1 = ny0 + bh
        right_lim = max_right_x_for_band(ny0, ny1, width=width, height=height)
        left_lim = LEFT_X * sx
        nx0 = max(left_lim, min(b.x0, right_lim - bw))
        return BBox(x0=nx0, y0=ny0, x1=nx0 + bw, y1=ny1, kind=b.kind, label_id=b.label_id)

    current = [_clamp_label(b) for b in current]

    for _ in range(max_iters):
        moved = False
        for i in range(len(current)):
            for res in reserved:
                if current[i].intersects(res, margin=min_gap):
                    bw, bh = current[i].width, current[i].height
                    if current[i].center[1] < res.center[1]:
                        ny0 = res.y0 - min_gap - bh
                    else:
                        ny0 = res.y1 + min_gap
                    current[i] = _clamp_label(
                        BBox(
                            x0=current[i].x0,
                            y0=ny0,
                            x1=current[i].x0 + bw,
                            y1=ny0 + bh,
                            kind=current[i].kind,
                            label_id=current[i].label_id,
                        )
                    )
                    moved = True

            for j in range(i + 1, len(current)):
                a, b = current[i], current[j]
                if not a.intersects(b, margin=min_gap):
                    continue
                ax, ay = a.center
                bx, by = b.center
                overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0) + min_gap
                overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0) + min_gap

                # Prefer horizontal separation when vertical slew budget is tight.
                can_push_y = True
                if max_slew_px is not None:
                    if (a.label_id in prev and abs(ay - prev[a.label_id][1]) >= max_slew_px * 0.9) or (
                        b.label_id in prev and abs(by - prev[b.label_id][1]) >= max_slew_px * 0.9
                    ):
                        can_push_y = False

                if can_push_y and overlap_y <= overlap_x:
                    push = overlap_y * 0.5 + 0.5
                    sgn = -1.0 if ay <= by else 1.0
                    current[i] = _clamp_label(
                        BBox(a.x0, a.y0 + sgn * push, a.x1, a.y1 + sgn * push, a.kind, a.label_id)
                    )
                    current[j] = _clamp_label(
                        BBox(b.x0, b.y0 - sgn * push, b.x1, b.y1 - sgn * push, b.kind, b.label_id)
                    )
                else:
                    push = overlap_x * 0.5 + 0.5
                    sgn = -1.0 if ax <= bx else 1.0
                    current[i] = _clamp_label(
                        BBox(a.x0 + sgn * push, a.y0, a.x1 + sgn * push, a.y1, a.kind, a.label_id)
                    )
                    current[j] = _clamp_label(
                        BBox(b.x0 - sgn * push, b.y0, b.x1 - sgn * push, b.y1, a.kind, b.label_id)
                    )
                moved = True
        if not moved:
            break

    # If dense clustering still leaves any conflict, resolve cleanly with constrained 1D spacing.
    has_conflict = any(
        current[i].intersects(current[j], margin=min_gap)
        for i in range(len(current))
        for j in range(i + 1, len(current))
    )
    if has_conflict and current:
        order = sorted(
            range(len(current)),
            key=lambda k: (
                prev[current[k].label_id][1] if current[k].label_id in prev else current[k].center[1],
                current[k].label_id,
            ),
        )
        heights = [current[k].height for k in order]
        centers = _isotonic_space_1d(
            [current[k].center[1] for k in order],
            heights,
            min_gap=min_gap,
            y_min=y_min,
            y_max=y_max,
        )
        if max_slew_px is not None:
            for _ in range(4):
                changed = False
                for idx, k in enumerate(order):
                    lbl_id = current[k].label_id
                    if lbl_id in prev:
                        py = prev[lbl_id][1]
                        if abs(centers[idx] - py) > max_slew_px:
                            centers[idx] = py + max(
                                -max_slew_px, min(max_slew_px, centers[idx] - py)
                            )
                            changed = True
                if not changed:
                    break
                centers = _isotonic_space_1d(
                    centers,
                    heights,
                    min_gap=min_gap,
                    y_min=y_min,
                    y_max=y_max,
                )
        for idx, k in enumerate(order):
            b = current[k]
            bh = b.height
            ny0 = centers[idx] - bh * 0.5
            right_lim = max_right_x_for_band(ny0, ny0 + bh, width=width, height=height)
            left_lim = LEFT_X * sx
            nx0 = max(left_lim, min(b.x0, right_lim - b.width))
            current[k] = BBox(nx0, ny0, nx0 + b.width, ny0 + bh, b.kind, b.label_id)

    return current


class HudLayoutSolver:
    """Solves non-overlapping, safe-zone-compliant, temporally smooth HUD layouts."""

    def __init__(
        self,
        mode: str = "right_column_docked",
        max_visible_labels: int = 14,
        min_gap_px: float = 10.0,
        max_slew_px: float = 10.0,
        smooth_alpha: float = 0.28,
        width: int = 1080,
        height: int = 1920,
        fonts_dir: Path | str | None = None,
        fade_frames: int = 10,
    ) -> None:
        if mode not in ("right_column_docked", "radial_callout"):
            raise ValueError(f"Unsupported star_label_mode '{mode}'")
        self.mode = mode
        self.max_visible_labels = int(max_visible_labels)
        self.min_gap_px = float(min_gap_px)
        self.max_slew_px = float(max_slew_px)
        self.smooth_alpha = float(smooth_alpha)
        self.width = int(width)
        self.height = int(height)
        self.fonts_dir = fonts_dir
        self.fade_frames = max(1, int(fade_frames))

    def _select_visible_anchors(
        self,
        anchors: Sequence[AnchorInput],
        active_prev: set[str],
    ) -> list[AnchorInput]:
        """Select up to max_visible_labels targets in front of the camera inside frame bounds."""
        edge_enter = 18.0
        edge_stay = 4.0
        candidates: list[AnchorInput] = []
        for a in anchors:
            if a.z_cam <= 0.0:
                continue
            margin = edge_stay if a.name in active_prev else edge_enter
            if (
                margin <= a.u <= (self.width - margin)
                and margin <= a.v <= (self.height - margin)
            ):
                candidates.append(a)

        # Keep highest priority items; break ties deterministically by name.
        candidates.sort(key=lambda a: (-float(a.priority), a.name))
        return candidates[: self.max_visible_labels]

    def solve_frame(
        self,
        frame: int,
        t_sec: float,
        t_yr: float,
        anchors: Sequence[AnchorInput],
        hook_lines: list[str],
        rate_label: str,
        prev_centers: Mapping[str, tuple[float, float]] | None = None,
        clock_text_override: str | None = None,
        cards: Sequence[ResolvedCard] | None = None,
        clock_format: str = "standard",
    ) -> FrameLayout:
        """Solve non-overlapping HUD layout for one frame given optional previous centers and cards."""
        prev = prev_centers or {}
        sx = float(self.width) / 1080.0
        sy = float(self.height) / 1920.0
        active_cards = [c for c in (cards or ()) if float(c.alpha) > 0.004]
        card_boxes = [c.box for c in active_cards]

        hook_box = clamp_box_to_safe_zone(
            measure_hook_box(hook_lines, width=self.width, height=self.height, fonts_dir=self.fonts_dir),
            width=self.width,
            height=self.height,
        )
        clock_text = (clock_text_override if clock_text_override is not None
                      else format_star_clock(t_yr, auto_scale=clock_format == "auto_scale"))
        clock_box = clamp_box_to_safe_zone(
            measure_clock_box(
                clock_text,
                rate_label,
                width=self.width,
                height=self.height,
                fonts_dir=self.fonts_dir,
            ),
            width=self.width,
            height=self.height,
        )

        # Label vertical band sits strictly between hook_box and clock_box with >= min_gap_px margin.
        y_min = max(LABEL_BAND_Y[0] * sy, hook_box.y1 + max(12.0, self.min_gap_px))
        y_max = min(LABEL_BAND_Y[1] * sy, clock_box.y0 - max(12.0, self.min_gap_px))

        selected = self._select_visible_anchors(anchors, set(prev.keys()))
        if not selected:
            return FrameLayout(
                frame=frame,
                t_sec=t_sec,
                t_yr=t_yr,
                hook_box=hook_box,
                clock_box=clock_box,
                cards=list(active_cards),
            )

        sizes = [
            measure_label_size(a.name, a.value_text, scale=sy, fonts_dir=self.fonts_dir)
            for a in selected
        ]
        # 3D hero-disc repulsion obstacles for planets, rings, or black-hole horizons.
        disc_obstacles = [
            BBox(
                x0=a.u - (a.r_px + 8.0),
                y0=a.v - (a.r_px + 8.0),
                x1=a.u + (a.r_px + 8.0),
                y1=a.v + (a.r_px + 8.0),
                kind="hero_disc",
                label_id=f"disc_{a.name}",
            )
            for a in anchors
            if a.z_cam > 0.0 and a.r_px > 4.0
        ]

        if self.mode == "right_column_docked":
            # Uniformly dock right edge inside lower-right safe zone (x <= 890 at 1080p).
            right_col_x1 = (RIGHT_X_LOWER - 8.0) * sx
            max_lbl_w = max((s[0] for s in sizes), default=120.0)
            col_x0 = right_col_x1 - max_lbl_w

            # Card avoidance is per label box, never a whole-column band snap
            # (Fix 9): the old band restriction teleported every label when a
            # card edge crossed col_x0, even when the label boxes sat clear
            # of the card (polaris-not-always Frame 245: 287.79 px jump).
            # Individual boxes are shifted in the placement loop below, and
            # any vertical displacement is slew-limited after spacing.
            eff_y_min, eff_y_max = y_min, y_max

            desired_y: list[float] = []
            for idx, a in enumerate(selected):
                h = sizes[idx][1]
                raw_y = max(eff_y_min + h * 0.5, min(eff_y_max - h * 0.5, a.v))
                if a.name in prev:
                    py = prev[a.name][1]
                    blended = py + self.smooth_alpha * (raw_y - py)
                    step = max(-self.max_slew_px * 0.75, min(self.max_slew_px * 0.75, blended - py))
                    raw_y = py + step
                desired_y.append(raw_y)

            order = sorted(
                range(len(selected)),
                key=lambda i: (
                    prev[selected[i].name][1] if selected[i].name in prev else desired_y[i],
                    selected[i].name,
                ),
            )
            ord_anchors = [selected[i] for i in order]
            ord_sizes = [sizes[i] for i in order]
            ord_desired = [desired_y[i] for i in order]
            ord_heights = [s[1] for s in ord_sizes]

            solved_y = _isotonic_space_1d(
                ord_desired,
                ord_heights,
                min_gap=self.min_gap_px,
                y_min=eff_y_min,
                y_max=eff_y_max,
            )

            # Enforce slew-rate bound for labels present on the previous frame via alternating projection.
            for _ in range(8):
                changed = False
                for idx, a in enumerate(ord_anchors):
                    if a.name in prev:
                        py = prev[a.name][1]
                        if abs(solved_y[idx] - py) > self.max_slew_px:
                            solved_y[idx] = py + max(
                                -self.max_slew_px, min(self.max_slew_px, solved_y[idx] - py)
                            )
                            changed = True
                if not changed:
                    break
                solved_y = _isotonic_space_1d(
                    solved_y,
                    ord_heights,
                    min_gap=self.min_gap_px,
                    y_min=eff_y_min,
                    y_max=eff_y_max,
                )
            # The slew clamp is applied last (Fix 9): re-running the spacing
            # solve after clamping used to override the 15 px bound.
            for idx, a in enumerate(ord_anchors):
                if a.name in prev:
                    py = prev[a.name][1]
                    solved_y[idx] = py + max(
                        -self.max_slew_px, min(self.max_slew_px, solved_y[idx] - py)
                    )

            ord_anchors, ord_sizes, solved_y = _uncross_docked_2opt(
                ord_anchors=ord_anchors,
                ord_sizes=ord_sizes,
                solved_y=solved_y,
                right_col_x1=right_col_x1,
                width=self.width,
                height=self.height,
                prev=prev,
                max_slew_px=self.max_slew_px,
                min_gap_px=self.min_gap_px,
                y_min=eff_y_min,
                y_max=eff_y_max,
            )
            # Final slew clamp after uncrossing as well (Fix 9): nothing after
            # this point may move a continuing label more than max_slew_px.
            for idx, a in enumerate(ord_anchors):
                if a.name in prev:
                    py = prev[a.name][1]
                    solved_y[idx] = py + max(
                        -self.max_slew_px, min(self.max_slew_px, solved_y[idx] - py)
                    )

            labels: list[SolvedLabel] = []
            for idx, a in enumerate(ord_anchors):
                bw, bh = ord_sizes[idx]
                cy = solved_y[idx]
                x1 = min(right_col_x1, max_right_x_for_band(cy - bh * 0.5, cy + bh * 0.5, self.width, self.height))
                box = clamp_box_to_safe_zone(
                    BBox(
                        x0=x1 - bw,
                        y0=cy - bh * 0.5,
                        x1=x1,
                        y1=cy + bh * 0.5,
                        kind="label",
                        label_id=a.name,
                    ),
                    width=self.width,
                    height=self.height,
                )
                # Neighbour fit (Fix 11): an avoidance move must fit
                # between the previous placed label and the next slot's
                # spaced box, or it pushes this label into a neighbour
                # and fails Gate B2. The isotonic spacing already left
                # min_gap between slots; a move that cannot fit is
                # skipped, so the label covers the obstacle instead of
                # overlapping its neighbour (covering a small hero disc
                # is not a gate failure; overlapping a label is).
                def _neighbour_fits(y0: float) -> bool:
                    lo = labels[-1].box.y1 + self.min_gap_px if labels else eff_y_min
                    if idx + 1 < len(ord_anchors):
                        hi = (
                            solved_y[idx + 1]
                            - ord_sizes[idx + 1][1] * 0.5
                            - self.min_gap_px
                            - bh
                        )
                    else:
                        hi = eff_y_max - bh
                    return lo <= y0 <= hi

                def _avoid_y(y0_down: float, y0_up: float, cur_y0: float) -> float | None:
                    """Pick the nearer clear side of an obstacle that fits between neighbours.

                    Each candidate is slew-limited against the previous
                    frame and clamped to the label band first. Returns
                    None when neither side fits.
                    """
                    for y0 in sorted((y0_down, y0_up), key=lambda y: abs(y - cur_y0)):
                        if a.name in prev:
                            prev_cy = prev[a.name][1]
                            cand_cy = y0 + bh * 0.5
                            y0 = (
                                prev_cy
                                + max(-self.max_slew_px, min(self.max_slew_px, cand_cy - prev_cy))
                                - bh * 0.5
                            )
                        y0 = max(eff_y_min, min(eff_y_max - bh, y0))
                        if _neighbour_fits(y0):
                            return y0
                    return None

                # Shift box horizontally if a card overlaps this specific row:
                # try shifting right into the upper safe band first (for
                # left-docked cards like precession_card), then left of cb.x0.
                for cb in card_boxes:
                    if box.intersects(cb, margin=self.min_gap_px):
                        nx0 = cb.x1 + self.min_gap_px
                        max_right = max_right_x_for_band(
                            box.y0, box.y1, self.width, self.height
                        )
                        if nx0 + bw <= max_right:
                            box = BBox(nx0, box.y0, nx0 + bw, box.y1, kind="label", label_id=a.name)
                        elif cb.x0 - self.min_gap_px - bw >= LEFT_X * sx:
                            nx1 = cb.x0 - self.min_gap_px
                            box = BBox(nx1 - bw, box.y0, nx1, box.y1, kind="label", label_id=a.name)
                # Per-box vertical fallback (Fix 9): if the box still intersects
                # a card (no horizontal room), move it to the nearer clear side
                # of that card that fits within [eff_y_min, eff_y_max - bh],
                # slew-limited against the previous frame so the avoidance
                # itself can never teleport the label. Fix 11: the move must
                # also fit between the neighbouring labels; if neither side
                # fits, the label keeps its spaced position.
                for cb in card_boxes:
                    if box.intersects(cb, margin=self.min_gap_px):
                        y0_down = cb.y1 + self.min_gap_px
                        y0_up = cb.y0 - self.min_gap_px - bh
                        new_y0 = _avoid_y(y0_down, y0_up, box.y0)
                        if new_y0 is None:
                            continue
                        nx1 = min(
                            box.x1,
                            max_right_x_for_band(
                                new_y0, new_y0 + bh, self.width, self.height
                            ),
                        )
                        box = BBox(nx1 - bw, new_y0, nx1, new_y0 + bh, kind="label", label_id=a.name)
                # Hero-disc repulsion (Fix 10): disc_obstacles were built from
                # anchor r_px but never applied in docked mode. Push the label
                # to the nearer clear side of the disc that fits within
                # [eff_y_min, eff_y_max - bh], slew-limited like the card
                # fallback so the repulsion cannot teleport it either.
                # Fix 11: the push must also fit between the neighbouring
                # labels; if neither side fits, the label keeps its spaced
                # position and covers the disc instead of overlapping a
                # neighbouring label.
                for ob in disc_obstacles:
                    if box.intersects(ob, margin=self.min_gap_px):
                        y0_down = ob.y1 + self.min_gap_px
                        y0_up = ob.y0 - self.min_gap_px - bh
                        new_y0 = _avoid_y(y0_down, y0_up, box.y0)
                        if new_y0 is None:
                            continue
                        nx1 = min(
                            box.x1,
                            max_right_x_for_band(
                                new_y0, new_y0 + bh, self.width, self.height
                            ),
                        )
                        box = BBox(nx1 - bw, new_y0, nx1, new_y0 + bh, kind="label", label_id=a.name)
                elbow, attach = _right_column_elbow(a.u, a.v, box, r_px=a.r_px)
                labels.append(
                    SolvedLabel(
                        name=a.name,
                        anchor_u=a.u,
                        anchor_v=a.v,
                        text=a.name,
                        value_text=a.value_text,
                        box=box,
                        elbow_xy=elbow,
                        attach_xy=attach,
                    )
                )
            return FrameLayout(
                frame=frame,
                t_sec=t_sec,
                t_yr=t_yr,
                hook_box=hook_box,
                clock_box=clock_box,
                labels=labels,
                cards=list(active_cards),
            )

        # Radial callout mode (push beyond 3D hero disc radius + avoid cards and hero discs).
        cx_scr, cy_scr = self.width * 0.5, self.height * 0.5
        raw_boxes: list[BBox] = []
        for idx, a in enumerate(selected):
            bw, bh = sizes[idx]
            dx = a.u - cx_scr
            dy = a.v - cy_scr
            norm = max((dx * dx + dy * dy) ** 0.5, 1.0)
            offset_dist = (
                max(70.0 * sx, a.r_px + max(bw, bh) * 0.5 + 16.0)
                if a.r_px > 0.0
                else 70.0 * sx
            )
            target_cx = a.u + (dx / norm) * offset_dist
            target_cy = a.v + (dy / norm) * offset_dist

            if a.name in prev:
                px, py = prev[a.name]
                target_cx = px + max(-self.max_slew_px, min(self.max_slew_px, self.smooth_alpha * (target_cx - px)))
                target_cy = py + max(-self.max_slew_px, min(self.max_slew_px, self.smooth_alpha * (target_cy - py)))

            raw_boxes.append(
                BBox(
                    x0=target_cx - bw * 0.5,
                    y0=target_cy - bh * 0.5,
                    x1=target_cx + bw * 0.5,
                    y1=target_cy + bh * 0.5,
                    kind="label",
                    label_id=a.name,
                )
            )

        resolved = _resolve_2d_collisions(
            raw_boxes,
            reserved=[hook_box, clock_box] + card_boxes + disc_obstacles,
            min_gap=self.min_gap_px,
            width=self.width,
            height=self.height,
            prev_centers=prev,
            max_slew_px=self.max_slew_px,
        )
        labels_rad: list[SolvedLabel] = []
        for a, box in zip(selected, resolved):
            elbow, attach = _radial_elbow(a.u, a.v, box)
            labels_rad.append(
                SolvedLabel(
                    name=a.name,
                    anchor_u=a.u,
                    anchor_v=a.v,
                    text=a.name,
                    value_text=a.value_text,
                    box=box,
                    elbow_xy=elbow,
                    attach_xy=attach,
                )
            )
        return FrameLayout(
            frame=frame,
            t_sec=t_sec,
            t_yr=t_yr,
            hook_box=hook_box,
            clock_box=clock_box,
            labels=labels_rad,
            cards=list(active_cards),
        )

    def solve_sequence(
        self,
        frames_anchors: Sequence[dict[str, Any]],
        hook_lines: list[str],
        rate_labels: Sequence[str] | None = None,
        distance_unit: str = "ly",
        distance_decimals: int = 1,
        priority_map: Mapping[str, float] | None = None,
        cards_per_frame: Sequence[Sequence[ResolvedCard]] | None = None,
    ) -> list[FrameLayout]:
        """Solve temporally smoothed layouts across all frames with smooth cosine alpha fades."""
        layouts: list[FrameLayout] = []
        prev_centers: dict[str, tuple[float, float]] = {}
        prio = priority_map or {}

        for idx, frame_rec in enumerate(frames_anchors):
            frame_num = int(frame_rec.get("frame", idx))
            t_sec = float(frame_rec.get("t_sec", 0.0))
            t_yr = float(frame_rec.get("t_yr", 0.0))
            r_label = (
                str(rate_labels[idx])
                if rate_labels is not None
                else str(frame_rec.get("rate_label", ""))
            )
            raw_anchors = frame_rec.get("anchors", {})
            anchor_inputs: list[AnchorInput] = []
            for name, info in raw_anchors.items():
                if "value_text" in info:
                    val_txt = str(info["value_text"])
                elif "dist_ly" in info:
                    val_txt = format_distance(info["dist_ly"], unit=distance_unit, decimals=distance_decimals)
                else:
                    val_txt = str(info.get("value", ""))
                anchor_inputs.append(
                    AnchorInput(
                        name=str(name),
                        u=float(info["u"]),
                        v=float(info["v"]),
                        z_cam=float(info["z_cam"]),
                        in_frame=bool(info["in_frame"]),
                        value_text=val_txt,
                        priority=float(info.get("priority", prio.get(name, 0.0))),
                        r_px=float(info.get("r_px", 0.0)),
                    )
                )

            frame_cards = cards_per_frame[idx] if cards_per_frame is not None and idx < len(cards_per_frame) else None
            solved = self.solve_frame(
                frame=frame_num,
                t_sec=t_sec,
                t_yr=t_yr,
                anchors=anchor_inputs,
                hook_lines=hook_lines,
                rate_label=r_label,
                prev_centers=prev_centers,
                cards=frame_cards,
            )
            layouts.append(solved)
            prev_centers = {lbl.name: lbl.box.center for lbl in solved.labels}

        # Apply smooth cosine fade-in / fade-out ramps on entering/exiting labels.
        n_tot = len(layouts)
        if n_tot > 1 and self.fade_frames > 1:
            presence: dict[str, list[int]] = {}
            for f_i, lay in enumerate(layouts):
                for lbl in lay.labels:
                    presence.setdefault(lbl.name, []).append(f_i)

            spans_by_name: dict[str, list[tuple[int, int]]] = {}
            for name, frames_list in presence.items():
                spans: list[tuple[int, int]] = []
                s = frames_list[0]
                e = frames_list[0]
                for f_i in frames_list[1:]:
                    if f_i == e + 1:
                        e = f_i
                    else:
                        spans.append((s, e))
                        s = e = f_i
                spans.append((s, e))
                spans_by_name[name] = spans

            k = float(self.fade_frames)
            for f_i, lay in enumerate(layouts):
                new_labels: list[SolvedLabel] = []
                for lbl in lay.labels:
                    alpha = 1.0
                    for s, e in spans_by_name.get(lbl.name, ()):
                        if s <= f_i <= e:
                            if s > 0:
                                age_in = float(f_i - s + 1)
                                if age_in < k:
                                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * age_in / k)))
                            if e < n_tot - 1:
                                rem_out = float(e - f_i + 1)
                                if rem_out < k:
                                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * rem_out / k)))
                            break
                    new_labels.append(
                        SolvedLabel(
                            name=lbl.name,
                            anchor_u=lbl.anchor_u,
                            anchor_v=lbl.anchor_v,
                            text=lbl.text,
                            value_text=lbl.value_text,
                            box=lbl.box,
                            elbow_xy=lbl.elbow_xy,
                            attach_xy=lbl.attach_xy,
                            alpha=round(max(0.0, min(1.0, alpha)), 4),
                        )
                    )
                layouts[f_i] = FrameLayout(
                    frame=lay.frame,
                    t_sec=lay.t_sec,
                    t_yr=lay.t_yr,
                    hook_box=lay.hook_box,
                    clock_box=lay.clock_box,
                    labels=new_labels,
                    cards=lay.cards,
                )
        return layouts
