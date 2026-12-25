"""Name tags that follow bodies in a kit film.

The whole film is planned before the first frame: each tag gets the one side of
its body that stays clear the longest, and fades out before it would touch a
caption, the counter, another tag, another body or the edge of the safe area.
So a tag never jumps from side to side and never pops off.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from hud_overlay.minimal_narrated import minimal_frame_layout, tag_box
from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

SIDES = ("right", "left", "above", "below")
FADE_SEC = 0.35
MIN_SHOWN_SEC = 1.2       # shorter flashes cannot be read, so they are dropped
BLINK_SEC = 3.0           # a tag that comes back sooner than this looks like a mistake
# Rings and glowing discs reach past the ball itself.
REACH = {"saturn": 2.35, "black_hole": 2.7, "voyager": 2.2}
COUNTER_BOX = (68.0, 1372.0, 430.0, 1474.0)  # at 1080x1920


def _clash(a, b, margin: float) -> bool:
    return (a[0] < b[2] + margin and b[0] < a[2] + margin
            and a[1] < b[3] + margin and b[1] < a[3] + margin)


def _touches_disc(box, x: float, y: float, r: float) -> bool:
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return math.hypot(dx, dy) < r


def _fade(ok: np.ndarray, fps: float) -> np.ndarray:
    """Opacity that is zero wherever ``ok`` is false and eases in and out."""
    n = len(ok)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    ok = ok.copy()
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < MIN_SHOWN_SEC * fps:
            ok[a:b] = False
    if not ok.any():
        return np.zeros(n)
    off = np.flatnonzero(~ok)
    if not len(off):
        return np.ones(n)
    gap = np.abs(np.arange(n)[:, None] - off[None, :]).min(axis=1) / fps
    x = np.clip(gap / FADE_SEC, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def blinks(alpha: np.ndarray, fps: float) -> list[tuple[float, float]]:
    """Short gaps in the middle of a tag, as (gone, back) in seconds."""
    edge = np.flatnonzero(np.diff((np.asarray(alpha) > 0.5).astype(int)))
    gone = [i for i in edge if alpha[i] > 0.5]
    back = [i for i in edge if alpha[i] <= 0.5]
    out = []
    for a in gone:
        b = next((x for x in back if x > a), None)
        if b is not None and (b - a) / fps < BLINK_SEC:
            out.append(((a + 1) / fps, (b + 1) / fps))
    return out


def plan(spec: Any, actor: Any, track: dict[str, np.ndarray], width: int, height: int
         ) -> dict[str, dict[str, Any]]:
    """{body name: side, text, note and opacity in every frame}."""
    tagged = [(i, b) for i, b in enumerate(actor.bodies) if b.tag is not None]
    if not tagged:
        return {}
    fps, k = float(spec.fps), width / 1080.0
    x, y, z, r = (track[c] for c in ("x", "y", "z", "r_px"))
    reach = np.array([REACH.get(b.look, 1.0) for b in actor.bodies])
    wide = r * reach
    n = len(x)
    size, step = (width, height), 3
    text = [[b for _n, b in minimal_frame_layout(spec, i / fps, i, size=size)["boxes"]]
            for i in range(0, n, step)]
    if getattr(spec.hud, "live_counter", None) is not None:
        for boxes in text:
            boxes.append(tuple(v * k for v in COUNTER_BOX))

    # The edges of this picture; a split screen gives it only a part of the frame.
    top, bottom = track["top"], track["bottom"]
    out: dict[str, dict[str, Any]] = {}
    taken: list[list[tuple]] = [[] for _ in range(n)]
    for i, b in tagged:
        name, note = b.tag.text or b.name, b.tag.note
        end = b.tag.end_sec if b.tag.end_sec is not None else n / fps
        t = np.arange(n) / fps
        want = (t >= b.tag.start_sec) & (t <= end) & (z[:, i] > 0.05)
        want &= (x[:, i] > 0) & (x[:, i] < width) & (y[:, i] > top) & (y[:, i] < bottom)
        # Hidden behind a nearer body: no tag.
        for j in range(x.shape[1]):
            if j != i and actor.bodies[j].look != "voyager":  # its thin frame hides nothing
                want &= ~((z[:, j] > 0.05) & (z[:, j] < z[:, i]) & (np.hypot(
                    x[:, j] - x[:, i], y[:, j] - y[:, i]) < r[:, j] - 0.3 * r[:, i]))
        best, best_boxes, best_score = None, [], 0.0
        for side in SIDES:
            ok, boxes = want.copy(), [None] * n
            for f in np.flatnonzero(want):
                box = boxes[f] = tag_box(name, note, side, x[f, i], y[f, i], wide[f, i], k)
                ok[f] = (box[1] >= top[f] and box[3] <= bottom[f] and is_box_in_safe_zone(BBox(*box), width=width, height=height)[0]
                         and not any(_clash(box, o, 14.0 * k)
                                     for o in (*text[min(f // step, len(text) - 1)],
                                               *text[min(f // step + 1, len(text) - 1)],
                                               *taken[f]))
                         and not any(j != i and z[f, j] > 0.05 and r[f, j] > 3.0 * k
                                     and _touches_disc(box, x[f, j], y[f, j], wide[f, j] + 6.0 * k)
                                     for j in range(x.shape[1])))
            alpha = _fade(ok, fps)
            # A side that keeps the tag up without a break beats a slightly longer one.
            score = alpha.sum() - 1.5 * fps * len(blinks(alpha, fps))
            if best is None or score > best_score * 1.05:
                best_score = score
                best = {"side": side, "text": name, "note": note, "alpha": alpha,
                        "reach": float(reach[i]),
                        "wanted_sec": float(want.sum() / fps)}
                best_boxes = boxes
        for f in np.flatnonzero(best["alpha"] > 0.0):
            taken[f].append(best_boxes[f])
        out[b.name] = best
    return out


def problems(actor: Any, tags: dict[str, dict[str, Any]], fps: float, limit: int
             ) -> list[str]:
    out = []
    if tags and limit < 1:
        return ["name tags are switched off: set hud.max_callouts to 3"]
    if tags:
        at_once = np.sum([v["alpha"] > 0.0 for v in tags.values()], axis=0)
        if at_once.max() > limit:
            out.append(f"{at_once.max()} name tags show at once at {at_once.argmax() / fps:.1f} s "
                       f"(limit {limit}): give them different start_sec and end_sec")
    for name, v in tags.items():
        shown = float((v["alpha"] > 0.5).sum() / fps)
        if shown < MIN_SHOWN_SEC:
            out.append(f"the tag of {name} never has a clear place to show: change its "
                       "start_sec and end_sec, or the camera")
    return out
