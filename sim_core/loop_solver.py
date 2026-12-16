"""Periodic loop and hook epoch tools for Rig v3 Phase 2.

D1 default: the hook is built at bake level. Frame 0 opens on the payoff
geometry with trails pre-rolled. No post-render jump-cut flash is spliced in.

This module holds the pure math behind that choice:
- C2 periodic cubic splines for camera paths that close on themselves.
- Loop closure error measurement for Gate B3.
- Payoff epoch solving, so t0 can shift onto the high action geometry.
- Synodic and integer period spans for physically exact loop timelines.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def periodic_spline(points, times, query_times):
    """Evaluate a C2 periodic cubic spline through points at query times.

    Args:
        points: Array of shape (n, dim) or (n,) with the knot values.
            The last point does not need to repeat the first. If it does
            repeat the first and its time closes the period, it is kept.
        times: Strictly increasing knot times, length n, at least 4 knots
            for a periodic cubic (scipy requirement after closure).
        query_times: Times to evaluate. Values outside the knot range wrap
            into the period, so pos(T) equals pos(0) by construction.

    Returns:
        (pos, vel) arrays. pos has shape (len(query_times), dim) for 2D
        input or (len(query_times),) for 1D input. vel matches pos.
    """
    pts = np.asarray(points, dtype=float)
    t = np.asarray(times, dtype=float)
    q = np.asarray(query_times, dtype=float)
    if pts.ndim not in (1, 2):
        raise ValueError("points must be 1D or 2D")
    if t.ndim != 1 or len(t) != len(pts):
        raise ValueError("times must be 1D with one entry per point")
    if len(t) < 3:
        raise ValueError("periodic spline needs at least 3 knots")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")

    period = t[-1] - t[0]
    # scipy periodic splines need the endpoint value to equal the start
    # value. If the caller gave open knots, close them explicitly with a
    # wrapped final knot one median step past the last knot.
    if not np.allclose(pts[0], pts[-1]):
        step = float(np.median(np.diff(t)))
        t = np.concatenate([t, [t[-1] + step]])
        pts = np.concatenate([pts, pts[:1]], axis=0)
        period = t[-1] - t[0]

    spline = CubicSpline(t, pts, bc_type="periodic", axis=0)
    wrapped = t[0] + np.mod(q - t[0], period)
    pos = spline(wrapped)
    vel = spline(wrapped, 1)
    return pos, vel


def loop_closure_error(pos, vel=None):
    """Measure how well a sampled path closes on itself.

    Args:
        pos: Array of shape (n, dim) or (n,). First and last samples are
            compared. For a seamless loop the last sample is the frame that
            would follow the final rendered frame, or the final frame
            itself when the caller sampled a closed path.
        vel: Optional matching velocity array.

    Returns:
        Dict with pos_error (Euclidean norm of last minus first) and
        vel_error (same for velocity, or None when vel is not given).
    """
    p = np.asarray(pos, dtype=float)
    if len(p) < 2:
        raise ValueError("loop_closure_error needs at least 2 samples")
    result = {"pos_error": float(np.linalg.norm(p[-1] - p[0]))}
    if vel is None:
        result["vel_error"] = None
    else:
        v = np.asarray(vel, dtype=float)
        if v.shape != p.shape:
            raise ValueError("vel must match pos shape")
        result["vel_error"] = float(np.linalg.norm(v[-1] - v[0]))
    return result


def solve_hook_epoch(times, score):
    """Return the time of maximum score, refined by a parabola.

    The score is any payoff measure sampled over candidate epochs, for
    example inverse distance at closest approach or braid separation rate.
    The discrete peak is refined with the three points around it so the
    hook epoch is not limited to the sample grid. Peaks at the array edge
    return the edge time without refinement.

    Returns:
        (epoch, peak_score) as floats. peak_score is the refined parabola
        vertex value, or the sample value at an edge.
    """
    t = np.asarray(times, dtype=float)
    s = np.asarray(score, dtype=float)
    if t.ndim != 1 or s.ndim != 1 or len(t) != len(s) or len(t) == 0:
        raise ValueError("times and score must be equal length 1D arrays")
    idx = int(np.argmax(s))
    if idx == 0 or idx == len(t) - 1:
        return float(t[idx]), float(s[idx])
    x0, x1, x2 = t[idx - 1], t[idx], t[idx + 1]
    y0, y1, y2 = s[idx - 1], s[idx], s[idx + 1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0:
        return float(x1), float(y1)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a >= 0:
        return float(x1), float(y1)
    vertex_x = -b / (2.0 * a)
    if not (x0 <= vertex_x <= x2):
        return float(x1), float(y1)
    c = y1 - a * x1 * x1 - b * x1
    vertex_y = a * vertex_x * vertex_x + b * vertex_x + c
    return float(vertex_x), float(vertex_y)


def synodic_period(p1, p2):
    """Synodic period of two orbiting bodies from their orbital periods.

    Returns 1 / |1/p1 - 1/p2| in the same unit as the inputs. Raises when
    the periods are equal, because the geometry then never repeats
    relative to itself on a finite span.
    """
    if p1 <= 0 or p2 <= 0:
        raise ValueError("periods must be positive")
    rate = abs(1.0 / p1 - 1.0 / p2)
    if rate == 0.0:
        raise ValueError("equal periods have no finite synodic period")
    return 1.0 / rate


def integer_period_span(period, target_duration):
    """Nearest exact integer multiple of period to target_duration.

    A loop timeline built on an integer number of periods returns every
    body to its start phase, so the seam is exact by construction.

    Returns:
        (n, span) where n is the integer period count, at least 1, and
        span equals n * period.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    if target_duration <= 0:
        raise ValueError("target_duration must be positive")
    n = max(1, int(round(target_duration / period)))
    return n, n * period


def retime_u(u_values, from_dur, to_dur):
    """Map normalized beat positions between durations.

    Beat space u in [0, 1] is duration independent, so retiming a beat
    from one cut length to another is the identity in u space. This
    helper exists so callers state the mapping explicitly and so invalid
    durations fail early. Returns a float numpy array copy.
    """
    if from_dur <= 0 or to_dur <= 0:
        raise ValueError("durations must be positive")
    u = np.asarray(u_values, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("u values must lie in [0, 1]")
    return u.copy()
