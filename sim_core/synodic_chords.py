"""Accumulating synodic chord web and conjunction finder (Rig v7 P3).

Two planets on near-circular orbits stamp a persistent chord
between them every few simulated days. Over one resonance cycle
the chords accumulate into the petal pattern: Earth and Venus draw
five petals in 8 Earth orbits because Venus completes 13.004
orbits in the same span, and the 0.004 orbit drift (about 0.9
days) is why the flower does not close exactly. This module owns
the geometry and the truth; the bake feeds it ephemeris positions
and the runner draws the stamped chords with birth-frame
visibility.

Periods are sidereal, cited: Earth 365.256363004 d and Venus
224.70079922 d (JPL approximate planetary positions, Standish
1992, Table 1 mean elements; the same periods the ephemeris bake
reproduces). The synodic period follows from them, it is not
rounded to the 8:13 ratio.
"""

from __future__ import annotations

import math

import numpy as np

EARTH_PERIOD_DAYS = 365.256363004
VENUS_PERIOD_DAYS = 224.70079922
PERIOD_CITATION = (
    "Sidereal periods: Earth 365.256363004 d, Venus 224.70079922 d "
    "(JPL approximate planetary positions, Standish 1992).")


def synodic_period_days(
    period_a_days: float = EARTH_PERIOD_DAYS,
    period_b_days: float = VENUS_PERIOD_DAYS,
) -> float:
    """Synodic period of two same-direction orbits, in days."""
    return abs(1.0 / (1.0 / float(period_a_days)
                      - 1.0 / float(period_b_days)))


def resonance_truth(
    span_days: float,
    period_a_days: float = EARTH_PERIOD_DAYS,
    period_b_days: float = VENUS_PERIOD_DAYS,
    ratio_a: int = 8,
    ratio_b: int = 13,
) -> dict[str, float]:
    """Orbit counts and drift over a span, from true periods.

    ``resonance_drift_days`` is how far the span runs past an exact
    ratio_b orbits of the inner planet: for 8.000 Earth orbits
    (2,922.05 d) Venus completes 13.004 orbits and the pattern has
    drifted by about 0.9 days. Nothing here rounds to the ratio.
    """
    span = float(span_days)
    return {
        "span_days": span,
        "earth_orbits_completed": span / float(period_a_days),
        "venus_orbits_completed": span / float(period_b_days),
        "synodic_period_days": synodic_period_days(
            period_a_days, period_b_days),
        "resonance_drift_days": span - float(ratio_b) * float(period_b_days),
        "ratio_a": float(ratio_a),
        "ratio_b": float(ratio_b),
    }


def venus_flower(years: float = 8.0) -> dict[str, float]:
    """Earth-Venus flower truth over ``years`` Earth orbits.

    Kept as the small public summary the proof spec claims read:
    orbit counts, synodic period, drift, conjunction count and the
    chord count at the house 6-day stamp interval.
    """
    span_days = float(years) * EARTH_PERIOD_DAYS
    truth = resonance_truth(span_days)
    truth["inferior_conjunction_count"] = float(
        int(round(span_days / truth["synodic_period_days"])))
    truth["chord_count"] = float(len(chord_times(span_days, 6.0)))
    return truth


def chord_times(span_days: float, interval_days: float) -> np.ndarray:
    """Chord stamp times: every interval from 0, inside the span."""
    if float(interval_days) <= 0.0:
        raise ValueError("chord interval must be positive")
    n = int(math.floor(float(span_days) / float(interval_days))) + 1
    return np.arange(n, dtype=np.float64) * float(interval_days)


def _interp_rows(t: np.ndarray, pos: np.ndarray,
                 t_new: np.ndarray) -> np.ndarray:
    """Linear interpolation of (frames, 3) positions at new times."""
    return np.column_stack([
        np.interp(t_new, t, pos[:, axis]) for axis in range(3)])


def stamp_chords(
    t_days: np.ndarray,
    center_scene_xyz: np.ndarray,
    target_scene_xyz: np.ndarray,
    center_pos_au: np.ndarray,
    target_pos_au: np.ndarray,
    interval_days: float = 6.0,
    conjunction_days: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Stamp persistent chords between two bodies over the timeline.

    Inputs are per-frame scene positions (what the runner draws)
    and per-frame physical positions in AU (what the truth reads),
    on a shared day grid starting at 0. Each chord records its
    scene endpoints, its birth frame (first frame at or after the
    stamp time, so a chord never appears before it exists), its
    physical length in AU, and a conjunction-proximity weight in
    [0, 1] that peaks at inferior conjunction, where chords pile
    into the petal cusps. The runner grades emission by age and
    weight; the bake reports the counts.
    """
    t = np.asarray(t_days, dtype=np.float64).reshape(-1)
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t_days must be strictly increasing")
    span = float(t[-1] - t[0])
    stamps = chord_times(span, interval_days) + float(t[0])
    starts = _interp_rows(t, np.asarray(center_scene_xyz, float), stamps)
    ends = _interp_rows(t, np.asarray(target_scene_xyz, float), stamps)
    starts_au = _interp_rows(t, np.asarray(center_pos_au, float), stamps)
    ends_au = _interp_rows(t, np.asarray(target_pos_au, float), stamps)
    birth = np.searchsorted(t, stamps, side="left")
    birth = np.clip(birth, 0, len(t) - 1).astype(np.int64)
    lengths_au = np.linalg.norm(ends_au - starts_au, axis=-1)
    if conjunction_days is not None and len(conjunction_days):
        conj = np.asarray(conjunction_days, dtype=np.float64)
        nearest = np.min(np.abs(stamps[:, None] - conj[None, :]), axis=1)
        # Weight decays over a quarter synodic period from a cusp.
        scale = 0.25 * synodic_period_days()
        weight = np.exp(-0.5 * (nearest / scale) ** 2)
    else:
        # No conjunction list: weight by closeness, shortest chord
        # (inferior conjunction geometry) at weight 1.
        lo, hi = float(lengths_au.min()), float(lengths_au.max())
        weight = 1.0 - (lengths_au - lo) / max(hi - lo, 1e-12)
    return {
        "stamp_days": stamps - float(t[0]),
        "start_scene_xyz": starts,
        "end_scene_xyz": ends,
        "birth_frame": birth,
        "length_au": lengths_au,
        "weight": np.clip(weight, 0.0, 1.0),
    }


def find_conjunctions(
    t_days: np.ndarray,
    center_pos_au: np.ndarray,
    target_pos_au: np.ndarray,
    min_separation_days: float = 100.0,
) -> list[dict[str, float]]:
    """Inferior conjunctions: local minima of the pair distance.

    The caller supplies the sampling density (the bake scans the
    ephemeris daily, then this finder parabolically refines each
    minimum on that grid). Minima closer than
    ``min_separation_days`` merge to the deeper one, so a flat
    sampled minimum cannot double-count a cusp.
    """
    from sim_core.galactic_probes import parabolic_minimum

    t = np.asarray(t_days, dtype=np.float64).reshape(-1)
    rel = (np.asarray(target_pos_au, float)
           - np.asarray(center_pos_au, float))
    dist = np.linalg.norm(rel, axis=-1)
    candidates: list[int] = []
    for i in range(1, len(t) - 1):
        if dist[i] <= dist[i - 1] and dist[i] < dist[i + 1]:
            candidates.append(i)
    merged: list[int] = []
    for i in candidates:
        if merged and float(t[i] - t[merged[-1]]) < float(min_separation_days):
            if dist[i] < dist[merged[-1]]:
                merged[-1] = i
            continue
        merged.append(i)
    out: list[dict[str, float]] = []
    for i in merged:
        lo, hi = max(0, i - 1), min(len(t), i + 2)
        day, dmin = parabolic_minimum(t[lo:hi], dist[lo:hi])
        out.append({
            "day": float(day - t[0]),
            "min_dist_au": float(dmin),
            "sample_index": float(i),
        })
    return out


def relative_trail_xyz(
    pos_au: np.ndarray,
    frame_pos_au: np.ndarray,
    units_per_au: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Trail of a body in another body's frame, in scene units.

    Plots ``r_target(t) - r_frame(t)`` at a declared display scale:
    Venus seen from Earth traces the five-loop rosette while the
    heliocentric chord web draws the five petals. The scale is a
    display parameter, disclosed wherever the film states it.
    """
    rel = (np.asarray(pos_au, dtype=np.float64)
           - np.asarray(frame_pos_au, dtype=np.float64))
    return rel * float(units_per_au) * float(scale)


def chord_points(n: int = 480) -> list[tuple[tuple[float, float],
                                             tuple[float, float]]]:
    """Idealised circular-orbit chord endpoints (unit Earth orbit).

    A geometry sanity shape only: true periods, Venus at 0.723 AU,
    no eccentricity. Film chords stamp from ephemeris positions
    through :func:`stamp_chords`, never from this idealisation.
    """
    span_days = 8.0 * EARTH_PERIOD_DAYS
    stamps = np.linspace(0.0, span_days, int(n), endpoint=False)
    earth_ang = 2.0 * math.pi * stamps / EARTH_PERIOD_DAYS
    venus_ang = 2.0 * math.pi * stamps / VENUS_PERIOD_DAYS
    out = []
    for ea, va in zip(earth_ang, venus_ang):
        out.append(((float(math.cos(ea)), float(math.sin(ea))),
                    (float(0.723 * math.cos(va)),
                     float(0.723 * math.sin(va)))))
    return out
