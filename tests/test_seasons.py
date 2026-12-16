"""Unit tests for the seasons bake's pure helpers (sim_core/seasons.py)."""

from __future__ import annotations

import numpy as np

from sim_core.seasons import (
    display_radius,
    ecliptic_rotate,
    quadrant_index,
    sun_ecliptic_longitude_deg,
)


def test_ecliptic_rotate_keeps_x_and_norm() -> None:
    v = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 0.25]])
    out = ecliptic_rotate(v)
    assert np.allclose(out[:, 0], v[:, 0])
    assert np.allclose(np.linalg.norm(out, axis=1), np.linalg.norm(v, axis=1))


def test_sun_longitude_opposite_earth() -> None:
    # Earth on the +x axis (equatorial): the Sun's geocentric ecliptic
    # longitude is 180 degrees.
    earth = np.array([[1.0, 0.0, 0.0]])
    lon = sun_ecliptic_longitude_deg(earth)
    assert abs(float(lon[0]) - 180.0) < 1e-9


def test_display_radius_extremes() -> None:
    a, e = 1.0, 0.083277
    r_peri = float(display_radius(a, e, np.array([0.0]))[0])
    r_ap = float(display_radius(a, e, np.array([np.pi]))[0])
    assert abs(r_peri - a * (1.0 - e)) < 1e-12
    assert abs(r_ap - a * (1.0 + e)) < 1e-12


def test_quadrant_index_boundaries() -> None:
    crossings = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    jd = np.array([10.0, 19.9, 20.0, 35.0, 49.9, 50.0])
    idx = quadrant_index(jd, crossings)
    assert list(idx) == [0, 0, 1, 2, 3, 3]
