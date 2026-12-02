"""Tests for the helical system display mapping (pure maths, no bake)."""

from __future__ import annotations

import numpy as np

from sim_core.helical import (
    GALACTIC_RADIUS_UNITS,
    INNER_SCALE,
    icrs_to_galactic_matrix,
    scale_helio_offsets,
    sun_path_from_phase,
    sun_phase_rad,
)


def test_sun_path_starts_at_galactic_radius() -> None:
    pos = sun_path_from_phase(np.array([0.0]))
    assert pos.shape == (1, 3)
    assert np.allclose(pos[0], [GALACTIC_RADIUS_UNITS, 0.0, 0.0], atol=1e-12)


def test_sun_path_stays_on_circle() -> None:
    phi = np.linspace(0.0, 2.0 * np.pi, 37)
    pos = sun_path_from_phase(phi)
    r = np.linalg.norm(pos[:, :2], axis=1)
    assert np.allclose(r, GALACTIC_RADIUS_UNITS, atol=1e-9)


def test_phase_sweeps_in_two_acts() -> None:
    duration = 48.0
    t = np.linspace(0.0, duration, 49)
    phase = sun_phase_rad(t, duration)
    assert abs(float(phase[0])) < 1e-12
    assert np.all(np.diff(phase) > 0.0)
    mid = float(sun_phase_rad(np.array([0.5 * duration]), duration)[0])
    end = float(phase[-1])
    assert abs(np.degrees(mid) - 27.0) < 0.5
    assert abs(np.degrees(end) - 120.0) < 0.5


def test_rotation_matrix_is_orthonormal() -> None:
    rot = icrs_to_galactic_matrix()
    assert rot.shape == (3, 3)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-10)
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-10


def test_scale_offsets_compress_radii() -> None:
    rot = icrs_to_galactic_matrix()
    helio = np.array([[[1.0, 0.0, 0.0], [30.0, 0.0, 0.0]]])
    out = scale_helio_offsets(helio, rot)
    r = np.linalg.norm(out[0], axis=1)
    assert abs(float(r[0]) - INNER_SCALE * np.log1p(1.0)) < 1e-9
    assert abs(float(r[1]) - INNER_SCALE * np.log1p(30.0)) < 1e-9
