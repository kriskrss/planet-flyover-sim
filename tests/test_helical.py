"""Tests for the helical system display mapping (pure maths, no bake)."""

from __future__ import annotations

import numpy as np

from sim_core.helical import INNER_SCALE, icrs_to_galactic_matrix, scale_helio_offsets, sun_path_scene


def test_sun_path_starts_at_origin() -> None:
    pos = sun_path_scene(np.array([0.0]))
    assert pos.shape == (1, 3)
    assert np.allclose(pos[0], [0.0, 0.0, 0.0], atol=1e-12)


def test_sun_path_moves_forward_and_curves() -> None:
    t = np.linspace(0.0, 400.0, 41)
    pos = sun_path_scene(t)
    assert np.all(np.diff(pos[:, 1]) > 0.0)
    assert np.all(np.diff(pos[:, 0]) < 0.0)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert float(steps.max() / steps.min()) < 1.05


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
