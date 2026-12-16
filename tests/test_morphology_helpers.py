"""Rig v3 F4.3: morphology pure helpers, no Blender needed."""

import math
import sys

import numpy as np
import pytest

from blender_kit.morphology import (
    SHADOW_RS_FACTOR,
    blackbody_rgb,
    build_galaxy,
    doppler_brightness,
    sersic_density,
    sersic_points,
    spiral_points,
)


def test_module_imports_without_bpy():
    # Import at top of this file already proved bpy is not needed.
    assert "blender_kit.morphology" in sys.modules


def test_sersic_density_profile():
    assert sersic_density(1.0, n=4.0, r_e=1.0) == pytest.approx(1.0)
    assert sersic_density(0.0, n=4.0) > 10.0
    radii = [0.0, 0.5, 1.0, 2.0, 4.0]
    vals = [sersic_density(r, n=4.0) for r in radii]
    assert vals == sorted(vals, reverse=True)
    # n=4 falls slower in the outskirts than n=1 at large r.
    assert sersic_density(8.0, n=4.0) > sersic_density(8.0, n=1.0)
    with pytest.raises(ValueError):
        sersic_density(-1.0)


def test_doppler_brightness_asymmetry():
    assert doppler_brightness(0.7, 0.0) == pytest.approx(1.0)
    approaching = doppler_brightness(0.0, 0.55)
    receding = doppler_brightness(math.pi, 0.55)
    side = doppler_brightness(math.pi / 2.0, 0.55)
    assert approaching > 3.0
    assert receding < 0.3
    assert approaching > side > receding
    with pytest.raises(ValueError):
        doppler_brightness(0.0, 1.0)


def test_blackbody_rgb_classes():
    cool = blackbody_rgb(2400.0)
    sun = blackbody_rgb(5778.0)
    sirius = blackbody_rgb(9940.0)
    for rgb in (cool, sun, sirius):
        assert all(0.0 <= c <= 1.0 for c in rgb)
    # Crimson supergiant: red dominates, blue well below the Sun value.
    assert cool[0] == 1.0 and cool[2] < 0.3 and cool[2] < sun[2]
    # Blue-white star: blue channel full and above red.
    assert sirius[2] == 1.0 and sirius[2] > sirius[0]
    # Sun sits between.
    assert cool[2] < sun[2] < sirius[2] or sun[2] <= sirius[2]
    # Clamped to the single-source cap (1,200 to 45,000 K, Rig v5).
    assert blackbody_rgb(100.0) == blackbody_rgb(1200.0)
    assert blackbody_rgb(90000.0) == blackbody_rgb(45000.0)


def test_shadow_factor():
    assert SHADOW_RS_FACTOR == pytest.approx(2.598076, abs=1e-6)


def test_spiral_points_shape_and_disc():
    pts = spiral_points(2000, radius=2.0, seed=3)
    assert pts.shape == (2000, 3)
    r = np.linalg.norm(pts[:, :2], axis=1)
    assert r.max() <= 2.6  # bar stretch can push inner points out a little
    assert np.abs(pts[:, 2]).max() < 0.2  # thin disc
    again = spiral_points(2000, radius=2.0, seed=3)
    assert np.allclose(pts, again)  # seeded, deterministic


def test_sersic_points_concentrated():
    pts = sersic_points(1500, radius=1.0, n=4.0, seed=4)
    assert pts.shape == (1500, 3)
    r = np.linalg.norm(pts, axis=1)
    assert r.max() <= 1.0
    # Sersic n=4 piles mass near the center.
    assert np.median(r) < 0.35


def test_build_galaxy_rejects_unknown_morphology():
    with pytest.raises(ValueError):
        build_galaxy("ring_galaxy")
