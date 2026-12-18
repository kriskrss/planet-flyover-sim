"""Render polish (Dec 17): animated FOV, roll, group span, glow,
spiral depth, transparency sort, final grade."""

import math

import numpy as np
import pytest

from blender_kit.camera_rigs import ContinuousOrbitRig
from blender_kit.render_polish import (
    apply_final_grade,
    apply_volumetric_glow,
    composite_transparent_layers,
    dense_spiral_particles,
    sort_transparent_back_to_front,
    spiral_particle_depth,
    volumetric_glow_alpha,
    volumetric_glow_sprite,
)
from sim_core.shot_design import compile_shot, group_span_framing


def _shot(**kw):
    base = {
        "preset": "scale_engulf_pullback",
        "hero": "origin",
        "hero_radius_units": 1.0,
        "rung_radii": [0.5, 1.0, 2.0, 4.0],
        "orbit_deg": 70.0,
    }
    base.update(kw)
    return base


def test_animated_fov_compiles_and_holds_dwell():
    c = compile_shot(_shot(fov_start_deg=28.0, fov_end_deg=44.0), 45.0)
    fovs = [k["fov_x_deg"] for k in c.keyframes]
    assert fovs[0] == pytest.approx(28.0)
    assert fovs == sorted(fovs)
    assert fovs[-1] == pytest.approx(44.0)
    assert c.metrics["fov_end_deg"] == 44.0


def test_animated_fov_needs_both_ends():
    with pytest.raises(ValueError, match="authored together"):
        compile_shot(_shot(fov_start_deg=28.0), 45.0)


def test_authored_roll_compiles():
    c = compile_shot(_shot(roll_start_deg=-8.0, roll_end_deg=6.0), 45.0)
    rolls = [k["roll_deg"] for k in c.keyframes]
    assert rolls[0] == pytest.approx(-8.0)
    assert rolls[-1] == pytest.approx(6.0)
    assert rolls == sorted(rolls)


def test_unauthored_shot_keyframes_unchanged_shape():
    c = compile_shot(_shot(), 45.0)
    assert all("fov_x_deg" not in k and "roll_deg" not in k
               for k in c.keyframes)


def test_group_span_vertical_stack_height_binds():
    # Four stacked systems, portrait frame: height binds.
    subjects = [(0.0, -6.0, 1.6), (0.0, -2.0, 1.8),
                (0.0, 2.0, 2.0), (0.0, 6.0, 2.2)]
    g = group_span_framing(subjects, 0.62, 37.3)
    assert g["binding_axis"] == "y"
    assert g["fill_y"] == pytest.approx(0.62, abs=1e-6)
    assert g["fill_x"] < 0.62
    assert g["centroid"][1] == pytest.approx(0.3)


def test_group_span_shot_solves_distance():
    subjects = [[0.0, -6.0, 1.6], [0.0, -2.0, 1.8],
                [0.0, 2.0, 2.0], [0.0, 6.0, 2.2]]
    c = compile_shot(
        _shot(hero_radius_units=None, group_subjects=subjects), 45.0)
    assert c.metrics["group_span"]["subjects"] == 4
    assert c.metrics["group_span"]["binding_axis"] == "y"


def test_rig_evaluates_fov_and_roll():
    rig = ContinuousOrbitRig([
        {"t_sec": 0.0, "dist": 10.0, "elev_deg": 20.0, "azim_deg": 0.0,
         "target": "origin", "fov_x_deg": 28.0, "roll_deg": -10.0},
        {"t_sec": 10.0, "dist": 20.0, "elev_deg": 20.0, "azim_deg": 30.0,
         "target": "origin", "fov_x_deg": 44.0, "roll_deg": 10.0},
    ], dist_interp="log")
    assert rig.has_animated_fov and rig.has_authored_roll
    assert rig.evaluate_fov_x_deg(0.0) == pytest.approx(28.0)
    assert rig.evaluate_fov_x_deg(10.0) == pytest.approx(44.0)
    mid = rig.evaluate_fov_x_deg(5.0)
    assert 28.0 < mid < 44.0
    assert rig.evaluate_roll_deg(5.0) == pytest.approx(0.0, abs=1.0)
    # Roll rotates the up vector: rolled y_up differs from unrolled.
    _p, _t, _x, y_up, _z = rig.evaluate_full(0.0, {"origin": np.zeros(3)})
    rig2 = ContinuousOrbitRig([
        {"t_sec": 0.0, "dist": 10.0, "elev_deg": 20.0, "azim_deg": 0.0,
         "target": "origin"},
        {"t_sec": 10.0, "dist": 20.0, "elev_deg": 20.0, "azim_deg": 30.0,
         "target": "origin"},
    ], dist_interp="log")
    _p2, _t2, _x2, y_up2, _z2 = rig2.evaluate_full(0.0, {"origin": np.zeros(3)})
    assert not np.allclose(y_up, y_up2)
    assert float(np.dot(y_up, y_up2)) == pytest.approx(
        math.cos(math.radians(10.0)), abs=1e-6)


def test_glow_alpha_no_hard_edge():
    a = volumetric_glow_alpha(np.array([0.0, 0.5, 0.9, 0.99, 1.0]))
    assert a[0] > a[1] > a[2] > a[3] > 0.0
    assert a[4] == 0.0
    sprite = volumetric_glow_sprite(64, (0.4, 0.6, 1.0), strength=0.6)
    assert sprite.shape == (64, 64, 4)
    assert sprite[0, 0, 3] == 0.0  # corner outside rim
    frame = np.zeros((100, 100, 3), dtype=np.float32)
    out = apply_volumetric_glow(frame, (0.5, 0.5), 0.4, (0.2, 0.4, 0.8))
    assert out[50, 50, 2] > out[50, 80, 2] > 0.0
    assert apply_volumetric_glow(frame, (0.5, 0.5), 0.4, (1, 1, 1),
                                 strength=0.0) is frame


def test_spiral_depth_and_density():
    pts = dense_spiral_particles(24000, radius_units=10.0, seed=17)
    assert pts["positions"].shape == (24000, 3)
    again = dense_spiral_particles(24000, radius_units=10.0, seed=17)
    assert np.array_equal(pts["positions"], again["positions"])
    d = spiral_particle_depth(
        np.array([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0]]),
        camera_pos=(10.0, 0.0, 0.0), near_dist=10.0, far_dist=100.0)
    assert d["size_scale"][0] > d["size_scale"][1]
    assert d["alpha_scale"][0] > d["alpha_scale"][1]


def test_transparency_sort_back_to_front():
    layers = [
        {"name": "near", "centroid": (0.0, 0.0, 2.0)},
        {"name": "far", "centroid": (0.0, 0.0, 20.0)},
        {"name": "mid", "centroid": (0.0, 0.0, 8.0)},
    ]
    ordered = sort_transparent_back_to_front(layers, (0.0, 0.0, 0.0))
    assert [x["name"] for x in ordered] == ["far", "mid", "near"]
    # Order changes the blend: near red over far blue reads redder
    # than the reverse.
    red = np.zeros((2, 2, 4), dtype=np.float32); red[..., 0] = 1; red[..., 3] = 0.5
    blue = np.zeros((2, 2, 4), dtype=np.float32); blue[..., 2] = 1; blue[..., 3] = 0.5
    out = composite_transparent_layers(
        np.zeros((2, 2, 3), dtype=np.float32),
        [{"rgba": red, "centroid": (0, 0, 2)},
         {"rgba": blue, "centroid": (0, 0, 20)}],
        (0, 0, 0))
    assert out[0, 0, 0] > out[0, 0, 2]


def test_final_grade_identity_and_lift():
    frame = np.linspace(0, 1, 12, dtype=np.float32).reshape(2, 2, 3)
    assert np.allclose(apply_final_grade(frame), frame)
    lifted = apply_final_grade(frame, shadow_lift=0.03, saturation=1.1)
    assert lifted.min() >= 0.02 - 1e-6
    assert lifted.max() <= 1.0
