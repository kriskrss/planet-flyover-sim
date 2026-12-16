"""Phase 5 F5.2: curve cloud geometry and FOV frame credit gate."""

import math

import numpy as np
import pytest

from blender_kit.curve_cloud_builder import fov_plane_size
from sim_core.curve_cloud import (
    auroral_oval_points,
    curve_cloud_polylines,
    dashed_ring_segments,
    fov_frame_deg,
    fov_frame_scale,
    load_points_csv,
    ring_points,
    validate_curve_cloud_spec,
    validate_fov_frame,
)


def test_ring_points_closed_and_radius():
    pts = ring_points(2.0, n=64)
    assert pts.shape == (65, 3)
    assert np.allclose(pts[0], pts[-1])
    assert np.allclose(np.linalg.norm(pts, axis=1), 2.0)


def test_ring_points_inclined_stays_on_sphere():
    pts = ring_points(3.0, n=32, incl_deg=90.0, node_deg=30.0, center=(1, 0, 0))
    assert np.allclose(np.linalg.norm(pts - np.array([1, 0, 0]), axis=1), 3.0)


def test_dashed_ring_segments():
    segs = dashed_ring_segments(1.5, dashes=12, duty=0.5)
    assert len(segs) == 12
    for seg in segs:
        assert np.allclose(np.linalg.norm(seg, axis=1), 1.5)
    with pytest.raises(ValueError):
        dashed_ring_segments(1.5, duty=1.0)


def test_auroral_oval_on_body_surface():
    pts = auroral_oval_points(1.0, colatitude_deg=18.0, pole_offset_deg=11.0)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0)
    # No tilt: oval sits at constant z = cos(colatitude).
    flat = auroral_oval_points(2.0, colatitude_deg=30.0, pole_offset_deg=0.0)
    assert np.allclose(flat[:, 2], 2.0 * math.cos(math.radians(30.0)))


def test_curve_cloud_spec_validation():
    good = [
        {"type": "ring", "radius": 1.0},
        {"type": "dashed", "radius": 2.0, "dashes": 24},
        {"type": "oval", "radius": 1.0, "colatitude_deg": 18},
        {"type": "points", "points": [[0, 0, 0], [1, 0, 0]]},
    ]
    assert validate_curve_cloud_spec(good) is good
    with pytest.raises(ValueError):
        validate_curve_cloud_spec([{"type": "sphere", "radius": 1.0}])
    with pytest.raises(ValueError):
        validate_curve_cloud_spec([{"type": "ring"}])
    with pytest.raises(ValueError):
        validate_curve_cloud_spec([])


def test_curve_cloud_polylines_expansion(tmp_path):
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text("x,y,z\n0,0,0\n1,1,0\n2,0,0\n")
    lines = curve_cloud_polylines(
        [
            {"type": "ring", "radius": 1.0, "n": 16},
            {"type": "dashed", "radius": 2.0, "dashes": 8},
            {"type": "points_csv", "path": "curve.csv"},
        ],
        repo_root=tmp_path,
    )
    assert len(lines) == 1 + 8 + 1
    assert lines[-1].shape == (3, 3)
    assert load_points_csv(csv_path).shape == (3, 3)


def test_fov_frame_scale_against_moon():
    assert fov_frame_scale(0.52) == pytest.approx(1.0)
    assert fov_frame_scale(0.013) == pytest.approx(0.025)
    with pytest.raises(ValueError):
        fov_frame_scale(0.0)


def test_fov_frame_credit_gate():
    spec = {
        "agency": "NASA",
        "instrument": "JWST NIRCam",
        "credit": "NASA, ESA, CSA",
        "image": "data/pinned/frame.png",
        "fov_arcsec": 46.8,
    }
    assert validate_fov_frame(spec) is spec
    assert fov_frame_deg(spec) == pytest.approx(0.013)
    for missing in ("agency", "instrument", "credit", "image"):
        broken = {k: v for k, v in spec.items() if k != missing}
        with pytest.raises(ValueError):
            validate_fov_frame(broken)
    no_size = {k: v for k, v in spec.items() if k != "fov_arcsec"}
    with pytest.raises(ValueError):
        validate_fov_frame(no_size)


def test_fov_plane_size():
    width, height = fov_plane_size(0.52, distance=100.0, aspect=2.0)
    assert width == pytest.approx(2 * 100 * math.tan(math.radians(0.26)))
    assert height == pytest.approx(width / 2)
