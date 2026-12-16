"""Phase 2 tests: periodic loop solver and Gate B3 hook and loop checks."""

import json
import math

import numpy as np
import pytest

from sim_core.loop_solver import (
    integer_period_span,
    loop_closure_error,
    periodic_spline,
    retime_u,
    solve_hook_epoch,
    synodic_period,
)
from verify.verify_hook_and_loop import check_hook, check_loop, main, verify_report

GOOD_FRAME0 = {
    "hero_px": 120.0,
    "group_span_frac": 0.4,
    "trails": True,
    "trail_span_frac": 0.3,
    "card1_alpha": 1.0,
    "counter_text": "+00:00:01.3",
    "first_second_motion_px_per_sec": 40.0,
}
GOOD_CARDS = [{"id": "c1_hook", "u_start": 0.0, "u_end": 0.16}]


def test_periodic_spline_closes_in_position_and_velocity():
    times = np.linspace(0.0, 10.0, 9)
    points = np.column_stack([np.cos(2 * np.pi * times / 10.0),
                              np.sin(2 * np.pi * times / 10.0)])
    pos, vel = periodic_spline(points, times, [0.0, 10.0, 20.0])
    assert np.allclose(pos[0], pos[1], atol=1e-9)
    assert np.allclose(pos[0], pos[2], atol=1e-9)
    assert np.allclose(vel[0], vel[1], atol=1e-9)


def test_periodic_spline_open_knots_wrap_and_stay_c2_at_seam():
    times = [0.0, 1.0, 2.0, 3.0]
    points = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [1.0, -1.0]]
    pos, vel = periodic_spline(points, times, [0.0, 4.0])
    assert np.allclose(pos[0], pos[1], atol=1e-9)
    assert np.allclose(vel[0], vel[1], atol=1e-9)


def test_periodic_spline_rejects_bad_input():
    with pytest.raises(ValueError):
        periodic_spline([[0.0], [1.0]], [0.0, 1.0], [0.5])
    with pytest.raises(ValueError):
        periodic_spline([[0.0], [1.0], [0.0]], [0.0, 0.0, 1.0], [0.5])


def test_loop_closure_error_measures_gap():
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.4]])
    vel = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    result = loop_closure_error(pos, vel)
    assert result["pos_error"] == pytest.approx(0.5)
    assert result["vel_error"] == pytest.approx(0.0)
    assert loop_closure_error(pos)["vel_error"] is None


def test_solve_hook_epoch_refines_peak_off_grid():
    times = np.linspace(0.0, 10.0, 21)
    score = -((times - 3.7) ** 2) + 5.0
    epoch, peak = solve_hook_epoch(times, score)
    assert epoch == pytest.approx(3.7, abs=0.05)
    assert peak == pytest.approx(5.0, abs=0.01)


def test_solve_hook_epoch_edge_peak_not_refined():
    epoch, peak = solve_hook_epoch([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])
    assert (epoch, peak) == (0.0, 3.0)


def test_synodic_period_earth_mars():
    # Earth 1 yr, Mars 1.881 yr gives about 2.135 yr.
    assert synodic_period(1.0, 1.881) == pytest.approx(2.135, abs=0.01)
    with pytest.raises(ValueError):
        synodic_period(1.0, 1.0)


def test_integer_period_span_nearest_exact_multiple():
    n, span = integer_period_span(11.86, 45.0)
    assert n == 4
    assert span == pytest.approx(47.44)
    n, span = integer_period_span(100.0, 45.0)
    assert (n, span) == (1, 100.0)


def test_retime_u_identity_and_validation():
    u = retime_u([0.0, 0.5, 1.0], 60.0, 30.0)
    assert list(u) == [0.0, 0.5, 1.0]
    with pytest.raises(ValueError):
        retime_u([1.2], 60.0, 30.0)
    with pytest.raises(ValueError):
        retime_u([0.5], 0.0, 30.0)


def test_check_hook_passes_good_frame0():
    assert check_hook(GOOD_FRAME0, GOOD_CARDS, 45.0) == []


def test_check_hook_group_span_can_carry_small_hero():
    frame0 = dict(GOOD_FRAME0, hero_px=4.0, group_span_frac=0.3)
    assert check_hook(frame0, GOOD_CARDS, 45.0) == []


def test_check_hook_rejects_small_hero_and_group():
    frame0 = dict(GOOD_FRAME0, hero_px=10.0, group_span_frac=0.1)
    errors = check_hook(frame0, GOOD_CARDS, 45.0)
    assert any("hero too small" in e for e in errors)


def test_check_hook_rejects_missing_trails_alpha_counter_motion():
    frame0 = dict(GOOD_FRAME0, trail_span_frac=0.05, card1_alpha=0.0,
                  counter_text="  ", first_second_motion_px_per_sec=12.0)
    errors = check_hook(frame0, GOOD_CARDS, 45.0)
    assert len(errors) == 4


def test_check_hook_trail_check_skipped_when_trails_off():
    frame0 = dict(GOOD_FRAME0, trails=False, trail_span_frac=0.0)
    assert check_hook(frame0, GOOD_CARDS, 45.0) == []


def test_check_hook_rejects_late_first_card():
    errors = check_hook(GOOD_FRAME0, [{"id": "c1", "u_start": 0.05, "u_end": 0.2}], 45.0)
    assert any("first card" in e for e in errors)


def test_check_loop_passes_closed_camera():
    cam_pos = [[0.0, 0.0, 10.0], [5.0, 0.0, 10.0], [0.0, 0.0, 10.0]]
    cam_quat = [[0, 0, 0, 1], [0, 0, 0.7, 0.7], [0, 0, 0, 1]]
    frame_diff = {"seam_diff": 2.0, "median_interframe_diff": 1.0}
    assert check_loop(cam_pos, cam_quat, frame_diff) == []


def test_check_loop_rejects_open_position():
    errors = check_loop([[0.0, 0.0, 10.0], [0.01, 0.0, 10.0]])
    assert any("position does not close" in e for e in errors)


def test_check_loop_rejects_quaternion_gap_and_sign_flip_is_fine():
    half_deg = math.radians(0.5) / 2.0
    cam_pos = [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]]
    rotated = [[0, 0, 0, 1], [0, 0, math.sin(half_deg), math.cos(half_deg)]]
    errors = check_loop(cam_pos, rotated)
    assert any("orientation does not close" in e for e in errors)
    flipped = [[0, 0, 0, 1], [0, 0, 0, -1]]
    assert check_loop(cam_pos, flipped) == []


def test_check_loop_rejects_seam_pixel_jump():
    cam_pos = [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]]
    errors = check_loop(cam_pos, None, [1.0, 1.1, 0.9, 4.0])
    assert any("seam pixel diff" in e for e in errors)
    assert check_loop(cam_pos, None, (2.5, 1.0)) == []


def test_verify_report_and_cli_exit_codes(tmp_path):
    report = {
        "duration_sec": 45.0,
        "frame0": GOOD_FRAME0,
        "cards": GOOD_CARDS,
        "loop": {"seamless": True,
                 "cam_pos": [[0, 0, 10], [0, 0, 10]],
                 "cam_quat": [[0, 0, 0, 1], [0, 0, 0, 1]],
                 "frame_diff": {"seam_diff": 1.0, "median_interframe_diff": 1.0}},
    }
    assert verify_report(report) == []
    good = tmp_path / "good.json"
    good.write_text(json.dumps(report))
    assert main([str(good)]) == 0
    report["frame0"] = dict(GOOD_FRAME0, hero_px=2.0, group_span_frac=0.05)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(report))
    assert main([str(bad)]) == 1
