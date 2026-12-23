"""Phase 2 tests: Gate B3 hook and loop checks."""

import json
import math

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
