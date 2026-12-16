"""Trail pre-roll truth and Gate B3 producer tests."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sim_core.composable_bake import (
    TRAIL_PREROLL_CAP_FRAMES,
    _kepler_propagate_state,
    _preroll_plan,
)
from tools.hook_report import build_hook_report
from verify.verify_hook_and_loop import check_loop, verify_report

GOOD_FRAME0 = {
    "hero_px": 120.0, "group_span_frac": 0.4, "trails": True,
    "trail_span_frac": 0.3, "card1_alpha": 1.0,
    "counter_declared": False, "counter_text": None,
    "first_second_motion_px_per_sec": 40.0,
}


def _spec(preroll_yr=0.0, preroll_sec=0.0, fps=30):
    return SimpleNamespace(
        fps=fps,
        hook_opening=SimpleNamespace(
            trail_preroll_yr=preroll_yr, trail_preroll_sec=preroll_sec))


def test_preroll_frames_from_years_and_clock_rate():
    # 1.0 sim yr at 0.05 yr/s and 30 fps is 600 frames, not 90.
    plan = _preroll_plan(_spec(preroll_yr=1.0), rate_yr_per_sec=0.05)
    assert plan["frames"] == 600
    assert plan["covered_yr"] == pytest.approx(1.0)
    assert plan["capped"] is False


def test_preroll_sec_and_default_and_cap():
    assert _preroll_plan(_spec(preroll_sec=2.0), 0.05)["frames"] == 60
    assert _preroll_plan(_spec(), 0.05)["frames"] == 90
    plan = _preroll_plan(_spec(preroll_yr=100.0), rate_yr_per_sec=0.05)
    assert plan["frames"] == TRAIL_PREROLL_CAP_FRAMES
    assert plan["capped"] is True
    assert plan["frames_requested"] == 60000


def test_kepler_propagate_circular_orbit_past():
    # Earth-like circular orbit: quarter period back is (0, -1, 0).
    r0 = np.array([1.0, 0.0, 0.0])
    v0 = np.array([0.0, 2.0 * math.pi, 0.0])
    out = _kepler_propagate_state(r0, v0, np.array([-0.25, -1.0, 0.5]))
    assert out[0] == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)
    assert out[1] == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert out[2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)


def test_kepler_propagate_eccentric_matches_elements():
    from sim_core.composable_bake import _kepler_elements_to_xyz

    a, ecc = 0.387, 0.205  # Mercury-like
    period = a ** 1.5
    from sim_core.trajectory import conic_state

    r0, v0 = conic_state(a, ecc, 7.0, 48.0, 29.0, np.radians(174.0))
    xyz = np.array([r0])
    vel = np.array([v0])
    # Propagate frame-0 state half a period back; compare with the
    # element solution at that time. Exact state in, exact orbit out.
    dt = np.array([-period / 2.0])
    out = _kepler_propagate_state(xyz[0], vel[0], dt)
    t_eval = np.concatenate([[0.0], dt])
    truth = _kepler_elements_to_xyz(
        t_eval, a, ecc, period, 7.0, 48.0, 29.0, 174.0)[1:]
    assert float(np.linalg.norm(out - truth)) < 1e-8


def test_seamless_loop_missing_fields_fails():
    base = {"duration_sec": 45.0, "frame0": GOOD_FRAME0,
            "cards": [{"id": "c1", "u_start": 0.0}]}
    for loop in ({"seamless": True},
                 {"seamless": True, "cam_pos": [[0, 0, 10], [0, 0, 10]]},
                 {"seamless": True, "cam_pos": [[0, 0, 10], [0, 0, 10]],
                  "cam_quat": [[0, 0, 0, 1], [0, 0, 0, 1]]},
                 {"seamless": True, "cam_pos": [[0, 0, 10], [0, 0, 10]],
                  "cam_quat": None, "frame_diff": None}):
        errors = verify_report({**base, "loop": loop})
        assert any("missing" in e for e in errors), loop
    # Non-seamless and legacy check_loop stay lenient.
    assert verify_report({**base, "loop": {"seamless": False}}) == []
    assert check_loop([[0, 0, 10], [0, 0, 10]]) == []
    assert check_loop([[0, 0, 10], [0, 0, 10]], strict=True)


def test_counter_declared_but_empty_fails_undeclared_passes():
    base = {"duration_sec": 45.0, "cards": [{"id": "c1", "u_start": 0.0}],
            "loop": {"seamless": False}}
    declared = {**GOOD_FRAME0, "counter_declared": True, "counter_text": None}
    assert verify_report({**base, "frame0": declared})
    assert verify_report({**base, "frame0": GOOD_FRAME0}) == []


def test_hook_report_producer_fields(tmp_path):
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "schema_version: 3\nslug: hook-test\ntemplate: composable\n"
        "mode: silent_sim\nduration_sec: 45.0\nfps: 30\n"
        "resolution: [1080, 1920]\n"
        "hook_opening: {mode: payoff_frame_zero, trail_preroll_yr: 1.0}\n"
        "loop: {seamless: true}\n"
        "timeline: {kind: integrated_clock, start_yr: 0.0, "
        "clock_schedule: [{t_sec: 0.0, rate_yr_per_sec: 0.05, label: SIM}, "
        "{t_sec: 45.0, rate_yr_per_sec: 0.05, label: SIM}]}\n"
        "actors:\n- {id: main, kind: kepler_bodies, trails: true, bodies: "
        "[{name: Earth, semi_major_au: 1.0, period_yr: 1.0, radius_units: 0.3}]}\n"
        "scale_map: {scheme: solar_system_log_v1, inner_scale: 3.0}\n"
        "camera: {rig: continuous_orbit, keyframes: "
        "[{t_sec: 0.0, target: origin, dist: 10.0, elev_deg: 40.0, azim_deg: -90.0}, "
        "{t_sec: 45.0, target: origin, dist: 10.0, elev_deg: 40.0, azim_deg: -90.0}]}\n"
        "hud: {format: five_cards_v1, cards: [\n"
        " {id: c1, preset: hook_payoff_card, headline: [Hook], u_start: 0.0, u_end: 0.16},\n"
        " {id: c2, preset: beat_card, header: A, u_start: 0.21, u_end: 0.36},\n"
        " {id: c3, preset: beat_card, header: B, u_start: 0.41, u_end: 0.56},\n"
        " {id: c4, preset: beat_card, header: C, u_start: 0.61, u_end: 0.76},\n"
        " {id: c5, preset: reference_end_card, header: Ref, u_start: 0.82, u_end: 0.98}]}\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "truth_summary.json").write_text(json.dumps(
        {"trail_preroll": {"frames": 600, "methods": {"main": "kepler"}}}))
    (out / "scene_package.json").write_text(json.dumps({"actors": [{
        "id": "main", "kind": "kepler_bodies", "names": ["Earth"],
        "pos_key": "actor_main_scene_xyz",
        "trail_preroll_key": "actor_main_trail_preroll_scene_xyz",
        "radii_units": {"Earth": 0.3}, "trails": True}]}))
    pose = {"cam_pos": [0.0, -10.0, 6.0], "cam_target": [0.0, 0.0, 0.0],
            "cam_up": [0.0, 0.0, 1.0]}
    (out / "frame_manifest.json").write_text(json.dumps(
        {"frames": [pose, pose]}))
    scene = np.zeros((31, 1, 3))
    scene[:, 0, 0] = np.linspace(3.0, 3.5, 31)
    pre = np.zeros((600, 1, 3))
    pre[:, 0, 0] = np.linspace(-3.0, 3.0, 600)
    np.savez(out / "truth_frames.npz",
             actor_main_scene_xyz=scene,
             actor_main_trail_preroll_scene_xyz=pre)
    report = build_hook_report(spec_path, out)
    frame0 = report["frame0"]
    assert frame0["card1_alpha"] == 1.0
    assert frame0["counter_declared"] is False
    assert frame0["counter_text"] is None
    assert frame0["hero_px"] > 0
    assert frame0["trail_span_frac"] > 0.15
    assert frame0["first_second_motion_px_per_sec"] is not None
    loop = report["loop"]
    assert loop["seamless"] is True
    assert loop["cam_pos"][0] == loop["cam_pos"][1]
    assert len(loop["cam_quat"]) == 2
    # No rendered frames: frame_diff present but null, B3 must fail.
    assert "frame_diff" in loop and loop["frame_diff"] is None
    errors = verify_report(report)
    assert any("frame_diff missing" in e for e in errors)
