"""Tests for HUD safe zones, temporal-smoothed solver, tabular digits, and Gate B2 bounds."""

from __future__ import annotations

import numpy as np

from hud_overlay.draw_hud import (
    format_distance,
    format_star_clock,
    load_play_font,
    measure_tabular_width,
    render_hud_frame,
)
from hud_overlay.layout_solver import HudLayoutSolver
from hud_overlay.safe_zones import BBox, is_box_in_safe_zone
from verify.verify_hud_bounds import verify_hud_bounds


def test_safe_zone_polygon_boundaries() -> None:
    ok_upper, _ = is_box_in_safe_zone(BBox(70, 185, 1010, 420, label_id="u"))
    assert ok_upper is True

    # Crossing lower-right icon zone (x > 890 below y = 920) must fail.
    ok_icon, errs_icon = is_box_in_safe_zone(BBox(700, 950, 950, 1010, label_id="icon"))
    assert ok_icon is False
    assert any("right_x=890.0" in e for e in errs_icon)

    # Top and bottom edges.
    ok_top, _ = is_box_in_safe_zone(BBox(100, 175, 400, 230, label_id="top"))
    assert ok_top is False
    ok_bot, _ = is_box_in_safe_zone(BBox(100, 1480, 400, 1545, label_id="bot"))
    assert ok_bot is False


def test_hud_layout_solver_zero_overlap_and_smooth_slew() -> None:
    """Stress-test 18 clustered crossing stars over 60 frames in both docked and radial modes."""
    names = [
        "Sirius", "Alpha Centauri", "Vega", "Arcturus", "Capella", "Rigel",
        "Procyon", "Achernar", "Betelgeuse", "Altair", "Aldebaran", "Antares",
        "Spica", "Pollux", "Deneb", "Kochab", "Castor", "Regulus",
    ]
    frames_data = []
    for f in range(60):
        t_sec = f / 30.0
        anchors = {}
        for idx, name in enumerate(names):
            # Make stars cluster near center and cross slowly vertically; last star sits behind camera.
            z_cam = -2.0 if idx == 17 else 15.0 + 0.2 * idx
            u = 360.0 + 180.0 * np.sin(0.04 * f + idx * 0.45)
            v = 680.0 + 260.0 * np.cos(0.03 * f + idx * 0.35)
            anchors[name] = {
                "u": float(u),
                "v": float(v),
                "z_cam": float(z_cam),
                "in_frame": z_cam > 0.0,
                "value_text": format_distance(4.4 + idx * 3.1 + 0.02 * f),
                "priority": float(len(names) - idx),
            }
        frames_data.append(
            {
                "frame": f,
                "t_sec": t_sec,
                "t_yr": float(f * 25000.0),
                "rate_label": "STAR CLOCK x1,000",
                "anchors": anchors,
            }
        )

    hook_lines = ["This is why you see", "the same stars every night."]

    for mode in ("right_column_docked", "radial_callout"):
        solver = HudLayoutSolver(mode=mode, max_visible_labels=14)
        layouts = solver.solve_sequence(frames_data, hook_lines=hook_lines)
        gate = verify_hud_bounds(
            anchors_or_path={"width": 1080, "height": 1920, "frames": frames_data},
            solved_layouts=layouts,
            min_margin_px=6.0,
            max_slew_px=15.0,
        )
        assert gate.passed is True, f"Mode {mode} failed Gate B2: {gate.errors}"
        assert gate.metrics["overlap_count"] == 0
        assert gate.metrics["safe_zone_violations"] == 0
        assert gate.metrics["behind_cam_labels"] == 0
        assert gate.metrics["max_slew_px"] <= 15.0


def test_verify_hud_bounds_catches_collisions_and_safe_zone_breach() -> None:
    solver = HudLayoutSolver(mode="right_column_docked", max_visible_labels=4)
    anchors = {
        "width": 1080,
        "height": 1920,
        "frames": [
            {
                "frame": 0,
                "t_sec": 0.0,
                "t_yr": 0.0,
                "anchors": {
                    "Sirius": {"u": 400.0, "v": 600.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 8.6},
                    "Vega": {"u": 410.0, "v": 605.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 25.0},
                },
            }
        ],
    }
    layouts = solver.solve_sequence(anchors["frames"], hook_lines=["Hook line one", "Hook line two"])
    # Inject a duplicate overlapping label to verify deterministic rejection.
    bad_lbl = layouts[0].labels[0]
    layouts[0].labels.append(bad_lbl)
    res = verify_hud_bounds(anchors_or_path=anchors, solved_layouts=layouts)
    assert res.passed is False
    assert res.metrics["overlap_count"] >= 1


def test_tabular_digits_and_2x_hud_render() -> None:
    font = load_play_font("regular", 40)
    widths = [measure_tabular_width(font, f"{d}.{d} ly") for d in range(10)]
    assert max(widths) - min(widths) < 1e-6

    assert format_star_clock(0.0) == "NOW (+0 YR)"
    assert format_star_clock(125000.0) == "+125,000 YR"

    solver = HudLayoutSolver(mode="right_column_docked")
    frames = [
        {
            "frame": 0,
            "t_sec": 0.0,
            "t_yr": 0.0,
            "rate_label": "HUMAN LIFETIME PACE",
            "anchors": {
                "Sirius": {"u": 380.0, "v": 620.0, "z_cam": 12.0, "in_frame": True, "dist_ly": 8.6},
                "Alpha Centauri": {"u": 430.0, "v": 710.0, "z_cam": 12.0, "in_frame": True, "dist_ly": 4.4},
            },
        }
    ]
    layouts = solver.solve_sequence(frames, hook_lines=["This is why you see", "the same stars every night."])
    hud_img = render_hud_frame(
        layouts[0],
        hook_lines=["This is why you see", "the same stars every night."],
        clock_text="NOW (+0 YR)",
        rate_label="HUMAN LIFETIME PACE",
        supersample=2,
    )
    assert hud_img.size == (1080, 1920)
    assert hud_img.mode == "RGBA"
    alpha = np.asarray(hud_img)[:, :, 3]
    assert int(np.sum(alpha > 20)) > 5000
    # Nothing drawn inside top YouTube/Reels header margin y < 180 or bottom y > 1540.
    assert int(np.max(alpha[:175, :])) == 0
    assert int(np.max(alpha[1545:, :])) == 0
