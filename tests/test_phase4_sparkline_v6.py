"""Rig v6 Phase 4 part B: in-card sparkline axis, live cursor, escape line."""
from __future__ import annotations

import numpy as np
import pytest

from hud_overlay.sparkline import (
    CURSOR, CURSOR_ABOVE, THRESHOLD, axis_bounds, cursor_pixel,
    format_axis_value, render_sparkline, sparkline_layout, sparkline_points,
)

SPEED = np.linspace(10.0, 50.0, 101)          # km/s, climbing out
ESCAPE = np.linspace(45.0, 38.0, 101)         # escape speed falls with distance


def _colour_pixels(img, rgb, tol=40):
    a = np.asarray(img).astype(int)
    return int((np.abs(a[:, :, :3] - np.array(rgb)).max(axis=2) < tol).sum())


def test_axis_bounds_nice_ticks_cover_trace_and_threshold():
    lo, hi, ticks = axis_bounds(SPEED, threshold=42.1)
    assert (lo, hi) == (10.0, 50.0)
    assert ticks == [10.0, 20.0, 30.0, 40.0, 50.0]
    # Threshold above the trace widens the bounds so the line shows.
    lo, hi, ticks = axis_bounds(np.linspace(0.0, 10.0, 20), threshold=42.0)
    assert lo <= 0.0 and hi >= 42.0 and ticks[0] == lo and ticks[-1] == hi
    # Constant trace still gets a window.
    lo, hi, ticks = axis_bounds(np.full(10, 7.0))
    assert lo < 7.0 < hi and len(ticks) >= 2


def test_axis_bounds_explicit_and_threshold_outside_raises():
    lo, hi, ticks = axis_bounds(SPEED, threshold=42.1, vmin=0.0, vmax=60.0)
    assert (lo, hi) == (0.0, 60.0) and ticks[0] == 0.0 and ticks[-1] == 60.0
    with pytest.raises(ValueError, match="outside explicit"):
        axis_bounds(SPEED, threshold=70.0, vmin=0.0, vmax=60.0)
    with pytest.raises(ValueError, match="vmax > vmin"):
        axis_bounds(SPEED, vmin=60.0, vmax=60.0)


def test_format_axis_value_units_and_compact():
    assert format_axis_value(42.0, unit="km/s") == "42 km/s"
    assert format_axis_value(1.5e9) == "1.5B"
    assert format_axis_value(0.25) == "0.25"
    assert format_axis_value(42.14, fmt="{:,.1f}", unit="km/s") == "42.1 km/s"


def test_layout_unit_on_top_tick_and_gutter():
    lay = sparkline_layout(SPEED, (732, 128), unit="km/s", threshold=ESCAPE)
    assert lay["axis"] and lay["tick_labels"][-1] == "50 km/s"
    assert lay["tick_labels"][0] == "10"
    assert lay["plot"][0] > 40  # gutter reserved for tick labels
    bare = sparkline_layout(SPEED, (440, 96))
    assert not bare["axis"] and bare["plot"] == (6.0, 6.0, 434.0, 90.0)


def test_escape_line_scalar_and_array_and_cursor_state():
    below = render_sparkline(SPEED, 10, size=(732, 128), unit="km/s",
                             threshold=42.1, threshold_label="escape")
    above = render_sparkline(SPEED, 90, size=(732, 128), unit="km/s",
                             threshold=ESCAPE, threshold_label="escape")
    assert _colour_pixels(below, THRESHOLD[:3]) > 50   # dashed coral line
    assert _colour_pixels(above, THRESHOLD[:3]) > 50
    # Cursor gold below escape speed, mint once the value reaches it.
    assert _colour_pixels(below, CURSOR[:3]) > 20
    assert _colour_pixels(above, CURSOR_ABOVE[:3]) > 20
    with pytest.raises(ValueError, match="threshold array"):
        render_sparkline(SPEED, 0, threshold=np.linspace(1, 2, 50))
    with pytest.raises(ValueError, match="finite"):
        render_sparkline(SPEED, 0, threshold=float("nan"))


def test_live_cursor_pixel_matches_axis_layout():
    kw = dict(size=(732, 128), unit="km/s", threshold=ESCAPE)
    lay = sparkline_layout(SPEED, kw["size"], unit="km/s", threshold=ESCAPE)
    x0, y0, x1, y1 = lay["plot"]
    cx, cy = cursor_pixel(SPEED, 80, **kw)
    assert cx == pytest.approx(x0 + (x1 - x0) * 0.8)
    assert cy == pytest.approx(y1 - (y1 - y0) * (42.0 - 10.0) / 40.0)
    # Cursor moves right and up along a rising trace; label drawn in
    # the reserved top strip (non-transparent pixels above the plot).
    assert cursor_pixel(SPEED, 100, **kw)[0] > cursor_pixel(SPEED, 0, **kw)[0]
    img = render_sparkline(SPEED, 80, **kw)
    assert np.asarray(img.split()[3])[: int(y0), :].max() > 0


def test_backward_compatible_bare_trace():
    img = render_sparkline(SPEED, 50)
    assert img.size == (440, 96)
    pts, vmin, vmax = sparkline_points(SPEED, 440, 96)
    assert (vmin, vmax) == (10.0, 50.0) and pts[0] == (6.0, 90.0)
    assert cursor_pixel(SPEED, 100)[0] > cursor_pixel(SPEED, 0)[0]
    with pytest.raises(ValueError):
        render_sparkline(SPEED, 101)
    # show_axis=False wins even with a unit/threshold present.
    lay = sparkline_layout(SPEED, (440, 96), unit="km/s", show_axis=False)
    assert not lay["axis"]


def _card():
    return {"id": "c", "preset": "beat_card", "u_start": 0.5, "u_end": 0.7,
            "header": "Speed", "counter_unit": "km/s"}


def test_sparkline_layer_escape_array_inside_grown_card():
    from hud_overlay.five_cards import (
        card_box, sparkline_layer, sparkline_reserved_height)

    spark = {"truth_key": "speed", "height_px": 128,
             "escape_truth_key": "escape"}
    arrays = {"speed": SPEED, "escape": ESCAPE}
    layer = sparkline_layer(_card(), spark, arrays, 80, total_frames=101)
    assert layer.size == (1080, 1920)
    grown = card_box(_card(), {}, sparkline_height=sparkline_reserved_height(spark))
    plain = card_box(_card(), {})
    assert grown[3] == plain[3] and grown[1] < plain[1]  # grows up, bottom anchored
    alpha = np.asarray(layer.split()[3])
    ys, xs = np.nonzero(alpha)
    assert grown[0] <= xs.min() and xs.max() <= grown[2]
    assert grown[1] <= ys.min() and ys.max() <= grown[3]
    # Text shifts up with the grown pill; the trace starts below
    # the first text line, in the reserved strip at the pill bottom.
    assert ys.min() > grown[1] + 48
    assert ys.min() >= grown[3] - 18 - 128
    assert _colour_pixels(layer, THRESHOLD[:3]) > 50
    with pytest.raises(ValueError, match="threshold key"):
        sparkline_layer(_card(), {**spark, "escape_truth_key": "nope"},
                        arrays, 0)
    with pytest.raises(ValueError, match="missing"):
        sparkline_layer(_card(), {"truth_key": "nope"}, arrays, 0)


def test_sparkline_layer_resamples_threshold_and_bare_opt_out():
    from hud_overlay.five_cards import sparkline_layer

    # Per-frame escape array against a short rung trace.
    spark = {"truth_key": "rungs", "escape_truth_key": "escape",
             "height_px": 96}
    arrays = {"rungs": np.linspace(10.0, 50.0, 12), "escape": ESCAPE}
    layer = sparkline_layer(_card(), spark, arrays, 800, total_frames=1620)
    assert np.asarray(layer.split()[3]).max() > 0
    bare = sparkline_layer(_card(), {"truth_key": "speed", "show_axis": False,
                                     "height_px": 96},
                           {"speed": SPEED}, 50)
    assert _colour_pixels(bare, THRESHOLD[:3]) < 5  # antialias specks only


def test_composite_config_dict_spec_and_summary_threshold():
    from types import SimpleNamespace

    from hud_overlay.composite import _sparkline_config

    spec = SimpleNamespace(hud=SimpleNamespace(sparkline={
        "truth_key": "speed", "card_index": 3, "height_px": 128,
        "unit": "km/s", "escape_threshold_key": "escape_speed_kms"}))
    cfg = _sparkline_config(spec, {"escape_speed_kms": 42.1},
                            {"speed": SPEED}, n_cards=5)
    assert cfg["threshold"] == 42.1 and "escape_threshold_key" not in cfg
    # Array threshold key stays a key; missing keys fail before rendering.
    spec.hud.sparkline = {"truth_key": "speed", "card_index": 0,
                          "escape_truth_key": "escape"}
    cfg = _sparkline_config(spec, {}, {"speed": SPEED, "escape": ESCAPE})
    assert cfg["escape_truth_key"] == "escape"
    with pytest.raises(ValueError, match="truth key"):
        _sparkline_config(spec, {}, {"escape": ESCAPE})
    with pytest.raises(ValueError, match="card_index"):
        _sparkline_config(
            SimpleNamespace(hud=SimpleNamespace(
                sparkline={"truth_key": "speed", "card_index": 9})),
            {}, {"speed": SPEED})
    assert _sparkline_config(SimpleNamespace(hud=SimpleNamespace(
        sparkline=None)), {}, {}) is None
