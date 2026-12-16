"""Rig v3 Phase 3: cosmic_zoom_v1 multiscale math (F3.1, F3.3, D8)."""

import math

import numpy as np
import pytest

from sim_core.multiscale import (
    AU_KM,
    LY_AU,
    MPC_AU,
    PC_AU,
    declutter_labels,
    field_radius_au,
    format_span,
    home_pin_label,
    log_scale_trajectory,
    scale_window_alpha,
    shell_map,
    shell_radius,
    span_readout,
)

# Cosmic Address keyframes from the plan: inner Solar System to the
# Local Supercluster and back home for the loop.
KEYFRAMES = [(0.0, 0.3), (15.0, 2.2), (32.0, 9.0), (50.0, 12.3), (60.0, 0.3)]


def test_constants_are_defined_values():
    assert AU_KM == 149_597_870.700  # IAU 2012 exact
    assert PC_AU == pytest.approx(648_000.0 / math.pi)  # IAU 2015 exact
    assert MPC_AU == pytest.approx(PC_AU * 1e6)
    # Light-year from exact c and the Julian year.
    assert LY_AU == pytest.approx(63_241.077, rel=1e-5)


def test_trajectory_hits_keyframes_and_clamps():
    for t, expected in KEYFRAMES:
        assert log_scale_trajectory(KEYFRAMES, t) == pytest.approx(expected, abs=1e-9)
    assert log_scale_trajectory(KEYFRAMES, -5.0) == pytest.approx(0.3)
    assert log_scale_trajectory(KEYFRAMES, 999.0) == pytest.approx(0.3)
    values = log_scale_trajectory(KEYFRAMES, np.array([0.0, 30.0, 60.0]))
    assert values.shape == (3,)
    assert isinstance(log_scale_trajectory(KEYFRAMES, 30.0), float)


def test_trajectory_is_c2_at_knots():
    # Second derivative estimated either side of each interior knot must
    # agree; a C1-only interpolant (PCHIP, linear) fails this.
    h = 1e-3
    for t_knot, _ in KEYFRAMES[1:-1]:
        def second_deriv(t):
            return (
                log_scale_trajectory(KEYFRAMES, t + h)
                - 2.0 * log_scale_trajectory(KEYFRAMES, t)
                + log_scale_trajectory(KEYFRAMES, t - h)
            ) / h**2

        left = second_deriv(t_knot - 2 * h)
        right = second_deriv(t_knot + 2 * h)
        assert left == pytest.approx(right, abs=1e-2)


def test_trajectory_rejects_bad_keyframes():
    with pytest.raises(ValueError):
        log_scale_trajectory([(0.0, 1.0)], 0.0)
    with pytest.raises(ValueError):
        log_scale_trajectory([(0.0, 1.0), (0.0, 2.0)], 0.0)


def test_shell_map_preserves_direction_and_zero():
    d = np.array([3.0, 4.0, 0.0])
    out = shell_map(d, L=0.0)
    assert out.shape == (3,)
    # Same direction: cross product zero, dot product positive.
    assert np.linalg.norm(np.cross(d, out)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.dot(d, out)) > 0.0
    assert np.linalg.norm(out) == pytest.approx(10.0 * math.asinh(5.0))
    assert np.allclose(shell_map(np.zeros(3), L=5.0), 0.0)


def test_shell_ordering_monotonic_across_16_orders():
    radii_au = 10.0 ** np.arange(0.0, 14.0)  # 1 AU to 1e13 AU
    for L in (0.3, 2.2, 6.0, 9.0, 12.3):
        scene = shell_radius(radii_au, L)
        assert np.all(np.diff(scene) > 0.0), f"ordering broke at L={L}"
        # Hero shell at the field radius sits in the conditioned band.
        hero = shell_radius(10.0**L, L)
        assert 0.5 <= hero <= 30.0


def test_shell_map_batch_and_per_row_L():
    d = np.array([[1.0, 0.0, 0.0], [0.0, 121.0, 0.0], [0.0, 0.0, 0.0]])
    out = shell_map(d, L=np.array([0.0, math.log10(121.0), 3.0]))
    assert out.shape == (3, 3)
    assert np.linalg.norm(out[1]) == pytest.approx(10.0 * math.asinh(1.0))
    assert np.allclose(out[2], 0.0)
    with pytest.raises(ValueError):
        shell_map(d, L=np.array([0.0, 1.0]))


def test_span_readout_units_and_parity():
    # Heliopause field: span is the full 242 AU width.
    value, unit = span_readout(121.0)
    assert unit == "AU"
    assert value == pytest.approx(242.0)
    # Voyager light-day ring radius reads in AU, not ly.
    assert span_readout(173.14)[1] == "AU"
    # Moon-scale field reads in km with exact AU conversion parity.
    value, unit = span_readout(0.00257)
    assert unit == "km"
    assert value == pytest.approx(2 * 0.00257 * AU_KM)
    # Proxima-scale field reads in ly.
    value, unit = span_readout(2.12 * LY_AU)
    assert unit == "ly"
    assert value == pytest.approx(4.24)
    # Milky Way field radius 15 kpc reads in kpc.
    value, unit = span_readout(15.0 * 1000.0 * PC_AU)
    assert unit == "kpc"
    assert value == pytest.approx(30.0)
    # Cosmic Web field reads in Mly.
    value, unit = span_readout(250.0e6 * LY_AU)
    assert unit == "Mly"
    assert value == pytest.approx(500.0)
    assert format_span(121.0) == "SPAN 242 AU"
    with pytest.raises(ValueError):
        span_readout(0.0)


def test_span_readout_from_trajectory_L():
    # D8 parity: readout derives from physical field radius 10**L.
    for _, L in KEYFRAMES:
        value, unit = span_readout(field_radius_au(L))
        assert value > 0.0
        assert unit in {"km", "AU", "ly", "kpc", "Mly"}


def test_scale_window_alpha_fades_in_log_space():
    # Planet discs: visible until span passes 1,000 AU, gone a decade up.
    assert scale_window_alpha(100.0, 0.0, 1_000.0) == pytest.approx(1.0)
    assert scale_window_alpha(1_000.0, 0.0, 1_000.0) == pytest.approx(0.5)
    assert scale_window_alpha(100_000.0, 0.0, 1_000.0) == pytest.approx(0.0)
    # Outer structure fades in across its lower edge.
    assert scale_window_alpha(10.0, 1_000.0, math.inf) == pytest.approx(0.0)
    assert scale_window_alpha(1_000.0, 1_000.0, math.inf) == pytest.approx(0.5)
    assert scale_window_alpha(100_000.0, 1_000.0, math.inf) == pytest.approx(1.0)
    # Monotonic through the fade.
    spans = 10.0 ** np.linspace(1.0, 5.0, 41)
    alphas = [scale_window_alpha(s, 0.0, 1_000.0) for s in spans]
    assert all(a >= b for a, b in zip(alphas, alphas[1:]))


def test_home_pin_label_handoff():
    assert home_pin_label(0.3) == "YOU ARE HERE \u00b7 EARTH"
    assert home_pin_label(2.2) == "YOU ARE HERE \u00b7 SOLAR SYSTEM"
    assert home_pin_label(9.0) == "YOU ARE HERE \u00b7 MILKY WAY"
    assert home_pin_label(12.3) == "YOU ARE HERE \u00b7 MILKY WAY"


def test_declutter_labels_budget_priority_and_flicker():
    labels = [
        {"name": f"label{i}", "priority": float(i), "alpha": 1.0, "visible_frames": 100}
        for i in range(8)
    ]
    labels.append({"name": "flicker", "priority": 99.0, "alpha": 1.0, "visible_frames": 3})
    labels.append({"name": "faded", "priority": 98.0, "alpha": 0.01, "visible_frames": 100})
    labels.append({"name": "home_pin", "priority": 100.0, "alpha": 1.0})
    picked = declutter_labels(labels, max_visible=5, min_visibility_frames=24)
    names = [lab["name"] for lab in picked]
    assert len(picked) == 5
    assert names[0] == "home_pin"
    assert "flicker" not in names
    assert "faded" not in names
    assert names[1:] == ["label7", "label6", "label5", "label4"]
