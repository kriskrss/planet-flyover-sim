"""Phase G1 tests for the gravity sheet physics core (no Blender, no data files)."""

import numpy as np
import pytest

from sim_core import gravity_sheet as gs


def test_schwarzschild_radius():
    assert gs.schwarzschild_radius_km(10.0) == pytest.approx(29.5325, abs=0.001)
    assert gs.schwarzschild_radius_km(1.0) == pytest.approx(2.95325, abs=0.0001)


def test_well_depth_ordering_moon_earth_jupiter_sun_bh():
    # Masses in solar masses; the plan's G1 bar is a strict monotonic order.
    masses = {
        "Moon": 3.694e-8,
        "Earth": 3.003e-6,
        "Jupiter": 9.545e-4,
        "Sun": 1.0,
        "BH": 10.0,
    }
    depths = {}
    for name, m in masses.items():
        if name == "BH":
            continue
        w = gs.well_weight(m, sun_well_weight=5.0)
        depths[name] = gs.well_depth(w, gs.well_eps(name, w))
    assert depths["Moon"] < depths["Earth"] < depths["Jupiter"] < depths["Sun"]
    # The black hole throat depth exceeds the Sun's rounded well depth.
    assert depths["Sun"] < 15.0  # bh_throat_depth default
    # Non-Sun cups are cradles: depth is about 1.15 times the sphere radius.
    assert depths["Jupiter"] == pytest.approx(1.15 * gs.SPHERE_RADII["Jupiter"], abs=0.06)
    assert depths["Earth"] == pytest.approx(1.15 * gs.SPHERE_RADII["Earth"], abs=0.06)
    assert depths["Sun"] == pytest.approx(2.5, abs=0.15)


def test_sheet_height_and_normals_match_finite_difference():
    wells = [
        {"x": 0.0, "y": 0.0, "W": 5.0, "eps": 0.9, "r_cut": 30.0},
        {"x": 6.9, "y": 0.0, "W": 0.62, "eps": 0.55, "r_cut": 8.0},
    ]
    rng = np.random.default_rng(7)
    xy = rng.uniform(-12.0, 12.0, size=(60, 2))
    z, normals = gs.evaluate_sheet_height_and_normals(xy, wells)
    assert np.all(np.isfinite(z))
    assert np.all(np.isfinite(normals))
    assert np.allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-9)
    h = 1e-5
    for i in (0, 17, 42):
        zx, _ = gs.evaluate_sheet_height_and_normals(xy[i : i + 1] + [h, 0.0], wells)
        zm, _ = gs.evaluate_sheet_height_and_normals(xy[i : i + 1] - [h, 0.0], wells)
        dz_dx_fd = (zx[0] - zm[0]) / (2 * h)
        assert abs(-normals[i, 0] / normals[i, 2] - dz_dx_fd) < 1e-4


def test_sheet_height_at_well_centre_and_far_field():
    wells = [{"x": 0.0, "y": 0.0, "W": 5.0, "eps": 0.9, "r_cut": 30.0}]
    z, _ = gs.evaluate_sheet_height_and_normals(np.array([[0.0, 0.0]]), wells)
    assert z[0] == pytest.approx(-5.0 / 0.9, abs=1e-9)
    z_far, _ = gs.evaluate_sheet_height_and_normals(np.array([[100.0, 0.0]]), wells)
    assert abs(z_far[0]) < 1e-6


def test_black_hole_throat_is_open_and_capped():
    throat = {"x": 62.0, "y": 0.0, "rh": 0.55, "core_depth": 14.0, "r_cut": 30.0, "w_bh": 2.4}
    # Points at the horizon rim, then further out.
    xy = np.array([[62.55, 0.0], [62.70, 0.0], [63.15, 0.0], [64.20, 0.0], [70.0, 0.0]])
    z, normals = gs.evaluate_sheet_height_and_normals(xy, [], throat=throat)
    # Deepest at the rim, rising monotonically outward, always below zero.
    assert z[0] < z[1] < z[2] < z[3] < z[4] < 0.0
    assert z[0] < -5.0
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(normals))


def test_seating_gap_within_tolerance():
    wells = [
        {"x": 0.0, "y": 0.0, "W": 5.0, "eps": 0.9, "r_cut": 30.0},
        {"x": 3.6, "y": 0.0, "W": 0.11, "eps": 0.23, "r_cut": 4.0},
    ]
    xy = np.array([[0.0, 0.0], [3.6, 0.0]])
    radii = np.array([0.50, 0.21])
    centres = gs.seat_spheres_on_sheet(xy, radii, wells)
    for i in range(2):
        # Seating is on the full sheet, the body's own well included: the
        # sphere rests in the dent its own weight makes.
        z_bg, normals = gs.evaluate_sheet_height_and_normals(xy[i : i + 1], wells)
        expected = np.array([xy[i, 0], xy[i, 1], z_bg[0]]) + 0.92 * radii[i] * normals[0]
        assert np.allclose(centres[i], expected, atol=1e-9)
        # The sphere centre rests just above the sheet surface at its centre.
        assert centres[i, 2] - z_bg[0] > 0.8 * radii[i]


def test_galilean_period_ratios():
    # The true JPL periods are 1 : 2.007 : 4.044, not exactly 1 : 2 : 4.
    # The exact resonance is the Laplace relation n_Io - 3 n_Europa +
    # 2 n_Ganymede = 0, which the film's physics must hold.
    t_days = np.linspace(0.0, 100.0, 2001)
    moons = gs.propagate_moons_kepler(t_days, ["Io", "Europa", "Ganymede"])
    periods = {}
    rates = {}
    for name, data in moons.items():
        angle = np.unwrap(data["angle_rad"])
        slope, _ = np.polyfit(t_days, angle, 1)
        rates[name] = slope
        periods[name] = 2.0 * np.pi / slope
    assert periods["Europa"] / periods["Io"] == pytest.approx(2.0, rel=0.02)
    assert periods["Ganymede"] / periods["Io"] == pytest.approx(4.0, rel=0.02)
    laplace = rates["Io"] - 3.0 * rates["Europa"] + 2.0 * rates["Ganymede"]
    assert abs(laplace) / rates["Io"] < 0.005
    # Display offsets keep every Galilean moon inside Jupiter's dimple.
    offsets = [gs.moon_offset_units(n) for n in ("Io", "Europa", "Ganymede", "Callisto")]
    assert offsets == sorted(offsets)
    assert offsets[-1] < 1.6


def test_schwarzschild_stable_orbits_stay_bound():
    res = gs.integrate_schwarzschild_orbits([6.5, 4.2], duration_geom=352.0)
    for orbit in res["orbits"]:
        assert not orbit["absorbed"]
        assert orbit["max_energy_drift"] < 1e-5
        assert np.min(orbit["r_rs"]) > 3.0
        assert np.max(orbit["r_rs"]) < 8.0


def test_schwarzschild_plunge_inside_isco():
    res = gs.integrate_schwarzschild_orbits([2.85], duration_geom=352.0)
    orbit = res["orbits"][0]
    assert orbit["absorbed"]
    assert orbit["r_rs"][-1] <= 1.05
    # Radius falls monotonically once the plunge starts.
    falling = orbit["r_rs"][orbit["r_rs"] < 2.85]
    assert np.all(np.diff(falling) <= 1e-9)


def test_moon_display_offset():
    assert gs.moon_offset_units("Moon") == pytest.approx(0.34, abs=1e-9)
    assert gs.moon_offset_units("Io") == pytest.approx(0.62, abs=1e-9)
    assert gs.moon_offset_units("Callisto") == pytest.approx(1.31, abs=0.02)
