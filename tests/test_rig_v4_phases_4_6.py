"""Rig v4 phases 4-6: interior, tidal, sky dome, eclipse, magnetosphere."""
import math
from datetime import datetime, timezone

import numpy as np
import pytest

from blender_kit.v4_builders import cone_points, wedge_sphere_points
from sim_core.eclipse import earth_eclipse, ground_track_width_km, shadow_speed_kmh
from sim_core.interior import get_model, wedge_open_fraction
from sim_core.magnetosphere import (
    auroral_oval_latitude_deg, dipole_field_line, dynamic_pressure_npa,
    is_g5_compression, magnetopause_radius_re, shue98,
)
from sim_core.sky_dome import (
    alt_az_deg, angular_separation_deg, compass_point, gmst_deg,
    heliocentric_to_alt_az, separation_in_moon_widths,
)
from sim_core.tidal import (
    EUROPA_TIDAL, check_amplification_disclosure, flex_m,
    optical_libration_deg, surface_shift_km,
)


def test_interior_layers_monotonic_and_fractions():
    for body in ("europa", "earth"):
        model = get_model(body)
        fracs = model.fractions()
        assert fracs == sorted(fracs) and fracs[-1] == 1.0
        assert all(0.0 < f <= 1.0 for f in fracs)
    europa = get_model("Europa")
    assert europa.layers[-2].kind == "subsurface_ocean"
    assert "model values" in europa.disclosure()
    with pytest.raises(ValueError):
        get_model("pluto")


def test_wedge_open_fraction():
    assert wedge_open_fraction(0.05) == 0.0
    assert wedge_open_fraction(0.30) == 1.0
    assert 0.0 < wedge_open_fraction(0.18) < 1.0
    pts = wedge_sphere_points(6.0, 105.0)
    assert len(pts) > 0
    assert np.allclose(np.linalg.norm(pts, axis=1), 6.0)


def test_tidal_solver_and_disclosure_gate():
    assert optical_libration_deg(0.009, math.pi / 2) == pytest.approx(
        math.degrees(0.018), rel=1e-9)
    assert flex_m(EUROPA_TIDAL, 0.0) > flex_m(EUROPA_TIDAL, math.pi)
    assert surface_shift_km(EUROPA_TIDAL, math.pi / 2) > 0
    assert check_amplification_disclosure(1.0, "") == []
    assert check_amplification_disclosure(50.0, "no note")
    assert check_amplification_disclosure(
        50.0, "Rocking amplified for visibility.") == []


def test_sky_dome_alt_az():
    # Polaris-like: dec near +90 stays near altitude = latitude.
    when = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)
    alt, _az = alt_az_deg(37.95, 89.26, 37.7, -121.5, when)
    assert alt == pytest.approx(37.7, abs=1.0)
    assert 0.0 <= gmst_deg(when) < 360.0
    out = heliocentric_to_alt_az(np.array([1.5, 0.0, 0.0]),
                                 np.array([1.0, 0.0, 0.0]),
                                 37.7, -121.5, when)
    assert out["distance_au"] == pytest.approx(0.5)
    assert angular_separation_deg((0.0, 0.0), (0.0, 10.0)) == pytest.approx(10.0)
    assert separation_in_moon_widths(5.2) == pytest.approx(10.0)
    assert compass_point(90.0) == "E" and compass_point(180.0) == "S"


def test_eclipse_width_sanity_2024():
    # 2024-04-08: Moon near perigee, about 359,828 km; NASA path width
    # about 198 km maximum. Analytic cone must land in that band.
    cone = earth_eclipse(359_828.0)
    assert cone.total
    width = ground_track_width_km(cone)
    assert 150.0 < width < 230.0
    assert cone.penumbra_radius_km > cone.umbra_radius_km
    # Far Moon gives annular: no totality width.
    far = earth_eclipse(406_700.0)
    assert not far.total and ground_track_width_km(far) == 0.0
    assert 0 < shadow_speed_kmh(359_828.0) < 3000.0
    start, end = cone_points(10.0, 2.0, 100.0)
    assert start.shape == end.shape == (49, 3)


def test_shue98_quiet_and_g5_compression():
    quiet_p = dynamic_pressure_npa(5.0, 400.0)
    r0_quiet, alpha_quiet = shue98(quiet_p, 0.0)
    assert 9.0 < r0_quiet < 13.0
    assert magnetopause_radius_re(0.0, r0_quiet, alpha_quiet) == \
        pytest.approx(r0_quiet)
    assert magnetopause_radius_re(math.pi / 2, r0_quiet, alpha_quiet) > r0_quiet

    # G5 storm: fast dense wind, strong southward Bz compresses inside GEO.
    g5_p = dynamic_pressure_npa(20.0, 800.0)
    r0_g5, _ = shue98(g5_p, -20.0)
    assert r0_g5 < 6.6
    assert is_g5_compression(20.0, 800.0, -20.0)
    assert not is_g5_compression(5.0, 400.0, 0.0)


def test_dipole_and_auroral_oval():
    line = dipole_field_line(6.6)
    radii = np.linalg.norm(line, axis=1)
    assert radii.max() == pytest.approx(6.6, rel=0.01)
    assert radii.min() >= 0.99
    quiet = auroral_oval_latitude_deg(dynamic_pressure_npa(5.0, 400.0), 0.0)
    storm = auroral_oval_latitude_deg(dynamic_pressure_npa(20.0, 800.0), -20.0)
    assert storm < quiet  # oval expands equatorward in a storm


def test_series_yaml_loads():
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name in ("inside_worlds", "sky_this_month"):
        data = yaml.safe_load((root / "series" / f"{name}.yaml").read_text())
        assert data["series_id"] == name
        assert data["hud"]["format"] == "five_cards_v1"
        assert len(data["hud"]["card_timing"]) == 5
