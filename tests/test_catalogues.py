"""Catalogue accuracy tests for 25 benchmark stars and all 8 planets."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.catalogues import HYGCatalogue, JPLEphemeris

# 25 benchmark stars from plan Section 7.1 with expected J2000 distances (ly)
BENCHMARK_25_STARS: list[tuple[str, float, float]] = [
    ("Sirius", 8.60, 0.05),
    ("Alpha Centauri", 4.37, 0.05),
    ("Vega", 25.04, 0.05),
    ("Arcturus", 36.72, 0.05),
    ("Proxima", 4.24, 0.05),
    ("Barnard's Star", 5.96, 0.05),
    ("Gliese 710", 63.80, 0.50),
    ("Deneb", 1411.93, 5.0),
    ("Rigel", 862.85, 5.0),
    ("Betelgeuse", 497.95, 5.0),
    ("Capella", 42.80, 0.05),
    ("Procyon", 11.46, 0.05),
    ("Achernar", 139.44, 0.10),
    ("Hadar", 392.02, 1.0),
    ("Altair", 16.73, 0.05),
    ("Acrux", 321.97, 1.0),
    ("Aldebaran", 66.64, 0.10),
    ("Spica", 249.74, 1.0),
    ("Antares", 553.75, 2.0),
    ("Pollux", 33.78, 0.05),
    ("Fomalhaut", 25.13, 0.05),
    ("Mimosa", 278.53, 1.0),
    ("Canopus", 309.15, 1.0),
    ("Regulus", 79.30, 0.10),
    ("Kochab", 130.93, 0.10),
]

# Published J2000 semi-major axes (AU) and mean orbital speeds (AU/yr)
PLANET_J2000_REF: dict[str, tuple[float, float]] = {
    "Mercury": (0.387, 10.10),
    "Venus": (0.723, 7.38),
    "Earth": (1.000, 6.28),
    "Mars": (1.524, 5.08),
    "Jupiter": (5.203, 2.75),
    "Saturn": (9.537, 2.04),
    "Uranus": (19.191, 1.43),
    "Neptune": (30.069, 1.14),
}


def test_25_benchmark_stars_resolve_with_6d_vectors() -> None:
    """All 25 benchmark stars resolve cleanly with finite 6D Galactocentric states."""
    hyg = HYGCatalogue()
    for name, expected_ly, tol_ly in BENCHMARK_25_STARS:
        star = hyg.get_star(name)
        assert star.has_complete_kinematics, f"{name} missing kinematics"
        assert np.all(np.isfinite(star.helio_pos_pc))
        assert np.all(np.isfinite(star.helio_vel_kms))
        assert np.all(np.isfinite(star.gc_pos_kpc))
        assert np.all(np.isfinite(star.gc_vel_kpc_myr))
        assert abs(star.dist_ly - expected_ly) <= tol_ly, (
            f"{name}: got {star.dist_ly:.3f} ly vs expected {expected_ly:.3f} +- {tol_ly}"
        )


def test_background_stars_vectorized() -> None:
    """Verify background star slice returns finite naked-eye stars down to mag 6.5."""
    hyg = HYGCatalogue()
    bg = hyg.background_stars(mag_limit=6.5)
    assert len(bg["hyg_id"]) > 8000
    assert bg["pos_pc"].shape[1] == 3
    assert np.all(np.isfinite(bg["pos_pc"]))
    assert np.all(bg["mag"] <= 6.5)


def test_de421_all_8_planets_j2000() -> None:
    """All 8 planets from JPL DE421 match J2000 heliocentric distances and orbital speeds."""
    jpl = JPLEphemeris()
    try:
        for planet, (a_au, v_au_yr) in PLANET_J2000_REF.items():
            pos_au, vel_au_yr = jpl.state_heliocentric(planet, jd=2451545.0)
            r = float(np.linalg.norm(pos_au))
            v = float(np.linalg.norm(vel_au_yr))
            # Allow orbital eccentricity range around semi-major axis
            assert abs(r - a_au) / a_au < 0.25, f"{planet} distance {r:.3f} AU vs a={a_au}"
            assert abs(v - v_au_yr) / v_au_yr < 0.25, f"{planet} speed {v:.3f} AU/yr vs {v_au_yr}"
    finally:
        jpl.close()
