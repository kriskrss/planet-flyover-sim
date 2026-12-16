"""Deeper Well, Lighter Step bake tests: ladder depths, surface pulls, slopes, spec.

The film's truth is a constants computation from the published
radii and masses of Earth and Uranus (NASA Planetary Fact Sheet)
under the well ladder scale (the log map on surface potential in
sim_core/rogue_well_math.py, the same map as the gravity sheet's
ladder_display_depth). These tests pin the body stats, the depth
map, the funnel profile and tangent slopes, and the bake end to
end: well depths, escape speeds, surface pulls, slope angles and
frame truth shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.gravity_sheet import ladder_display_depth
from sim_core.spec_schema import load_spec
from sim_core.well_comparison_math import (
    body_stats,
    funnel_slope,
    funnel_z,
    ladder_depth,
    tangent_line,
)

FILM = Path(__file__).resolve().parents[1] / "films" / "uranus-against-earth"

# (radius km, mass kg, surface gravity m/s2, escape speed km/s,
#  well depth units, slope angle deg at the 1-bar surface)
EXPECTED = {
    "Earth": (6371.0, 5.9724e24, 9.82, 11.19, 2.27, 32.9),
    "Uranus": (25559.0, 8.681e25, 8.87, 21.29, 3.18, 12.7),
}
MOON_V_ESC_KMS = 2.375


def test_ladder_depth_matches_gravity_sheet() -> None:
    # The well comparison depth map is the gravity sheet's map:
    # the Moon lands at about 0.5 units, a black hole on the cap.
    for v_esc in (2.375, 11.19, 21.29, 100.0, 299792.458):
        assert abs(ladder_depth(v_esc, MOON_V_ESC_KMS) - ladder_display_depth(v_esc, MOON_V_ESC_KMS)) < 1e-9
    assert abs(ladder_depth(MOON_V_ESC_KMS, MOON_V_ESC_KMS) - 0.5) < 0.05
    assert abs(ladder_depth(299792.458, MOON_V_ESC_KMS) - 17.0) < 1e-9


def test_body_stats_earth_uranus() -> None:
    for name, (radius_km, mass_kg, g_want, v_want, _, _) in EXPECTED.items():
        stats = body_stats(radius_km, mass_kg)
        assert abs(stats["g_ms2"] - g_want) < 0.02, name
        assert abs(stats["v_esc_kms"] - v_want) < 0.02, name
    # Uranus packs 14.54 Earth masses and is 4.01 times wider.
    earth = body_stats(*EXPECTED["Earth"][:2])
    uranus = body_stats(*EXPECTED["Uranus"][:2])
    assert abs(EXPECTED["Uranus"][1] / EXPECTED["Earth"][1] - 14.54) < 0.01
    assert abs(EXPECTED["Uranus"][0] / EXPECTED["Earth"][0] - 4.01) < 0.01
    assert abs(earth["density_kg_m3"] / 1000.0 - 5.51) < 0.02
    # Uranus density 1.24 g/cm3 from the declared equatorial
    # radius; the published 1.27 uses the volumetric mean radius.
    assert abs(uranus["density_kg_m3"] / 1000.0 - 1.24) < 0.02


def test_funnel_shape_and_tangent() -> None:
    depth, eps, rim = 2.27, 1.35, 6.0
    # The funnel's lowest point is -depth on the axis, and the
    # taper brings it back to the flat sheet at the rim.
    assert abs(float(funnel_z(0.0, depth, eps, rim)) + depth) < 1e-9
    assert abs(float(funnel_z(rim, depth, eps, rim))) < 1e-9
    assert abs(float(funnel_z(2.0 * rim, depth, eps, rim))) < 1e-9
    # The slope is zero on the axis and grows outward.
    assert abs(float(funnel_slope(0.0, depth, eps, rim))) < 1e-12
    assert float(funnel_slope(0.9, depth, eps, rim)) > 0.0
    # The tangent line touches the funnel at the surface point
    # and lifts away from it: at the surface radius the line and
    # the funnel agree, and a step outward puts the line above
    # the funnel.
    tan = tangent_line(0.9, depth, eps, rim, 2.5)
    assert abs(tan["z"] - float(funnel_z(0.9, depth, eps, rim))) < 1e-9
    assert abs(tan["angle_deg"] - 32.9) < 0.2
    r_out = 0.9 + 0.5 * tan["dir_r"]
    z_line = tan["z"] + 0.5 * tan["dir_z"]
    assert z_line > float(funnel_z(r_out, depth, eps, rim))
    r_in = 0.9 - 0.5 * tan["dir_r"]
    z_line_in = tan["z"] - 0.5 * tan["dir_z"]
    assert z_line_in < float(funnel_z(r_in, depth, eps, rim))


def test_slope_story() -> None:
    # Earth's wall pitches steeper than Uranus's at the surface,
    # by more than twice: that is the film's story.
    earth = tangent_line(0.9, 2.27, 1.35, 6.0, 2.5)
    uranus = tangent_line(3.6106, 3.18, 5.4159, 6.0, 2.5)
    assert abs(earth["angle_deg"] - 32.9) < 0.2
    assert abs(uranus["angle_deg"] - 12.7) < 0.2
    assert earth["angle_deg"] / uranus["angle_deg"] > 2.0


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    wc = summary["well_comparison"]
    assert wc["well_measure"] == "ladder_depth"
    assert abs(wc["moon_reference_v_esc_kms"] - MOON_V_ESC_KMS) < 0.01
    assert abs(wc["slope_ratio_earth_over_uranus"] - 2.87) < 0.05
    for row in wc["bodies"]:
        _, _, g_want, v_want, d_want, slope_want = EXPECTED[row["name"]]
        assert abs(row["g_ms2"] - g_want) < 0.02
        assert abs(row["v_esc_kms"] - v_want) < 0.02
        assert abs(row["depth_units"] - d_want) < 0.02
        assert abs(row["slope_angle_deg"] - slope_want) < 0.2
    earth, uranus = wc["bodies"]
    assert abs(uranus["mass_ratio_vs_reference"] - 14.54) < 0.01
    assert abs(uranus["width_ratio_vs_reference"] - 4.01) < 0.01
    assert abs(earth["centre_z_units"] - (0.9 - 2.27)) < 0.02
    assert abs(uranus["centre_z_units"] - (3.6106 - 3.18)) < 0.02
    assert summary["energy_drift_max"] == 0.0
    assert summary["angmom_drift_max"] == 0.0
    assert wc["field_radius_end_units"] > 1.02 * wc["row_half_extent_units"]
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["body_centre_xyz"].shape == (2, 900, 3)
        assert truth["well_depth_frame"].shape == (2, 900)
        assert bool(np.all(truth["well_ramp_frame"] == 1.0))
        assert truth["slope_point_xyz"].shape == (2, 3)
        assert truth["slope_dir_xyz"].shape == (2, 3)
        assert truth["slope_scale_frame"].shape == (900,)
        assert float(truth["slope_scale_frame"][0]) == 0.0
        assert float(truth["slope_scale_frame"][-1]) == 1.0
        assert bool(np.all(truth["body_ring_outer_factor"] == 1.0))
        # The tangent directions point outward, away from the
        # other body: Earth's line runs to -X, Uranus's to +X.
        assert float(truth["slope_dir_xyz"][0, 0]) < 0.0
        assert float(truth["slope_dir_xyz"][1, 0]) > 0.0
