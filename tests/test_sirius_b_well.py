"""Sirius B: Half the Mass, Deeper Well bake tests: ladder depths, story checks, spec.

The film's truth is a constants computation from the published
radii and masses of Earth, Sirius A and Sirius B (Bond et al.
2017, HST astrometry, for the Sirius masses; NASA Planetary Fact
Sheet for Earth) under the well ladder scale (the log map on
surface potential in sim_core/rogue_well_math.py, the same map as
the gravity sheet's ladder_display_depth). These tests pin the
body stats, the depth map, the Sirius story (B sits 3.34 units
deeper than A and escapes about ten times faster, from a ball
smaller than Earth), the drawn-radius override for Sirius A
(187 Earth widths at true scale cannot fit the row), and the bake
end to end: well depths, escape speeds, surface pulls, slope
angles and frame truth shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.spec_schema import load_spec
from sim_core.well_comparison_math import body_stats, ladder_depth, tangent_line
from verify.verify_visibility import verify_visibility

FILM = Path(__file__).resolve().parents[1] / "films" / "sirius-b-deeper-well"

M_SUN_KG = 1.98847e30

# (radius km, mass kg, surface gravity m/s2, escape speed km/s,
#  well depth units, slope angle deg at the surface)
EXPECTED = {
    "Earth": (6371.0, 5.9724e24, 9.82, 11.19, 2.27, 32.9),
    "Sirius A": (1191438.0, 2.063 * M_SUN_KG, 192.9, 677.94, 8.18, 30.2),
    "Sirius B": (5844.0, 1.018 * M_SUN_KG, 3956036.0, 6799.86, 11.52, 74.4),
}
MOON_V_ESC_KMS = 2.375


def test_body_stats_sirius() -> None:
    for name, (radius_km, mass_kg, g_want, v_want, _, _) in EXPECTED.items():
        stats = body_stats(radius_km, mass_kg)
        assert abs(stats["g_ms2"] - g_want) < max(0.02, 0.01 * g_want), name
        assert abs(stats["v_esc_kms"] - v_want) < max(0.02, 0.01 * v_want), name
    # Sirius A holds about twice Sirius B's mass, and is 187
    # times wider than Earth while Sirius B is slightly narrower.
    assert abs(EXPECTED["Sirius A"][1] / EXPECTED["Sirius B"][1] - 2.03) < 0.01
    assert abs(EXPECTED["Sirius A"][0] / EXPECTED["Earth"][0] - 187.01) < 0.05
    assert abs(EXPECTED["Sirius B"][0] / EXPECTED["Earth"][0] - 0.92) < 0.01
    # Sirius B is a white dwarf: two million g/cm3, against
    # Earth's 5.51 and Sirius A's 0.58.
    sirius_b = body_stats(*EXPECTED["Sirius B"][:2])
    assert abs(sirius_b["density_kg_m3"] / 1000.0 - 2421339.0) < 5000.0


def test_sirius_depths_and_slopes() -> None:
    for name, (_, _, _, v_want, d_want, _) in EXPECTED.items():
        depth = ladder_depth(v_want, MOON_V_ESC_KMS)
        assert abs(depth - d_want) < 0.02, name
    # B sits 3.34 ladder units deeper than A and escapes about
    # ten times faster: that is the film's story.
    assert abs(ladder_depth(6799.86, MOON_V_ESC_KMS) - ladder_depth(677.94, MOON_V_ESC_KMS) - 3.34) < 0.02
    assert abs(6799.86 / 677.94 - 10.03) < 0.05
    # B's wall runs nearly vertical down its narrow shaft; A's
    # wide bowl and Earth's wall pitch near 30 degrees.
    earth = tangent_line(0.9, 2.27, 1.35, 6.0, 2.5)
    sirius_a = tangent_line(3.6, 8.18, 5.4, 6.0, 2.5)
    sirius_b = tangent_line(5844.0 * 0.000141263, 11.52, 1.5 * 5844.0 * 0.000141263, 6.0, 2.5)
    assert abs(earth["angle_deg"] - 32.9) < 0.2
    assert abs(sirius_a["angle_deg"] - 30.2) < 0.2
    assert abs(sirius_b["angle_deg"] - 74.4) < 0.2


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    wc = summary["well_comparison"]
    assert wc["well_measure"] == "ladder_depth"
    assert abs(wc["moon_reference_v_esc_kms"] - MOON_V_ESC_KMS) < 0.01
    assert abs(wc["sirius_depth_gap_units"] - 3.34) < 0.05
    assert abs(wc["sirius_escape_ratio"] - 10.03) < 0.05
    assert wc["slope_ratio_earth_over_uranus"] is None
    assert "Sirius A" in wc["drawn_radius_note"]
    for row in wc["bodies"]:
        _, _, g_want, v_want, d_want, slope_want = EXPECTED[row["name"]]
        assert abs(row["g_ms2"] - g_want) < max(0.02, 0.01 * g_want)
        assert abs(row["v_esc_kms"] - v_want) < max(0.02, 0.01 * v_want)
        assert abs(row["depth_units"] - d_want) < 0.02
        assert abs(row["slope_angle_deg"] - slope_want) < 0.2
    earth, sirius_a, sirius_b = wc["bodies"]
    assert sirius_a["drawn_radius_override"] is True
    assert abs(sirius_a["radius_units"] - 3.6) < 1e-9
    assert earth["drawn_radius_override"] is False
    assert sirius_b["drawn_radius_override"] is False
    assert abs(sirius_b["radius_units"] - 5844.0 * 0.000141263) < 1e-4
    assert abs(sirius_a["mass_ratio_vs_reference"] - 686860.0) < 500.0
    assert abs(sirius_b["mass_ratio_vs_reference"] - 338942.0) < 500.0
    assert abs(earth["centre_z_units"] - (0.9 - 2.27)) < 0.02
    assert abs(sirius_b["centre_z_units"] - (5844.0 * 0.000141263 - 11.52)) < 0.02
    assert summary["energy_drift_max"] == 0.0
    assert summary["angmom_drift_max"] == 0.0
    # The row must fit at the wide stops (distance 52), not at
    # the plunge frames that close to distance 14.
    assert wc["wide_field_radius_units"] > 1.02 * wc["row_half_extent_units"]
    assert wc["field_radius_end_units"] < wc["row_half_extent_units"]
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["body_centre_xyz"].shape == (3, 900, 3)
        assert truth["well_depth_frame"].shape == (3, 900)
        assert bool(np.all(truth["well_ramp_frame"] == 1.0))
        assert truth["slope_point_xyz"].shape == (3, 3)
        assert truth["slope_dir_xyz"].shape == (3, 3)
        assert truth["slope_scale_frame"].shape == (900,)
        assert float(truth["slope_scale_frame"][0]) == 0.0
        assert float(truth["slope_scale_frame"][-1]) == 1.0
        assert bool(np.all(truth["body_ring_outer_factor"] == 1.0))
        # This film sets label_values false: the docked labels are
        # names only, so the camera's close pass over Sirius A
        # cannot push a wide value label into the table card. The
        # numbers live in the table cards alone.
        assert [str(s) for s in truth["body_label_text"]] == ["", "", ""]
        # The tangent directions point outward, away from the
        # other bodies: Earth's line runs to -X, both Sirius
        # lines to +X (Sirius A sits at x = 0, so its outer
        # side is +X, away from Earth).
        assert float(truth["slope_dir_xyz"][0, 0]) < 0.0
        assert float(truth["slope_dir_xyz"][1, 0]) > 0.0
        assert float(truth["slope_dir_xyz"][2, 0]) > 0.0


def test_label_values_default_writes_value_lines(tmp_path: Path) -> None:
    # The default (label_values true, as sim 18 uses) still writes
    # the escape-and-depth line per body. Flipping the flag must
    # not silently change the default film's labels.
    spec = load_spec(FILM / "spec.yaml")
    wc = spec.subjects.well_comparison.model_copy(update={"label_values": True})
    subjects = spec.subjects.model_copy(update={"well_comparison": wc})
    spec = spec.model_copy(update={"subjects": subjects})
    bake_film(spec, tmp_path)
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert [str(s) for s in truth["body_label_text"]] == [
            "ESCAPE 11.19 KM/S · WELL 2.27 UNITS",
            "ESCAPE 677.94 KM/S · WELL 8.18 UNITS",
            "ESCAPE 6799.86 KM/S · WELL 11.52 UNITS",
        ]


def test_b0_single_body_targets(tmp_path: Path) -> None:
    # Regression: Gate B0 read body_centre_xyz frame-major
    # (xyz[:, idx, :]) although the bake writes it body-major
    # (n_bodies, n_frames, 3), so at the Sirius A keyframe it
    # checked Sirius B's seat for Sirius A and failed the frame
    # as clipped. The film's camera plunges to single bodies,
    # so B0 must read each body's own seat.
    spec = load_spec(FILM / "spec.yaml")
    bake_film(spec, tmp_path)
    result = verify_visibility(tmp_path, spec)
    assert result.passed, result.errors
    assert result.metrics["clipped_frames"] == 0
    assert result.metrics["occluded_frames"] == 0
