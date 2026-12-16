"""One Star, Three Wells: Our Sun's Real Ending bake tests.

The film's truth is a constants computation from the published
Sun values (NASA Planetary Fact Sheet) and the stage masses and
radii of Schroder and Connon Smith 2008 (red-giant mass loss)
and Kalirai et al. 2008 (white dwarf remnant mass), under the
well ladder scale (the log map on surface potential in
sim_core/rogue_well_math.py, the same map as the gravity
sheet's ladder_display_depth). These tests pin the body stats,
the depth map, the film's story (the red giant's well shallows
to 3.75 units, the white dwarf's plunges to 10.75, 2.70 deeper
than today's Sun, escaping 6.46 times faster, while Jupiter's
ring widens 1.85-fold), the stage morph (depth, drawn radius,
slope line and ring interpolated between the holds), and the
bake end to end: well depths, escape speeds, surface pulls,
slope angles and frame truth shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.spec_schema import load_spec
from sim_core.well_comparison_math import (
    body_stats,
    funnel_slope,
    funnel_z,
    ladder_depth,
    tangent_line,
)
from verify.verify_visibility import verify_visibility

FILM = Path(__file__).resolve().parents[1] / "films" / "one-star-three-wells"

M_SUN_KG = 1.98847e30

# (radius km, mass kg, surface gravity m/s2, escape speed km/s,
#  well depth units, slope angle deg at the surface)
EXPECTED = {
    "Sun today": (695700.0, 1.00 * M_SUN_KG, 274.2, 617.68, 8.05, 59.8),
    "Red giant peak": (178099200.0, 0.67 * M_SUN_KG, 0.0028, 31.60, 3.75, 12.0),
    "White dwarf": (9000.0, 0.54 * M_SUN_KG, 884800.0, 3990.74, 10.75, 71.9),
}
MOON_V_ESC_KMS = 2.375
# Drawn disc radii (units) and ring radii (units) per stage, from the spec.
DRAWN_RADIUS = {"Sun today": 1.2, "Red giant peak": 4.5, "White dwarf": 0.9}
RING_RADIUS = {"Sun today": 5.0, "Red giant peak": 7.47, "White dwarf": 9.26}
# Frame indices: 0 s, 15 s (red-giant hold), 29.97 s (white dwarf hold).
F_STAGE = {"Sun today": 0, "Red giant peak": 450, "White dwarf": 899}


def test_body_stats_stages() -> None:
    for name, (radius_km, mass_kg, g_want, v_want, _, _) in EXPECTED.items():
        stats = body_stats(radius_km, mass_kg)
        assert abs(stats["g_ms2"] - g_want) < max(0.02, 0.01 * g_want), name
        assert abs(stats["v_esc_kms"] - v_want) < max(0.02, 0.01 * v_want), name
    # The giant is 256 Sun radii wide and holds 0.67 solar
    # masses; the dwarf is 1.41 Earth widths and holds 0.54.
    assert abs(EXPECTED["Red giant peak"][0] / EXPECTED["Sun today"][0] - 256.0) < 0.5
    assert abs(EXPECTED["Red giant peak"][1] / EXPECTED["Sun today"][1] - 0.67) < 0.01
    assert abs(EXPECTED["White dwarf"][1] / EXPECTED["Sun today"][1] - 0.54) < 0.01
    assert abs(EXPECTED["White dwarf"][0] / 6371.0 - 1.41) < 0.01
    # The white dwarf is enormously dense: about 352,000 g/cm3.
    dwarf = body_stats(*EXPECTED["White dwarf"][:2])
    assert abs(dwarf["density_kg_m3"] / 1000.0 - 352000.0) < 5000.0


def test_stage_depths_and_slopes() -> None:
    for name, (_, _, _, v_want, d_want, _) in EXPECTED.items():
        depth = ladder_depth(v_want, MOON_V_ESC_KMS)
        assert abs(depth - d_want) < 0.02, name
    # The giant's well shallows below today's Sun and the
    # dwarf's plunges deeper: that is the film's story.
    today_d = ladder_depth(617.68, MOON_V_ESC_KMS)
    giant_d = ladder_depth(31.60, MOON_V_ESC_KMS)
    dwarf_d = ladder_depth(3990.74, MOON_V_ESC_KMS)
    assert giant_d < today_d < dwarf_d
    assert abs(dwarf_d - today_d - 2.70) < 0.02
    assert abs(3990.74 / 617.68 - 6.46) < 0.05
    # The walls tell it in slope: the giant runs nearly flat,
    # the dwarf nearly vertical, today's Sun between them.
    for name, (_, _, _, _, d_want, slope_want) in EXPECTED.items():
        r = DRAWN_RADIUS[name]
        tan = tangent_line(r, d_want, 1.5 * r, 10.0, 2.5)
        assert abs(tan["angle_deg"] - slope_want) < 0.2, name


def test_funnel_z_and_slope_accept_arrays() -> None:
    # Regression: the stages bake calls funnel_z/funnel_slope
    # with per-frame depth/eps arrays. They must broadcast
    # exactly as scalars do, and match the scalar call frame
    # by frame.
    r = np.array([1.2, 4.5, 0.9])
    depth = np.array([8.05, 3.75, 10.75])
    eps = np.array([1.8, 6.75, 1.35])
    z = funnel_z(r, depth, eps, 10.0)
    slope = funnel_slope(r, depth, eps, 10.0)
    assert z.shape == (3,)
    assert slope.shape == (3,)
    for i in range(3):
        assert abs(float(z[i]) - float(funnel_z(r[i], depth[i], eps[i], 10.0))) < 1e-12
        assert (
            abs(float(slope[i]) - float(funnel_slope(r[i], depth[i], eps[i], 10.0)))
            < 1e-12
        )
    # The funnel's lowest point is -depth on the axis.
    assert abs(float(funnel_z(0.0, 8.05, 1.8, 10.0)) + 8.05) < 1e-9


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    wc = summary["well_comparison"]
    assert wc["well_measure"] == "ladder_depth"
    assert abs(wc["moon_reference_v_esc_kms"] - MOON_V_ESC_KMS) < 0.01
    assert abs(wc["stage_escape_ratio"] - 6.46) < 0.05
    assert abs(wc["stage_ring_widen"] - 1.85) < 0.02
    assert wc["slope_ratio_earth_over_uranus"] is None
    assert wc["sirius_depth_gap_units"] is None
    assert "red giant" in wc["drawn_radius_note"].lower()
    for row in wc["stages"]:
        _, _, g_want, v_want, d_want, slope_want = EXPECTED[row["name"]]
        assert abs(row["g_ms2"] - g_want) < max(0.02, 0.01 * g_want)
        assert abs(row["v_esc_kms"] - v_want) < max(0.02, 0.01 * v_want)
        assert abs(row["depth_units"] - d_want) < 0.02
        assert abs(row["slope_angle_deg"] - slope_want) < 0.2
        assert row["drawn_radius_override"] is True
    today, giant, dwarf = wc["stages"]
    assert abs(today["radius_units"] - 1.2) < 1e-9
    assert abs(giant["radius_units"] - 4.5) < 1e-9
    assert abs(dwarf["radius_units"] - 0.9) < 1e-9
    assert abs(today["ring_radius_units"] - 5.0) < 1e-9
    assert abs(dwarf["ring_radius_units"] - 9.26) < 1e-9
    assert summary["energy_drift_max"] == 0.0
    assert summary["angmom_drift_max"] == 0.0
    # The wide stops must hold the widest ring, not just the row.
    assert wc["wide_field_radius_units"] > 1.02 * 9.26
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["body_centre_xyz"].shape == (1, 900, 3)
        assert truth["well_depth_frame"].shape == (1, 900)
        assert truth["body_radius_units_frame"].shape == (1, 900)
        assert truth["slope_point_xyz_frame"].shape == (1, 900, 3)
        assert truth["slope_dir_xyz_frame"].shape == (1, 900, 3)
        assert truth["slope_angle_deg_frame"].shape == (1, 900)
        assert truth["orbit_ring_radius_frame"].shape == (900,)
        assert truth["orbit_ring_z_frame"].shape == (900,)
        assert [str(s) for s in truth["stage_names"]] == [
            "Sun today",
            "Red giant peak",
            "White dwarf",
        ]
        assert [str(s) for s in truth["body_hex_frame"][:1]] == ["#FFC85C"]
        assert [str(s) for s in truth["body_hex_frame"][450:451]] == ["#FF5A2A"]
        assert [str(s) for s in truth["body_hex_frame"][-1:]] == ["#FFFFFF"]
        assert [str(s) for s in truth["body_label_text_frame"][0]] == ["SUN TODAY"]
        assert [str(s) for s in truth["body_label_text_frame"][450]] == [
            "RED GIANT PEAK"
        ]
        assert [str(s) for s in truth["body_label_text_frame"][-1]] == [
            "WHITE DWARF"
        ]
        # The label, the clock and the card switch stage at the
        # hold starts, never mid-transition: at 10 s (inside the
        # first transition) the label still names today's Sun,
        # and at 20 s (inside the second) it still names the
        # red giant, matching the card on screen then.
        assert [str(s) for s in truth["body_label_text_frame"][300]] == [
            "SUN TODAY"
        ]
        assert [str(s) for s in truth["body_label_text_frame"][600]] == [
            "RED GIANT PEAK"
        ]
        # On the holds the morph sits exactly on the stage values.
        for name, f_idx in F_STAGE.items():
            _, _, _, v_want, d_want, slope_want = EXPECTED[name]
            assert abs(float(truth["well_depth_frame"][0, f_idx]) - d_want) < 0.02
            assert (
                abs(float(truth["body_radius_units_frame"][0, f_idx]) - DRAWN_RADIUS[name])
                < 1e-9
            )
            assert (
                abs(float(truth["orbit_ring_radius_frame"][f_idx]) - RING_RADIUS[name])
                < 1e-9
            )
            assert (
                abs(float(truth["slope_angle_deg_frame"][0, f_idx]) - slope_want)
                < 0.2
            )
            # The body rests with its lower pole at the funnel's
            # lowest point: centre height = drawn radius - depth.
            centre_z = float(truth["body_centre_xyz"][0, f_idx, 2])
            assert (
                abs(centre_z - (DRAWN_RADIUS[name] - d_want)) < 0.02
            ), name
        # Between the holds the morph moves smoothly, never
        # jumping: consecutive depth steps stay small (the
        # smoothstep peaks near 0.088 units per frame on the
        # 7.0-unit second transition; a jump would be far larger).
        depths = truth["well_depth_frame"][0]
        assert bool(np.all(np.abs(np.diff(depths)) < 0.12))
        # The slope line draws in over the declared window.
        assert float(truth["slope_scale_frame"][0]) == 0.0
        assert float(truth["slope_scale_frame"][-1]) == 1.0


def test_b0_visibility(tmp_path: Path) -> None:
    # The camera plunges to the white dwarf at the end; Gate B0
    # must read the body's own seat at that keyframe.
    spec = load_spec(FILM / "spec.yaml")
    bake_film(spec, tmp_path)
    result = verify_visibility(tmp_path, spec)
    assert result.passed, result.errors
    assert result.metrics["clipped_frames"] == 0
    assert result.metrics["occluded_frames"] == 0
