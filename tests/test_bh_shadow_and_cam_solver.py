"""Rig v3 F6.1: BH shadow gate and camera framing solver."""

import math

import pytest

from sim_core.scale_journey import ladder_rungs
from tools.solve_camera import (
    camera_keyframes_yaml,
    fov_y_deg,
    main as solve_main,
    place_subject,
    screen_uv,
    solve_camera_distance,
    solve_framing,
    subject_radius_px,
)
from verify.verify_bh_shadow import (
    AU_KM,
    bh_report,
    check_bh_record,
    comparison_rings,
    isco_radius_km,
    main as verify_main,
    schwarzschild_radius_km,
    shadow_radius_km,
)


def test_schwarzschild_sun_and_sgra():
    assert schwarzschild_radius_km(1.0) == pytest.approx(2.953, abs=0.01)
    # Sgr A* horizon radius about 12.7 million km.
    assert schwarzschild_radius_km(4.297e6) == pytest.approx(1.27e7, rel=0.02)
    with pytest.raises(ValueError):
        schwarzschild_radius_km(0.0)


def test_shadow_and_isco_factors():
    rs = schwarzschild_radius_km(21.2)
    assert shadow_radius_km(21.2) == pytest.approx(2.598076 * rs, rel=1e-6)
    assert isco_radius_km(21.2) == pytest.approx(3.0 * rs)
    assert rs < shadow_radius_km(21.2) < isco_radius_km(21.2)


def test_comparison_rings():
    recs = {r["name"]: r for r in ladder_rungs("black_holes")}
    # Cygnus X-1 shadow is a few hundred km. No ring fits.
    assert not any(comparison_rings(recs["Cygnus X-1"]).values())
    # Sgr A* shadow radius about 0.22 AU. Earth orbit does not fit.
    assert comparison_rings(recs["Sagittarius A*"])["earth_orbit_1au"] is False
    # M87* shadow radius about 333 AU. Neptune and Voyager rings fit.
    m87 = comparison_rings(recs["M87*"])
    assert m87["neptune_orbit_30au"] is True
    assert m87["voyager_light_day_173au"] is True
    # TON 618 at range midpoint swallows every ring.
    assert all(comparison_rings(recs["TON 618"]).values())
    rep = bh_report(recs["TON 618"])
    lo, hi = rep["shadow_radius_au_range"]
    assert lo < rep["shadow_radius_au"] < hi
    assert rep["shadow_radius_km"] / AU_KM == pytest.approx(
        rep["shadow_radius_au"])


def test_check_bh_record_pass_and_fail():
    for rec in ladder_rungs("black_holes"):
        assert check_bh_record(rec) == []
    bad = {"name": "Fake", "mass_msun": 10.0, "mass_range_msun": [20.0, 30.0],
           "display_range_text": "10 Suns"}
    errors = check_bh_record(bad)
    assert any("outside range" in e for e in errors)
    assert any("citation" in e for e in errors)
    assert any("about/to" in e for e in errors)
    assert check_bh_record({"name": "NoMass", "citation": "x"})


def test_verify_cli_passes(capsys):
    assert verify_main([]) == 0
    out = capsys.readouterr().out
    assert "PASS: 12 black hole records" in out
    assert "TON 618" in out


def test_solve_camera_distance_fill():
    dist = solve_camera_distance(1.0, fill_frac=0.6)
    # Diameter fills 60 percent of 1080 px width.
    assert subject_radius_px(1.0, dist) == pytest.approx(0.6 * 540.0, rel=0.01)
    # Larger fill means closer camera; larger subject means farther.
    assert solve_camera_distance(1.0, fill_frac=0.8) < dist
    assert solve_camera_distance(2.0, fill_frac=0.6) == pytest.approx(2.0 * dist)
    with pytest.raises(ValueError):
        solve_camera_distance(0.0)
    with pytest.raises(ValueError):
        solve_camera_distance(1.0, fill_frac=1.5)


def test_fov_y_portrait():
    # Narrow horizontal fov on a tall frame gives a wide vertical fov.
    assert fov_y_deg(37.3, 1080 / 1920) > 37.3
    assert fov_y_deg(37.3, 1.0) == pytest.approx(37.3)


def test_place_subject_safe_window():
    placed = place_subject(300.0, center_x=900.0, center_y=200.0)
    assert placed["center_x_px"] + 300.0 <= 890.0
    assert placed["center_y_px"] - 300.0 >= 420.0
    assert placed["fits_safe_window"] is True
    big = place_subject(600.0)
    assert big["fits_safe_window"] is False
    u, v = screen_uv(540.0, 960.0)
    assert (u, v) == (0.5, 0.5)


def test_solve_framing_and_yaml(capsys):
    f = solve_framing(1.0)
    assert f["fits_safe_window"] is True
    assert f["center_x_px"] + f["radius_px"] <= 890.0
    assert 420.0 <= f["center_y_px"] - f["radius_px"]
    assert f["center_y_px"] + f["radius_px"] <= 1480.0
    text = camera_keyframes_yaml("ic1101", 1.0, t_sec=48.0)
    assert "camera:" in text and "subject: ic1101" in text
    assert "distance_units:" in text
    assert solve_main(["--radius", "1.0", "--name", "ton618"]) == 0
    assert "ton618" in capsys.readouterr().out
    assert math.isfinite(f["camera_distance_units"])
