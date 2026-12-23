"""Rig v3 F6.1: BH shadow gate."""

import pytest

from sim_core.scale_journey import ladder_rungs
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
