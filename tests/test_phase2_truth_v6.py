"""Rig v6 Phase 2 part B: halo/star/BH truth and proof-film contract.

The three proof films are milky-way-halo-to-andromeda (new),
star-types-ladder, and black-holes-bh1-to-ton618 (re-shot). These
tests pin the definition traps the phase exists to close: no bare
1,000,000 ly halo claim, stellar falloff as a range, jets only on
cited M87* and TON 618, dormant rungs with no jet, and Card 1 under
the v6 script contract on all three specs.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from sim_core import phase2_truth as p2
from sim_core.scale_journey import ladder_rungs
from sim_core.spec_schema import load_spec
from verify.verify_claims import check_packaging, check_script_contract

REPO = Path(__file__).resolve().parent.parent
PROOF_SLUGS = (
    "milky-way-halo-to-andromeda",
    "star-types-ladder",
    "black-holes-bh1-to-ton618",
)


def _spec(slug):
    return yaml.safe_load((REPO / "films" / slug / "spec.yaml").read_text())


def _script(slug):
    return (REPO / "films" / slug / "SCRIPT.md").read_text()


# --- Halo record -----------------------------------------------------------


def test_halo_record_definition_and_range():
    record = p2.load_halo_record()
    mw = record["milky_way"]
    assert "virial" in mw["virial_definition"]
    assert "not a surface" in mw["virial_definition"]
    assert mw["virial_radius_kpc"] == pytest.approx(287.0)
    assert mw["halo_edge_radius_kpc"] == pytest.approx(292.0)
    assert mw["display_radius_ly"] == pytest.approx(950_000.0)
    assert "950,000" in mw["display_text"]
    assert "virial" in mw["display_text"]
    assert mw["virial_citation"] and mw["halo_edge_citation"]
    stellar = record["stellar_halo"]
    assert stellar["outer_slope_range"] == [4.6, 6.0]
    assert stellar["break_radius_kpc"] == pytest.approx(27.0)


def test_halo_record_checksum_pinned():
    pinned = (REPO / "data" / "checksums.sha256").read_text()
    digest = hashlib.sha256(
        (REPO / "data" / "milky_way_halo_pinned.json").read_bytes()
    ).hexdigest()
    assert f"{digest}  milky_way_halo_pinned.json" in pinned


def test_halo_truth_summary_numbers():
    summary = p2.halo_truth_summary()
    assert summary["milky_way_halo_display_radius_ly"] == pytest.approx(950_000.0)
    assert summary["milky_way_halo_edge_radius_ly"] == pytest.approx(
        292_000 * p2.PC_TO_LY, rel=1e-9)
    assert summary["milky_way_halo_virial_radius_ly"] == pytest.approx(
        287_000 * p2.PC_TO_LY, rel=1e-9)
    edge_range = summary["milky_way_halo_edge_radius_range_ly"]
    assert edge_range["min"] < 950_000.0 < edge_range["max"]
    assert summary["milky_way_halo_to_disk_diameter_ratio"] == pytest.approx(
        19.05, abs=0.05)
    assert summary["halo_edge_to_andromeda_frac"] == pytest.approx(0.375, abs=0.005)
    assert summary["stellar_halo_outer_slope_range"] == {"min": 4.6, "max": 6.0}


def test_stellar_halo_density_falloff_is_a_range():
    inside = p2.stellar_halo_density_ratio(10.0)
    assert inside[0] == inside[1] > 1.0
    at_break = p2.stellar_halo_density_ratio(27.0)
    assert at_break == pytest.approx((1.0, 1.0))
    low, high = p2.stellar_halo_density_ratio(100.0)
    assert 0.0 < low < high < 0.01
    # The slope range spreads the density by more than 5x at 100 kpc.
    assert high / low > 5.0
    with pytest.raises(ValueError):
        p2.stellar_halo_density_ratio(0.0)


def test_halo_scene_radii_match_spec_hero():
    radii = p2.halo_scene_radii(11.0)
    assert radii["disk_radius_units"] == pytest.approx(2.1654, abs=1e-3)
    assert radii["halo_edge_radius_units"] == pytest.approx(4.124, abs=0.01)
    assert radii["andromeda_distance_units"] == pytest.approx(11.0)
    assert radii["disk_exaggeration"] == pytest.approx(10.0)
    spec = _spec("milky-way-halo-to-andromeda")
    assert spec["camera"]["shot"]["hero_radius_units"] == pytest.approx(
        radii["disk_radius_units"], abs=1e-3)


def test_no_bare_million_light_year_claim():
    bare = re.compile(r"1,000,000|1 million|1M ly|million-light-year galaxy")
    for slug in PROOF_SLUGS:
        for text in ((REPO / "films" / slug / "spec.yaml").read_text(),
                     _script(slug)):
            assert not bare.search(text), slug
    halo_script = _script("milky-way-halo-to-andromeda")
    assert "950,000" in halo_script
    assert "virial radius" in halo_script
    assert "not a surface" in halo_script
    assert "4.6 to 6" in halo_script


# --- Stars -----------------------------------------------------------------


def test_star_surface_truth_caps_and_policies():
    sun = p2.star_surface_truth(5778.0, radius_rsun=1.0,
                                morphology="main_sequence")
    assert sun["limb_darkening_u"] == pytest.approx(0.60)
    assert sun["corona_shell"] is True
    assert sun["granulation_exaggerated"] is True
    assert sun["teff_capped"] is False

    pulsar = p2.star_surface_truth(1_500_000.0, morphology="pulsar")
    assert pulsar["teff_render_k"] == pytest.approx(45_000.0)
    assert pulsar["teff_capped"] is True
    assert pulsar["corona_shell"] is False

    supergiant = p2.star_surface_truth(3200.0, radius_rsun=2150.0,
                                       morphology="red_supergiant")
    assert supergiant["corona_shell"] is False
    assert supergiant["extended_atmosphere_shell"] is True
    assert supergiant["limb_darkening_u"] > sun["limb_darkening_u"]

    assert p2.limb_darkening_u(2500.0) > p2.limb_darkening_u(10000.0)


def test_glare_and_band_caps():
    assert p2.star_glare_truth(False)["enabled"] is False
    glare = p2.star_glare_truth(True, strength=2.0)
    assert glare["enabled"] is True
    assert glare["strength"] <= p2.STAR_GLARE_MAX_STRENGTH
    assert glare["before_hud"] is True
    assert p2.milky_way_band_truth(False)["peak_luma"] == 0.0
    band = p2.milky_way_band_truth(True, peak_luma=0.5)
    assert band["peak_luma"] <= 0.045


def test_star_ladder_summary_ratio():
    summary = p2.star_ladder_truth_summary()
    assert summary["stars_first_rung_name"] == "Crab Pulsar"
    assert summary["stars_last_rung_name"] == "Stephenson 2-18"
    assert summary["stars_size_ratio"] == pytest.approx(136_000_000, rel=0.01)


# --- Black holes -----------------------------------------------------------


def test_jets_only_on_cited_active_rungs():
    rungs = ladder_rungs("black_holes")
    jet_names = [r["name"] for r in rungs
                 if p2.jet_policy(r["name"])["jet_drawn"]]
    assert jet_names == ["M87*", "TON 618"]
    for name in jet_names:
        policy = p2.jet_policy(name)
        assert policy["dust_torus_drawn"] is True
        assert policy["citation"]
    for dormant in ("Gaia BH1", "Gaia BH2", "VFTS 243"):
        policy = p2.jet_policy(dormant)
        assert policy["jet_drawn"] is False
        assert policy["dormant"] is True
    assert p2.jet_policy("Sagittarius A*")["jet_drawn"] is False
    assert p2.jet_policy("Some Unlisted Hole")["jet_drawn"] is False
    # Aliases resolve to the same cited objects, nothing wider.
    assert p2.jet_policy("M87")["jet_drawn"] is True
    assert p2.jet_policy("TON618")["jet_drawn"] is True


def test_black_hole_disc_and_shadow_math():
    assert p2.shadow_diameter_km(8.9) == pytest.approx(136.6, abs=1.0)
    ton = p2.black_hole_truth("TON 618", 5.3e10)
    assert ton["shadow_diameter_light_days"] == pytest.approx(31.4, abs=0.2)
    assert ton["jet_drawn"] is True
    gaia = p2.black_hole_truth("Gaia BH2", 8.9)
    assert gaia["jet_drawn"] is False
    assert gaia["bright_disc_drawn"] is False

    assert p2.disc_temperature_norm(p2.ISCO_RADIUS_RS) == 0.0
    peak_r = p2.ISCO_RADIUS_RS * 49.0 / 36.0
    assert p2.disc_temperature_norm(peak_r) == pytest.approx(1.0)
    assert p2.disc_temperature_norm(30.0) < p2.disc_temperature_norm(6.0)
    assert p2.disc_orbital_beta(p2.ISCO_RADIUS_RS) == pytest.approx(0.5)
    assert p2.doppler_beaming_ratio(6.0, inclination_deg=0.0) == pytest.approx(1.0)
    assert p2.doppler_beaming_ratio(6.0, inclination_deg=72.0) > 2.0
    assert p2.SHADOW_RADIUS_RS == pytest.approx(2.598, abs=0.001)


def test_galaxy_display_truth_by_morphology():
    spiral = p2.galaxy_display_truth("barred_spiral")
    assert spiral["luminous_spiral"] is True
    assert spiral["arms"] == 2
    assert spiral["dust_lane_alpha"] > 0.0
    elliptical = p2.galaxy_display_truth("giant_elliptical_cd")
    assert elliptical["arms"] == 0
    assert elliptical["dust_lane_alpha"] == 0.0
    with pytest.raises(ValueError):
        p2.galaxy_display_truth("cream_oval")


# --- Proof film specs ------------------------------------------------------


@pytest.mark.parametrize("slug", PROOF_SLUGS)
def test_proof_spec_shot_and_script_contract(slug):
    spec = _spec(slug)
    assert spec["packaging"]["script_contract"] == "v6"
    assert spec["packaging"]["hero_object"]
    assert spec["packaging"]["hero_number"] is not None
    assert "shot" in spec["camera"]
    assert "raw_keyframe_waiver_reason" not in spec["camera"]
    errors, warnings = check_script_contract(spec, _script(slug))
    assert errors == []
    assert warnings == []
    # Load compiles the shot: zoom floor, fill band, dex caps all pass.
    loaded = load_spec(REPO / "films" / slug / "spec.yaml")
    keyframes = loaded.camera.keyframes
    assert len(keyframes) >= 5
    assert keyframes[-1].dist / keyframes[0].dist >= 4.0


def test_proof_spec_card1_shape():
    want = {
        "milky-way-halo-to-andromeda": ("Milky Way", 950000),
        "star-types-ladder": ("Stephenson 2-18", [1900, 2150]),
        "black-holes-bh1-to-ton618": ("TON 618", [24, 39]),
    }
    for slug, (hero, number) in want.items():
        spec = _spec(slug)
        assert spec["packaging"]["hero_object"] == hero
        assert spec["packaging"]["hero_number"] == number
        headline = " ".join(spec["hud"]["cards"][0]["headline"])
        assert hero in headline
        # Range pair ("1,900 to 2,150") is one quantity: collapse
        # "N to M" to one token before the word cap.
        import re as _re
        collapsed = _re.sub(r"[\d,]+ to [\d,]+", "RANGE", headline)
        assert len(collapsed.split()) < 8
        assert "?" not in headline


def test_proof_claims_match_truth_summaries():
    summaries = {
        "milky-way-halo-to-andromeda": {
            **p2.halo_truth_summary(), "local_group_member_count": 10},
        "star-types-ladder": p2.star_ladder_truth_summary(),
        "black-holes-bh1-to-ton618": p2.black_hole_ladder_truth_summary(),
    }
    for slug, summary in summaries.items():
        errors, _warnings = check_packaging(_spec(slug)["packaging"], summary)
        assert errors == [], slug


def test_black_hole_spec_declares_cited_jets_only():
    spec = _spec("black-holes-bh1-to-ton618")
    assert spec["look"]["black_hole_jets"] == ["M87*", "TON 618"]
    assert spec["look"]["black_hole_dust_torus"] == ["M87*", "TON 618"]
    assert "Event Horizon Telescope" in spec["look"]["black_hole_jets_citation"]
    script = _script("black-holes-bh1-to-ton618")
    assert "only on M87* and TON 618" in script
    assert "Dormant rungs draw no jet" in script


def test_star_spec_glare_is_declared_awe():
    spec = _spec("star-types-ladder")
    assert spec["packaging"]["awe_film"] is True
    assert spec["look"]["star_glare"] is True
    assert spec["look"]["star_glare_strength"] <= p2.STAR_GLARE_MAX_STRENGTH


def test_halo_spec_actors_and_cards():
    spec = _spec("milky-way-halo-to-andromeda")
    actors = spec["actors"]
    assert len(actors) == 1
    assert actors[0]["kind"] == "cosmic_structure"
    assert actors[0]["structure"] == "local_group_field"
    assert "virial radius, not a surface" in actors[0]["disclosure"]
    cards_text = json.dumps(spec["hud"]["cards"])
    assert "950,000" in cards_text
    assert "slope 4.6 to 6" in cards_text
    assert math.isfinite(spec["duration_sec"])
