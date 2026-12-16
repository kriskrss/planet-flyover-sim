"""Rig v3 Phase 3: pinned cosmic structures and D7 disclosures (F3.2)."""

import pytest

from sim_core.cosmic_structures import (
    ACTOR_KINDS,
    disclosure_text,
    get_galaxy,
    get_structure,
    load_cosmic_structures,
    local_group_galaxies,
)


def test_pinned_landmark_values():
    heliosphere = get_structure("heliosphere")
    assert heliosphere["heliopause_au"] == pytest.approx(121.0, abs=5.0)
    shock = heliosphere["termination_shock_au"]
    assert shock["min"] == pytest.approx(85.0, abs=2.0)
    assert shock["max"] == pytest.approx(94.0, abs=2.0)

    fermi = get_structure("fermi_bubbles")
    assert fermi["lobe_height_ly"] == pytest.approx(25_000.0, abs=1_000.0)
    assert fermi["total_span_ly"] == pytest.approx(50_000.0, abs=2_000.0)

    wave = get_structure("radcliffe_wave")
    assert wave["length_ly"] == pytest.approx(8_800.0, abs=300.0)
    assert wave["amplitude_ly"] == pytest.approx(500.0, abs=100.0)

    erosita = get_structure("erosita_bubbles")
    assert erosita["lobe_height_ly"] == pytest.approx(45_000.0, abs=2_000.0)


def test_local_group_records_complete_and_cited():
    galaxies = local_group_galaxies()
    assert len(galaxies) >= 12
    names = {g["name"] for g in galaxies}
    for required in (
        "Milky Way", "LMC", "SMC", "Sagittarius dSph", "Segue 2", "Fornax",
        "M31", "M33", "NGC 6822", "IC 1613", "Centaurus A", "M81", "M87",
    ):
        assert required in names
    for galaxy in galaxies:
        assert galaxy["citation"]
        assert galaxy["diameter_ly"] > 0
        assert galaxy["distance_ly"] >= 0
        assert galaxy["distance_mly"] == pytest.approx(
            galaxy["distance_ly"] / 1e6, rel=1e-6
        )
    # Home galaxy first, at the origin.
    assert galaxies[0]["name"] == "Milky Way"
    assert galaxies[0]["distance_ly"] == 0.0


def test_m31_distance_pinned():
    m31 = get_galaxy("M31")
    assert m31["distance_mly"] == pytest.approx(2.54, abs=0.1)
    assert m31["diameter_ly"] == pytest.approx(152_000.0, rel=0.05)


def test_every_structure_cited_with_known_actor_kind():
    data = load_cosmic_structures()
    for name, record in data["structures"].items():
        assert record["citation"], name
        assert record["actor_kind"] in ACTOR_KINDS, name


def test_disclosure_text_for_every_actor_kind():
    for kind in ACTOR_KINDS:
        text = disclosure_text(kind)
        assert len(text) > 80
        # Plain language, no em dashes anywhere in shipped strings.
        assert "\u2014" not in text
    # D7 substance: shells are drawn surfaces, tracers are seeded.
    assert "not a photograph" in disclosure_text("heliosphere_shell")
    assert "not telescope images" in disclosure_text("galactic_structure")
    assert "seeded schematic" in disclosure_text("cosmic_web_filament")
    with pytest.raises(ValueError):
        disclosure_text("unknown_actor")


def test_unknown_records_raise():
    with pytest.raises(KeyError):
        get_structure("dark_matter_halo")
    with pytest.raises(KeyError):
        get_galaxy("NGC 9999")


def test_cosmic_builders_import_without_blender():
    # Module must import outside Blender; builders raise only when called.
    import blender_kit.cosmic_builders as builders

    with pytest.raises(RuntimeError):
        builders.build_heliosphere_shell(10.0)


def test_cosmic_builder_geometry_helpers():
    import numpy as np

    from blender_kit.cosmic_builders import (
        cosmic_web_nodes,
        local_group_placements,
        radcliffe_spine_points,
    )
    from sim_core.multiscale import LY_AU, shell_radius

    spine = radcliffe_spine_points(length_scene=20.0, amplitude_scene=1.14)
    assert spine.shape == (129, 3)
    assert spine[:, 0].min() == pytest.approx(-10.0)
    assert spine[:, 0].max() == pytest.approx(10.0)
    assert np.abs(spine[:, 2]).max() <= 1.14
    # Tapered ends.
    assert abs(spine[0, 2]) < 1e-9
    assert abs(spine[-1, 2]) < 1e-9

    # Placements shell-mapped at a Local Group scale: home at origin,
    # M31 farther out than the LMC, ordering preserved.
    L = 9.6  # field radius about 4e9 AU, about 63,000 ly

    def radius_for_ly(distance_ly):
        return float(shell_radius(distance_ly * LY_AU, L))

    placements = local_group_placements(radius_for_ly)
    by_name = {p["name"]: p for p in placements}
    assert np.allclose(by_name["Milky Way"]["position_scene"], 0.0)
    r_lmc = np.linalg.norm(by_name["LMC"]["position_scene"])
    r_m31 = np.linalg.norm(by_name["M31"]["position_scene"])
    r_m87 = np.linalg.norm(by_name["M87"]["position_scene"])
    assert 0.0 < r_lmc < r_m31 < r_m87

    nodes, edges = cosmic_web_nodes(n_nodes=24, scene_radius=30.0, seed=710)
    assert nodes.shape == (24, 3)
    assert np.linalg.norm(nodes, axis=1).max() <= 30.0
    assert edges
    assert all(0 <= a < b < 24 for a, b in edges)
    # Deterministic for a fixed seed.
    nodes2, edges2 = cosmic_web_nodes(n_nodes=24, scene_radius=30.0, seed=710)
    assert np.allclose(nodes, nodes2)
    assert edges == edges2
