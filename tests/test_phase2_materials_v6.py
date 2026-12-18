"""Rig v6 Phase 2 part A: HDR stars, corona, relativistic BH, galaxies.

Headless-safe: pure helper math plus source assertions on the bpy
material/geometry builders (EEVEE pixel checks run on the Mac).
Scope: blender_kit/materials.py, morphology.py, galaxy_builder.py,
cosmic_builders.py.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from blender_kit import cosmic_builders as cb
from blender_kit import galaxy_builder as gb
from blender_kit import materials as mat
from blender_kit import morphology as mo

REPO = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _func_src(rel: str, name: str) -> str:
    src = _src(rel)
    start = src.index(f"def {name}(")
    nxt = src.find("\ndef ", start + 1)
    return src[start:] if nxt == -1 else src[start:nxt]


# ------------------------------------------------------------------ stars


def test_star_hdr_strength_band() -> None:
    # Display exposure band, measured against the whiteout gate: the
    # old 5.5..8.5 band clipped ladder discs to 92.0% / 38.9% white
    # (16% ceiling) under AgX High Contrast plus bloom. Headless
    # probe: centre strength 2.0 gave 0% whiteout, 3.0 gave 91%.
    assert mat.star_hdr_strength(2400.0) == pytest.approx(0.85)
    assert mat.star_hdr_strength(12000.0) == pytest.approx(1.45)
    assert mat.star_hdr_strength(5778.0) == pytest.approx(1.178, abs=0.01)
    # Clamped outside the band, monotonic inside it.
    assert mat.star_hdr_strength(1000.0) == pytest.approx(0.85)
    assert mat.star_hdr_strength(40000.0) == pytest.approx(1.45)
    vals = [mat.star_hdr_strength(t) for t in (3000, 4500, 5778, 8000, 10000)]
    assert vals == sorted(vals)
    # Every rung centre stays above the 0.7 bloom core threshold, and
    # even a granulation peak at the hottest rung stays under the
    # measured 2.0 whiteout-safe strength. The limb (0.34x) must sit
    # well below centre so limb darkening reads.
    assert mat.STAR_HDR_STRENGTH_RANGE[0] > 0.7
    assert mat.STAR_HDR_STRENGTH_RANGE[1] * 1.25 < 2.0
    assert mat.limb_darkening_factor(0.0) * mat.star_hdr_strength(5778.0) < 0.5


def test_star_builder_defaults_use_display_band() -> None:
    # Ladder builder must not fall back to a flat clipped strength:
    # default strength resolves through star_hdr_strength(teff), the
    # corona sits at the halo display value, and granulation scale
    # follows drawn radius so cells stay near 0.07 R per rung.
    build_star = inspect.signature(mo.build_star).parameters
    assert build_star["strength"].default is None
    assert build_star["corona_strength"].default == pytest.approx(
        mat.STAR_CORONA_STRENGTH)
    assert mat.STAR_CORONA_STRENGTH <= 0.35
    morph_mat = inspect.signature(mo.build_star_material).parameters
    assert morph_mat["strength"].default is None
    assert "star_hdr_strength" in _func_src(
        "blender_kit/morphology.py", "build_star_material")
    assert "STAR_GRANULATION_SCALE_PER_RADIUS" in _func_src(
        "blender_kit/morphology.py", "build_star")
    corona = inspect.signature(mat.make_corona_shell_material).parameters
    assert corona["strength"].default == pytest.approx(mat.STAR_CORONA_STRENGTH)
    # Hero Sun path uses the band too, not the old clipped 6.5.
    assert "strength=6.5" not in _src("blender_kit/materials.py")


def test_limb_darkening_factor() -> None:
    assert mat.limb_darkening_factor(1.0) == pytest.approx(1.0)
    assert mat.limb_darkening_factor(0.0) == pytest.approx(0.34)
    assert mat.limb_darkening_factor(0.5) == pytest.approx(1 - 0.4 * 0.5 - 0.26 * 0.25)
    assert mat.limb_darkening_factor(-2.0) == mat.limb_darkening_factor(0.0)
    assert mat.limb_darkening_factor(2.0) == pytest.approx(1.0)


def test_granulation_factor() -> None:
    assert mat.granulation_factor(0.0) == pytest.approx(0.82)
    assert mat.granulation_factor(0.5) == pytest.approx(1.0)
    assert mat.granulation_factor(1.0) == pytest.approx(1.18)
    assert mat.granulation_factor(5.0) == pytest.approx(1.18)


def test_corona_shell_profile() -> None:
    assert mat.CORONA_RADIUS_FACTOR == pytest.approx(1.45)
    assert mat.corona_shell_profile(0.9) == pytest.approx(1.0)
    assert mat.corona_shell_profile(1.0) == pytest.approx(1.0)
    assert mat.corona_shell_profile(1.225) == pytest.approx(0.25)
    assert mat.corona_shell_profile(1.45) == pytest.approx(0.0)
    assert mat.corona_shell_profile(2.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        mat.corona_shell_profile(1.2, outer_factor=1.0)


def test_star_surface_material_source() -> None:
    src = _func_src("blender_kit/materials.py", "make_star_surface_material")
    assert "star_hdr_strength" in src  # HDR default, not dull grey
    assert "ShaderNodeTexNoise" in src and "ShaderNodeTexVoronoi" in src
    assert "limb_teff_factor" in src  # Planck limb hue shift
    assert inspect.signature(mat.make_star_surface_material).parameters[
        "strength"
    ].default is None
    corona = _func_src("blender_kit/materials.py", "make_corona_shell_material")
    assert "ShaderNodeLayerWeight" in corona and "BLENDED" in corona
    star = _func_src("blender_kit/morphology.py", "build_star")
    assert "CORONA_RADIUS_FACTOR" in star and "_corona" in star
    assert "poly.use_smooth = True" in star
    morph_mat = _func_src("blender_kit/morphology.py", "build_star_material")
    assert "ShaderNodeTexNoise" in morph_mat  # granulation
    assert "ShaderNodeValToRGB" not in morph_mat  # Phase 1 grey-ball fix


# ------------------------------------------------------------- black hole


def test_accretion_disc_temperature_profile() -> None:
    assert mat.accretion_disc_temperature(1.0) == pytest.approx(9000.0)
    assert mat.accretion_disc_temperature(1.5) == pytest.approx(9000.0 * 1.5**-0.75)
    assert mat.accretion_disc_temperature(2.0) < mat.accretion_disc_temperature(1.0)
    with pytest.raises(ValueError):
        mat.accretion_disc_temperature(0.0)


def test_disc_temperature_ramp() -> None:
    ramp = mat.disc_temperature_ramp(9)
    assert len(ramp) == 9
    assert ramp[0][0] == 0.0 and ramp[-1][0] == 1.0
    temps = [r[2] for r in ramp]
    assert temps == sorted(temps, reverse=True)  # cooling outward
    assert temps[0] == pytest.approx(1.0)
    assert temps[-1] == pytest.approx(1.5**-0.75)
    # Inner stop is blue-white, outer stop deep red-brown.
    assert ramp[0][1][2] > ramp[0][1][0]
    assert ramp[-1][1][0] > ramp[-1][1][1] > ramp[-1][1][2]
    assert mat.accretion_disc_ramp_color(-1.0) == mat.ACCRETION_DISC_RAMP_STOPS[0][1]
    assert mat.accretion_disc_ramp_color(2.0) == mat.ACCRETION_DISC_RAMP_STOPS[-1][1]


def test_doppler_disc_strength_endpoints() -> None:
    assert mat.doppler_disc_strength(0.0) == pytest.approx(4.2)
    assert mat.doppler_disc_strength(math.pi) == pytest.approx(0.35)
    side = mat.doppler_disc_strength(math.pi / 2)
    assert 0.35 < side < 4.2
    assert mat.doppler_disc_strength(0.0, beta=0.0) == pytest.approx(1.0)
    # Approaching half always brighter than receding half.
    assert mat.doppler_disc_strength(0.6) > mat.doppler_disc_strength(math.pi - 0.6)
    with pytest.raises(ValueError):
        mat.doppler_disc_strength(0.0, beta=1.0)


def test_spiral_shear_and_arch_fade() -> None:
    vals = [mat.spiral_shear_factor(0.5, t) for t in np.linspace(0, 6.28, 50)]
    assert min(vals) >= 0.86 and max(vals) <= 1.14
    assert mat.lensing_arch_fade(0.0) == pytest.approx(0.0)
    assert mat.lensing_arch_fade(0.5) == pytest.approx(1.0)
    assert mat.lensing_arch_fade(1.0) == pytest.approx(0.0, abs=1e-9)


def test_accretion_disc_mesh_data() -> None:
    data = mo.accretion_disc_mesh_data(rs_units=2.0, disc_strength=0.35)
    assert len(data["verts"]) == 256 * 20  # Carbon: 256 radial segments
    assert len(data["faces"]) == 256 * 19
    assert data["inner_radius"] == pytest.approx(6.0)  # ISCO 3 r_s
    assert data["outer_radius"] == pytest.approx(9.0)
    strengths = np.array(data["strengths"]).reshape(20, 256)
    # Approaching azimuth pi/2 (segment 64) beats receding (segment 192).
    assert strengths[0, 64] > 5.0 * strengths[0, 192]
    # Inner ring hotter/brighter than outer ring on the same azimuth.
    assert strengths[0, 64] > strengths[-1, 64]
    colors = np.array(data["colors"]).reshape(20, 256, 4)
    assert colors[0, 0, 2] > colors[0, 0, 0]  # blue-white inner
    assert colors[-1, 0, 0] > colors[-1, 0, 2]  # red-brown outer
    alphas = np.array(data["alphas"])
    assert alphas.min() >= 0.0 and alphas.max() <= 1.0
    with pytest.raises(ValueError):
        mo.accretion_disc_mesh_data(inner_rs=5.0, outer_rs=4.0)


def test_lensing_arch_geometry() -> None:
    points, fades = mo.lensing_arch_points(rs_units=1.0, side=1.0)
    assert points.shape == (65, 3) and fades.shape == (65,)
    shadow_r = mo.SHADOW_RS_FACTOR
    # Apex clears the shadow edge; endpoints meet the disc sides.
    assert points[32, 2] > shadow_r
    assert abs(points[0, 0]) == pytest.approx(1.12 * shadow_r)
    assert abs(points[-1, 0]) == pytest.approx(1.12 * shadow_r)
    assert fades[0] == pytest.approx(0.0) and fades[32] == pytest.approx(1.0)
    lower, _ = mo.lensing_arch_points(rs_units=1.0, side=-1.0)
    assert lower[32, 2] < -shadow_r
    src = _func_src("blender_kit/materials.py", "make_lensing_arch_material")
    assert "arch_half_span" in src and "SQRT" in src


def test_jet_guard_pinned_active_only() -> None:
    assert mo.ACTIVE_JET_BLACK_HOLES == frozenset({"M87*", "TON 618"})
    for allowed in ("M87*", "M87", "TON 618", "TON618", "bh_ladder_M87*",
                    "rung_TON 618"):
        assert mo.black_hole_jet_allowed(allowed), allowed
    for denied in ("Sgr A*", "Sagittarius A*", "Gaia BH1", "Gaia BH2",
                   "Gaia BH3", "black_hole", "M870", "TON 6180", "", None):
        assert not mo.black_hole_jet_allowed(denied), denied
    assert mo.require_active_jet_black_hole("bh_M87*") == "M87*"
    with pytest.raises(ValueError, match="truth-gated"):
        mo.require_active_jet_black_hole("Sgr A*", feature="relativistic jets")
    with pytest.raises(ValueError, match="truth-gated"):
        mo.require_active_jet_black_hole("Gaia BH1", feature="dust torus")


def test_build_black_hole_guard_wiring() -> None:
    src = _func_src("blender_kit/morphology.py", "build_black_hole")
    assert "require_active_jet_black_hole" in src
    assert "black_hole_jet_allowed" in src
    assert "accretion_disc_mesh_data" in src
    assert "lensing_arch_points" in src
    assert "make_relativistic_jet_material" in src
    assert "make_dust_torus_material" in src
    assert "dust_torus_points" in src and "jet_filament_points" in src
    sig = inspect.signature(mo.build_black_hole)
    assert sig.parameters["include_jets"].default is None  # auto: active only
    assert sig.parameters["include_dust_torus"].default is None


def test_jet_filament_and_dust_torus_points() -> None:
    north = mo.jet_filament_points(rs_units=1.0, side=1.0, length_rs=7.0)
    assert north.shape == (96, 3)
    assert north[0, 2] == pytest.approx(2.2)
    assert north[-1, 2] == pytest.approx(7.0)
    south = mo.jet_filament_points(rs_units=1.0, side=-1.0)
    assert south[-1, 2] < 0.0
    dust = mo.dust_torus_points(n_points=500, rs_units=2.0, seed=3)
    assert dust.shape == (500, 3)
    ring_r = np.linalg.norm(dust[:, :2], axis=1)
    assert ring_r.mean() == pytest.approx(11.2, abs=0.6)  # 5.6 r_s major
    assert np.abs(dust[:, 2]).mean() < ring_r.mean() * 0.2  # flattened
    again = mo.dust_torus_points(n_points=500, rs_units=2.0, seed=3)
    assert np.allclose(dust, again)  # seeded deterministic


def test_disc_and_jet_material_sources() -> None:
    disc = _func_src("blender_kit/materials.py", "make_accretion_disc_material")
    for attr in ("disc_color", "disc_strength", "disc_alpha"):
        assert attr in disc
    jet = _func_src("blender_kit/materials.py", "make_relativistic_jet_material")
    assert "ShaderNodeLayerWeight" in jet and "BLENDED" in jet
    torus = _func_src("blender_kit/materials.py", "make_dust_torus_material")
    assert "M87" in torus and "Sgr A*" in torus  # guard documented


# ---------------------------------------------------------------- galaxies


def test_spiral_arm_factor() -> None:
    # On-ridge azimuth at r=0.5: phase = 2*theta - winding*ln(r) = pi/2.
    winding = 2 / math.tan(math.radians(18.0))
    theta_ridge = (math.pi / 2 + winding * math.log(0.5)) / 2
    assert mat.spiral_arm_factor(0.5, theta_ridge) == pytest.approx(1.0, abs=1e-6)
    theta_gap = theta_ridge + math.pi / 2
    assert mat.spiral_arm_factor(0.5, theta_gap) == pytest.approx(0.0, abs=1e-6)
    vals = [mat.spiral_arm_factor(0.5, t) for t in np.linspace(0, 6.28, 100)]
    assert min(vals) >= 0.0 and max(vals) <= 1.0


def test_luminous_spiral_attributes() -> None:
    attrs = gb.luminous_spiral_galaxy_attributes(
        n_stars=2600, radius_units=2.0, seed=42
    )
    assert attrs["positions"].shape == (2600, 3)
    assert set(np.unique(attrs["components"])) == {0, 1, 2}
    # HDR core, dimmer rim; blue-white arms against gold core.
    assert attrs["strengths"].max() > 2.0
    core = attrs["norm_r"] < 0.1
    rim = attrs["norm_r"] > 0.9
    assert attrs["strengths"][core].mean() > attrs["strengths"][rim].mean()
    assert attrs["colors"][rim, 2].mean() > attrs["colors"][core, 2].mean()
    assert np.linalg.norm(attrs["positions"][:, :2], axis=1).max() <= 2.01
    with pytest.raises(ValueError):
        gb.luminous_spiral_galaxy_attributes(radius_units=0.0)


def test_galaxy_point_attributes_morphology() -> None:
    pts = mo.spiral_points(2000, radius=1.0)
    colors, strengths = mo.galaxy_point_attributes(pts, radius=1.0)
    assert colors.shape == (2000, 4) and strengths.shape == (2000,)
    assert strengths.max() > 2.0  # luminous core, not cream oval
    r = np.linalg.norm(pts[:, :2], axis=1)
    assert strengths[r < 0.15].mean() > strengths[r > 0.85].mean()
    src = _func_src("blender_kit/morphology.py", "build_barred_spiral")
    assert "galaxy_point_attributes" in src


def test_luminous_spiral_builder_source() -> None:
    src = _func_src("blender_kit/galaxy_builder.py", "build_luminous_spiral_galaxy")
    assert "_build_textured_glow_plane" in src
    assert "_build_galaxy_disk_plane" in src
    assert "_build_procedural_spiral_plane" in src  # texture-absent fallback
    assert "build_point_cloud_starfield" in src
    disk = _func_src("blender_kit/materials.py", "make_luminous_spiral_disk_material")
    assert "ARCTAN2" in disk and "LOGARITHM" in disk  # log-spiral shader
    assert "ShaderNodeValToRGB" in disk  # radial gold-to-blue ramp
    procedural = _func_src("blender_kit/galaxy_builder.py", "build_procedural_galaxy")
    assert "_GlowPlane" in procedural and "_build_procedural_spiral_plane" in procedural


def test_galaxy_visual_kind() -> None:
    assert cb.galaxy_visual_kind(100_000, "Milky Way") == "spiral"
    assert cb.galaxy_visual_kind(152_000, "M31") == "spiral"
    assert cb.galaxy_visual_kind(61_000, "M33") == "spiral"
    assert cb.galaxy_visual_kind(32_200, "LMC") == "irregular"
    assert cb.galaxy_visual_kind(18_900, "SMC") == "irregular"
    assert cb.galaxy_visual_kind(220, "Segue 2") == "dwarf_spheroidal"
    assert cb.galaxy_visual_kind(10_000, "IC 1613") == "dwarf_spheroidal"
    kinds = {
        g["name"]: cb.galaxy_visual_kind(g["diameter_ly"], g["name"])
        for g in cb.local_group_members()
    }
    assert list(kinds.values()).count("spiral") == 3


def test_dwarf_galaxy_attributes() -> None:
    attrs = cb.dwarf_galaxy_attributes(n_stars=700, radius_scene=1.0, seed=11)
    assert attrs["positions"].shape == (700, 3)
    # Flattened spheroid, concentrated core, dimmer than spiral cores.
    assert np.abs(attrs["positions"][:, 2]).max() <= 0.56
    assert attrs["strengths"].max() < 2.0
    irr = cb.dwarf_galaxy_attributes(kind="irregular", seed=5)
    assert irr["positions"].shape == (700, 3)
    again = cb.dwarf_galaxy_attributes(n_stars=700, radius_scene=1.0, seed=11)
    assert np.allclose(attrs["positions"], again["positions"])


def test_local_group_field_no_cream_ovals() -> None:
    src = _func_src("blender_kit/cosmic_builders.py", "build_local_group_field")
    assert "build_luminous_spiral_galaxy" in src
    assert "dwarf_galaxy_attributes" in src
    assert "galaxy_visual_kind" in src
    assert "_add_uv_sphere" not in src  # cream ellipsoid path gone
    assert "GALAXY_GOLD" not in src


def test_headless_imports_without_bpy() -> None:
    # Modules imported at top of this file already prove lazy bpy;
    # builders must refuse cleanly instead of crashing on import.
    with pytest.raises(RuntimeError, match="Blender"):
        mat.make_corona_shell_material("Nope")
    with pytest.raises(RuntimeError, match="Blender"):
        cb.build_local_group_field([], lambda ly: 1.0)
