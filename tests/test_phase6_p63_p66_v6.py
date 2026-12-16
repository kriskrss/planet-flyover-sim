"""Rig v6 Phase 6 P6.3 + P6.6: Kerr subrings and pulsar beams.

Covers geodesic winding orders and the 23.1x demagnification,
Kerr ISCO / assumed-spin / speedup disclosure, Einstein halo and
MRI strand data, the oblique-rotator magnetosphere with light
cylinder, multi-angle arc caps, and both proof-film specs.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from blender_kit import materials, morphology
from sim_core import geodesics, kerr, pulsar_magnetosphere as pulsar

ROOT = Path(__file__).resolve().parent.parent


def _spec(slug):
    path = ROOT / "films" / slug / "spec.yaml"
    return yaml.safe_load(path.read_text()), path.parent


# ------------------------------------------------------------------ P6.3

def test_subring_demagnification_is_e_to_the_pi():
    # Analytic declaration: widths/offsets are defined as e^(-n pi),
    # so this only pins the declared factor, not the physics.
    widths = geodesics.subring_widths(0.05, n_max=6)
    assert len(widths) == 7
    ratios = widths[:-1] / widths[1:]
    assert np.allclose(ratios, math.exp(math.pi), rtol=1e-12)
    assert geodesics.SUBRING_DEMAGNIFICATION == pytest.approx(23.1407, abs=1e-3)
    offsets = geodesics.subring_impact_offsets(0.5, n_max=6)
    assert np.allclose(offsets[:-1] / offsets[1:], math.exp(math.pi))


def test_subring_demagnification_derived_from_integrated_geodesics():
    """The 23.1x factor must come out of the RK4 integration itself.

    Each representative ray is bisected on b - b_crit until its
    integrated azimuth sweep reaches (n + 0.85) pi, so the offsets
    are measured from integrated geodesics, not from the analytic
    e^(-n pi) formula. Successive offset ratios approach e^pi from
    above as the order rises (measured Dec 16, 2026: 35.5, 24.4,
    23.4); order 0 is far from the photon sphere and is not in the
    asymptotic regime, so only orders 1->2 and 2->3 are pinned
    against e^pi, with the approach itself asserted.
    """
    rays = geodesics.geodesic_ray_set()
    assert [r["status"] for r in rays] == ["escaped"] * 4
    offsets = [r["b_rs"] - geodesics.B_CRIT_RS for r in rays]
    assert all(o > 0 for o in offsets)
    ratios = [offsets[i] / offsets[i + 1] for i in range(3)]
    e_pi = math.exp(math.pi)
    # Every extra half orbit needs a much closer aim, and the ratio
    # falls toward e^pi as the rays hug the photon sphere.
    assert ratios[0] > ratios[1] > ratios[2] > e_pi
    assert ratios[1] == pytest.approx(e_pi, rel=0.07)
    assert ratios[2] == pytest.approx(e_pi, rel=0.02)
    # The analytic widths the film declares use that same factor.
    assert geodesics.SUBRING_DEMAGNIFICATION == pytest.approx(e_pi)


def test_geodesic_rays_wind_by_order_and_escape():
    for order in range(4):
        ray = geodesics.ray_for_order(order)
        assert ray["status"] == "escaped"
        assert ray["order"] == order
        assert ray["delta_phi_rad"] >= (order + 0.5) * math.pi
        assert ray["b_rs"] > geodesics.B_CRIT_RS
    # Higher orders aim exponentially closer to b_crit and dip
    # closer to the photon sphere at 1.5 r_s.
    rays = geodesics.geodesic_ray_set()
    offsets = [r["b_rs"] - geodesics.B_CRIT_RS for r in rays]
    assert offsets == sorted(offsets, reverse=True)
    assert rays[3]["r_min_rs"] == pytest.approx(1.5, abs=0.05)


def test_captured_ray_and_order_classification():
    ray = geodesics.integrate_null_geodesic(2.0)
    assert ray["status"] == "captured"
    assert geodesics.classify_order(0.4 * math.pi) == 0
    assert geodesics.classify_order(1.6 * math.pi) == 1
    assert geodesics.classify_order(6.6 * math.pi) == 6
    with pytest.raises(ValueError):
        geodesics.ray_for_order(4)


def test_deflection_and_einstein_halo_lookup():
    assert geodesics.B_CRIT_RS == pytest.approx(2.598, abs=1e-3)
    near = geodesics.deflection_angle_rad(2.7)
    far = geodesics.deflection_angle_rad(20.0)
    assert near > geodesics.deflection_angle_rad(4.0) > far
    assert far == pytest.approx(2.0 / 20.0, rel=0.15)
    with pytest.raises(ValueError):
        geodesics.deflection_angle_rad(geodesics.B_CRIT_RS)
    lookup = geodesics.einstein_halo_lookup()
    assert lookup["b_rs"][-1] == pytest.approx(6.5)
    assert np.all(np.diff(lookup["deflection_rad"]) < 0)
    assert lookup["magnification"].max() == pytest.approx(1.0)
    assert np.all(np.isfinite(lookup["magnification"]))
    # Brightness peaks at the shadow edge and falls outward (C4:
    # the reciprocal Jacobian peaked at the outer cutoff).
    mag = lookup["magnification"]
    assert mag[0] == pytest.approx(1.0)
    assert mag[-1] < 0.05
    assert np.all(np.diff(mag) < 0)


def test_deflection_is_continuous_across_the_blend():
    """No jump where the strong-field log hands over to weak field.

    deflection_angle_rad blends by max(weak, strong); the two forms
    cross near b = 3.33 r_s. Continuity is checked directly: on a
    dense grid spanning the crossover, the left/right difference
    over a 2e-6 r_s window stays at derivative scale (under 1e-4
    rad), and the curve decreases monotonically with no step. This
    pins C0 continuity; the derivative itself has a kink at the
    crossover, which the halo lookup tolerates because it samples
    values, not derivatives, for its alpha.
    """
    grid = np.concatenate([
        np.linspace(2.65, 6.0, 671),
        np.linspace(6.05, 30.0, 240),
    ])
    values = np.array([geodesics.deflection_angle_rad(float(b))
                       for b in grid])
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values) < 0)
    h = 1e-6
    for b in grid[::17]:
        jump = abs(geodesics.deflection_angle_rad(float(b) + h)
                   - geodesics.deflection_angle_rad(float(b) - h))
        assert jump < 1e-4, f"deflection jump {jump} at b={b}"
    # Explicitly straddle the crossover.
    for b in (3.32, 3.3304, 3.34):
        left = geodesics.deflection_angle_rad(b - 1e-7)
        right = geodesics.deflection_angle_rad(b + 1e-7)
        assert abs(right - left) < 1e-5
    # Halo alpha peaks at the shadow edge, zero inside and outside.
    assert materials.einstein_halo_alpha(2.5) == 0.0
    assert materials.einstein_halo_alpha(2.7) > materials.einstein_halo_alpha(5.0)
    assert materials.einstein_halo_alpha(6.5) == 0.0


def test_field_width_readout():
    assert geodesics.field_width_rs(0.0) == pytest.approx(24.0)
    assert geodesics.field_width_rs(1.0) == pytest.approx(5.6)
    mid = geodesics.field_width_rs(0.5)
    assert 5.6 < mid < 24.0
    assert geodesics.field_width_uas(5.6, 5.3e10, 1700.0) > 0


def test_kerr_isco_spin_values():
    assert kerr.isco_rg(0.0) == pytest.approx(6.0)
    assert kerr.isco_rs(0.0) == pytest.approx(3.0)
    assert kerr.isco_rg(0.6) == pytest.approx(3.829, abs=1e-3)
    assert kerr.isco_rg(1.0) == pytest.approx(1.0, abs=1e-6)
    assert kerr.isco_rg(1.0, prograde=False) == pytest.approx(9.0, abs=1e-6)
    assert kerr.horizon_rg(0.0) == pytest.approx(2.0)
    assert kerr.photon_orbit_rg(0.0) == pytest.approx(3.0)
    assert kerr.critical_impact_rg(0.0) == pytest.approx(5.196, abs=1e-3)
    assert kerr.critical_impact_rg(1.0) == pytest.approx(2.0, abs=1e-6)
    assert kerr.critical_impact_rg(1.0, prograde=False) == pytest.approx(
        -7.0, abs=1e-6)
    with pytest.raises(ValueError):
        kerr.isco_rg(1.2)


def test_ton618_speedup_and_disclosure():
    numbers = kerr.ton618_proof_numbers(film_sec=51.0)
    assert numbers["spin_status"] == "assumed_model"
    assert numbers["isco_period_days"] == pytest.approx(153.6, abs=1.0)
    assert numbers["time_compression_x"] == pytest.approx(260281, abs=3000)
    assert numbers["disclosure"] == "Spin a* = 0.6 assumed · Speedup 260,000x"
    errors = kerr.check_bh_disclosure(
        spin_a_star=0.6, spin_status="assumed_model",
        speedup_x=numbers["time_compression_x"],
        script_text="Spin a* = 0.6 assumed. Speedup 260,000x.")
    assert errors == []
    # Missing assumed label or speedup fails loud (T6.2).
    assert kerr.check_bh_disclosure(
        spin_a_star=0.6, spin_status="assumed_model", speedup_x=None,
        script_text="spin 0.6")
    assert kerr.check_bh_disclosure(
        spin_a_star=None, spin_status=None, speedup_x=10.0)
    # 23x wording carries the baseline label when spinning (T6.3).
    assert "non-spinning baseline" in geodesics.subring_disclosure(0.6)


def test_mri_strands_shear_and_stratify():
    shells = morphology.mri_disc_strand_mesh_data(
        spin_a_star=0.6, phase_time=2.0)
    assert len(shells) == 5
    assert shells[0]["inner_rs"] == pytest.approx(kerr.isco_rs(0.6))
    # Inner ISCO strands lap outer strands by the Kerr rate ratio.
    assert shells[0]["omega_shear_ratio"] > 3.0
    z_offsets = [s["z_offset_over_r"] for s in shells]
    assert z_offsets == sorted(z_offsets)
    assert max(abs(z) for z in z_offsets) == pytest.approx(0.08)
    for shell in shells:
        assert len(shell["verts"]) == len(shell["strengths"])
        assert max(shell["alphas"]) <= 1.0
        assert max(shell["strengths"]) > min(shell["strengths"])
    # Strand pattern advects with phase and varies by shell.
    assert materials.mri_strand_factor(2.0, 0.3, 0, 0.0) != \
        materials.mri_strand_factor(2.0, 0.3, 0, 1.0)


def test_halo_subring_and_ray_mesh_data():
    halo = morphology.einstein_halo_mesh_data()
    assert halo["outer_radius"] == pytest.approx(6.5)
    assert halo["inner_radius"] > geodesics.B_CRIT_RS
    assert max(halo["halo_alpha"]) > 0.8
    rings = morphology.subring_ring_data()
    assert [r["order"] for r in rings] == list(range(7))
    widths = [r["width_rs"] for r in rings]
    assert widths[0] / widths[1] == pytest.approx(math.exp(math.pi))
    # Display floor keeps high orders drawable, declared in script.
    assert all(r["display_width"] >= 0.004 for r in rings)
    curves = morphology.geodesic_ray_curves()
    assert [c["order"] for c in curves] == [0, 1, 2, 3]
    assert all(c["points"].shape[1] == 3 for c in curves)


# ------------------------------------------------------------------ P6.6

def test_light_cylinder_and_polar_cap():
    assert pulsar.light_cylinder_radius_km(0.0337) == pytest.approx(
        1607.9, abs=2.0)
    assert pulsar.polar_cap_half_angle_deg(0.0337) == pytest.approx(
        4.52, abs=0.05)
    numbers = pulsar.crab_proof_numbers()
    assert numbers["light_cylinder_over_radius"] == pytest.approx(
        160.8, abs=1.0)
    assert numbers["arc_errors"] == []


def test_oblique_rotator_axis_and_beams():
    mu0 = pulsar.magnetic_axis(0.0)
    assert np.linalg.norm(mu0) == pytest.approx(1.0)
    # Inclination stays at alpha while the axis sweeps around z.
    for t in (0.0, 0.7, 1.9):
        mu = pulsar.magnetic_axis(t)
        assert math.degrees(math.acos(mu[2])) == pytest.approx(60.0)
    # Half a visual turn later the axis points the other way in xy.
    mu_half = pulsar.magnetic_axis(1.0 / (2 * pulsar.VISUAL_REV_PER_SEC))
    assert mu_half[0] == pytest.approx(-mu0[0])
    assert np.allclose(pulsar.beam_axis(mu0, -1.0), -mu0)
    with pytest.raises(ValueError):
        pulsar.magnetic_axis(0.0, alpha_mag_deg=0.0)


def test_closed_loops_inside_open_lines_sweep_back():
    mu = pulsar.magnetic_axis(0.3)
    closed = pulsar.closed_loop_set(mu)
    opened = pulsar.open_line_set(mu)
    assert len(closed) == 12
    assert len(opened) == 16
    for l_shell, _az, points in closed:
        assert l_shell < pulsar.DISPLAY_R_LC
        radii = np.linalg.norm(points, axis=1)
        assert radii.max() == pytest.approx(l_shell, rel=0.02)
        # Footpoints on the star surface.
        assert radii[0] == pytest.approx(1.0, abs=0.02)
        assert radii[-1] == pytest.approx(1.0, abs=0.02)
    for _hemi, _az, points in opened:
        radii = np.linalg.norm(points, axis=1)
        assert radii[0] == pytest.approx(1.0, abs=0.02)
        # Open lines cross the light cylinder and keep going.
        assert radii.max() > pulsar.DISPLAY_R_LC


def test_beam_crossing_pulses_once_per_turn():
    observer = np.array([1.0, 0.0, 0.35])
    times = np.linspace(0, 1.0 / pulsar.VISUAL_REV_PER_SEC, 401)
    intensity = [pulsar.beam_crossing_intensity(t, observer) for t in times]
    assert max(intensity) > 0.5
    assert min(intensity) < 0.05
    cone = morphology.pulsar_beam_cone_mesh_data(
        pulsar.beam_axis(pulsar.magnetic_axis(0.0)))
    assert max(cone["beam_axial"]) == pytest.approx(1.0)
    assert materials.pulsar_beam_fade(0.0, 0.0) == pytest.approx(1.0)
    assert materials.pulsar_beam_fade(1.0, 0.0) == pytest.approx(0.0)
    dashes = morphology.light_cylinder_ring_segments()
    assert len(dashes) == 36
    assert np.linalg.norm(dashes[0][0]) == pytest.approx(
        pulsar.DISPLAY_R_LC)


def test_damped_visual_spin_disclosure():
    spin = pulsar.spin_disclosure()
    assert spin["spin_mode"] == "damped_visual"
    assert spin["true_hz"] == pytest.approx(29.67, abs=0.05)
    assert spin["slowdown_x"] == pytest.approx(74.2, abs=0.5)
    assert spin["errors"] == []
    assert "slowed 74 times" in spin["disclosure"]
    # Undamped or strobing visual rates fail the T6.6 guard.
    assert pulsar.spin_disclosure(visual_rev_per_sec=29.67)["errors"]
    assert pulsar.spin_disclosure(visual_rev_per_sec=6.0)["errors"]


def test_multi_angle_arcs_caps_and_loop():
    assert pulsar.check_multi_angle_arcs(45.0) == []
    assert pulsar.arc_pose(0.0)[0] == pytest.approx(14.0)
    assert pulsar.arc_pose(0.49)[0] == pytest.approx(78.0)
    elev_end, azim_end = pulsar.arc_pose(1.0)
    assert elev_end == pytest.approx(14.0)
    assert azim_end == pytest.approx(360.0)
    # Quintic endpoints settle: zero slope at segment ends.
    assert pulsar.quintic_ease(0.0) == 0.0
    assert pulsar.quintic_ease(1.0) == 1.0
    assert pulsar.quintic_ease(0.5) == pytest.approx(0.5)
    # A whip arc breaks sweep and peak-rate caps.
    whip = ((0.0, 14.0, 0.0), (0.05, 78.0, 90.0), (1.0, 14.0, 360.0))
    assert pulsar.check_multi_angle_arcs(45.0, whip)


# ------------------------------------------------------------- proof films

def test_ton618_proof_film_spec_and_script():
    spec, folder = _spec("ton618-kerr-strands-and-subrings")
    script = (folder / "SCRIPT.md").read_text()
    assert spec["duration_sec"] == 51.0
    packaging = spec["packaging"]
    assert packaging["hero_number"] == 23
    compression = packaging["time_compression"]
    assert compression["spin_status"] == "assumed_model"
    assert compression["spin_a_star"] == 0.6
    numbers = kerr.ton618_proof_numbers(51.0)
    assert compression["factor"] == pytest.approx(
        numbers["time_compression_x"], abs=3000)
    look = spec["look"]
    assert look["phase6_disc_strands"] == "mri_filaments"
    assert look["phase6_lensing_halo"] is True
    assert look["phase6_geodesic_orders"] == [0, 1, 2, 3]
    assert look["black_hole_jets"] == ["TON 618"]
    cards = spec["hud"]["cards"]
    assert len(cards) == 5
    card_text = str(cards)
    assert "a* = 0.6 assumed" in card_text
    assert "260,000x" in card_text
    assert "non-spinning baseline" in card_text
    assert "260,281 times faster" in script
    assert "assumed" in script.lower()
    # Claim expectations match the computed truth numbers.
    claims = {c["truth_key"]: c for c in packaging["claims"]}
    assert claims["ton618_isco_rg"]["expected"] == pytest.approx(
        numbers["isco_rg"], abs=0.01)
    assert claims["ton618_subring_demagnification"]["expected"] == \
        pytest.approx(geodesics.SUBRING_DEMAGNIFICATION, abs=0.01)


def test_pulsar_proof_film_spec_and_script():
    spec, folder = _spec("pulsar-lighthouse-light-cylinder")
    script = (folder / "SCRIPT.md").read_text()
    assert spec["duration_sec"] == 45.0
    assert spec["loop"]["seamless"] is True
    packaging = spec["packaging"]
    assert packaging["hero_number"] == 1608
    assert packaging["time_compression"]["spin_mode"] == "damped_visual"
    look = spec["look"]
    assert look["pulsar_beams"] is True
    assert look["phase6_pulsar_magnetosphere"] is True
    assert look["phase6_alpha_mag_deg"] == 60.0
    assert look["phase6_closed_loops"] == 12
    assert look["phase6_open_lines"] == 16
    assert look["phase6_multi_angle_arcs"] is True
    cards = spec["hud"]["cards"]
    assert len(cards) == 5
    assert "1,608 km" in str(cards)
    assert "slowed 74 times" in script
    numbers = pulsar.crab_proof_numbers(45.0)
    claims = {c["truth_key"]: c for c in packaging["claims"]}
    assert claims["crab_light_cylinder_km"]["expected"] == pytest.approx(
        numbers["light_cylinder_km"], abs=2.0)
    assert claims["crab_spin_slowdown_x"]["expected"] == pytest.approx(
        numbers["slowdown_x"], abs=0.5)


def test_proof_specs_load_and_pass_script_contract():
    from sim_core.spec_schema import FilmSpec
    from verify.verify_claims import check_script_contract

    for slug in ("ton618-kerr-strands-and-subrings",
                 "pulsar-lighthouse-light-cylinder"):
        spec, folder = _spec(slug)
        FilmSpec.model_validate(spec)
        errors, _warnings = check_script_contract(
            spec, (folder / "SCRIPT.md").read_text())
        assert errors == [], f"{slug}: {errors}"
