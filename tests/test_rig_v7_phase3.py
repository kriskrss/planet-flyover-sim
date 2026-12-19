"""Rig v7 Phase 3: galactic probes and synodic chords, deep tests.

Covers the pinned escape records and hyperbolic excess velocity,
the Galactocentric lift frame, adaptive Galactic substepping and
encounter refinement, the multiscale handoff scale map, the
camera target handoff, the auto-scale Star Clock, the log-ramp
time-compression gate, synodic chord stamping and conjunction
finding, relative-frame trails, and both proof specs loading with
their declared Phase 3 features. Bake-level truth for the proof
films is checked by Gate A2 against truth_summary, not here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


# --- pinned escape records -------------------------------------------

def test_escape_records_load_with_citations():
    from sim_core.galactic_probes import load_escape_record

    v1 = load_escape_record(REPO / "data/horizons_pinned/voyager1_escape.json")
    v2 = load_escape_record(REPO / "data/horizons_pinned/voyager2_escape.json")
    assert v1.horizons_id == "-31" and v2.horizons_id == "-32"
    assert 165.0 < v1.dist_au < 175.0
    assert 138.0 < v2.dist_au < 146.0
    assert 16.5 < v1.speed_kms < 17.3
    assert 14.9 < v2.speed_kms < 15.6
    # Excess speed is below epoch speed: the Sun still pulls.
    assert 0.0 < v1.v_inf_speed_kms < v1.speed_kms
    assert 0.0 < v2.v_inf_speed_kms < v2.speed_kms
    for rec in (v1, v2):
        assert "Horizons" in rec.citation
        assert rec.source_url.startswith("https://ssd.jpl.nasa.gov/")
        assert rec.frame == "ecliptic J2000"


def test_escape_record_rejects_tampered_v_inf(tmp_path):
    from sim_core.galactic_probes import load_escape_record

    raw = json.loads(
        (REPO / "data/horizons_pinned/voyager1_escape.json").read_text())
    raw["v_inf_kms"] = [0.0, 0.0, 0.0]
    bad = tmp_path / "bad_escape.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="does not match"):
        load_escape_record(bad)


def test_escape_record_rejects_missing_citation(tmp_path):
    from sim_core.galactic_probes import load_escape_record

    raw = json.loads(
        (REPO / "data/horizons_pinned/voyager2_escape.json").read_text())
    raw["citation"] = ""
    bad = tmp_path / "bad_escape.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="citation"):
        load_escape_record(bad)


def test_hyperbolic_excess_bound_state_raises():
    from sim_core.galactic_probes import hyperbolic_excess_velocity

    # Earth-like circular state is bound: no escape velocity exists.
    pos = np.array([149597870.7, 0.0, 0.0])
    vel = np.array([0.0, 29.78, 0.0])
    with pytest.raises(ValueError, match="bound"):
        hyperbolic_excess_velocity(pos, vel)


def test_hyperbolic_excess_direction_and_magnitude():
    from sim_core.galactic_probes import (
        MU_SUN_KM3_S2, hyperbolic_excess_velocity)

    pos = np.array([-4.8e9, -2.0e10, 1.46e10])
    vel = np.array([-2.07, -13.61, 9.83])
    v_inf = hyperbolic_excess_velocity(pos, vel)
    energy = 0.5 * float(vel @ vel) - MU_SUN_KM3_S2 / float(
        np.linalg.norm(pos))
    assert float(np.linalg.norm(v_inf)) == pytest.approx(
        math.sqrt(2.0 * energy), rel=1e-12)
    # Outgoing asymptote stays within a few degrees of the current
    # velocity direction this far out.
    cosang = float(v_inf @ vel) / (
        np.linalg.norm(v_inf) * np.linalg.norm(vel))
    assert cosang > 0.995


def test_galactocentric_lift_shares_sun_frame():
    """Probe offset from the Sun survives the lift at AU scale.

    This is the frame regression test: adding ICRF components onto
    Galactocentric components kept the offset length but pointed it
    along wrong axes, moving the Gliese 445 pass from 1.9 to 5.7 ly.
    The lift must go through the Astropy transform the stars use.
    """
    from sim_core.catalogues import sun_galactocentric_state
    from sim_core.constants import PC_TO_LY
    from sim_core.galactic_probes import (
        galactocentric_state, load_escape_record)

    sun_p, sun_v, _ = sun_galactocentric_state(r0_kpc=8.178)
    rec = load_escape_record(REPO / "data/horizons_pinned/voyager1_escape.json")
    pos, vel = galactocentric_state(rec, r0_kpc=8.178)
    offset_ly = float(np.linalg.norm(pos - sun_p)) * 1000.0 * PC_TO_LY
    assert offset_ly == pytest.approx(rec.dist_au / 63241.077, rel=0.02)
    # Velocity offset magnitude is the excess speed, rotated.
    from sim_core.constants import KMS_TO_KPC_PER_MYR

    dv_kms = float(np.linalg.norm(vel - sun_v)) / KMS_TO_KPC_PER_MYR
    assert dv_kms == pytest.approx(rec.v_inf_speed_kms, rel=0.02)


# --- adaptive Galactic integration -----------------------------------

def test_galactic_substep_formula():
    from sim_core.integrators import galactic_substep_myr

    # Plan formula: min(0.02, max(1e-6, 0.05 * dt_frame)).
    assert galactic_substep_myr(10.0) == pytest.approx(0.02)
    assert galactic_substep_myr(0.001) == pytest.approx(5e-5)
    assert galactic_substep_myr(1e-9) == pytest.approx(1e-6)
    assert galactic_substep_myr(0.4) == pytest.approx(0.02)


def test_adaptive_integration_energy_and_steps():
    from sim_core.catalogues import sun_galactocentric_state
    from sim_core.integrators import integrate_galactic_orbits

    sun_p, sun_v, _ = sun_galactocentric_state(r0_kpc=8.178)
    pos0 = sun_p[None, :]
    vel0 = sun_v[None, :]
    # Log-time frame grid to 1 Gyr, like the proof film.
    u = np.linspace(0.0, 1.0, 401)
    t_myr = np.concatenate([[0.0], 10.0 ** (-5.0 + u[1:] * 8.0)])
    out = integrate_galactic_orbits(
        pos0, vel0, t_myr, adaptive=True)
    assert out["adaptive"] is True
    assert out["max_energy_drift"] <= 1e-5
    assert out["max_step_myr"] <= 0.02 + 1e-12
    assert out["min_step_myr"] < 1e-4
    assert out["substeps"] > 10000
    assert np.all(np.isfinite(out["pos_kpc"]))


def test_encounter_refinement_precision():
    """Parabolic refine on a 50-year grid lands within 5 years."""
    from sim_core.galactic_probes import encounter_minimum

    # Two bodies on straight lines with a known closest approach.
    t_yr = np.arange(0.0, 120001.0, 50.0)
    # Relative motion in kpc: min distance 0.5 pc at year 42317.
    rel0 = np.array([0.0005, -0.042317, 0.0])
    rel_vel = np.array([0.0, 0.001, 0.0])  # kpc per 1000 yr scaled below
    pos_a = np.zeros((len(t_yr), 3))
    pos_b = rel0[None, :] + (t_yr / 1000.0)[:, None] * rel_vel[None, :]
    enc = encounter_minimum(t_yr, pos_a, pos_b)
    assert enc["year"] == pytest.approx(42317.0, abs=5.0)
    assert enc["min_ly"] == pytest.approx(0.5 * 3.26156, abs=0.01)


# --- multiscale handoff scale map ------------------------------------

def test_multiscale_handoff_origin_blend():
    from sim_core.scale_maps import multiscale_handoff_v1

    sun = np.array([[-8.178, 0.0, 0.021]])
    bodies = np.array([[[-8.178, 0.0, 0.021], [0.0, 0.0, 0.0]]])
    early = multiscale_handoff_v1(
        bodies, sun_gc_kpc=sun, u=np.array([0.0]),
        r_ref=2.0, r_ref_end=42.0, log_field_start_au=2.0,
        log_field_end_au=9.7915, handoff_u=(0.45, 0.65))
    # Sun sits at the display origin before the handoff.
    assert np.linalg.norm(early["sun_scene_xyz"][0]) < 1e-9
    assert early["origin_blend"][0] == 0.0
    late = multiscale_handoff_v1(
        bodies, sun_gc_kpc=sun, u=np.array([1.0]),
        r_ref=2.0, r_ref_end=42.0, log_field_start_au=2.0,
        log_field_end_au=9.7915, handoff_u=(0.45, 0.65))
    # Galactic centre sits at the display origin after the handoff,
    # and the Sun is out at Galactic radius in scene units.
    assert np.linalg.norm(late["gc_scene_xyz"][0]) < 1e-9
    assert np.linalg.norm(late["sun_scene_xyz"][0]) > 5.0
    assert late["origin_blend"][0] == 1.0
    mid = multiscale_handoff_v1(
        bodies, sun_gc_kpc=sun, u=np.array([0.55]),
        r_ref=2.0, r_ref_end=42.0, handoff_u=(0.45, 0.65))
    assert 0.0 < mid["origin_blend"][0] < 1.0
    # Field scale grows from 100 AU toward 30 kpc.
    assert early["field_au"][0] == pytest.approx(100.0)
    assert late["field_au"][0] > 1e9


def test_multiscale_handoff_rejects_bad_window():
    from sim_core.scale_maps import multiscale_handoff_v1

    with pytest.raises(ValueError, match="handoff_u"):
        multiscale_handoff_v1(
            np.zeros((1, 1, 3)), u=np.array([0.5]),
            handoff_u=(0.65, 0.45))


def test_multiscale_registered_in_scale_maps():
    from sim_core.scale_maps import AVAILABLE_SCALE_MAPS

    assert "multiscale_handoff_v1" in AVAILABLE_SCALE_MAPS


# --- camera target handoff and mandala -------------------------------

def _handoff_shot(**over):
    shot = {
        "preset": "home_anchor_horizon_widening",
        "hero": "Sun",
        "secondary": "Galactic Centre",
        "hero_radius_units": 3.4,
        "fill_frac": 0.64,
        "zoom_ratio": 6.0,
        "elev_start_deg": 20.0,
        "elev_end_deg": 34.0,
        "orbit_deg": 100.0,
        "foreground_element": "probe trails",
        "target_handoff_u": [0.45, 0.65],
    }
    shot.update(over)
    return shot


def test_target_handoff_compiles_boundary_keyframes():
    from sim_core.shot_design import compile_shot

    compiled = compile_shot(_handoff_shot(), duration_sec=45.0)
    kfs = compiled.keyframes
    times = [kf["t_sec"] for kf in kfs]
    assert times == sorted(times)
    # Boundary keyframes exist at u 0.45 and 0.65.
    assert any(abs(t - 0.45 * 45.0) < 1e-6 for t in times)
    assert any(abs(t - 0.65 * 45.0) < 1e-6 for t in times)
    for kf in kfs:
        u = kf["t_sec"] / 45.0
        if u <= 0.45:
            assert kf["target"] == "Sun"
        elif u >= 0.65:
            assert kf["target"] == "Galactic Centre"
        else:
            raise AssertionError("keyframe inside the blend window")
    assert compiled.metrics["target_handoff_u"] == [0.45, 0.65]
    assert compiled.metrics["target_handoff_secondary"] == "Galactic Centre"


def test_target_handoff_requires_secondary_and_window():
    from sim_core.shot_design import compile_shot

    with pytest.raises(ValueError, match="secondary"):
        compile_shot(_handoff_shot(secondary=None), duration_sec=45.0)
    with pytest.raises(ValueError, match="target_handoff_u"):
        compile_shot(
            _handoff_shot(target_handoff_u=[0.65, 0.45]),
            duration_sec=45.0)
    with pytest.raises(ValueError, match="differ from hero"):
        compile_shot(_handoff_shot(secondary="Sun"), duration_sec=45.0)


def test_mandala_requires_declared_reason():
    from sim_core.shot_design import SHOT_PRESETS, compile_shot

    preset = SHOT_PRESETS["oblique_to_polar_mandala"]
    assert preset.elev_start == 26.0 and preset.elev_end == 86.0
    assert preset.symmetric is True
    shot = {
        "preset": "oblique_to_polar_mandala",
        "hero": "Sun",
        "hero_radius_units": 2.45,
        "fill_frac": 0.68,
        "zoom_ratio": 3.1,
    }
    with pytest.raises(ValueError, match="top_down_reason"):
        compile_shot(shot, duration_sec=45.0)
    shot["top_down_reason"] = "petal pattern reads from over the plane"
    compiled = compile_shot(shot, duration_sec=45.0)
    elevs = [kf["elev_deg"] for kf in compiled.keyframes]
    assert elevs[0] == pytest.approx(26.0)
    assert elevs[-1] == pytest.approx(86.0)


# --- auto-scale Star Clock -------------------------------------------

def test_auto_scale_clock_formats():
    from hud_overlay.draw_hud import format_star_clock

    assert format_star_clock(0.0, auto_scale=True) == "NOW (+0 YR)"
    assert format_star_clock(40200.0, auto_scale=True) == "+40.2 KYR"
    assert format_star_clock(225_000_000.0, auto_scale=True) == "+225 MYR"
    assert format_star_clock(1e9, auto_scale=True) == "+1.00 BILLION YR"
    # Standard form unchanged.
    assert format_star_clock(40200.0) == "+40,200 YR"
    assert format_star_clock(1e9) == "+1,000,000,000 YR"


def test_rate_label_large_rates():
    from sim_core.milkyway import format_rate_label

    assert format_rate_label(25_000_000.0) == (
        "STAR CLOCK  1 SEC = 25,000,000 YR")
    assert "79,500,000" in format_rate_label(79_485_660.0)
    assert format_rate_label(5.0).startswith("HUMAN LIFETIME PACE")


def test_manifest_clock_format_auto_scale():
    from sim_core.milkyway import build_frame_manifest

    manifest = build_frame_manifest(
        slug="x", template="composable", mode="silent_sim",
        width=1080, height=1920, fps=30, duration_sec=1.0,
        hook_lines=["x"], hook_color="#A8E6CF",
        hud_cfg={"clock_format": "auto_scale"},
        scale_map_cfg={}, sun_galactic_cfg={}, tracked_stars=[],
        t_sec=np.array([0.0, 0.5]), t_yr=np.array([0.0, 40200.0]),
        rate_yr_per_sec=np.array([5.0, 25000000.0]),
        schedule_labels=["A", "B"],
        sun_scene_xyz=np.zeros((2, 3)),
        camera_poses=[
            {"cam_pos": [0, 0, 10], "cam_target": [0, 0, 0],
             "cam_up": [0, 0, 1], "dist": 10.0, "elev_deg": 20.0,
             "azim_deg": 0.0},
            {"cam_pos": [0, 0, 10], "cam_target": [0, 0, 0],
             "cam_up": [0, 0, 1], "dist": 10.0, "elev_deg": 20.0,
             "azim_deg": 0.0},
        ],
        galaxy_rotation_sign=1.0, omega_gal_rad_per_myr=0.0)
    frames = manifest["frames"]
    assert frames[1]["clock_text"] == "+40.2 KYR"
    assert "25,000,000" in frames[1]["rate_label"]


# --- log-ramp time-compression gate ----------------------------------

def _log_ramp_spec(script_factor_start=157788000,
                   script_factor_end=2508376664016000):
    return {
        "packaging": {"time_compression": {
            "kind": "log_ramp",
            "start_factor": script_factor_start,
            "end_factor": script_factor_end,
            "disclosure": "Time compression ramps on a log scale.",
        }},
        "epoch": {"clock_schedule": [
            {"t_sec": 0.0, "rate_yr_per_sec": 5.0, "label": "A"},
            {"t_sec": 45.0, "rate_yr_per_sec": 79485660.0, "label": "B"},
        ]},
    }


def test_log_ramp_gate_accepts_declared_ramp():
    from verify.verify_claims import check_time_compression

    script = ("Time compression ramps on a log scale from "
              "157,788,000 to 2,508,376,664,016,000 times faster "
              "than real time.")
    assert check_time_compression(_log_ramp_spec(), script) == []


def test_log_ramp_gate_rejects_missing_end_disclosure():
    from verify.verify_claims import check_time_compression

    script = "Time runs 157,788,000 times faster than real time."
    findings = check_time_compression(_log_ramp_spec(), script)
    assert any("end factor" in f for f in findings)
    assert any("ramps" in f for f in findings)


def test_log_ramp_gate_rejects_schedule_mismatch():
    from verify.verify_claims import check_time_compression

    spec = _log_ramp_spec(script_factor_end=10**12)
    script = ("ramps on a log scale from 157,788,000 to "
              "1,000,000,000,000 times faster")
    findings = check_time_compression(spec, script)
    assert any("peak rate" in f for f in findings)


def test_constant_factor_gate_unchanged():
    from verify.verify_claims import check_time_compression

    spec = {"packaging": {"time_compression": {"factor": 5614497}}}
    assert check_time_compression(
        spec, "Time runs 5,614,497 times faster.") == []
    assert check_time_compression(spec, "No numbers here.")
    assert check_time_compression({"packaging": {}}, "x")


# --- synodic chords ----------------------------------------------------

def test_venus_flower_truth_from_true_periods():
    from sim_core.synodic_chords import chord_points, venus_flower

    flower = venus_flower()
    assert flower["earth_orbits_completed"] == pytest.approx(8.0)
    assert 13.0 < flower["venus_orbits_completed"] < 13.01
    assert flower["inferior_conjunction_count"] == 5
    assert flower["synodic_period_days"] == pytest.approx(583.92, abs=0.05)
    assert flower["resonance_drift_days"] == pytest.approx(0.94, abs=0.05)
    assert flower["chord_count"] == 488
    assert len(chord_points()) == 480


def test_stamp_chords_birth_frames_and_weights():
    from sim_core.synodic_chords import stamp_chords

    # Circular coplanar orbits, daily frames over 8 Earth years.
    t_days = np.linspace(0.0, 2922.05, 1347)
    earth_ang = 2 * np.pi * t_days / 365.256363004
    venus_ang = 2 * np.pi * t_days / 224.70079922
    earth = np.column_stack([np.cos(earth_ang), np.sin(earth_ang),
                             np.zeros_like(t_days)])
    venus = 0.723 * np.column_stack(
        [np.cos(venus_ang), np.sin(venus_ang), np.zeros_like(t_days)])
    chords = stamp_chords(
        t_days, earth * 6.0, venus * 6.0, earth, venus,
        interval_days=6.0,
        conjunction_days=np.array([260.0, 844.0, 1428.0, 2012.0, 2596.0]))
    assert len(chords["stamp_days"]) == 488
    assert np.all(np.diff(chords["birth_frame"]) >= 0)
    # A chord never appears before its stamp day.
    assert np.all(t_days[chords["birth_frame"]] >= chords["stamp_days"] - 1e-9)
    assert np.all((chords["weight"] >= 0.0) & (chords["weight"] <= 1.0))
    # Weight peaks near a conjunction stamp.
    near = np.argmin(np.abs(chords["stamp_days"] - 260.0))
    far = np.argmin(np.abs(chords["stamp_days"] - 552.0))
    assert chords["weight"][near] > chords["weight"][far]
    # Chord lengths span inferior to superior conjunction geometry.
    assert chords["length_au"].min() < 0.35
    assert chords["length_au"].max() > 1.6


def test_find_conjunctions_on_circular_orbits():
    from sim_core.synodic_chords import find_conjunctions

    t_days = np.arange(0.0, 2922.05, 1.0)
    earth_ang = 2 * np.pi * t_days / 365.256363004
    venus_ang = 2 * np.pi * t_days / 224.70079922 + 0.5
    earth = np.column_stack([np.cos(earth_ang), np.sin(earth_ang),
                             np.zeros_like(t_days)])
    venus = 0.723 * np.column_stack(
        [np.cos(venus_ang), np.sin(venus_ang), np.zeros_like(t_days)])
    conj = find_conjunctions(t_days, earth, venus)
    assert len(conj) == 5
    intervals = np.diff([c["day"] for c in conj])
    assert np.allclose(intervals, 583.92, atol=2.0)
    assert all(c["min_dist_au"] == pytest.approx(0.277, abs=0.01)
               for c in conj)


def test_relative_trail_rosette_geometry():
    from sim_core.synodic_chords import relative_trail_xyz

    t_days = np.arange(0.0, 2922.05, 2.17)
    earth_ang = 2 * np.pi * t_days / 365.256363004
    venus_ang = 2 * np.pi * t_days / 224.70079922
    earth = np.column_stack([np.cos(earth_ang), np.sin(earth_ang),
                             np.zeros_like(t_days)])
    venus = 0.723 * np.column_stack(
        [np.cos(venus_ang), np.sin(venus_ang), np.zeros_like(t_days)])
    rel = relative_trail_xyz(venus, earth, units_per_au=6.0, scale=0.42)
    radius = np.linalg.norm(rel, axis=-1)
    # Rosette radius oscillates between conjunction distances.
    assert radius.min() == pytest.approx(0.277 * 6.0 * 0.42, abs=0.05)
    assert radius.max() == pytest.approx(1.723 * 6.0 * 0.42, abs=0.05)


# --- proof specs --------------------------------------------------------

def test_voyager_proof_spec_declares_phase3():
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/voyager-1-and-2-billion-years/spec.yaml")
    assert spec.scale_map.scheme == "multiscale_handoff_v1"
    assert spec.scale_map.handoff_u == (0.45, 0.65)
    assert spec.hud.clock_format == "auto_scale"
    shot = spec.camera.shot
    assert shot.target_handoff_u == (0.45, 0.65)
    assert shot.secondary == "Galactic Centre"
    targets = [kf.target for kf in spec.camera.keyframes]
    assert targets[0] == "Sun" and targets[-1] == "Galactic Centre"
    actor = spec.actors[0]
    assert [c.name for c in actor.spacecraft] == ["Voyager 1", "Voyager 2"]
    assert spec.packaging.time_compression["kind"] == "log_ramp"


def test_venus_proof_spec_declares_phase3():
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/venus-earth-five-petal-flower/spec.yaml")
    planets, web = spec.actors
    assert planets.trail_frame_body == "Earth"
    assert web.geom_type == "synodic_chord_web"
    assert web.chord_interval_days == 6.0
    assert web.center_body == "Earth" and web.target_body == "Venus"
    shot = spec.camera.shot
    assert shot.preset == "oblique_to_polar_mandala"
    assert shot.top_down_reason
    elevs = [kf.elev_deg for kf in spec.camera.keyframes]
    assert elevs[0] == pytest.approx(26.0)
    assert elevs[-1] == pytest.approx(86.0)


def test_coverage_includes_galactic_probes():
    from sim_core.coverage import SHARED_ENGINE, bespoke_modules

    assert "galactic_probes" in SHARED_ENGINE
    assert "synodic_chords" in SHARED_ENGINE
    assert "galactic_probes" not in bespoke_modules(REPO / "sim_core")


def test_counter_never_rounds_nonzero_to_zero() -> None:
    from hud_overlay.five_cards import format_truth_value

    assert format_truth_value(0.003176, "{:,.0f}", "ly") == "0.003 ly"
    assert format_truth_value(51299.7, "{:,.0f}", "ly") == "51,300 ly"
    assert format_truth_value(0.0, "{:,.0f}", "ly") == "0 ly"


def test_pin_object_escape_record_roundtrip(tmp_path):
    """The escape pin tool rebuilds the tracked record format."""
    from sim_core.galactic_probes import load_escape_record
    from tools.pin_object import (
        build_escape_record, escape_filename, pin_record)

    raw = json.loads(
        (REPO / "data/horizons_pinned/voyager1_escape.json").read_text())
    row = {"jd_tdb": raw["epoch_jd_tdb"], "pos_km": raw["pos_km"],
           "vel_kms": raw["vel_kms"], "epoch_utc": raw["epoch_utc"]}
    record = build_escape_record(
        "Voyager 1", "-31", row, raw["source_url"],
        solution=raw["solution"], pinned_on=raw["pinned_on"])
    assert record["v_inf_kms"] == pytest.approx(raw["v_inf_kms"])
    assert escape_filename("Voyager 1") == "voyager1_escape.json"
    data_dir = tmp_path / "data"
    pinned = pin_record(
        record, data_dir / "horizons_pinned", data_dir=data_dir,
        filename=escape_filename("Voyager 1"))
    assert pinned.name == "voyager1_escape.json"
    loaded = load_escape_record(pinned)
    assert loaded.name == "Voyager 1"
    assert "horizons_pinned/voyager1_escape.json" in (
        data_dir / "checksums.sha256").read_text()


def test_quadratic_preroll_shape_and_join():
    from sim_core.composable_bake import _quadratic_preroll

    arr = np.zeros((4, 2, 3))
    arr[:, 0, 0] = [0.0, 1.0, 3.0, 6.0]  # accelerating body
    arr[:, 1, 1] = [5.0, 5.0, 5.0, 5.0]  # static body
    pre = _quadratic_preroll(arr, 3)
    assert pre.shape == (3, 2, 3)
    # One step before frame 0 joins the baked motion exactly.
    assert pre[-1, 0, 0] == pytest.approx(-0.5)
    assert pre[:, 1, 1] == pytest.approx([5.0, 5.0, 5.0])
