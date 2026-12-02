"""Phase 1 exit gate tests for sim_core, verify_spec, and verify_truth."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_core.bake import bake_film
from sim_core.catalogues import HYGCatalogue, sun_galactocentric_state
from sim_core.constants import (
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    PC_TO_LY,
    PLANET_MASSES_MSUN,
)
from sim_core.integrators import (
    MilkyWayPotential,
    integrate_galactic_orbits,
    velocity_verlet_nbody,
)
from sim_core.scale_maps import apply_scale_map
from sim_core.spec_schema import load_spec
from sim_core.time_curves import build_time_curve
from verify.verify_spec import lint_text, verify_spec
from verify.verify_truth import BENCHMARK_STAR_DISTANCES_LY, verify_truth

# Standard astronomy reference distances (light years) for the 20 brightest named HYG stars
STANDARD_TOP20_DIST_LY: dict[str, float] = {
    "Sirius": 8.60,
    "Canopus": 309.15,
    "Arcturus": 36.72,
    "Rigil Kentaurus": 4.37,
    "Vega": 25.04,
    "Capella": 42.80,
    "Rigel": 862.85,
    "Procyon": 11.46,
    "Achernar": 139.44,
    "Betelgeuse": 497.95,
    "Hadar": 392.02,
    "Altair": 16.73,
    "Acrux": 321.97,
    "Aldebaran": 66.64,
    "Spica": 249.74,
    "Antares": 553.75,
    "Pollux": 33.78,
    "Fomalhaut": 25.13,
    "Mimosa": 278.53,
    "Deneb": 1411.93,
}


def _sample_spec_dict(duration_sec: float = 4.0) -> dict:
    return {
        "slug": "same-stars-every-night",
        "template": "galactic_orbit",
        "mode": "silent_sim",
        "duration_sec": duration_sec,
        "fps": 30,
        "resolution": [1080, 1920],
        "hook": {
            "lines": [
                "This is why you see",
                "the same stars every night.",
            ],
            "color": "#A8E6CF",
        },
        "epoch": {
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 25.0, "label": "HUMAN LIFETIME PACE"},
                {"t_sec": 1.5, "rate_yr_per_sec": 25.0, "label": "HUMAN LIFETIME PACE"},
                {"t_sec": duration_sec, "rate_yr_per_sec": 450000.0, "label": "STAR CLOCK x18,000"},
            ],
        },
        "subjects": {
            "sun_galactic": {
                "r0_kpc": 8.178,
                "v_circ_kms": 232.0,
                "z_amp_pc": 68.0,
                "z_period_myr": 64.0,
            },
            "tracked_stars": [
                "Sirius",
                "Alpha Centauri",
                "Vega",
                "Arcturus",
                "Capella",
                "Rigel",
                "Procyon",
                "Altair",
                "Aldebaran",
                "Pollux",
                "Deneb",
                "Kochab",
            ],
            "background_stars_mag_limit": 6.5,
        },
        "scale_map": {
            "scheme": "galactic_neighborhood_v1",
            "galaxy_radius_units": 42.0,
            "local_bubble_exaggeration": 14.0,
            "trail_thickness_units": 0.18,
        },
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 14.0, "elev_deg": 18.0, "azim_deg": -35.0, "target": "sun"},
                {
                    "t_sec": duration_sec,
                    "dist": 92.0,
                    "elev_deg": 54.0,
                    "azim_deg": 80.0,
                    "target": "galactic_center",
                },
            ],
        },
        "hud": {
            "star_label_mode": "right_column_docked",
            "max_visible_labels": 14,
            "distance_unit": "ly",
            "distance_decimals": 1,
        },
        "score": {
            "style": "minimalist_piano_organ",
            "key": "D_minor",
            "bpm": 72,
            "pulse_tick": True,
        },
    }


def _clean_script_md() -> str:
    return (
        "# Same Stars Every Night\n\n"
        "Hook: This is why you see the same stars every night.\n\n"
        "Body sizes and orbital spacings are scaled for visibility on screen.\n\n"
        "Credits: Star data: HYG Database (Astronexus), CC BY-SA 4.0.\n"
    )


def test_top20_brightest_named_stars_frame0_distances() -> None:
    """Exit gate: 20 brightest named stars match standard distances within 0.05 ly."""
    hyg = HYGCatalogue()
    sun_pos, _, _ = sun_galactocentric_state()
    top20 = hyg.brightest_named_stars(20)
    assert len(top20) == 20

    for star in top20:
        assert star.has_complete_kinematics, f"{star.proper} missing 6D kinematics"
        gc_dist_ly = float(np.linalg.norm(star.gc_pos_kpc - sun_pos)) * 1000.0 * PC_TO_LY
        assert abs(gc_dist_ly - star.dist_ly) < 1e-4

        ref_ly = STANDARD_TOP20_DIST_LY[star.proper]
        err_ly = abs(gc_dist_ly - ref_ly)
        assert err_ly <= 0.05, (
            f"{star.proper}: measured={gc_dist_ly:.4f} ly vs standard={ref_ly:.2f} ly "
            f"(err={err_ly:.4f} ly)"
        )

    # Explicit anchor star checks named in Phase 1 exit gate
    assert abs(hyg.get_star("Sirius").dist_ly - 8.60) <= 0.05
    assert abs(hyg.get_star("Alpha Centauri").dist_ly - 4.37) <= 0.05
    assert abs(hyg.get_star("Vega").dist_ly - 25.00) <= 0.05
    assert abs(hyg.get_star("Arcturus").dist_ly - 36.70) <= 0.05


def test_earth_sun_100_orbit_verlet() -> None:
    """Exit gate: Earth-Sun 100-orbit Velocity-Verlet holds |dE/E0| < 1e-6 and T = 365.256 +- 0.02 d."""
    m_sun = PLANET_MASSES_MSUN["Sun"]
    m_earth = PLANET_MASSES_MSUN["Earth"]
    masses = np.array([m_sun, m_earth], dtype=np.float64)
    mu = G_AU_YR_MSUN * (m_sun + m_earth)

    a_au = 1.00000011
    ecc = 0.01671022
    r_peri = a_au * (1.0 - ecc)
    v_peri = math.sqrt(mu * (1.0 + ecc) / (a_au * (1.0 - ecc)))

    pos0 = np.array(
        [
            [-(m_earth / (m_sun + m_earth)) * r_peri, 0.0, 0.0],
            [(m_sun / (m_sun + m_earth)) * r_peri, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    vel0 = np.array(
        [
            [0.0, -(m_earth / (m_sun + m_earth)) * v_peri, 0.0],
            [0.0, (m_sun / (m_sun + m_earth)) * v_peri, 0.0],
        ],
        dtype=np.float64,
    )

    dt_yr = 0.25 / DAYS_PER_JULIAN_YR
    # 101 nominal years so 100 full crossings are guaranteed
    n_steps = int(round(101.0 / dt_yr))
    res = velocity_verlet_nbody(pos0, vel0, masses, dt=dt_yr, n_steps=n_steps, record_every=1)

    assert res["max_energy_drift"] < 1e-6
    assert res["max_angmom_drift"] < 1e-10

    rel_pos = res["pos"][:, 1, :] - res["pos"][:, 0, :]
    y = rel_pos[:, 1]
    x = rel_pos[:, 0]
    t = res["t"]

    # Find upward crossings of y = 0 with x > 0
    crossings = []
    for idx in range(len(y) - 1):
        if y[idx] <= 0.0 < y[idx + 1] and x[idx] > 0.0:
            frac = -y[idx] / (y[idx + 1] - y[idx])
            t_cross = t[idx] + frac * (t[idx + 1] - t[idx])
            crossings.append(float(t_cross))

    assert len(crossings) >= 100
    periods_days = np.diff(crossings[:101]) * DAYS_PER_JULIAN_YR
    mean_period_days = float(np.mean(periods_days))
    assert abs(mean_period_days - 365.256) <= 0.02, f"Measured period {mean_period_days:.6f} d"


def test_arcturus_at_plus_6_81_myr() -> None:
    """Exit gate: Arcturus integrated to +6.81 Myr lands near 2,750 +- 100 ly."""
    hyg = HYGCatalogue()
    sun_p0, sun_v0, _ = sun_galactocentric_state()
    arc = hyg.get_star("Arcturus")

    pos0 = np.stack([sun_p0, arc.gc_pos_kpc], axis=0)
    vel0 = np.stack([sun_v0, arc.gc_vel_kpc_myr], axis=0)

    t_myr = np.linspace(0.0, 6.81, 69)
    sim = integrate_galactic_orbits(pos0, vel0, t_myr, max_dt_myr=0.01, method="verlet")

    assert sim["max_energy_drift"] < 1e-6
    assert sim["max_lz_drift"] < 1e-10

    sep_kpc = float(np.linalg.norm(sim["pos_kpc"][-1, 1] - sim["pos_kpc"][-1, 0]))
    sep_ly = sep_kpc * 1000.0 * PC_TO_LY
    assert abs(sep_ly - 2750.0) <= 100.0, f"Arcturus at +6.81 Myr: {sep_ly:.2f} ly"


def test_time_curves_and_scale_maps() -> None:
    """Verify monotonic smooth Star Clock curves and registered scale maps."""
    curve = build_time_curve(
        duration_sec=26.0,
        fps=30,
        start_yr=0.0,
        clock_schedule=[
            {"t_sec": 0.0, "rate_yr_per_sec": 25.0, "label": "HUMAN LIFETIME PACE"},
            {"t_sec": 4.5, "rate_yr_per_sec": 25.0, "label": "HUMAN LIFETIME PACE"},
            {"t_sec": 10.0, "rate_yr_per_sec": 25000.0, "label": "STAR CLOCK x1,000"},
            {"t_sec": 26.0, "rate_yr_per_sec": 450000.0, "label": "STAR CLOCK x18,000"},
        ],
    )
    assert len(curve["t_yr"]) == 780
    assert curve["t_yr"][0] == 0.0
    assert np.all(np.diff(curve["t_yr"]) > 0.0)
    # First 4.5 seconds hold steady at 25 yr/s -> ~112.5 yr
    idx_4_5 = int(round(4.5 * 30))
    assert abs(curve["t_yr"][idx_4_5] - 112.5) < 1e-6

    sun_gc = np.array([[8.178, 0.0, 0.02]], dtype=np.float64)
    stars_gc = np.array([[[8.180, 0.002, 0.02], [12.0, 3.0, 0.1]]], dtype=np.float64)
    mapped = apply_scale_map(
        "galactic_neighborhood_v1",
        sun_gc_kpc=sun_gc,
        bodies_gc_kpc=stars_gc,
        galaxy_radius_units=42.0,
        local_bubble_exaggeration=14.0,
    )
    assert mapped["sun_scene_xyz"].shape == (1, 3)
    assert mapped["bodies_scene_xyz"].shape == (1, 2, 3)
    # Near star receives almost full 14x exaggeration, far star stays near 1x
    near_rel = np.linalg.norm(mapped["bodies_scene_xyz"][0, 0] - mapped["sun_scene_xyz"][0])
    s_gal = 42.0 / 15.0
    raw_near = np.linalg.norm(stars_gc[0, 0] - sun_gc[0]) * s_gal
    assert near_rel / raw_near > 13.5


def test_bake_and_gate_a_b1_end_to_end(tmp_path: Path) -> None:
    """Verify full spec load -> Gate A -> bake -> Gate B1 pipeline."""
    spec_path = tmp_path / "spec.yaml"
    script_path = tmp_path / "SCRIPT.md"
    out_dir = tmp_path / "out"

    spec_path.write_text(yaml.safe_dump(_sample_spec_dict(duration_sec=4.0)), encoding="utf-8")
    script_path.write_text(_clean_script_md(), encoding="utf-8")

    spec = load_spec(spec_path)
    assert spec.slug == "same-stars-every-night"

    gate_a = verify_spec(spec_path, script_path=script_path)
    assert gate_a.passed, gate_a.errors
    assert len(gate_a.resolved_stars) == 12

    summary = bake_film(spec_path, out_dir)
    assert summary["num_frames"] == 120
    assert (out_dir / "truth_frames.npz").exists()
    assert (out_dir / "truth_summary.json").exists()

    gate_b1 = verify_truth(out_dir, spec_path=spec_path)
    assert gate_b1.passed, gate_b1.errors
    assert gate_b1.metrics["max_frame0_ref_err_ly"] <= 0.05
    assert gate_b1.metrics["energy_drift_max"] < 1e-6


def test_verify_spec_catches_rubric_hard_fails(tmp_path: Path) -> None:
    """Verify Gate A catches em/en dashes, AI slop, negative parallelisms, and missing credits."""
    assert lint_text("This is plain language.") == []
    assert any("em dash" in e for e in lint_text("Bad \u2014 dash"))
    assert any("en dash" in e for e in lint_text("Bad \u2013 dash"))

    for bad_word in ("delve", "tapestry", "intricate", "pivotal", "seamless", "robust"):
        assert lint_text(f"We see a {bad_word} pattern here."), f"Failed to catch {bad_word}"

    assert lint_text("This is not just fast, but steady.")
    assert lint_text("Here's the thing about gravity.")
    assert lint_text("Watch this cosmic dance unfold.")

    # Missing HYG credit and missing scale disclosure in SCRIPT.md
    spec_path = tmp_path / "spec.yaml"
    script_path = tmp_path / "SCRIPT.md"
    spec_dict = _sample_spec_dict(duration_sec=2.0)
    spec_dict["subjects"]["tracked_stars"] = ["Sirius", "Nonexistent Star XYZ"]
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    script_path.write_text("# Clean title\n\nSirius is 8.6 ly away.\n", encoding="utf-8")

    gate_a = verify_spec(spec_path, script_path=script_path)
    assert not gate_a.passed
    joined = "\n".join(gate_a.errors)
    assert "Nonexistent Star XYZ" in joined
    assert "HYG" in joined
    assert "scale disclosure" in joined


def test_verify_truth_catches_corrupted_bake(tmp_path: Path) -> None:
    """Verify Gate B1 catches SHA mismatches, NaNs, drifted frame-0 distances, and energy blow-up."""
    spec_path = tmp_path / "spec.yaml"
    out_dir = tmp_path / "out"
    spec_path.write_text(yaml.safe_dump(_sample_spec_dict(duration_sec=2.0)), encoding="utf-8")
    bake_film(spec_path, out_dir)

    # Corrupt frame-0 Sirius distance and energy drift, then update SHA so array checks run
    npz_path = out_dir / "truth_frames.npz"
    with np.load(npz_path, allow_pickle=False) as orig:
        payload = {k: orig[k].copy() for k in orig.files}

    payload["tracked_dist_ly"][0, 0] = 498.0  # Wrong Sirius distance
    payload["energy_drift_max"] = np.asarray(1e-2, dtype=np.float64)
    payload["t_yr"][10] = payload["t_yr"][5]  # Break strict monotonicity
    np.savez_compressed(npz_path, **payload)

    # First check SHA mismatch triggers
    res_sha = verify_truth(out_dir, spec_path=spec_path)
    assert not res_sha.passed
    assert any("SHA-256 mismatch" in e for e in res_sha.errors)

    # Fix SHA in summary and verify physics checks trigger
    import hashlib

    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    summary_path = out_dir / "truth_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["truth_frames_sha256"] = sha
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res_phys = verify_truth(out_dir, spec_path=spec_path)
    assert not res_phys.passed
    joined = "\n".join(res_phys.errors)
    assert "Sirius" in joined
    assert "Energy drift" in joined
    assert "strictly increasing" in joined
