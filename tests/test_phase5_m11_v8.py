"""Rig v8 Phase 5 (M1.1) tests: MLX GPU Kerr raytracer, shadow asymmetry, 34.8:1 comparison ring & ratio gate, timing."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from sim_core.kerr import TON618_ASSUMED_SPIN, TON618_MASS_MSUN, critical_impact_rg
from sim_core.kerr_raytracer_mlx import (
    NEPTUNE_ORBIT_AU,
    TON618_NEPTUNE_SCALE_RATIO,
    KerrCameraConfig,
    KerrRaytracerMLX,
    bardeen_shadow_extents_rg,
    measure_comparison_ring_pixels,
    ton618_neptune_comparison_spec,
)
from sim_core.spec_schema import LookSpec
from verify.verify_bh_shadow import (
    verify_baked_bh_truth,
    verify_comparison_ring_rendered_ratio,
)
from verify.verify_truth import verify_pairwise_ratios, verify_truth

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def shared_raytracer() -> KerrRaytracerMLX:
    """Reuse one MLX Metal raytracer + HYG sky across module tests."""
    return KerrRaytracerMLX(sky_width=2048, sky_height=1024)


# --- 1. Exact Bardeen Kerr shadow asymmetry ---


def test_bardeen_analytic_matches_kerr_py():
    for a in (0.0, 0.3, 0.6, 0.95):
        ext = bardeen_shadow_extents_rg(a, inclination_deg=90.0)
        assert ext["prograde_rg"] == pytest.approx(
            critical_impact_rg(a, prograde=True), abs=1e-3
        )
        assert ext["retrograde_rg"] == pytest.approx(
            critical_impact_rg(a, prograde=False), abs=1e-3
        )
    # Schwarzschild is symmetric; spinning Kerr shifts toward retrograde side.
    sh0 = bardeen_shadow_extents_rg(0.0, inclination_deg=90.0)
    sh6 = bardeen_shadow_extents_rg(0.6, inclination_deg=90.0)
    assert sh0["asymmetry_rg"] == pytest.approx(0.0, abs=1e-9)
    assert sh6["asymmetry_rg"] > 2.4
    assert sh6["prograde_rg"] == pytest.approx(3.8385, abs=0.01)
    assert sh6["retrograde_rg"] == pytest.approx(-6.3156, abs=0.01)
    # Negative spin mirrors the horizontal asymmetry.
    sh_neg = bardeen_shadow_extents_rg(-0.6, inclination_deg=90.0)
    assert sh_neg["prograde_rg"] == pytest.approx(-sh6["retrograde_rg"], abs=1e-4)
    assert sh_neg["retrograde_rg"] == pytest.approx(-sh6["prograde_rg"], abs=1e-4)


def test_mlx_raytracer_shadow_asymmetry_matches_bardeen(shared_raytracer: KerrRaytracerMLX):
    # Schwarzschild a*=0.0: symmetric +/- 5.196 r_g.
    sh0 = shared_raytracer.measure_shadow_extents(
        KerrCameraConfig(
            width=540, height=960, a_star=0.0, r_obs_rg=40.0, inclination_deg=90.0, fov_x_deg=24.0
        )
    )
    assert abs(sh0["prograde_rg"] + sh0["retrograde_rg"]) < 0.03
    assert sh0["prograde_err_rg"] < 0.05
    assert sh0["retrograde_err_rg"] < 0.05

    # Kerr a*=0.6 equatorial: exact Bardeen asymmetric shadow (+3.838 / -6.316 r_g).
    sh6 = shared_raytracer.measure_shadow_extents(
        KerrCameraConfig(
            width=540, height=960, a_star=0.6, r_obs_rg=40.0, inclination_deg=90.0, fov_x_deg=24.0
        )
    )
    assert abs(sh6["retrograde_rg"]) > abs(sh6["prograde_rg"]) + 2.3
    assert sh6["prograde_err_rg"] < 0.05
    assert sh6["retrograde_err_rg"] < 0.05
    assert sh6["centroid_shift_rg"] < -1.1

    # Kerr a*=0.3 equatorial reference (+4.565 / -5.774 r_g).
    sh3 = shared_raytracer.measure_shadow_extents(
        KerrCameraConfig(
            width=540, height=960, a_star=0.3, r_obs_rg=40.0, inclination_deg=90.0, fov_x_deg=24.0
        )
    )
    assert sh3["prograde_err_rg"] < 0.05
    assert sh3["retrograde_err_rg"] < 0.05

    # Kerr a*=0.6 inclined (75 deg) still exhibits clear asymmetry and matches Bardeen.
    sh6_inc = shared_raytracer.measure_shadow_extents(
        KerrCameraConfig(
            width=540, height=960, a_star=0.6, r_obs_rg=40.0, inclination_deg=75.0, fov_x_deg=24.0
        )
    )
    assert sh6_inc["prograde_err_rg"] < 0.05
    assert sh6_inc["retrograde_err_rg"] < 0.05
    assert sh6_inc["asymmetry_rg"] > 2.2


# --- 2. Doppler beaming, turbulent shear, warped HYG stars ---


def test_doppler_beaming_and_turbulent_shear_and_hyg_stars(shared_raytracer: KerrRaytracerMLX):
    base_cfg = KerrCameraConfig(
        width=540, height=960, a_star=0.6, r_obs_rg=38.0, inclination_deg=76.0,
        fov_x_deg=26.0, sim_time=0.0, star_exposure=1.8, disk_exposure=1.7, dither_lsb=0.0,
    )
    rgb_t0 = shared_raytracer.render_frame(base_cfg)
    assert isinstance(rgb_t0, np.ndarray)
    assert rgb_t0.shape == (960, 540, 3)
    assert rgb_t0.dtype == np.uint8

    # Approaching prograde right half must be significantly brighter than receding left half.
    luma = 0.2126 * rgb_t0[..., 0] + 0.7152 * rgb_t0[..., 1] + 0.0722 * rgb_t0[..., 2]
    right_mean = float(luma[:, 270:].mean())
    left_mean = float(luma[:, :270].mean())
    assert right_mean > left_mean * 1.8, f"Doppler beaming too weak: right={right_mean}, left={left_mean}"

    # Advancing sim_time shears turbulent MRI plasma filaments in the accretion disk.
    rgb_t1 = shared_raytracer.render_frame(
        KerrCameraConfig(
            width=540, height=960, a_star=0.6, r_obs_rg=38.0, inclination_deg=76.0,
            fov_x_deg=26.0, sim_time=25.0, star_exposure=1.8, disk_exposure=1.7, dither_lsb=0.0,
        )
    )
    assert isinstance(rgb_t1, np.ndarray)
    diff = float(np.abs(rgb_t1.astype(np.float32) - rgb_t0.astype(np.float32)).mean())
    assert diff > 0.8, f"Expected turbulent plasma shear motion across sim_time, got mean diff {diff}"

    # Warped HYG background stars contribute real light outside the disk/shadow.
    rgb_nostar = shared_raytracer.render_frame(
        KerrCameraConfig(
            width=540, height=960, a_star=0.6, r_obs_rg=38.0, inclination_deg=76.0,
            fov_x_deg=26.0, sim_time=0.0, star_exposure=0.0, disk_exposure=1.7, dither_lsb=0.0,
        )
    )
    assert isinstance(rgb_nostar, np.ndarray)
    top_strip_diff = np.abs(
        rgb_t0[:180, :, :].astype(np.float32) - rgb_nostar[:180, :, :].astype(np.float32)
    )
    assert float(top_strip_diff.max()) > 25.0, "Expected visible warped HYG stars in background sky"
    assert int((top_strip_diff.max(axis=2) > 10.0).sum()) >= 20


# --- 3. True-Scale 34.8:1 Comparison Ring & pairwise_ratio_check gate (wrong ratio FAILs) ---


def test_ton618_neptune_comparison_spec_is_34_8_to_1():
    comp = ton618_neptune_comparison_spec(TON618_MASS_MSUN, NEPTUNE_ORBIT_AU)
    assert comp["true_ratio"] == pytest.approx(34.796085, rel=1e-5)
    assert round(float(comp["true_ratio"]), 1) == 34.8
    assert comp["ton618_rs_rg"] / comp["neptune_orbit_rg"] == pytest.approx(
        comp["true_ratio"], rel=1e-12
    )


def test_rendered_comparison_ring_ratio_passes_under_0_1_pct_and_wrong_ratio_fails(
    shared_raytracer: KerrRaytracerMLX,
):
    comp = ton618_neptune_comparison_spec()
    # True-scale 34.8:1 render -> PASS (< 0.1% error)
    cfg_ok = KerrCameraConfig(
        width=1080, height=1920, a_star=TON618_ASSUMED_SPIN, r_obs_rg=16.0,
        inclination_deg=76.0, fov_x_deg=18.0, comparison_ring=True,
        comparison_outer_rg=float(comp["ton618_rs_rg"]),
        comparison_inner_rg=float(comp["neptune_orbit_rg"]),
        comparison_sigma_px=0.90, dither_lsb=1.0, dither_seed=7,
    )
    rgb_ok = shared_raytracer.render_frame(cfg_ok)
    assert isinstance(rgb_ok, np.ndarray)
    px_per_rg = cfg_ok.px_per_rg()
    gate_ok = verify_comparison_ring_rendered_ratio(
        rgb_ok,
        expected_outer_px=float(comp["ton618_rs_rg"]) * px_per_rg,
        expected_inner_px=float(comp["neptune_orbit_rg"]) * px_per_rg,
        expected_ratio=float(comp["true_ratio"]),
        rel_tol=1e-3,
    )
    assert gate_ok["passed"] is True, gate_ok
    assert gate_ok["rel_error"] < 1e-3, gate_ok

    # Deliberately distorted ring ratio (e.g., 30:1 instead of 34.8:1) -> MUST FAIL!
    bad_inner_rg = float(comp["ton618_rs_rg"]) / 30.0
    cfg_bad = KerrCameraConfig(
        width=1080, height=1920, a_star=TON618_ASSUMED_SPIN, r_obs_rg=16.0,
        inclination_deg=76.0, fov_x_deg=18.0, comparison_ring=True,
        comparison_outer_rg=float(comp["ton618_rs_rg"]),
        comparison_inner_rg=bad_inner_rg,
        comparison_sigma_px=0.90, dither_lsb=0.0,
    )
    rgb_bad = shared_raytracer.render_frame(cfg_bad)
    assert isinstance(rgb_bad, np.ndarray)
    gate_bad = verify_comparison_ring_rendered_ratio(
        rgb_bad,
        expected_outer_px=float(comp["ton618_rs_rg"]) * px_per_rg,
        expected_inner_px=bad_inner_rg * px_per_rg,
        expected_ratio=float(comp["true_ratio"]),
        rel_tol=1e-3,
    )
    assert gate_bad["passed"] is False, gate_bad
    assert gate_bad["errors"]


def test_pairwise_ratio_check_gate_in_truth_frames_passes_and_wrong_ratio_fails(tmp_path: Path):
    from sim_core.bake import bake_film

    spec_path = REPO / "films" / "ton618-kerr-strands-and-subrings" / "spec.yaml"
    out_dir = tmp_path / "ton618_ok"
    bake_film(spec_path, out_dir)

    # 1. Clean baked truth_frames.npz passes Gate B1 with < 0.1% error.
    res_ok = verify_truth(out_dir, spec_path=spec_path)
    assert res_ok.passed is True, res_ok.errors
    assert res_ok.metrics["pairwise_ratio_pairs_checked"] == 11.0
    assert res_ok.metrics["pairwise_ratio_max_rel_err"] < 1e-6
    assert res_ok.metrics["comparison_ring_ratio_rel_err"] < 1e-6
    assert res_ok.metrics["comparison_ring_true_ratio"] == pytest.approx(
        TON618_NEPTUNE_SCALE_RATIO, rel=1e-6
    )

    def _tamper_and_check(modifier) -> tuple[bool, list[str], list[str]]:
        t_dir = tmp_path / f"tamper_{time.perf_counter_ns()}"
        t_dir.mkdir(parents=True)
        with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as z:
            payload = {k: z[k].copy() for k in z.files}
        modifier(payload)
        npz_p = t_dir / "truth_frames.npz"
        np.savez_compressed(npz_p, **payload)
        summary = json.loads((out_dir / "truth_summary.json").read_text(encoding="utf-8"))
        summary["truth_frames_sha256"] = hashlib.sha256(npz_p.read_bytes()).hexdigest()
        (t_dir / "truth_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        tr = verify_truth(t_dir, spec_path=spec_path)
        ladders = json.loads((REPO / "data" / "scale_ladders_pinned.json").read_text())
        bh_errs = verify_baked_bh_truth(t_dir, ladders["black_holes"])
        return tr.passed, tr.errors, bh_errs

    # 2. Wrong comparison_ring_drawn_radii (off by 0.5% -> > 0.1% tolerance) MUST FAIL both gates!
    passed, errs, bh_errs = _tamper_and_check(
        lambda p: p.__setitem__(
            "comparison_ring_drawn_radii",
            np.array([p["comparison_ring_drawn_radii"][0], p["comparison_ring_drawn_radii"][1] * 1.005]),
        )
    )
    assert passed is False
    assert any("comparison_ring_drawn_radii" in e for e in errs), errs
    assert any("comparison_ring_drawn_radii" in e for e in bh_errs), bh_errs

    # 3. Wrong ladder rung size (off by 2%) MUST FAIL pairwise_ratio_check!
    def _corrupt_rung(p):
        sizes = p["actor_ladder_sizes"].astype(np.float64).copy()
        sizes[5] *= 1.02
        p["actor_ladder_sizes"] = sizes

    passed2, errs2, _ = _tamper_and_check(_corrupt_rung)
    assert passed2 is False
    assert any("pairwise_ratio_check" in e for e in errs2), errs2

    # 4. Wrong comparison_ring_radii_au (e.g. 20:1 instead of 34.8:1) MUST FAIL!
    passed3, errs3, _ = _tamper_and_check(
        lambda p: p.__setitem__(
            "comparison_ring_radii_au",
            np.array([600.0, 30.0], dtype=np.float64),
        )
    )
    assert passed3 is False
    assert any("TON 618/Neptune" in e for e in errs3), errs3


# --- 4. Timing benchmark (<= 0.35 s/frame at 1080x1920 on MLX GPU) ---


def test_mlx_1080x1920_timing_under_0_35_sec_per_frame(shared_raytracer: KerrRaytracerMLX):
    comp = ton618_neptune_comparison_spec()
    cfg = KerrCameraConfig(
        width=1080, height=1920, a_star=0.6, r_obs_rg=38.0, inclination_deg=76.0,
        fov_x_deg=26.0, comparison_ring=True,
        comparison_outer_rg=float(comp["ton618_rs_rg"]),
        comparison_inner_rg=float(comp["neptune_orbit_rg"]),
        dither_lsb=1.0,
    )
    # Warmup GPU Metal kernel
    _ = shared_raytracer.render_frame(cfg)

    times = []
    for i in range(5):
        c_i = KerrCameraConfig(
            width=1080, height=1920, a_star=0.6, r_obs_rg=34.0 + i, inclination_deg=76.0,
            fov_x_deg=26.0, sim_time=float(i) * 4.0, comparison_ring=True,
            comparison_outer_rg=float(comp["ton618_rs_rg"]),
            comparison_inner_rg=float(comp["neptune_orbit_rg"]),
            dither_lsb=1.0, dither_seed=i + 1,
        )
        t0 = time.perf_counter()
        rgb = shared_raytracer.render_frame(c_i)
        dt = time.perf_counter() - t0
        assert isinstance(rgb, np.ndarray) and rgb.shape == (1920, 1080, 3)
        times.append(dt)

    mean_s = sum(times) / len(times)
    assert mean_s <= 0.35, f"Mean 1080x1920 render time {mean_s:.4f} s/frame exceeds 0.35 s/frame"
    # Extrapolated 1,530-frame build must be strictly < 10 minutes (600 s).
    assert mean_s * 1530.0 < 600.0


# --- 5. Schema & dependency declarations ---


def test_schema_and_pyproject_declare_mlx_kerr_and_comparison_ring():
    look = LookSpec(kerr_raytracer="mlx", comparison_ring="ton618_neptune_true_scale")
    assert look.kerr_raytracer == "mlx"
    assert look.comparison_ring == "ton618_neptune_true_scale"
    with pytest.raises(Exception):
        LookSpec(kerr_raytracer="invalid_engine")  # type: ignore[arg-type]

    pyproject_text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert '"mlx' in pyproject_text, "pyproject.toml must declare mlx dependency"
