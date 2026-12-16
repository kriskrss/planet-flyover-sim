"""Phase 1 Proposal C4 tests: log-distance, screen_uv offset, portrait FOV, and gimbal-safe poles."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from blender_kit.camera_rigs import (
    CameraWaypoint,
    ContinuousOrbitRig,
    compute_fov_xy,
    parallel_transport_up,
    project_points_numpy,
    spherical_camera_basis,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_log_distance_pchip_expands_exponentially() -> None:
    wps = [
        CameraWaypoint(t_sec=0.0, dist=3.1, elev_deg=25.0, azim_deg=-60.0, target="o"),
        CameraWaypoint(t_sec=10.0, dist=278.0, elev_deg=25.0, azim_deg=-60.0, target="o"),
    ]
    rig_lin = ContinuousOrbitRig(wps, dist_interp="linear")
    rig_log = ContinuousOrbitRig(wps, dist_interp="log")

    d_lin_mid, _, _ = rig_lin.evaluate_spherical(5.0)
    d_log_mid, _, _ = rig_log.evaluate_spherical(5.0)
    # Linear midpoint is ~140.5; log midpoint is exact geometric mean sqrt(3.1 * 278.0) ~ 29.36
    assert d_lin_mid == pytest.approx(140.55, rel=0.02)
    assert d_log_mid == pytest.approx(math.sqrt(3.1 * 278.0), rel=1e-4)

    # Constant fractional expansion rate per second across log spline
    ts = np.linspace(0.0, 10.0, 21)
    dists = np.array([rig_log.evaluate_spherical(float(t))[0] for t in ts])
    ratios = dists[1:] / dists[:-1]
    assert np.allclose(ratios, ratios[0], rtol=1e-4)


def test_gimbal_safe_polar_zenith_and_parallel_transport() -> None:
    # Exact +90 and -90 elevation must remain strictly finite and orthonormal
    for elev in (90.0, -90.0):
        for az in (-90.0, 0.0, 45.0):
            xr, yu, zb = spherical_camera_basis(elev, az)
            assert np.all(np.isfinite(xr)) and np.all(np.isfinite(yu)) and np.all(np.isfinite(zb))
            assert np.linalg.norm(xr) == pytest.approx(1.0, abs=1e-9)
            assert np.linalg.norm(yu) == pytest.approx(1.0, abs=1e-9)
            assert abs(float(np.dot(xr, yu))) < 1e-9
            assert abs(float(np.dot(yu, zb))) < 1e-9

    # Crossing through exact +90 deg elevation with parallel transport keeps up-vector smooth
    up = np.array([0.0, 1.0, 0.0])
    f_prev = np.array([0.0, 0.05, -0.99875])
    f_prev /= np.linalg.norm(f_prev)
    for dy in (0.0, -0.05, -0.10):
        f_cur = np.array([0.0, dy, -1.0])
        f_cur /= np.linalg.norm(f_cur)
        up = parallel_transport_up(f_prev, f_cur, up)
        assert float(np.dot(up, np.array([0.0, 1.0, 0.0]))) > 0.98
        f_prev = f_cur


def test_screen_uv_and_portrait_fov_blender_parity(tmp_path: Path) -> None:
    """Verify NumPy projection, screen_uv framing offset, portrait horizontal FOV, and r_px parity."""
    out_json = tmp_path / "c4_parity.json"
    script_path = tmp_path / "check_c4_blender.py"

    rig = ContinuousOrbitRig(
        [
            CameraWaypoint(t_sec=0.0, dist=20.0, elev_deg=25.0, azim_deg=-90.0, target="hero", screen_uv=(0.38, 0.56)),
            CameraWaypoint(t_sec=4.0, dist=20.0, elev_deg=90.0, azim_deg=-90.0, target="hero", screen_uv=(0.50, 0.62)),
        ],
        dist_interp="log",
        sensor_fit="HORIZONTAL",
        fov_x_deg=54.0,
        width=1080,
        height=1920,
    )
    fov_x, fov_y = compute_fov_xy(width=1080, height=1920, sensor_fit="HORIZONTAL", fov_x_deg=54.0)
    assert math.degrees(fov_x) == pytest.approx(54.0, abs=1e-6)

    lookup = {"hero": np.array([3.0, -1.0, 0.5])}
    cam_p0, aim_p0, xr0, yu0, zb0 = rig.evaluate_full(0.0, lookup)
    cam_p1, aim_p1, xr1, yu1, zb1 = rig.evaluate_full(4.0, lookup)

    proj0_np = project_points_numpy(lookup["hero"], cam_p0, xr0, yu0, zb0, fov_x, fov_y, 1080, 1920)
    proj1_np = project_points_numpy(lookup["hero"], cam_p1, xr1, yu1, zb1, fov_x, fov_y, 1080, 1920)

    # Tracked hero target must land right on declared screen_uv (0.38, 0.56) and (0.50, 0.62)
    assert float(proj0_np["u"][0]) == pytest.approx(0.38 * 1080.0, abs=0.5)
    assert float(proj0_np["v"][0]) == pytest.approx(0.56 * 1920.0, abs=0.5)
    assert float(proj1_np["u"][0]) == pytest.approx(0.50 * 1080.0, abs=0.5)
    assert float(proj1_np["v"][0]) == pytest.approx(0.62 * 1920.0, abs=0.5)

    script_path.write_text(
        f"""import json, sys
sys.path.insert(0, {str(REPO_ROOT)!r})

from blender_kit.compat_53 import configure_eevee_render, reset_scene
from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.project_2d import project_world_points

scene = reset_scene()
configure_eevee_render(scene, width=1080, height=1920, samples=4)
cam = create_camera(scene, sensor_fit="HORIZONTAL", fov_x_deg=54.0)
assert cam.data.sensor_fit == "HORIZONTAL"

apply_camera_pose(cam, {cam_p0.tolist()!r}, {aim_p0.tolist()!r}, up_vec={yu0.tolist()!r})
a0 = project_world_points(scene, cam, {{"hero": [3.0, -1.0, 0.5]}}, radii_world={{"hero": 1.2}})

apply_camera_pose(cam, {cam_p1.tolist()!r}, {aim_p1.tolist()!r}, up_vec={yu1.tolist()!r})
a1 = project_world_points(scene, cam, {{"hero": [3.0, -1.0, 0.5]}}, radii_world={{"hero": 1.2}})

with open({str(out_json)!r}, "w") as fh:
    json.dump({{"angle_x": float(cam.data.angle_x), "a0": a0, "a1": a1}}, fh)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender C4 check failed:\n{proc.stdout}\n{proc.stderr}"
    res = json.loads(out_json.read_text(encoding="utf-8"))

    assert math.degrees(res["angle_x"]) == pytest.approx(54.0, abs=0.01)
    assert abs(res["a0"]["hero"]["u"] - float(proj0_np["u"][0])) < 0.5
    assert abs(res["a0"]["hero"]["v"] - float(proj0_np["v"][0])) < 0.5
    assert abs(res["a1"]["hero"]["u"] - float(proj1_np["u"][0])) < 0.5
    assert abs(res["a1"]["hero"]["v"] - float(proj1_np["v"][0])) < 0.5
    assert res["a0"]["hero"]["r_px"] > 20.0
