"""Tests for camera spline continuity and 3D-to-2D projection accuracy (<= 1.5 px)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from blender_kit.camera_rigs import CameraWaypoint, ContinuousOrbitRig
from tests.blender_env import require_blender_ok


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_camera_rig_smooth_continuity_and_target_blend() -> None:
    rig = ContinuousOrbitRig(
        [
            CameraWaypoint(t_sec=0.0, dist=14.0, elev_deg=18.0, azim_deg=-35.0, target="sun"),
            CameraWaypoint(t_sec=7.0, dist=28.0, elev_deg=68.0, azim_deg=10.0, target="sun"),
            CameraWaypoint(t_sec=15.0, dist=58.0, elev_deg=82.0, azim_deg=45.0, target="galactic_center"),
            CameraWaypoint(t_sec=26.0, dist=92.0, elev_deg=54.0, azim_deg=80.0, target="galactic_center"),
        ]
    )

    lookup = {
        "sun": np.array([22.9, 0.0, 0.0]),
        "galactic_center": np.array([0.0, 0.0, 0.0]),
    }

    ts = np.linspace(0.0, 26.0, 131)
    positions = np.array([rig.evaluate(t, lookup)[0] for t in ts])
    targets = np.array([rig.evaluate(t, lookup)[1] for t in ts])

    # Every frame must move (no static camera stalls) and second-difference stays smooth.
    step_norms = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert np.all(step_norms > 1e-3), f"Camera stalled: min step {np.min(step_norms)}"

    accel = np.linalg.norm(np.diff(positions, n=2, axis=0), axis=1)
    assert np.max(accel) < 1.0, f"Unexpected camera jump: max second-diff {np.max(accel)}"

    # Target starts on sun and ends cleanly on galactic center.
    assert np.allclose(targets[0], lookup["sun"], atol=1e-6)
    assert np.allclose(targets[-1], lookup["galactic_center"], atol=1e-6)


def test_blender_3d_to_2d_projection_parity(tmp_path: Path) -> None:
    """Render 5 emissive markers in headless Blender and assert <= 1.5 px centroid parity."""
    png_path = tmp_path / "markers.png"
    anchors_path = tmp_path / "screen_anchors.json"
    script_path = tmp_path / "run_proj_check.py"

    script_path.write_text(
        f"""import sys
sys.path.insert(0, {str(REPO_ROOT)!r})

import bpy
from blender_kit.compat_53 import (
    configure_eevee_render,
    reset_scene,
    setup_observatory_world,
)
from blender_kit.materials import make_emissive_material
from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.project_2d import project_world_points, write_screen_anchors

scene = reset_scene()
configure_eevee_render(scene, width=1080, height=1920, samples=8)
setup_observatory_world(scene, bg_hex="#000000", strength=1.0)

# Distinct well-separated 3D marker coordinates spread across the 1080x1920 viewport.
markers = {{
    "center": (0.0, 0.0, 0.0),
    "upper_left": (-1.8, 0.5, 3.2),
    "upper_right": (1.9, -0.4, 2.8),
    "lower_left": (-1.6, -0.3, -3.1),
    "lower_right": (1.7, 0.6, -2.9),
}}
behind = ("behind_cam", (0.0, -22.0, 0.0))

mat = make_emissive_material("MarkerWhite", "#FFFFFF", strength=14.0)
for name, loc in markers.items():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.14, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)

cam = create_camera(scene, lens_mm=50.0)
apply_camera_pose(cam, (0.0, -14.0, 0.0), (0.0, 0.0, 0.0))

all_points = dict(markers)
all_points[behind[0]] = behind[1]
anchors = project_world_points(scene, cam, all_points)
write_screen_anchors({str(anchors_path)!r}, 1080, 1920, 30, [{{"frame": 0, "t_sec": 0.0, "t_yr": 0.0, "anchors": anchors}}])

scene.render.filepath = {str(png_path)!r}
bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, "Blender")
    assert png_path.exists()
    assert anchors_path.exists()

    payload = json.loads(anchors_path.read_text(encoding="utf-8"))
    anchors = payload["frames"][0]["anchors"]

    assert anchors["behind_cam"]["z_cam"] <= 0.0
    assert anchors["behind_cam"]["in_frame"] is False

    img = np.asarray(Image.open(png_path).convert("L"), dtype=np.float64)
    h, w = img.shape
    assert (w, h) == (1080, 1920)

    max_err_px = 0.0
    for name in ("center", "upper_left", "upper_right", "lower_left", "lower_right"):
        info = anchors[name]
        assert info["in_frame"] is True
        u_exp = float(info["u"])
        v_exp = float(info["v"])

        # Measure luminance-weighted centroid inside a 45x45 pixel patch around expected projection.
        x0 = max(0, int(round(u_exp)) - 22)
        x1 = min(w, int(round(u_exp)) + 23)
        y0 = max(0, int(round(v_exp)) - 22)
        y1 = min(h, int(round(v_exp)) + 23)
        patch = img[y0:y1, x0:x1]
        weights = np.clip(patch - 30.0, 0.0, None)
        total_w = float(np.sum(weights))
        assert total_w > 100.0, f"Marker '{name}' did not render visibly near ({u_exp}, {v_exp})"

        yy, xx = np.mgrid[y0:y1, x0:x1]
        u_meas = float(np.sum(xx * weights) / total_w)
        v_meas = float(np.sum(yy * weights) / total_w)
        err = float(np.hypot(u_meas - u_exp, v_meas - v_exp))
        max_err_px = max(max_err_px, err)
        assert err <= 1.5, (
            f"Marker '{name}' centroid ({u_meas:.2f}, {v_meas:.2f}) drifted {err:.2f} px "
            f"from projection ({u_exp:.2f}, {v_exp:.2f})"
        )

    assert max_err_px <= 1.5
