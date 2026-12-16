"""Phase 2 proposal C1: screen-adaptive Geometry-Nodes curves and fans."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

from blender_kit import curves_gn

REPO = Path(__file__).resolve().parents[1]


def test_radius_law_scales_with_distance_and_clamps() -> None:
    near = curves_gn.screen_adaptive_radius(10.0, 40.0)
    far = curves_gn.screen_adaptive_radius(100.0, 40.0)
    assert far > near > 0.0
    # Unclamped law: r = px * d * tan(fov/2) / (width/2)
    expect = 3.5 * 10.0 * math.tan(math.radians(20.0)) / 540.0
    assert abs(near - expect) < 1e-9
    assert curves_gn.screen_adaptive_radius(1e-9, 40.0) == 0.002  # r_min
    assert curves_gn.screen_adaptive_radius(1e9, 40.0) == 0.05  # r_max


def test_fan_area_matches_quarter_disc() -> None:
    angles = np.linspace(0.0, math.pi / 2.0, 181)
    pts = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles), np.zeros_like(angles)])
    area = curves_gn.fan_area((0.0, 0.0, 0.0), pts)
    assert abs(area - (math.pi * 100.0 / 4.0)) < 0.05


def test_dash_arcs_cover_the_fraction() -> None:
    arcs = curves_gn.dash_arcs(0.5, 48)
    total = sum(e - s for s, e in arcs)
    assert abs(total - math.pi) < 1e-9
    assert len(arcs) == 48


def test_blender_curve_fan_and_dashes(tmp_path: Path) -> None:
    script = tmp_path / "check_c1.py"
    out_txt = tmp_path / "c1.txt"
    script.write_text(
        f"""
import sys
sys.path.insert(0, {str(REPO)!r})
import numpy as np
import bpy
from blender_kit.compat_53 import reset_scene
from blender_kit import curves_gn

scene = reset_scene()
cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

t = np.linspace(0.0, 6.28, 40)
pts = np.column_stack([np.cos(t) * 5.0, np.sin(t) * 5.0, np.zeros_like(t)])
tube = curves_gn.build_curve_object("Trail", pts, camera_obj=cam, fov_x_deg=40.0)
assert any(m.type == "NODES" and m.node_group and m.node_group.name == "PF_ScreenAdaptiveRadius"
           for m in tube.modifiers), "GN radius modifier missing"
dg = bpy.context.evaluated_depsgraph_get()
mesh = tube.evaluated_get(dg).to_mesh()
tube_verts = len(mesh.vertices)

fan = curves_gn.build_swept_area_fan("Fan", (0.0, 0.0, 0.0), pts[:12])
fan_faces = len(fan.data.polygons)

dash = curves_gn.build_dashed_circle("Ref", 8.0)
dash_splines = len(dash.data.splines)

with open({str(out_txt)!r}, "w") as fh:
    fh.write(f"{{tube_verts}},{{fan_faces}},{{dash_splines}}")
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender C1 check failed:\n{proc.stdout}\n{proc.stderr}"
    tube_verts, fan_faces, dash_splines = (int(v) for v in out_txt.read_text().split(","))
    # 40 points x 8 profile segments: the evaluated tube must be a real mesh.
    assert tube_verts >= 40 * 8
    assert fan_faces == 11  # 12 path points -> 11 fan triangles
    assert dash_splines == 48
