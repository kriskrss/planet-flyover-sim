"""Phase 1 Proposal C3 tests: multi-well UV warp, analytic normals, and unified sheet shaders."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from blender_kit.sheet_mesh import build_uniform_sheet_grid, uv_warp_multi_well
from tests.blender_env import require_blender_ok
from sim_core.gravity_sheet import resolve_wells_at_frame

REPO_ROOT = Path(__file__).resolve().parent.parent


def _quad_signed_areas(xy: np.ndarray, faces: list[tuple[int, int, int, int]]) -> np.ndarray:
    f_arr = np.asarray(faces, dtype=np.int32)
    p0 = xy[f_arr[:, 0]]
    p1 = xy[f_arr[:, 1]]
    p2 = xy[f_arr[:, 2]]
    p3 = xy[f_arr[:, 3]]
    a1 = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    a2 = 0.5 * ((p2[:, 0] - p0[:, 0]) * (p3[:, 1] - p0[:, 1]) - (p2[:, 1] - p0[:, 1]) * (p3[:, 0] - p0[:, 0]))
    return a1 + a2


def test_uv_warp_multi_well_three_bodies_and_ladder() -> None:
    res = 256
    uv, faces = build_uniform_sheet_grid(res)

    # 3-body scene: Earth + Sirius A + narrow Sirius B (eps = 0.50)
    wells_3 = [
        {"x": -18.0, "y": 0.0, "W": 1.2, "eps": 1.15, "r_cut": 8.0},
        {"x": 0.0, "y": 0.0, "W": 9.8, "eps": 1.20, "r_cut": 24.0},
        {"x": 16.0, "y": 0.0, "W": 5.8, "eps": 0.50, "r_cut": 10.0},
    ]
    xy_3 = uv_warp_multi_well(uv, center_xy=(0.0, 0.0), half_extent=45.0, wells=wells_3)
    areas_3 = _quad_signed_areas(xy_3, faces)
    assert np.all(areas_3 > 0.0), f"Inverted quads detected: min area {np.min(areas_3)}"

    for w in wells_3:
        d = np.hypot(xy_3[:, 0] - w["x"], xy_3[:, 1] - w["y"])
        count = int(np.sum(d <= 2.0 * w["eps"]))
        assert count >= 24, f"Well at ({w['x']}, {w['y']}) has only {count} vertices inside 2*eps"

    # 12-rung ladder spread across 130 units
    wells_ladder = [
        {"x": -40.0 + i * 8.0, "y": 0.0, "W": 4.0 + i * 0.5, "eps": 0.8 + 0.1 * (i % 3), "r_cut": 6.0}
        for i in range(12)
    ]
    xy_l = uv_warp_multi_well(uv, center_xy=(4.0, 0.0), half_extent=95.0, wells=wells_ladder)
    areas_l = _quad_signed_areas(xy_l, faces)
    assert np.all(areas_l > 0.0), f"Inverted quads on ladder: min area {np.min(areas_l)}"
    for w in wells_ladder:
        d = np.hypot(xy_l[:, 0] - w["x"], xy_l[:, 1] - w["y"])
        count = int(np.sum(d <= 2.0 * w["eps"]))
        assert count >= 24, f"Ladder well at x={w['x']} has only {count} vertices inside 2*eps"


def test_resolve_wells_at_frame_time_varying() -> None:
    wells_spec = [
        {"x": [0.0, 1.0, 2.0], "y": 0.0, "W": [4.0, 6.0, 8.0], "eps": [0.5, 0.75, 1.0], "r_cut": 12.0}
    ]
    w0 = resolve_wells_at_frame(wells_spec, 0)
    w2 = resolve_wells_at_frame(wells_spec, 2)
    assert w0[0] == {"x": 0.0, "y": 0.0, "W": 4.0, "eps": 0.5, "r_cut": 12.0}
    assert w2[0] == {"x": 2.0, "y": 0.0, "W": 8.0, "eps": 1.0, "r_cut": 12.0}


def test_blender_unified_matte_and_neon_sheets(tmp_path: Path) -> None:
    """Verify single unified sheet mesh (0 wireframe modifiers) in both matte_grey and neon palettes."""
    matte_png = tmp_path / "sheet_matte.png"
    neon_png = tmp_path / "sheet_neon.png"
    script_path = tmp_path / "check_c3_blender.py"
    script_path.write_text(
        f"""import sys
sys.path.insert(0, {str(REPO_ROOT)!r})

import bpy
from blender_kit.compat_53 import configure_eevee_render, reset_scene, setup_observatory_world
from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.materials import make_silicone_sheet_material
from blender_kit.sheet_mesh import create_sheet_object, update_sheet

wells = [
    {{"x": -6.0, "y": 0.0, "W": 3.0, "eps": 0.9, "r_cut": 12.0}},
    {{"x": 6.0, "y": 0.0, "W": 8.4, "eps": 0.6, "r_cut": 16.0}},
]

for palette, out_path in (("matte_grey", {str(matte_png)!r}), ("neon", {str(neon_png)!r})):
    scene = reset_scene()
    configure_eevee_render(scene, width=360, height=640, samples=4)
    setup_observatory_world(scene, bg_hex="#010103" if palette == "neon" else "#080A0E")

    mat = make_silicone_sheet_material(
        base_hex="#060714" if palette == "neon" else "#5A5E66",
        grid_lines=True,
        contour_lines=True,
        palette=palette,
        half_extent=30.0,
    )
    obj, uv = create_sheet_object("GravitySheet", 192, mat, uniform=True)
    assert len(obj.modifiers) == 0, "Expected zero WIREFRAME modifiers on unified sheet"
    update_sheet(obj, uv, center_xy=(0.0, 0.0), half_extent=30.0, wells=wells, throat=None, multi_well=True)

    # Confirm deep -14.0 well reaches below -6.0 contour threshold
    min_z = min(v.co.z for v in obj.data.vertices)
    assert min_z < -10.0, f"Expected deep throat < -10, got {{min_z}}"

    key_data = bpy.data.lights.new("Key", type="AREA")
    key_data.energy = 12000.0
    key_data.size = 30.0
    key_obj = bpy.data.objects.new("Key", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.location = (8.0, -14.0, 22.0)

    cam = create_camera(scene, lens_mm=30.0)
    apply_camera_pose(cam, (0.0, -24.0, 14.0), (0.0, 0.0, -2.5))
    scene.render.filepath = out_path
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
    require_blender_ok(proc, "Blender C3 check")
    for p in (matte_png, neon_png):
        assert p.exists()
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        assert float(np.std(arr)) > 8.0, f"Rendered {p.name} appears blank"
