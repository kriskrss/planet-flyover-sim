"""Phase 2 rig-v8 tests (Carbon W1.2: P0-1, P0-6, P1-2, P1-5, and 6A verbatim)."""

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from blender_kit.camera_rigs import (
    CameraWaypoint,
    ContinuousOrbitRig,
    compute_fov_xy,
    project_points_numpy,
    spherical_camera_basis,
)
from blender_kit.scene_runner import (
    _is_custom_bg_starfield,
    _starfield_enabled_for_package,
)
from blender_kit.starfield_sky import (
    BUILD_STARFIELD_CMD,
    STARFIELD_EXR_HEIGHT,
    STARFIELD_EXR_VERSION,
    STARFIELD_EXR_WIDTH,
    STARFIELD_MAG_LIMIT,
    build_hyg_starfield_array,
    equirect_uv_from_xyz,
    load_hyg_sky_stars,
    mag_to_linear_intensity,
    resolve_starfield_exr,
    splat_stars_equirect,
    starfield_meta_path,
)
from tests.blender_env import require_blender_ok

REPO = Path(__file__).resolve().parents[1]


def _run_blender_script(tmp_path: Path, name: str, code: str) -> dict:
    script = tmp_path / f"{name}.py"
    out_json = tmp_path / f"{name}.json"
    script.write_text(
        code.replace("__REPO__", repr(str(REPO))).replace("__OUT__", repr(str(out_json))),
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, name)
    return json.loads(out_json.read_text(encoding="utf-8"))


# ------------------------------------------------------------ 1. HYG 8K EXR sky


def test_equirect_mapping_cardinals_wrap_and_poles() -> None:
    dirs = np.array(
        [
            [1.0, 0.0, 0.0],    # +X -> u=0.50, v=0.50
            [0.0, 1.0, 0.0],    # +Y -> u=0.25, v=0.50
            [0.0, -1.0, 0.0],   # -Y -> u=0.75, v=0.50
            [-1.0, 0.0, 0.0],   # -X -> u=0.00, v=0.50 (seam wrap)
            [0.0, 0.0, 1.0],    # +Z -> v=1.00
            [0.0, 0.0, -1.0],   # -Z -> v=0.00
        ],
        dtype=np.float64,
    )
    u, v, lat = equirect_uv_from_xyz(dirs)
    assert u[0] == pytest.approx(0.50, abs=1e-9)
    assert u[1] == pytest.approx(0.25, abs=1e-9)
    assert u[2] == pytest.approx(0.75, abs=1e-9)
    assert u[3] == pytest.approx(0.00, abs=1e-9)
    assert v[:4] == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-9)
    assert v[4] == pytest.approx(1.0, abs=1e-9)
    assert v[5] == pytest.approx(0.0, abs=1e-9)
    assert lat[4] == pytest.approx(math.pi / 2.0, abs=1e-9)
    assert lat[5] == pytest.approx(-math.pi / 2.0, abs=1e-9)

    # Seam wrap test: star right on -X (u=0) must splat symmetrically across col 0 and col W-1
    seam_img = splat_stars_equirect(
        np.array([[-1.0, 0.0, 0.0]]),
        np.array([1.0]),
        np.array([0.0]),
        width=128,
        height=64,
    )
    assert np.all(np.isfinite(seam_img))
    mid_row = 32
    assert float(seam_img[mid_row, 0].sum()) > 0.1
    assert float(seam_img[mid_row, -1].sum()) > 0.1
    assert float(seam_img[mid_row, 0].sum()) == pytest.approx(
        float(seam_img[mid_row, -1].sum()), rel=0.05
    )

    # Near-pole test: star at dec=+89.5 deg stays finite and spreads smoothly in longitude
    dec_rad = math.radians(89.5)
    pole_img = splat_stars_equirect(
        np.array([[math.cos(dec_rad), 0.0, math.sin(dec_rad)]]),
        np.array([2.0]),
        np.array([0.6]),
        width=128,
        height=64,
    )
    assert np.all(np.isfinite(pole_img))
    assert float(pole_img[-1].max()) > 0.1
    # Horizontal spread near pole is much wider than at equator
    assert int(np.count_nonzero(pole_img[-1, :, 0] > 0.1 * pole_img[-1, :, 0].max())) > 10


def test_mag_to_linear_intensity_monotonic() -> None:
    mags = np.linspace(-1.5, STARFIELD_MAG_LIMIT, 40)
    peaks, sigmas = mag_to_linear_intensity(mags, mag_limit=STARFIELD_MAG_LIMIT)
    assert np.all(np.isfinite(peaks)) and np.all(peaks > 0.0)
    assert np.all(np.isfinite(sigmas)) and np.all(sigmas >= 0.45)
    # Brighter (smaller mag) -> strictly higher peak intensity and non-increasing sigma
    assert np.all(np.diff(peaks) < 0.0)
    assert np.all(np.diff(sigmas) <= 1e-12)


def test_psf_energy_peak_and_small_builder_determinism(tmp_path: Path) -> None:
    # Synthetic mini HYG CSV with Sol (must be excluded), a NaN row (must be excluded), and 3 stars
    mini_csv = tmp_path / "mini_hyg.csv.gz"
    rows = [
        "id,proper,mag,ci,x,y,z",
        "0,Sol,-26.7,0.65,0.0,0.0,0.0",
        "10,Sirius,-1.44,0.0,1.0,0.0,0.0",
        "20,Betelgeuse,0.45,1.85,0.0,1.0,0.0",
        "30,FaintStar,7.2,0.5,0.0,-1.0,0.0",
        "40,TooFaint,9.5,0.5,0.0,0.0,1.0",
        "50,BadNan,nan,0.5,1.0,1.0,0.0",
    ]
    with gzip.open(mini_csv, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    stars = load_hyg_sky_stars(mini_csv, mag_limit=STARFIELD_MAG_LIMIT)
    assert stars["hyg_id"].tolist() == [10, 20, 30]
    assert np.all(np.isfinite(stars["unit_xyz"]))
    assert np.allclose(np.linalg.norm(stars["unit_xyz"], axis=1), 1.0, atol=1e-12)

    img1, meta1 = build_hyg_starfield_array(mini_csv, width=256, height=128, mag_limit=STARFIELD_MAG_LIMIT)
    img2, meta2 = build_hyg_starfield_array(mini_csv, width=256, height=128, mag_limit=STARFIELD_MAG_LIMIT)
    assert np.array_equal(img1, img2)
    assert meta1 == meta2
    assert meta1["star_count"] == 3
    assert img1.shape == (128, 256, 3) and img1.dtype == np.float32

    # PSF energy and peak sanity on a single centered star at (u=0.5, v=0.5)
    single = splat_stars_equirect(
        np.array([[1.0, 0.0, 0.0]]),
        np.array([2.0]),
        np.array([0.65]),
        width=256,
        height=128,
        mag_limit=STARFIELD_MAG_LIMIT,
    )
    peak_expected, _ = mag_to_linear_intensity(np.array([2.0]), mag_limit=STARFIELD_MAG_LIMIT, height=128)
    # Max channel peak should be proportional to expected peak * max(rgb) (within sub-texel factor)
    assert float(single.max()) > 0.25 * float(peak_expected[0])
    assert float(single.max()) <= 1.05 * float(peak_expected[0])
    assert float(single.sum()) > float(single.max())  # energy distributed over >1 pixel PSF


def test_resolve_starfield_exr_fail_loud_missing_and_stale(tmp_path: Path) -> None:
    missing = tmp_path / "starfield_hyg_8k.exr"
    with pytest.raises(FileNotFoundError) as exc_info:
        resolve_starfield_exr(missing)
    assert BUILD_STARFIELD_CMD in str(exc_info.value)

    # Create dummy EXR + stale sidecar (wrong version)
    hyg_dummy = tmp_path / "hyg_v44.csv.gz"
    hyg_dummy.write_bytes(b"hyg-v44-dummy")
    missing.write_bytes(b"exr-bytes")
    meta_p = starfield_meta_path(missing)
    meta_p.write_text(
        json.dumps(
            {
                "version": STARFIELD_EXR_VERSION + 99,
                "width": STARFIELD_EXR_WIDTH,
                "height": STARFIELD_EXR_HEIGHT,
                "mag_limit": STARFIELD_MAG_LIMIT,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Stale HYG starfield EXR"):
        resolve_starfield_exr(missing, hyg_path=hyg_dummy)

    # Stale HYG sha256 mismatch
    meta_p.write_text(
        json.dumps(
            {
                "version": STARFIELD_EXR_VERSION,
                "width": STARFIELD_EXR_WIDTH,
                "height": STARFIELD_EXR_HEIGHT,
                "mag_limit": STARFIELD_MAG_LIMIT,
                "hyg_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SHA-256 changed"):
        resolve_starfield_exr(missing, hyg_path=hyg_dummy)

    # No sidecar + EXR older than HYG catalogue
    meta_p.unlink()
    os.utime(missing, (1000, 1000))
    os.utime(hyg_dummy, (2000, 2000))
    with pytest.raises(RuntimeError, match="older than"):
        resolve_starfield_exr(missing, hyg_path=hyg_dummy)

    # Fresh EXR passes
    os.utime(missing, (3000, 3000))
    assert resolve_starfield_exr(missing, hyg_path=hyg_dummy) == missing


def test_custom_star_field_6d_detection_and_starfield_gate(tmp_path: Path) -> None:
    # 1. Custom 3D galactocentric slice (same-stars-every-night-recut-v6): radii != 900
    custom_npz = tmp_path / "bg_custom.npz"
    np.savez(custom_npz, scene_xyz=np.array([[10.0, 2.0, 0.5], [-18.0, 4.0, -1.0]], dtype=np.float32))
    pkg_sf6d = {"actors": [{"id": "stars", "kind": "star_field_6d"}]}
    assert _is_custom_bg_starfield(pkg_sf6d, custom_npz) is True

    # 2. Default far-sphere slice (R=900) even with star_field_6d actor (voyager max_bg_stars: 0)
    r900_npz = tmp_path / "bg_r900.npz"
    np.savez(r900_npz, scene_xyz=np.array([[900.0, 0.0, 0.0], [0.0, -900.0, 0.0]], dtype=np.float32))
    assert _is_custom_bg_starfield(pkg_sf6d, r900_npz) is False

    # 3. Non-star_field_6d film (e.g. re-baked over stale out/bg_stars_hyg.npz) uses EXR sky
    pkg_other = {
        "actors": [{"id": "planets", "kind": "ephemeris_bodies"}],
        "lighting": {"bg_stars_source": "star_field_6d"},
    }
    assert _is_custom_bg_starfield(pkg_other, custom_npz) is False

    # 4. Starfield gate respects look.starfield=false and matte_grey potential sheets
    assert _starfield_enabled_for_package({"actors": []}, {"starfield": True}) is True
    assert _starfield_enabled_for_package({"actors": []}, {"starfield": False}) is False
    assert _starfield_enabled_for_package(
        {"actors": [{"kind": "potential_sheet", "palette": "matte_grey"}]},
        {"starfield": True},
    ) is False
    assert _starfield_enabled_for_package(
        {"actors": [{"kind": "potential_sheet", "palette": "neon"}]},
        {"starfield": True},
    ) is True


def test_blender_world_starfield_nodes_and_starfield_false(tmp_path: Path) -> None:
    res = _run_blender_script(
        tmp_path,
        "world_starfield_nodes",
        """
import json, sys
from pathlib import Path
sys.path.insert(0, __REPO__)
import bpy
from blender_kit.compat_53 import PALETTE_HEX, reset_scene, setup_observatory_world
from blender_kit.scene_runner import _build_milky_way_band
from blender_kit.starfield_sky import resolve_starfield_exr

exr = resolve_starfield_exr()
scene = reset_scene()

# 1. With EXR starfield enabled
setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"], starfield_exr_path=exr)
wnt = scene.world.node_tree
env = wnt.nodes.get("HYG_Starfield_Env")
base = wnt.nodes.get("ObservatoryBaseSky")
add = wnt.nodes.get("ObservatorySkyAdd")
bg = wnt.nodes.get("Background")
mw = _build_milky_way_band(0.04, 12.0)
mw_mat = mw.data.materials[0]
mw_nodes = {n.name: n.type for n in mw_mat.node_tree.nodes}

on_info = {
    "has_env": env is not None and env.type == "TEX_ENVIRONMENT",
    "projection": env.projection if env else None,
    "colorspace": env.image.colorspace_settings.name if (env and env.image) else None,
    "has_base_sky": base is not None,
    "has_sky_add": add is not None and add.operation == "ADD",
    "bg_color_linked_from": bg.inputs["Color"].links[0].from_node.name if bg.inputs["Color"].is_linked else None,
    "mw_render_method": getattr(mw_mat, "surface_render_method", None),
    "mw_has_add_transparent": ("MilkyWayBandAdd" in mw_nodes and "MilkyWayBandTransparent" in mw_nodes),
}

# 2. With starfield=false (starfield_exr_path=None)
setup_observatory_world(scene, bg_hex="#05070B", starfield_exr_path=None)
wnt2 = scene.world.node_tree
bg2 = wnt2.nodes.get("Background")
off_info = {
    "has_env": wnt2.nodes.get("HYG_Starfield_Env") is not None,
    "bg_color_linked": bool(bg2.inputs["Color"].is_linked),
}

Path(__OUT__).write_text(json.dumps({"on": on_info, "off": off_info}, indent=2), encoding="utf-8")
""",
    )
    assert res["on"]["has_env"] is True
    assert res["on"]["projection"] == "EQUIRECTANGULAR"
    assert res["on"]["colorspace"] == "Linear Rec.709"
    assert res["on"]["has_base_sky"] is True
    assert res["on"]["has_sky_add"] is True
    assert res["on"]["bg_color_linked_from"] == "ObservatorySkyAdd"
    assert res["on"]["mw_render_method"] == "BLENDED"
    assert res["on"]["mw_has_add_transparent"] is True
    assert res["off"]["has_env"] is False
    assert res["off"]["bg_color_linked"] is False


# ------------------------------------------------------------ 2. Camera P0-6 & DOF


def test_evaluate_sequence_authored_roll_and_animated_fov_carbon_p06() -> None:
    """Carbon P0-6 acceptance: elev=20, orbit=90, roll -6->+6, fov 30->44, screen_uv=(0.35,0.42)."""
    rig = ContinuousOrbitRig(
        [
            CameraWaypoint(
                t_sec=0.0, dist=15.0, elev_deg=20.0, azim_deg=0.0,
                target="hero", screen_uv=(0.35, 0.42), fov_x_deg=30.0, roll_deg=-6.0,
            ),
            CameraWaypoint(
                t_sec=10.0, dist=25.0, elev_deg=20.0, azim_deg=90.0,
                target="hero", screen_uv=(0.35, 0.42), fov_x_deg=44.0, roll_deg=6.0,
            ),
        ],
        dist_interp="log",
        sensor_fit="HORIZONTAL",
        width=1080,
        height=1920,
    )
    ts = np.linspace(0.0, 10.0, 61)
    lookup = {"hero": np.array([1.2, -0.5, 0.3])}
    poses = rig.evaluate_sequence(ts, lookup)

    for t, (cam_pos, _aim, xr, yu, zb) in zip(ts, poses):
        _d, el, az = rig.evaluate_spherical(float(t))
        _xw, yw, _zw = spherical_camera_basis(el, az)
        measured_roll = math.degrees(math.atan2(float(np.dot(xr, yw)), float(np.dot(yu, yw))))
        expected_roll = rig.evaluate_roll_deg(float(t))
        assert abs(measured_roll - expected_roll) < 0.1

        fx_deg = rig.evaluate_fov_x_deg(float(t))
        fx, fy = compute_fov_xy(width=1080, height=1920, sensor_fit="HORIZONTAL", fov_x_deg=fx_deg)
        proj = project_points_numpy(lookup["hero"], cam_pos, xr, yu, zb, fx, fy, 1080, 1920)
        drift_px = math.hypot(
            float(proj["u"][0]) - 0.35 * 1080.0,
            float(proj["v"][0]) - 0.42 * 1920.0,
        )
        assert drift_px < 0.5

    _d, el_n, az_n = rig.evaluate_spherical(10.0)
    _xw_n, yw_n, _zw_n = spherical_camera_basis(el_n, az_n)
    final_roll = math.degrees(math.atan2(float(np.dot(poses[-1][2], yw_n)), float(np.dot(poses[-1][3], yw_n))))
    assert final_roll == pytest.approx(6.0, abs=0.1)


def test_evaluate_sequence_zero_roll_90deg_orbit_no_dutch_roll() -> None:
    rig = ContinuousOrbitRig(
        [
            CameraWaypoint(t_sec=0.0, dist=15.0, elev_deg=20.0, azim_deg=0.0, target="o"),
            CameraWaypoint(t_sec=10.0, dist=15.0, elev_deg=20.0, azim_deg=90.0, target="o"),
        ],
        width=1080,
        height=1920,
    )
    ts = np.linspace(0.0, 10.0, 61)
    poses = rig.evaluate_sequence(ts, {"o": np.zeros(3)})
    for t, (_cp, _aim, xr, yu, _zb) in zip(ts, poses):
        _d, el, az = rig.evaluate_spherical(float(t))
        _xw, yw, _zw = spherical_camera_basis(el, az)
        unintended_roll = abs(math.degrees(math.atan2(float(np.dot(xr, yw)), float(np.dot(yu, yw)))))
        assert unintended_roll < 0.2


def test_evaluate_sequence_polar_crossing_and_closed_loop_closure() -> None:
    # Over-the-pole continuity: no 180 deg up-vector flip
    rig_pole = ContinuousOrbitRig(
        [
            CameraWaypoint(t_sec=0.0, dist=20.0, elev_deg=70.0, azim_deg=0.0, target="o"),
            CameraWaypoint(t_sec=5.0, dist=20.0, elev_deg=90.0, azim_deg=90.0, target="o"),
            CameraWaypoint(t_sec=10.0, dist=20.0, elev_deg=70.0, azim_deg=180.0, target="o"),
        ],
        width=1080,
        height=1920,
    )
    poses_p = rig_pole.evaluate_sequence(np.linspace(0.0, 10.0, 101), {"o": np.zeros(3)})
    max_jump = max(
        math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(poses_p[i][3], poses_p[i + 1][3]))))))
        for i in range(len(poses_p) - 1)
    )
    assert max_jump < 20.0

    # Closed 360 deg loop with polar excursion + screen_uv closes seam cleanly
    rig_loop = ContinuousOrbitRig(
        [
            CameraWaypoint(t_sec=0.0, dist=15.0, elev_deg=20.0, azim_deg=0.0, target="o", screen_uv=(0.45, 0.55)),
            CameraWaypoint(t_sec=5.0, dist=15.0, elev_deg=85.0, azim_deg=180.0, target="o", screen_uv=(0.45, 0.55)),
            CameraWaypoint(t_sec=10.0, dist=15.0, elev_deg=20.0, azim_deg=360.0, target="o", screen_uv=(0.45, 0.55)),
        ],
        width=1080,
        height=1920,
    )
    poses_c = rig_loop.evaluate_sequence(np.linspace(0.0, 10.0, 101), {"o": np.zeros(3)})
    assert float(np.linalg.norm(poses_c[0][0] - poses_c[-1][0])) < 1e-6
    assert float(np.dot(poses_c[0][3], poses_c[-1][3])) == pytest.approx(1.0, abs=1e-9)


def test_blender_dof_focus_distance_tracks_target_only_when_enabled(tmp_path: Path) -> None:
    res = _run_blender_script(
        tmp_path,
        "dof_focus_check",
        """
import json, math, sys
from pathlib import Path
sys.path.insert(0, __REPO__)
import bpy
from blender_kit.compat_53 import reset_scene, update_scene_frame
from blender_kit.camera_rigs import apply_camera_pose, create_camera

scene = reset_scene()
cam_no_dof = create_camera(scene, name="CamNoDOF", fov_x_deg=34.0)
default_focus = float(cam_no_dof.data.dof.focus_distance)
apply_camera_pose(cam_no_dof, (0.0, -25.0, 3.0), (1.0, 2.0, -1.0))
no_dof_state = {
    "use_dof": bool(cam_no_dof.data.dof.use_dof),
    "focus_distance": float(cam_no_dof.data.dof.focus_distance),
    "unchanged": abs(float(cam_no_dof.data.dof.focus_distance) - default_focus) < 1e-6,
}

cam_dof = create_camera(scene, name="CamWithDOF", fov_x_deg=34.0)
cam_dof.data.dof.use_dof = True
cam_dof.data.dof.aperture_fstop = 2.8

p0, t0 = (0.0, -18.0, 4.0), (1.5, 0.5, -0.5)
pm, tm = (12.0, -30.0, 9.0), (-2.0, 1.0, 0.5)
d0_exp = math.dist(p0, t0)
dm_exp = math.dist(pm, tm)

apply_camera_pose(cam_dof, p0, t0)
cam_dof.data.dof.keyframe_insert("focus_distance", frame=0)
d0_imm = float(cam_dof.data.dof.focus_distance)

apply_camera_pose(cam_dof, pm, tm)
cam_dof.data.dof.keyframe_insert("focus_distance", frame=15)
dm_imm = float(cam_dof.data.dof.focus_distance)

# Verify scrub read-back at frame 0 and mid frame 15
update_scene_frame(scene, 0)
d0_read = float(cam_dof.data.dof.focus_distance)
update_scene_frame(scene, 15)
dm_read = float(cam_dof.data.dof.focus_distance)

Path(__OUT__).write_text(json.dumps({
    "no_dof": no_dof_state,
    "d0_exp": d0_exp, "d0_imm": d0_imm, "d0_read": d0_read,
    "dm_exp": dm_exp, "dm_imm": dm_imm, "dm_read": dm_read,
}, indent=2), encoding="utf-8")
""",
    )
    assert res["no_dof"]["use_dof"] is False
    assert res["no_dof"]["unchanged"] is True
    assert abs(res["d0_imm"] - res["d0_exp"]) < 1e-3
    assert abs(res["d0_read"] - res["d0_exp"]) < 1e-3
    assert abs(res["dm_imm"] - res["dm_exp"]) < 1e-3
    assert abs(res["dm_read"] - res["dm_exp"]) < 1e-3


# ------------------------------------------------------------ 3. Earth cloud specular mask


def test_blender_earth_cloud_specular_mask_topology(tmp_path: Path) -> None:
    res = _run_blender_script(
        tmp_path,
        "earth_cloud_specular_topology",
        """
import json, sys
from pathlib import Path
sys.path.insert(0, __REPO__)
from blender_kit.compat_53 import reset_scene
from blender_kit.materials import make_earth_hero_material, make_planet_pbr_material

reset_scene()

def inspect_earth(mat):
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    r_in = bsdf.inputs["Roughness"]
    r_from = r_in.links[0].from_node if r_in.is_linked else None
    mask = nt.nodes.get("EarthCloudRoughnessMask")
    surf = nt.nodes.get("EarthSurfaceRoughness")
    calpha = nt.nodes.get("EarthCloudAlpha")
    out = {
        "roughness_linked_from": r_from.name if r_from else None,
        "roughness_linked_type": r_from.type if r_from else None,
        "has_mask_node": mask is not None,
        "direct_unmasked_link": (r_from is not None and r_from.name == "EarthSurfaceRoughness"),
    }
    if mask is not None:
        out["mask_data_type"] = mask.data_type
        out["mask_b_value"] = round(float(mask.inputs[3].default_value), 6)
        out["mask_fac_from"] = mask.inputs[0].links[0].from_node.name if mask.inputs[0].is_linked else None
        out["mask_a_from"] = mask.inputs[2].links[0].from_node.name if mask.inputs[2].is_linked else None
    if calpha is not None:
        out["cloud_alpha_mult"] = round(float(calpha.inputs[1].default_value), 6)
    return out

hero = make_earth_hero_material()
pbr_clouds = make_planet_pbr_material("Earth", use_cloud_layer=True)
pbr_noclouds = make_planet_pbr_material("Earth", use_cloud_layer=False)

Path(__OUT__).write_text(json.dumps({
    "hero": inspect_earth(hero),
    "pbr_clouds": inspect_earth(pbr_clouds),
    "pbr_noclouds": inspect_earth(pbr_noclouds),
}, indent=2), encoding="utf-8")
""",
    )
    for key in ("hero", "pbr_clouds"):
        info = res[key]
        assert info["has_mask_node"] is True
        assert info["direct_unmasked_link"] is False
        assert info["roughness_linked_from"] == "EarthCloudRoughnessMask"
        assert info["mask_data_type"] == "FLOAT"
        assert info["mask_b_value"] == pytest.approx(0.95, abs=1e-6)
        assert info["mask_fac_from"] == "EarthCloudAlpha"
        assert info["mask_a_from"] == "EarthSurfaceRoughness"
        assert info["cloud_alpha_mult"] == pytest.approx(0.72, abs=1e-6)

    # Clouds off -> specular behavior unchanged (direct link from EarthSurfaceRoughness)
    assert res["pbr_noclouds"]["has_mask_node"] is False
    assert res["pbr_noclouds"]["direct_unmasked_link"] is True


# ------------------------------------------------------------ 4. Cross-dissolve linked-socket fix


def test_blender_key_rung_dissolve_topology_and_evaluation(tmp_path: Path) -> None:
    res = _run_blender_script(
        tmp_path,
        "dissolve_topology",
        """
import json, sys
from pathlib import Path
sys.path.insert(0, __REPO__)
import bpy
from blender_kit.compat_53 import reset_scene, update_scene_frame
from blender_kit.morphology import build_star_material
from blender_kit.scene_runner import _key_rung_dissolve

scene = reset_scene()

# 1. Linked Emission Strength material (exact failing case)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0)
obj = bpy.context.active_object
orig_mat = build_star_material(teff_k=5778.0, name="OrigStarMat", strength=1.2)
obj.data.materials.append(orig_mat)

# 2. Unwired material (no Surface or Volume link) -> must not crash
bpy.ops.mesh.primitive_cube_add(size=1.0)
empty_obj = bpy.context.active_object
empty_mat = bpy.data.materials.new("EmptyMat")
empty_mat.use_nodes = True
empty_mat.node_tree.nodes.clear()
empty_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
empty_obj.data.materials.append(empty_mat)

# 3. Volume-only material -> volume mix inserted cleanly
bpy.ops.mesh.primitive_cube_add(size=1.0)
vol_obj = bpy.context.active_object
vol_mat = bpy.data.materials.new("VolOnlyMat")
vol_mat.use_nodes = True
vnt = vol_mat.node_tree
vnt.nodes.clear()
vout = vnt.nodes.new("ShaderNodeOutputMaterial")
vscat = vnt.nodes.new("ShaderNodeVolumePrincipled")
vnt.links.new(vscat.outputs["Volume"], vout.inputs["Volume"])
vol_obj.data.materials.append(vol_mat)

_key_rung_dissolve([obj, empty_obj, vol_obj], [(1, 60)], fade_frames=18, n_frames=80)

dup = obj.data.materials[0]
nt = dup.node_tree
alpha_n = nt.nodes.get("pf_dissolve_alpha")
out_n = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
mix_n = out_n.inputs["Surface"].links[0].from_node if out_n.inputs["Surface"].is_linked else None
in1_from = mix_n.inputs[1].links[0].from_node if (mix_n and mix_n.inputs[1].is_linked) else None
in2_from = mix_n.inputs[2].links[0].from_node if (mix_n and mix_n.inputs[2].is_linked) else None
fac_from = mix_n.inputs["Fac"].links[0].from_node if (mix_n and mix_n.inputs["Fac"].is_linked) else None

# Evaluate keyframed Value across frames 0, 1, 9 (mid), 18 (full)
evals = {}
for f in (0, 1, 9, 18):
    update_scene_frame(scene, f)
    evals[str(f)] = round(float(alpha_n.outputs[0].default_value), 6)

vdup = vol_obj.data.materials[0]
vnt2 = vdup.node_tree
vout2 = next(n for n in vnt2.nodes if n.type == "OUTPUT_MATERIAL")
vmix = vout2.inputs["Volume"].links[0].from_node if vout2.inputs["Volume"].is_linked else None

Path(__OUT__).write_text(json.dumps({
    "duplicated": dup.name != orig_mat.name,
    "orig_untouched": orig_mat.node_tree.nodes.get("pf_dissolve_alpha") is None,
    "render_method": getattr(dup, "surface_render_method", None),
    "overlap": getattr(dup, "use_transparency_overlap", None),
    "has_alpha_value": alpha_n is not None and alpha_n.type == "VALUE",
    "has_action": bool(nt.animation_data and nt.animation_data.action),
    "upstream_mix": mix_n is not None and mix_n.type == "MIX_SHADER",
    "in1_transparent": in1_from is not None and in1_from.type == "BSDF_TRANSPARENT",
    "in2_original_emission": in2_from is not None and in2_from.type == "EMISSION",
    "fac_from_alpha": fac_from is not None and fac_from.name == "pf_dissolve_alpha",
    "evals": evals,
    "empty_has_alpha": empty_obj.data.materials[0].node_tree.nodes.get("pf_dissolve_alpha") is not None,
    "vol_upstream_mix": vmix is not None and vmix.type == "MIX_SHADER" and vmix.name == "pf_dissolve_volume_mix",
}, indent=2), encoding="utf-8")
""",
    )
    assert res["duplicated"] is True
    assert res["orig_untouched"] is True
    assert res["render_method"] == "BLENDED"
    assert res["overlap"] is False
    assert res["has_alpha_value"] is True
    assert res["has_action"] is True
    assert res["upstream_mix"] is True
    assert res["in1_transparent"] is True
    assert res["in2_original_emission"] is True
    assert res["fac_from_alpha"] is True
    assert res["evals"]["0"] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < res["evals"]["1"] < 0.02
    assert res["evals"]["9"] == pytest.approx(0.5, abs=1e-6)
    assert res["evals"]["18"] == pytest.approx(1.0, abs=1e-6)
    assert res["empty_has_alpha"] is False
    assert res["vol_upstream_mix"] is True


# ------------------------------------------------------------ 5. 6A verbatim check


_VERBATIM_6A = """### 6A. Stop Doing Immediately (Process & Design Anti-Patterns)
1. **STOP building silent 5-card textbox reels as the default rig workflow.** All 12 Dec 19 v7 proofs still burned 4.6 hours rendering `five_cards_v1` rounded-rect panels that spoil the answer on frame 0—directly opposite to Dec 22's winning narrated format.
2. **STOP fighting Mach banding with `±6 LSB` full-sky grain + `CRF 15 slow`.** It bloats files to `80–111 MB`, contaminates V1 occupancy, slows encoding 3×, and gets completely wiped out whenever `master.mp4 > 80 MB` triggers `CRF 23` `ig.mp4` re-encoding. Use adaptive gradient-only dither (`±1.5 LSB`) or 10-bit masters.
3. **STOP masking bad 3D renders with HUD cards or occupancy hacks.** `ton618/spec.yaml:138-140` literally moved Card 2 earlier (`u=0.20`) *"so the card covers any remaining dark frames"*; `venus` dimmed its defining 5-petal chord web to `alpha: 0.02` (making it nearly invisible!) just to stay inside V4 halo bounds. Fix the 3D shot/shader, never game the gate.
4. **STOP rendering photoreal black holes, nebulae, or planetary catastrophes with EEVEE translucent UV spheres, `POLY` sticks, and realized icosphere confetti.** Use either real ray-marched Kerr (`mlx`) / OpenVDB Volumes (Cycles Metal) OR let Muse video generation own organic/surface shots and composite rig counters on top.
5. **STOP chasing 6-hour full-rebuild calibration loops on `fill_frac` / `zoom_ratio` without locking `camera_rigs.py` and fixing preview speed first.**"""


def test_6a_verbatim_in_verification_and_rubric() -> None:
    for rel in ("SIMULATION-VERIFICATION.md", "SIMULATION-RUBRIC.md"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert _VERBATIM_6A in text, f"Verbatim 6A block missing or drifted in {rel}"
