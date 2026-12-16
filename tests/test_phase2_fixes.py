"""Tests for Phase 2 fixes: extra_bodies, binaries, Gate B0 v2, and C1 Geometry Nodes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from sim_core.bake import bake_film
from sim_core.catalogues import BinaryStarCatalogue
from verify.verify_visibility import verify_visibility


def test_nbody_extra_bodies_and_star_binaries_bake(tmp_path: Path) -> None:
    spec_dict = {
        "schema_version": 2,
        "slug": "test-extra-binaries",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 2025.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.25, "label": "ORBIT CLOCK"},
                {"t_sec": 1.0, "rate_yr_per_sec": 0.25, "label": "ORBIT CLOCK"},
            ],
        },
        "actors": [
            {
                "id": "nb",
                "kind": "nbody_group",
                "bodies": ["Sun", "Earth"],
                "kernel": "de421",
                "epoch_jd": 2461200.5,
                "extra_bodies": [
                    {"name": "Kamo'oalewa", "catalogue": "sbdb", "query": "469219 Kamo'oalewa"},
                    {"name": "Io", "catalogue": "satellite", "query": "Io", "parent": "Jupiter"},
                    {
                        "name": "TestProbe",
                        "pos_au": [1.5, 0.0, 0.0],
                        "vel_au_yr": [0.0, 5.1, 0.0],
                        "mass_msun": 1e-20,
                    },
                ],
            },
            {
                "id": "stars",
                "kind": "star_field_6d",
                "tracked_stars": [],
                "max_bg_stars": 0,
                "source": "gaia_dr3",
                "binaries": ["Alpha Centauri", "Sirius"],
            },
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "earth"},
                {"t_sec": 1.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "earth"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    bake_film(spec_path, out_dir)

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        names = [str(n) for n in tr["actor_nb_names"]]
        assert names == ["Sun", "Earth", "Kamo'oalewa", "Io", "TestProbe"]
        assert tr["actor_nb_scene_xyz"].shape == (24, 5, 3)
        assert tr["actor_nb_pos_au"].shape == (24, 5, 3)
        # Kamo'oalewa stays near ~0.9-1.1 AU from the Sun
        kamo_r = np.linalg.norm(tr["actor_nb_pos_au"][:, 2, :], axis=1)
        assert np.all((kamo_r > 0.7) & (kamo_r < 1.3))
        # Binary star pairs emitted and match BinaryStarCatalogue separation
        assert "actor_stars_binary_alpha_centauri_scene_xyz" in tr.files
        assert "actor_stars_binary_sirius_scene_xyz" in tr.files
        rel_ac = tr["actor_stars_binary_alpha_centauri_rel_au"]
        expected_ac = BinaryStarCatalogue().relative_orbit_au("Alpha Centauri", tr["t_yr"] - tr["t_yr"][0])
        np.testing.assert_allclose(rel_ac, expected_ac, atol=1e-12)

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    ids = [a["id"] for a in pkg["actors"]]
    assert "stars_binary_alpha_centauri" in ids
    assert "stars_binary_sirius" in ids


def test_gate_b0_checks_v2_composable_spec_with_potential_sheet(tmp_path: Path) -> None:
    def _run_case(palette: str, wells: list[dict], subdir: str):
        spec_dict = {
            "schema_version": 2,
            "slug": f"test-v2-b0-{palette.replace('_', '-')}",
            "template": "composable",
            "mode": "silent_sim",
            "duration_sec": 1.0,
            "fps": 24,
            "resolution": [1080, 1920],
            "timeline": {
                "kind": "calendar_utc",
                "start_yr": 2025.0,
                "start_utc": "2025-01-01T00:00:00",
                "end_utc": "2025-06-01T00:00:00",
                "label": "2025 SKY",
            },
            "actors": [
                {
                    "id": "sol",
                    "kind": "ephemeris_bodies",
                    "bodies": ["Sun", "Earth"],
                    "kernel": "de421",
                    "radii_units": {"Sun": 0.6, "Earth": 0.3},
                },
                {
                    "id": "sheet",
                    "kind": "potential_sheet",
                    "palette": palette,
                    "grid_res": 96,
                    "half_extent_units": 20.0,
                    "wells": wells,
                },
            ],
            "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
            "camera": {
                "rig": "continuous_orbit_pullback",
                "keyframes": [
                    {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "earth"},
                    {"t_sec": 1.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "earth"},
                ],
            },
            "hud": {"mode": "minimal_readout"},
        }
        cdir = tmp_path / subdir
        cdir.mkdir(parents=True, exist_ok=True)
        spec_path = cdir / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
        out_dir = cdir / "out"
        bake_film(spec_path, out_dir)
        return verify_visibility(out_dir, spec_path)

    # Clear matte sheet well -> Gate B0 checks frames > 0 and sheet occlusion = True
    res_matte = _run_case(
        "matte_grey",
        [{"name": "Sun", "x": 0.0, "y": 0.0, "W": 2.5, "eps": 1.0, "r_cut": 8.0}],
        "matte_ok",
    )
    assert res_matte.passed, res_matte.errors
    assert res_matte.metrics["frames_checked"] > 0
    assert res_matte.metrics["sheet_occlusion_tested"] is True

    # Neon wireframe sheet -> Gate B0 checks frames > 0 and skips surface occlusion
    res_neon = _run_case(
        "neon",
        [{"name": "Sun", "x": 0.0, "y": 0.0, "W": 2.5, "eps": 1.0, "r_cut": 8.0}],
        "neon_ok",
    )
    assert res_neon.passed, res_neon.errors
    assert res_neon.metrics["frames_checked"] > 0
    assert res_neon.metrics["sheet_occlusion_tested"] is False


def test_c1_gn_evaluated_world_radii_taper_dashed_polygons_and_primitives(tmp_path: Path) -> None:
    import subprocess
    from blender_kit import curves_gn

    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "check_c1_real.py"
    out_txt = tmp_path / "c1_real.txt"
    script.write_text(
        f"""
import math, sys
sys.path.insert(0, {str(repo)!r})
import numpy as np
import bpy
from blender_kit.compat_53 import reset_scene
from blender_kit import curves_gn

scene = reset_scene()
cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
cam.location = (0.0, 0.0, 20.0)
scene.collection.objects.link(cam)
scene.camera = cam

pts = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
# Curve A at origin (distance 20) with target_px=3.5
c_a = curves_gn.build_curve_object(
    "TrailA", pts, camera_obj=cam, fov_x_deg=40.0, width_px=1080.0, target_px=3.5, r_min=0.002, r_max=0.05
)
# Curve B translated to z=10 (distance 10) with target_px=7.0 and taper=0.25
c_b = curves_gn.build_curve_object(
    "TrailB", pts, camera_obj=cam, fov_x_deg=40.0, width_px=1080.0, target_px=7.0, r_min=0.002, r_max=0.5, taper_tail_ratio=0.25
)
c_b.location = (0.0, 0.0, 10.0)
curves_gn.update_curve_points(c_a, np.array([[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))

dash = curves_gn.build_dashed_circle("Dash", 4.0, camera_obj=cam, fov_x_deg=40.0)
arrow = curves_gn.build_arrowhead("Arrow", origin=(0, 0, 0), direction=(1, 0, 0), length=1.5)
strut = curves_gn.build_connector_strut("Strut", (0, 0, 0), (1, 1, 0), camera_obj=cam)
slope = curves_gn.build_slope_tangent("Slope", (0, 0, 0), (1, 0.5, 0), half_length=1.0, camera_obj=cam)

dg = bpy.context.evaluated_depsgraph_get()
me_a = c_a.evaluated_get(dg).to_mesh()
me_b = c_b.evaluated_get(dg).to_mesh()
me_dash = dash.evaluated_get(dg).to_mesh()
me_strut = strut.evaluated_get(dg).to_mesh()
me_slope = slope.evaluated_get(dg).to_mesh()

r_a = max(abs(v.co.y) for v in me_a.vertices)
r_b_head = max(abs(v.co.y) for v in me_b.vertices if v.co.x > 0.0)
r_b_tail = max(abs(v.co.y) for v in me_b.vertices if v.co.x < 0.0)
tf_vals = [d.value for d in me_b.attributes["trail_factor"].data]

with open({str(out_txt)!r}, "w") as fh:
    fh.write(",".join([
        f"{{r_a:.6f}}",
        f"{{r_b_head:.6f}}",
        f"{{r_b_tail:.6f}}",
        f"{{min(tf_vals):.4f}}",
        f"{{max(tf_vals):.4f}}",
        str(len(me_dash.polygons)),
        str(len(arrow.data.polygons)),
        str(len(me_strut.polygons)),
        str(len(me_slope.polygons)),
    ]))
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender C1 check failed:\n{proc.stdout}\n{proc.stderr}"
    vals = [float(x) for x in out_txt.read_text().split(",")]
    r_a, r_b_head, r_b_tail, tf_min, tf_max = vals[:5]
    dash_polys, arrow_polys, strut_polys, slope_polys = (int(x) for x in vals[5:])

    expect_a = curves_gn.screen_adaptive_radius(math.hypot(2.0, 20.0), 40.0, 1080.0, 3.5, 0.002, 0.05)
    expect_b = curves_gn.screen_adaptive_radius(math.hypot(2.0, 10.0), 40.0, 1080.0, 7.0, 0.002, 0.5)
    assert abs(r_a - expect_a) < 1e-4, f"r_a={r_a} != {expect_a}"
    assert abs(r_b_head - expect_b) < 1e-4, f"r_b_head={r_b_head} != {expect_b}"
    assert abs(r_b_tail - 0.25 * expect_b) < 1e-4, f"r_b_tail={r_b_tail} != {0.25 * expect_b}"
    assert abs(tf_min - 0.0) < 1e-5 and abs(tf_max - 1.0) < 1e-5
    assert dash_polys > 0
    assert arrow_polys > 0
    assert strut_polys > 0
    assert slope_polys > 0

