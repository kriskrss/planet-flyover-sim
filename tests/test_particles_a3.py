"""Phase 3 A3 tests: test-particle engine, samplers, export, Blender build."""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path

import numpy as np

from sim_core.constants import G_AU_YR_MSUN
from tests.blender_env import require_blender_ok
from sim_core.integrators import C_AU_PER_YR, PrimaryPhysics, orbital_elements
from sim_core.particles import (
    DISCLOSURE_LINE,
    elements_to_state,
    export_particles_npz,
    integrate_test_particles,
    roche_lobe_radius,
    sample_comet_shell,
    sample_lagrange_cloud,
    sample_resonant_belt,
    sample_roche_rubble,
    sample_tidal_envelope,
)

MU = G_AU_YR_MSUN


def test_elements_round_trip():
    a = np.array([1.0, 2.5])
    e = np.array([0.1, 0.6])
    inc = np.radians(np.array([5.0, 30.0]))
    Om = np.array([0.3, 1.2])
    w = np.array([0.7, 2.0])
    nu = np.array([1.0, 2.5])
    pos, vel = elements_to_state(a, e, inc, Om, w, nu, MU)
    for i in range(2):
        el = orbital_elements(pos[i], vel[i], MU)
        assert abs(el["a"] - a[i]) / a[i] < 1e-9
        assert abs(el["e"] - e[i]) < 1e-9


def test_samplers_seeded_and_shaped():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    p1, v1 = sample_resonant_belt(rng1, 1000, MU, 2.0)
    p2, v2 = sample_resonant_belt(rng2, 1000, MU, 2.0)
    assert p1.shape == (1000, 3) and v1.shape == (1000, 3)
    assert np.array_equal(p1, p2) and np.array_equal(v1, v2)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(v1))
    rng3 = np.random.default_rng(43)
    p3, _ = sample_resonant_belt(rng3, 1000, MU, 2.0)
    assert not np.array_equal(p1, p3)
    # Belt radii stay near the declared band.
    r = np.linalg.norm(p1, axis=1)
    assert np.all(r > 1.5) and np.all(r < 2.6)


def test_roche_rubble_contained():
    rng = np.random.default_rng(3)
    primary = np.zeros(3)
    secondary = np.array([1.0, 0.0, 0.0])
    v_sec = np.array([0.0, math.sqrt(MU / 1.0), 0.0])
    pos, vel = sample_roche_rubble(rng, 4000, primary, secondary, v_sec, 1.0, 0.01)
    r_l = roche_lobe_radius(1.0, 0.01, 1.0)
    dist = np.linalg.norm(pos - secondary[None, :], axis=1)
    assert np.all(dist <= r_l * 1.001)
    assert np.all(np.isfinite(vel))


def test_comet_shell_at_perihelion():
    rng = np.random.default_rng(5)
    pos, vel = sample_comet_shell(rng, 2000, MU, 0.5, 2.0, e_min=0.9, e_max=0.99)
    r = np.linalg.norm(pos, axis=1)
    assert np.all(r >= 0.5) and np.all(r <= 2.0)
    # At perihelion the velocity is perpendicular to the radius vector.
    cosang = np.abs(np.sum(pos * vel, axis=1) / (r * np.linalg.norm(vel, axis=1)))
    assert np.all(cosang < 1e-8)


def _lagrange_point(mpos_pair: np.ndarray) -> np.ndarray:
    primary, secondary = mpos_pair[0], mpos_pair[1]
    r_vec = secondary - primary
    # h direction from the initial geometry is fixed for a planar pair.
    axis = np.array([0.0, 0.0, 1.0])
    ang = math.pi / 3.0
    return (
        r_vec * math.cos(ang)
        + np.cross(axis, r_vec) * math.sin(ang)
        + primary
    )


def test_lagrange_cloud_librates_not_disperses():
    m_primary, m_secondary = 1.0, 3.0e-6
    pos_m = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    v_circ = math.sqrt(MU * (m_primary + m_secondary) / 1.0)
    vel_m = np.array([[0.0, 0.0, 0.0], [0.0, v_circ, 0.0]])
    masses = np.array([m_primary, m_secondary])
    rng = np.random.default_rng(11)
    ppos, pvel = sample_lagrange_cloud(
        rng, 400, pos_m[0], vel_m[0], pos_m[1], vel_m[1], side=1, spread_frac=0.02
    )
    period = 2.0 * math.pi * math.sqrt(1.0 / (MU * (m_primary + m_secondary)))
    t_out = np.linspace(0.0, 3.0 * period, 181)
    out = integrate_test_particles(
        pos_m, vel_m, masses, ppos, pvel, t_out, substeps_per_interval=4
    )
    l4_start = _lagrange_point(out["massive_pos"][0])
    l4_end = _lagrange_point(out["massive_pos"][-1])
    d_start = np.linalg.norm(out["pos"][0] - l4_start[None, :], axis=1)
    d_end = np.linalg.norm(out["pos"][-1] - l4_end[None, :], axis=1)
    assert np.all(np.isfinite(out["pos"]))
    assert float(np.median(d_end)) < 3.0 * float(np.median(d_start)) + 0.02


def _pca_spread(points: np.ndarray) -> float:
    """Largest principal-axis standard deviation of a point cloud."""
    centred = points - points.mean(axis=0, keepdims=True)
    cov = (centred.T @ centred) / len(points)
    return float(math.sqrt(max(np.linalg.eigvalsh(cov)[-1], 0.0)))


def test_tidal_stream_25k_acceptance(tmp_path: Path):
    """25,000-point tidal stream: stretches realistically without numerical ejections."""
    m_bh = 1.0e5
    pos_m = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    # Evolved giant star (R=0.05 AU ~ 10.7 R_sun, R_tidal ~ 2.32 AU) on a
    # near-parabolic plunge (periastron ~1.77 AU < R_tidal).
    v_esc = math.sqrt(2.0 * MU * m_bh / 60.0)
    vy_ratio = 0.175
    v_dir = np.array([-math.sqrt(1.0 - vy_ratio * vy_ratio), vy_ratio, 0.0])
    v_star = 0.98 * v_esc * v_dir
    vel_m = np.array([[0.0, 0.0, 0.0], v_star])
    masses = np.array([m_bh, 1.0])
    rng = np.random.default_rng(2026)
    ppos, pvel = sample_tidal_envelope(
        rng, 25000, pos_m[1], vel_m[1], radius=0.05, stretch=3.0, dispersion=0.01
    )
    t_out = np.linspace(0.0, 0.30, 121)
    t0 = time.perf_counter()
    out = integrate_test_particles(
        pos_m,
        vel_m,
        masses,
        ppos,
        pvel,
        t_out,
        method="dop853",
        softening=0.15,
        substeps_per_interval=16,
    )
    bake_sec = time.perf_counter() - t0
    assert np.all(np.isfinite(out["pos"]))
    spread0 = _pca_spread(out["pos"][0])
    spread1 = _pca_spread(out["pos"][-1])
    assert 1.8 * spread0 < spread1 < 100.0 * spread0
    max_r = float(np.max(np.linalg.norm(out["pos"][-1], axis=1)))
    max_speed = float(np.max(np.linalg.norm(out["vel_final"], axis=1)))
    assert max_r < 1000.0, f"Unphysical tidal ejection max_r={max_r:.1f} AU"
    assert max_speed < 0.1 * C_AU_PER_YR, f"Superluminal/relativistic blowup v={max_speed:.1f} AU/yr"
    assert out["max_substeps_used"] > 16
    path = export_particles_npz(
        tmp_path / "particles_scene.npz", out["pos"], ages=np.zeros(25000)
    )
    with np.load(path) as data:
        assert data["pos"].shape == (121, 25000, 3)
        assert data["pos"].dtype == np.float32
    print(
        f"tidal bake 25k x 121 frames: {bake_sec:.2f}s, "
        f"spread={spread0:.4f}->{spread1:.3f} AU ({spread1/spread0:.1f}x), "
        f"max_r={max_r:.1f} AU, max_v={max_speed/C_AU_PER_YR:.4f}c, "
        f"max_substeps={out['max_substeps_used']}"
    )
    assert bake_sec < 120.0


def test_massive_body_cap_and_physics_forwarding():
    import pytest

    with pytest.raises(ValueError, match="16"):
        integrate_test_particles(
            np.zeros((17, 3)),
            np.zeros((17, 3)),
            np.ones(17),
            np.zeros((4, 3)),
            np.zeros((4, 3)),
            np.array([0.0, 0.1]),
        )

    # J2 nodal precession on tracers matches massive-body physics forwarding.
    a_orb, incl = 0.1, math.radians(30.0)
    v_circ = math.sqrt(MU / a_orb)
    pos_m = np.array([[0.0, 0.0, 0.0]])
    vel_m = np.array([[0.0, 0.0, 0.0]])
    masses = np.array([1.0])
    ppos = np.array([[a_orb, 0.0, 0.0]])
    pvel = np.array([[0.0, v_circ * math.cos(incl), v_circ * math.sin(incl)]])
    period = 2.0 * math.pi * math.sqrt(a_orb**3 / MU)
    t_out = np.linspace(0.0, 3.0 * period, 121)
    phys_j2 = {0: PrimaryPhysics(j2=0.02, radius=0.02)}
    out_j2 = integrate_test_particles(
        pos_m, vel_m, masses, ppos, pvel, t_out, physics=phys_j2, substeps_per_interval=8
    )
    out_plain = integrate_test_particles(
        pos_m, vel_m, masses, ppos, pvel, t_out, physics=None, substeps_per_interval=8
    )
    h_j2 = np.cross(out_j2["pos"][-1, 0], out_j2["vel_final"][0])
    h_plain = np.cross(out_plain["pos"][-1, 0], out_plain["vel_final"][0])
    om_j2 = math.atan2(h_j2[0], -h_j2[1])
    om_plain = math.atan2(h_plain[0], -h_plain[1])
    assert om_j2 < -0.01 and abs(om_plain) < 1e-6

    # 1PN perihelion precession on tracers.
    m_prim = 10.0
    mu_pn = G_AU_YR_MSUN * m_prim
    a_pn, e_pn, c_test = 0.5, 0.3, 2000.0
    r_p = a_pn * (1.0 - e_pn)
    v_p = math.sqrt(mu_pn * (2.0 / r_p - 1.0 / a_pn))
    p_pn = 2.0 * math.pi * math.sqrt(a_pn**3 / mu_pn)
    t_pn = np.linspace(0.0, 5.0 * p_pn, 101)
    out_pn = integrate_test_particles(
        pos_m, vel_m, np.array([m_prim]),
        np.array([[r_p, 0.0, 0.0]]), np.array([[0.0, v_p, 0.0]]),
        t_pn, physics={0: PrimaryPhysics(pn1=True)}, c=c_test, substeps_per_interval=12,
    )
    el_pn = orbital_elements(out_pn["pos"][-1, 0], out_pn["vel_final"][0], mu_pn)
    ang_pn = math.atan2(el_pn["e_vec"][1], el_pn["e_vec"][0])
    assert ang_pn > 0.01  # measurable prograde 1PN precession


def test_export_float16_and_disclosure():
    pos = np.random.default_rng(1).normal(size=(4, 100, 3))
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        path = export_particles_npz(Path(td) / "p.npz", pos, pos_dtype="float16")
        with np.load(path) as data:
            assert data["pos"].dtype == np.float16
            assert data["age"].shape == (100,)
    assert "seed" in DISCLOSURE_LINE


REPO = Path(__file__).resolve().parents[1]


def test_blender_particle_points_build(tmp_path: Path):
    rng = np.random.default_rng(9)
    pos = rng.normal(size=(5, 3000, 3)) * 10.0
    npz_path = export_particles_npz(tmp_path / "particles_scene.npz", pos)
    script = tmp_path / "build_particles.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from blender_kit.compat_53 import reset_scene\n"
        "reset_scene()\n"
        "from blender_kit.galaxy_builder import build_particle_points, set_particle_frame\n"
        f"obj = build_particle_points('Stream', r'{npz_path}', frame=0, point_radius=0.05, color='#FFD27D')\n"
        "assert len(obj.data.vertices) == 3000, len(obj.data.vertices)\n"
        "assert 'particle_age' in obj.data.attributes\n"
        "mods = [m.type for m in obj.modifiers]\n"
        "assert 'NODES' in mods, mods\n"
        f"set_particle_frame(obj, r'{npz_path}', 3)\n"
        f"set_particle_frame(obj, r'{npz_path}', 4)\n"
        "import numpy as np\n"
        f"with np.load(r'{npz_path}', allow_pickle=False) as d:\n"
        "    arr = np.asarray(d['pos'], dtype=np.float32)\n"
        "set_particle_frame(obj, arr, 2)\n"
        "import bpy\n"
        "dg = bpy.context.evaluated_depsgraph_get()\n"
        "pc_counts = [len(i.object.data.points) for i in dg.object_instances if i.object.type == 'POINTCLOUD']\n"
        "assert any(c == 3000 for c in pc_counts), pc_counts\n"
        "gn_types = [n.bl_idname for n in obj.modifiers['ParticleInstances'].node_group.nodes]\n"
        "assert 'GeometryNodeRealizeInstances' not in gn_types, gn_types\n"
        "print('PARTICLE_BUILD_OK', max(pc_counts))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    require_blender_ok(proc, "Blender particles")
    assert "PARTICLE_BUILD_OK" in proc.stdout


def test_particle_swarm_end_to_end_bake_gate_a_and_scene_runner(tmp_path: Path):
    import json
    import os
    import yaml
    from sim_core.bake import bake_film
    from verify.verify_spec import verify_spec

    spec_dict = {
        "schema_version": 2,
        "slug": "test-a3-swarm-e2e",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.5, "label": "BELT CLOCK"},
                {"t_sec": 1.0, "rate_yr_per_sec": 0.5, "label": "BELT CLOCK"},
            ],
        },
        "actors": [
            {
                "id": "sol",
                "kind": "ephemeris_bodies",
                "bodies": ["Sun", "Earth"],
                "kernel": "de421",
            },
            {
                "id": "belt",
                "kind": "particle_swarm",
                "count": 400,
                "seed": 77,
                "parent_body": "Sun",
                "distribution": "resonant_belt",
                "a_center_au": 1.5,
                "a_rel_width": 0.08,
                "e_max": 0.12,
                "color_hex": "#FFD27D",
                "point_radius": 0.04,
                "method": "dop853",
            },
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 14.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
                {"t_sec": 1.0, "dist": 14.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")

    # Gate A fails without Option 1B seed-ensemble disclosure.
    bad_script = tmp_path / "SCRIPT_missing.md"
    bad_script.write_text(
        "Ephemerides from NASA/JPL. Bodies are scaled for visibility.\n",
        encoding="utf-8",
    )
    gate_fail = verify_spec(spec_path, script_path=bad_script)
    assert not gate_fail.passed
    assert any("Option 1B" in e or "seed-ensemble" in e for e in gate_fail.errors)

    # Gate A passes with DISCLOSURE_LINE.
    good_script = tmp_path / "SCRIPT.md"
    good_script.write_text(
        f"Ephemerides from NASA/JPL. Bodies are scaled for visibility. {DISCLOSURE_LINE}\n",
        encoding="utf-8",
    )
    gate_ok = verify_spec(spec_path, script_path=good_script)
    assert gate_ok.passed, gate_ok.errors

    # Plain-language seed/simulated-ensemble wording also passes.
    plain_script = tmp_path / "SCRIPT_plain.md"
    plain_script.write_text(
        "Ephemerides from NASA/JPL. Bodies are scaled for visibility. "
        "Belt particles are a seeded simulation.\n",
        encoding="utf-8",
    )
    gate_plain = verify_spec(spec_path, script_path=plain_script)
    assert gate_plain.passed, gate_plain.errors

    # Composable bake writes integrated particles_belt.npz and scene_package.json.
    out_dir = tmp_path / "out"
    bake_film(spec_path, out_dir)
    part_npz = out_dir / "particles_belt.npz"
    assert part_npz.exists()
    with np.load(part_npz, allow_pickle=False) as pd:
        ppos = pd["pos"]
        assert ppos.shape == (24, 400, 3)
        assert np.all(np.isfinite(ppos))
        # Particles actually orbit/move (not a frozen static ring).
        disp = float(np.median(np.linalg.norm(ppos[-1] - ppos[0], axis=1)))
        assert disp > 0.5

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    swarm_meta = next(a for a in pkg["actors"] if a["id"] == "belt")
    assert swarm_meta["particles_file"] == "particles_belt.npz"

    # Headless Blender scene_runner renders frames using build_particle_points + set_particle_frame.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [
            "blender", "-b", "--python-exit-code", "1", "--python-use-system-env",
            "--python", str(REPO / "blender_kit" / "scene_runner.py"), "--",
            "--truth", str(out_dir / "truth_frames.npz"),
            "--out", str(out_dir),
            "--frame-start", "0", "--frame-end", "2",
            "--force", "--samples", "4",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    require_blender_ok(proc, "Blender particles")
    assert (out_dir / "frames_3d" / "frame_0000.png").exists()
    assert (out_dir / "frames_3d" / "frame_0001.png").exists()
