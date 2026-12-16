"""Phase 2 proposal A4: IAU orientation and reference-frame algebra."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from sim_core import frames, orientation

REPO = Path(__file__).resolve().parents[1]

J2000 = orientation.J2000_JD_TT


def test_earth_pole_is_equatorial_north_at_j2000() -> None:
    pole = orientation.pole_vector("earth", J2000)
    np.testing.assert_allclose(pole, [0.0, 0.0, 1.0], atol=1e-9)
    # Axial tilt against the ecliptic pole is the obliquity itself.
    assert abs(orientation.axial_tilt_deg("earth", J2000) - 23.4393) < 0.01


def test_uranus_tilt_is_97_77_degrees() -> None:
    assert abs(orientation.axial_tilt_deg("uranus", J2000) - 97.77) < 0.35


def test_venus_two_days() -> None:
    # IAU sidereal period is retrograde, about -243.02 d; the solar day
    # against the 224.70 d orbital period is about 116.75 d.
    assert abs(orientation.sidereal_period_days("venus") - (-243.02)) < 0.05
    solar = orientation.solar_day_days("venus", 224.70)
    assert abs(abs(solar) - 116.75) < 0.05


def test_rotation_matrix_is_orthonormal_and_maps_z_to_pole() -> None:
    for body in ("mars", "jupiter", "saturn", "pluto", "titan"):
        m = orientation.rotation_matrix(body, J2000 + 5000.0)
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(m) - 1.0) < 1e-12
        np.testing.assert_allclose(m @ np.array([0.0, 0.0, 1.0]), orientation.pole_vector(body, J2000 + 5000.0), atol=1e-12)
        q = orientation.rotation_quaternion(body, J2000 + 5000.0)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-12


def test_earth_prime_meridian_repeats_after_one_sidereal_day() -> None:
    sidereal_day = 360.0 / 360.9856235
    x0 = orientation.rotation_matrix("earth", J2000) @ np.array([1.0, 0.0, 0.0])
    x1 = orientation.rotation_matrix("earth", J2000 + sidereal_day) @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(x0, x1, atol=1e-3)


def test_blender_apply_iau_orientation_matches_pole(tmp_path: Path) -> None:
    script = tmp_path / "check_a4_blender.py"
    out_txt = tmp_path / "pole.txt"
    script.write_text(
        f"""
import sys
sys.path.insert(0, {str(REPO)!r})
import bpy
from blender_kit.materials import apply_iau_orientation
from blender_kit.compat_53 import reset_scene

scene = reset_scene()
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0)
obj = bpy.context.active_object
apply_iau_orientation(obj, "uranus", 2451545.0)
bpy.context.view_layer.update()
import mathutils
pole = obj.rotation_quaternion @ mathutils.Vector((0.0, 0.0, 1.0))
with open({str(out_txt)!r}, "w") as fh:
    fh.write(",".join(f"{{v:.12f}}" for v in pole))
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender A4 check failed:\n{proc.stdout}\n{proc.stderr}"
    got = np.array([float(v) for v in out_txt.read_text().split(",")])
    np.testing.assert_allclose(got, orientation.pole_vector("uranus", J2000), atol=1e-6)


def test_subsolar_latitude_and_ring_opening() -> None:
    pole = orientation.pole_vector("saturn", J2000)
    assert abs(orientation.subsolar_lat_deg("saturn", J2000, pole) - 90.0) < 1e-9
    in_plane = np.cross(pole, np.array([0.0, 0.0, 1.0]))
    in_plane = in_plane / np.linalg.norm(in_plane)
    assert abs(orientation.ring_opening_deg("saturn", J2000, in_plane)) < 1e-9
    assert abs(orientation.ring_opening_deg("saturn", J2000, pole) - 90.0) < 1e-9


def _circular_pair(radius: float = 10.0, period: float = 100.0):
    w = 2.0 * np.pi / period

    def primary(t: float) -> np.ndarray:
        return np.zeros(3)

    def secondary(t: float) -> np.ndarray:
        return np.array([radius * np.cos(w * t), radius * np.sin(w * t), 0.0])

    return primary, secondary


def test_co_rotating_frame_pins_the_secondary() -> None:
    primary, secondary = _circular_pair()
    f = frames.co_rotating_frame(primary, secondary, name="synodic", primary_name="earth")
    for t in (0.0, 13.7, 55.25, 99.9):
        np.testing.assert_allclose(f.to_frame(secondary(t), t), [10.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(f.to_frame(primary(t), t), [0.0, 0.0, 0.0], atol=1e-9)
        r = f.rotation(t)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert frames.badge_text(f) == "FRAME: EARTH CO-ROTATING"
    assert frames.badge_text(frames.inertial_frame()) is None


def test_co_rotating_roundtrip() -> None:
    primary, secondary = _circular_pair()
    f = frames.co_rotating_frame(primary, secondary, name="synodic", primary_name="earth")
    p = np.array([3.0, -4.0, 5.0])
    np.testing.assert_allclose(f.to_inertial(f.to_frame(p, 42.0), 42.0), p, atol=1e-9)


def test_blended_frame_endpoints_and_smoothness() -> None:
    primary, secondary = _circular_pair()
    a = frames.inertial_frame()
    b = frames.co_rotating_frame(primary, secondary, name="synodic", primary_name="earth")
    blend = frames.blended_frame(a, b, blend_start=10.0, blend_end=20.0)
    p = np.array([10.0, 0.0, 0.0])
    np.testing.assert_allclose(blend.to_frame(p, 5.0), a.to_frame(p, 5.0), atol=1e-9)
    np.testing.assert_allclose(blend.to_frame(p, 25.0), b.to_frame(p, 25.0), atol=1e-9)
    # C1 check: the transformed point's velocity stays finite and does not
    # jump across the blend window (sampled finite differences).
    ts = np.linspace(9.0, 21.0, 241)
    pts = np.array([blend.to_frame(p, t) for t in ts])
    vel = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.diff(ts)
    assert float(np.max(np.abs(np.diff(vel)))) < 0.5


def test_kamooalewa_style_loop_closes_in_co_rotating_frame() -> None:
    # Sun-Earth synodic frame: Sun at origin, Earth on a circular orbit,
    # and a companion asteroid on a slightly larger, slightly slower
    # heliocentric orbit. In the Sun-Earth co-rotating frame Earth stays
    # pinned on +X, the badge says EARTH CO-ROTATING, and the companion's
    # loop stays bounded and closes after one synodic period.
    w_e = 2.0 * np.pi / 100.0
    w_a = 2.0 * np.pi / 103.0

    def sun(t: float) -> np.ndarray:
        return np.zeros(3)

    def earth(t: float) -> np.ndarray:
        return np.array([50.0 * np.cos(w_e * t), 50.0 * np.sin(w_e * t), 0.0])

    def asteroid(t: float) -> np.ndarray:
        return np.array([51.5 * np.cos(w_a * t), 51.5 * np.sin(w_a * t), 0.0])

    f = frames.co_rotating_frame(sun, earth, name="synodic", secondary_name="earth")
    assert frames.badge_text(f) == "FRAME: EARTH CO-ROTATING"
    np.testing.assert_allclose(f.to_frame(earth(23.4), 23.4), [50.0, 0.0, 0.0], atol=1e-6)
    start = f.to_frame(asteroid(0.0), 0.0)
    # Bounded by the asteroid's heliocentric radius for the whole synodic
    # cycle, and the relative configuration repeats after one synodic period.
    t_syn = 1.0 / (1.0 / 100.0 - 1.0 / 103.0)
    path = np.array([f.to_frame(asteroid(t), t) for t in np.linspace(0.0, t_syn, 101)])
    assert np.all(np.linalg.norm(path, axis=1) <= 51.5 + 1e-9)
    np.testing.assert_allclose(f.to_frame(asteroid(t_syn), t_syn), start, atol=0.05)


def test_corotating_origin_modes_and_v2_bake_does_not_crash(tmp_path: Path) -> None:
    import yaml
    from sim_core.bake import bake_film

    primary, secondary = _circular_pair(radius=10.0, period=100.0)
    f_sec = frames.co_rotating_frame(
        primary, secondary, name="sec", secondary_name="earth", origin_mode="secondary"
    )
    np.testing.assert_allclose(f_sec.to_frame(secondary(12.5), 12.5), [0.0, 0.0, 0.0], atol=1e-6)
    f_bar = frames.co_rotating_frame(
        primary, secondary, name="bar", secondary_name="earth", origin_mode="barycenter", mass_ratio=0.25
    )
    np.testing.assert_allclose(f_bar.to_frame(secondary(12.5), 12.5), [7.5, 0.0, 0.0], atol=1e-6)

    spec_dict = {
        "schema_version": 2,
        "slug": "test-corot-v2",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "frame": {
            "kind": "corotating",
            "primary": "Sun",
            "secondary": "Earth",
            "origin_mode": "primary",
            "blend_start_sec": 0.0,
            "blend_end_sec": 0.5,
        },
        "timeline": {
            "kind": "calendar_utc",
            "start_yr": 2025.0,
            "start_utc": "2025-01-01T00:00:00",
            "end_utc": "2025-07-01T00:00:00",
            "label": "COROT TEST",
        },
        "actors": [
            {"id": "sol", "kind": "ephemeris_bodies", "bodies": ["Sun", "Earth"], "kernel": "de421"},
            {
                "id": "kamo",
                "kind": "kepler_bodies",
                "bodies": [{"name": "Kamo", "semi_major_au": 1.0, "eccentricity": 0.1, "period_yr": 1.0}],
            },
            {"id": "vec", "kind": "body_vectors", "body": "Earth", "vector_kind": "velocity"},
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
        assert "frame_blend" in tr.files
        assert tr["frame_blend"][0] == 0.0
        assert tr["frame_blend"][-1] == 1.0
        earth_pos = tr["actor_sol_scene_xyz"][:, 1, :]
        # After blend completes, Earth stays pinned on the +X synodic axis (y == 0, z == 0).
        np.testing.assert_allclose(earth_pos[13:, 1], 0.0, atol=1e-5)
        np.testing.assert_allclose(earth_pos[13:, 2], 0.0, atol=1e-5)
        assert float(earth_pos[-1, 0]) > 0.0


def test_subsolar_lon_and_damped_visual_rate_clamp() -> None:
    # Sun along +X body-fixed direction gives subsolar_lon_deg == 0.
    x_body = orientation.rotation_matrix("earth", J2000) @ np.array([1.0, 0.0, 0.0])
    assert abs(orientation.subsolar_lon_deg("earth", J2000, x_body)) < 1e-9
    # One-quarter sidereal rotation later (+90 deg prograde), the subsolar point
    # sits 90 deg west (-90 deg) of the prime meridian.
    q_day = 0.25 * orientation.sidereal_period_days("earth")
    lon_q = orientation.subsolar_lon_deg("earth", J2000 + q_day, x_body)
    assert abs(lon_q - (-90.0)) < 1e-3

    # Damped visual spin: 100 days per frame would normally spin ~100 rev/frame.
    jds = np.linspace(J2000, J2000 + 2000.0, 21)
    mats = orientation.rotation_matrices_sequence("earth", jds, spin_mode="damped_visual", max_rev_per_frame=0.25)
    quats = orientation.rotation_quaternions_sequence("earth", jds, spin_mode="damped_visual", max_rev_per_frame=0.25)
    assert mats.shape == (21, 3, 3)
    assert quats.shape == (21, 4)
    for idx in range(len(jds)):
        # Pole vector (column 2) remains exact IAU 2018!
        np.testing.assert_allclose(mats[idx, :, 2], orientation.pole_vector("earth", float(jds[idx])), atol=1e-12)
        if idx > 0:
            # Prime meridian step <= 0.25 rev = 90 deg.
            rel_m = mats[idx - 1].T @ mats[idx]
            ang_deg = float(np.degrees(np.arccos(np.clip((np.trace(rel_m) - 1.0) * 0.5, -1.0, 1.0))))
            assert ang_deg <= 90.0 + 0.5


def test_a4_option_2b_bake_hud_badge_and_gate_a(tmp_path: Path) -> None:
    import json
    import yaml
    from PIL import Image, ImageDraw
    from hud_overlay.cards import draw_card_2x, resolve_effective_cards
    from hud_overlay.layout_solver import HudLayoutSolver
    from sim_core.bake import bake_film
    from verify.verify_hud_bounds import verify_hud_bounds
    from verify.verify_spec import verify_spec

    spec_dict = {
        "schema_version": 2,
        "slug": "test-a4-option2b",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [1080, 1920],
        "hook": {"lines": ["Co-rotating frame", "with IAU spin"], "color": "#A8E6CF"},
        "frame": {
            "kind": "corotating",
            "primary": "Sun",
            "secondary": "Earth",
            "origin_mode": "primary",
            "spin_mode": "damped_visual",
        },
        "timeline": {
            "kind": "calendar_utc",
            "start_yr": 2025.0,
            "start_utc": "2025-01-01T00:00:00",
            "end_utc": "2026-01-01T00:00:00",
            "label": "2025 ORBIT",
        },
        "actors": [
            {
                "id": "sol",
                "kind": "ephemeris_bodies",
                "bodies": ["Sun", "Earth", "Uranus"],
                "kernel": "de421",
                "orientation": "iau_2018",
            },
            {"id": "pole_u", "kind": "body_vectors", "body": "Uranus", "vector_kind": "spin_pole"},
            {"id": "mer_e", "kind": "body_vectors", "body": "Earth", "vector_kind": "meridian"},
            {"id": "sub_e", "kind": "body_vectors", "body": "Earth", "vector_kind": "subsolar"},
            {"id": "vel_e", "kind": "body_vectors", "body": "Earth", "vector_kind": "velocity"},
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

    # Gate A must reject missing damped-spin disclosure and empty badge_text
    bad_script = tmp_path / "SCRIPT_bad.md"
    bad_script.write_text("Ephemerides from NASA/JPL. Bodies are scaled for visibility.\n", encoding="utf-8")
    res_bad = verify_spec(spec_path, script_path=bad_script)
    assert not res_bad.passed
    assert any("damped-spin" in e for e in res_bad.errors)

    bad_badge_dict = dict(spec_dict)
    bad_badge_dict["frame"] = dict(spec_dict["frame"], badge_text="")
    bad_badge_path = tmp_path / "spec_bad_badge.yaml"
    bad_badge_path.write_text(yaml.safe_dump(bad_badge_dict), encoding="utf-8")
    good_script = tmp_path / "SCRIPT.md"
    good_script.write_text(
        "Ephemerides from NASA/JPL. Bodies are scaled for visibility. "
        "Body spin is damped for visual readability.\n",
        encoding="utf-8",
    )
    res_bad_badge = verify_spec(bad_badge_path, script_path=good_script)
    assert not res_bad_badge.passed
    assert any("badge_text" in e for e in res_bad_badge.errors)

    res_ok = verify_spec(spec_path, script_path=good_script)
    assert res_ok.passed, res_ok.errors

    out_dir = tmp_path / "out"
    bake_film(spec_path, out_dir)
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        for req_key in (
            "actor_sol_quat_wxyz_Earth",
            "actor_sol_quat_wxyz_Uranus",
            "subsolar_lat_deg",
            "subsolar_lon_deg",
            "ring_earth_opening_deg",
            "sidereal_rotations",
            "solar_days",
        ):
            assert req_key in tr.files, f"missing {req_key}"
        assert np.all(np.isfinite(tr["subsolar_lat_deg"][:, 1:]))
        assert np.all(np.isfinite(tr["subsolar_lon_deg"][:, 1:]))
        assert np.all(np.isfinite(tr["ring_earth_opening_deg"][:, 2:]))
        # body_vectors vector_kind outputs are unit vectors, not hardcoded +Z.
        assert not np.allclose(tr["actor_pole_u_dir_xyz"][0], [0.0, 0.0, 1.0], atol=0.1)
        assert not np.allclose(tr["actor_vel_e_dir_xyz"][0], [0.0, 0.0, 1.0], atol=0.1)
        assert not np.allclose(tr["actor_sub_e_dir_xyz"][0], tr["actor_vel_e_dir_xyz"][0], atol=0.1)

    from sim_core.spec_schema import load_spec

    spec_obj = load_spec(spec_path)
    cards = resolve_effective_cards(spec_obj, out_dir / "truth_frames.npz", 24, 1080, 1920)
    assert len(cards[0]) >= 1
    badge = [c for c in cards[0] if c.card_id == "frame_corotating_badge"][0]
    assert badge.header == "FRAME: EARTH CO-ROTATING"

    # Render badge at 2x and verify Gate B2 passes with HudLayoutSolver
    canvas = Image.new("RGBA", (2160, 3840), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_card_2x(canvas, draw, badge, ss=2, width=1080, height=1920)
    assert np.asarray(canvas)[..., 3].max() > 0

    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    frames_anchors = [
        {
            "frame": fr["frame"],
            "t_sec": fr["t_sec"],
            "t_yr": fr["t_yr"],
            "rate_label": fr["rate_label"],
            "anchors": {},
        }
        for fr in manifest["frames"]
    ]
    solver = HudLayoutSolver(mode="right_column_docked", width=1080, height=1920)
    solved = solver.solve_sequence(
        frames_anchors=frames_anchors,
        hook_lines=spec_obj.hook.lines,
        cards_per_frame=cards,
    )
    b2 = verify_hud_bounds(solved_layouts=solved, spec_or_path=spec_obj, truth_npz_path=out_dir / "truth_frames.npz")
    assert b2.passed, f"Gate B2 failed: {b2.errors}"
