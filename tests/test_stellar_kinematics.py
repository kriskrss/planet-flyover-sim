"""The Star That Replaces Proxima Centauri bake tests: encounter values, overtake order, spec.

The film's truth is straight-line space-velocity motion from the
present positions in the pinned HYG v4.4 catalogue (Gaia DR3 rows
in the repo cache return identical values for all five stars, so
the HYG rows are the single source). These tests pin the clock
span, the parabolic-minimum refinement, and the bake end to end:
every star's distance today, its closest approach and the year of
it, the overtake order and first-nearest years, the field-radius
guard, and the frame truth shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.spec_schema import load_spec
from sim_core.stellar_kinematics import _parabolic_minimum

FILM = Path(__file__).resolve().parents[1] / "films" / "the-star-that-replaces-proxima-centauri"
DISPLAY_NAMES = [
    "Proxima Centauri",
    "Alpha Centauri AB",
    "Barnard's Star",
    "Ross 248",
    "Gliese 445",
]
QUERY_NAMES = [
    "Proxima Centauri",
    "Rigil Kentaurus",
    "Barnard's Star",
    "Ross 248",
    "Gliese 445",
]
# (distance today ly, closest approach ly, year of closest approach)
EXPECTED = {
    "Proxima Centauri": (4.23, 3.50, 24838.0),
    "Alpha Centauri AB": (4.32, 2.87, 27610.0),
    "Barnard's Star": (5.95, 3.66, 9976.0),
    "Ross 248": (10.33, 3.07, 36352.0),
    "Gliese 445": (17.45, 3.43, 44842.0),
}
NEAREST_ORDER = [
    "Proxima Centauri",
    "Alpha Centauri AB",
    "Ross 248",
    "Alpha Centauri AB",
    "Gliese 445",
    "Alpha Centauri AB",
]
NEAREST_YEARS = [0.0, 2800.0, 37100.0, 39700.0, 43900.0, 49400.0]


def test_clock_span() -> None:
    spec = load_spec(FILM / "spec.yaml")
    cfg = spec.subjects.stellar_kinematics
    assert cfg is not None
    assert list(cfg.stars) == QUERY_NAMES
    assert list(cfg.display_names) == DISPLAY_NAMES
    assert abs(float(cfg.clock_years_per_sec) * spec.duration_sec - 60000.0) < 1e-9


def test_parabolic_minimum() -> None:
    # A parabola with its vertex at t=500, d=3.0, sampled yearly.
    t = np.linspace(0.0, 1000.0, 1001)
    d = 3.0 + 0.0001 * (t - 500.0) ** 2
    t_min, d_min = _parabolic_minimum(t, d)
    assert abs(t_min - 500.0) < 1.0
    assert abs(d_min - 3.0) < 0.01
    # Edge fallback: the minimum at the first sample.
    t_min, d_min = _parabolic_minimum(t, np.linspace(1.0, 2.0, 1001))
    assert t_min == 0.0
    assert d_min == 1.0


def test_bake_end_to_end(tmp_path: Path) -> None:
    spec = load_spec(FILM / "spec.yaml")
    summary = bake_film(spec, tmp_path)
    sk = summary["stellar_kinematics"]
    assert sk["stars"] == DISPLAY_NAMES
    assert sk["query_names"] == QUERY_NAMES
    assert sk["clock_years_per_sec"] == 2000.0
    assert abs(sk["span_years"] - 60000.0) < 1.0
    assert sk["dense_trail_points"] == 601
    for name, (d_now, d_min, t_min) in EXPECTED.items():
        assert abs(sk["dist_now_ly"][name] - d_now) < 0.02
        assert abs(sk["min_dist_ly"][name] - d_min) < 0.02
        assert abs(sk["min_year"][name] - t_min) < 150.0
    # Overtake order and first-nearest years, from the bake itself.
    seq_names = [name for _, name in sk["nearest_sequence"]]
    assert seq_names == NEAREST_ORDER
    seq_years = [float(year) for year, _ in sk["nearest_sequence"]]
    for got, want in zip(seq_years, NEAREST_YEARS):
        assert abs(got - want) < 300.0
    assert abs(sk["first_nearest_year"]["Ross 248"] - 37100.0) < 300.0
    assert abs(sk["first_nearest_year"]["Gliese 445"] - 43900.0) < 300.0
    assert sk["first_nearest_year"]["Barnard's Star"] is None
    assert sk["first_nearest_year"]["Proxima Centauri"] == 0
    assert abs(sk["dist_end_ly"]["Alpha Centauri AB"] - sk["min_dist_ly"]["Alpha Centauri AB"]) > 0.5
    assert summary["energy_drift_max"] == 0.0
    assert summary["angmom_drift_max"] == 0.0
    # v2 push-in: the opening wide shot still clears the farthest
    # star overall (Barnard's Star at 23.76 ly), but the closing
    # frame clears only the framed stars -- Barnard's Star is allowed
    # to leave the frame (spec exit_stars).
    assert sk["field_radius_start_ly"] > 1.02 * sk["max_star_radius_ly"]
    assert sk["exit_stars"] == ["Barnard's Star"]
    assert sk["framed_stars"] == [
        "Proxima Centauri",
        "Alpha Centauri AB",
        "Ross 248",
        "Gliese 445",
    ]
    assert sk["field_radius_min_margin_ly"] > 0.0
    assert sk["camera_dist_start"] == 75.0
    # Last frame is t=29.97s (frame 899 of 900), so the baked end
    # distance is a hair above the t=30.0s keyframe value of 30.0.
    assert abs(sk["camera_dist_end"] - 30.0) < 0.1
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert truth["star_scene_xyz"].shape == (900, 5, 3)
        assert truth["star_trail_scene_xyz"].shape == (601, 5, 3)
        assert truth["star_dist_ly_frame"].shape == (900, 5)
        assert truth["nearest_idx_frame"].shape == (900,)
        assert truth["star_presence_frame"].shape == (900, 5)
        assert truth["sun_presence_frame"].shape == (900,)
        assert bool(np.all(truth["star_presence_frame"]))
        assert bool(np.all(truth["sun_presence_frame"]))
        # Per-frame field-radius guard: every framed star fits inside
        # the frame at every frame; Barnard's Star is the only one
        # allowed out (it exits near the end of the push-in).
        framed = [i for i, n in enumerate(DISPLAY_NAMES) if n != "Barnard's Star"]
        framed_r = np.linalg.norm(truth["star_scene_xyz"][:, framed, :], axis=2).max(axis=1)
        assert bool(np.all(truth["field_radius_ly_frame"] >= 1.02 * framed_r))
        assert bool(np.all(np.diff(truth["camera_dist_frame"]) <= 0.0))
        # The nearest star at frame 0 is Proxima; at the last frame
        # it is Alpha Centauri AB, after the lead has changed hands
        # five times.
        assert int(truth["nearest_idx_frame"][0]) == 0
        assert int(truth["nearest_idx_frame"][-1]) == 1
        changes = int(np.sum(np.diff(truth["nearest_idx_frame"]) != 0))
        assert changes == 5


def test_zoom_camera_push_in(tmp_path: Path) -> None:
    """v2: the camera pushes in 75 -> 30; the four framed stars stay
    in frame for the whole film and Barnard's Star exits near the end.

    The bake's printed numbers do not move with the camera: the
    trajectories, encounters and overtake order are re-checked here
    against the same expectations as the end-to-end test.
    """
    from blender_kit.camera_rigs import (
        ContinuousOrbitRig,
        project_points_numpy,
    )

    spec = load_spec(FILM / "spec.yaml")
    dists = [float(kf.dist) for kf in spec.camera.keyframes]
    assert dists[0] == 75.0
    assert dists[-1] == 30.0
    assert all(b < a for a, b in zip(dists, dists[1:]))  # monotone push-in
    assert all(float(kf.elev_deg) == 35.0 for kf in spec.camera.keyframes)
    assert float(spec.camera.keyframes[0].azim_deg) == -90.0
    assert float(spec.camera.keyframes[-1].azim_deg) == -58.0

    summary = bake_film(spec, tmp_path)
    sk = summary["stellar_kinematics"]
    for name, (d_now, d_min, t_min) in EXPECTED.items():
        assert abs(sk["dist_now_ly"][name] - d_now) < 0.02
        assert abs(sk["min_dist_ly"][name] - d_min) < 0.02
        assert abs(sk["min_year"][name] - t_min) < 150.0
    assert [name for _, name in sk["nearest_sequence"]] == NEAREST_ORDER

    rig = ContinuousOrbitRig.from_spec_keyframes(
        list(spec.camera.keyframes),
        dist_interp=str(spec.camera.dist_interp),
        width=1080,
        height=1920,
    )
    fov_x = float(rig._fov_x_rad)
    fov_y = float(rig._fov_y_rad)
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        xyz = truth["star_scene_xyz"].astype(np.float64)
        names = [str(n) for n in truth["star_names"]]
    barnard_idx = names.index("Barnard's Star")
    for f_idx in range(900):
        t_sec = f_idx / 30.0
        cam_pos, _tgt, xr, yu, zb = rig.evaluate_full(t_sec, lambda _name, _t: np.zeros(3))
        proj = project_points_numpy(
            xyz[f_idx], cam_pos, xr, yu, zb, fov_x, fov_y, 1080, 1920
        )
        in_frame = proj["in_frame"]
        for i, name in enumerate(names):
            if i == barnard_idx:
                continue
            assert bool(in_frame[i]), f"{name} leaves the frame at {t_sec:.2f}s"
        if f_idx == 0:
            assert bool(in_frame[barnard_idx])
    assert not bool(in_frame[barnard_idx]), "Barnard's Star never exits the frame"
