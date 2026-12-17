"""Staging faults, Dec 16, 2026: ghost rungs and star strength.

Fault 1: the ghost Sun (drawn radius 7.108, corona shell 1.45x)
was visible from frame 0 of star-types-ladder with the camera at
10.06 units, inside its 10.31-unit corona shell, enclosing the
Crab Pulsar disc the opening card and Gate B0 secondary name.
Sagittarius A* did the same to Gaia BH2 on the black-hole ladder.
Ghost rungs now enter at their beat (own segment or named card)
and stay as the reference frame; Gate B0 presence masks come from
the same helper as the runner keyframes and anchors.

Fault 2: scene_runner passed strength=5.0 for star_field_6d
bodies, predating the 0.85..1.45 display exposure band in
materials. No test pinned 5.0 for a stated reason, so the explicit
strength is dropped and the band applies.
"""
import inspect
from pathlib import Path

import pytest

from blender_kit import materials, morphology, scene_runner
from blender_kit.scene_runner import scale_journey_rung_intervals
from sim_core.scale_journey import ladder_rungs, rung_size
from sim_core.scale_maps import scale_journey_radii
from sim_core.spec_schema import load_spec

REPO = Path(__file__).resolve().parents[1]
N = 1620  # 54 s at 30 fps, both ladder proof films


def _ladder(slug, ladder):
    """Names, drawn radii, home flags, cards, as the bake ships them."""
    spec = load_spec(REPO / "films" / slug / "spec.yaml")
    rungs = ladder_rungs(ladder)
    names = [r["name"] for r in rungs]
    radii = [float(v) for v in scale_journey_radii(
        [rung_size(r) for r in rungs])]
    is_home = [bool(r.get("is_home")) for r in rungs]
    cards = [(c.header, c.u_start) for c in spec.hud.cards]
    return names, radii, is_home, cards


def _visible_at(intervals, frame):
    return [i for i, iv in enumerate(intervals)
            if any(a <= frame <= b for a, b in iv)]


def test_shell_factors_mirror_builders():
    assert scene_runner.SCALE_JOURNEY_SHELL_FACTOR["stars"] == \
        materials.CORONA_RADIUS_FACTOR
    # Black-hole disc outer edge is 4.5 r_s, shadow drawn at
    # SHADOW_RS_FACTOR r_s, rung radius is the shadow radius.
    assert scene_runner.SCALE_JOURNEY_SHELL_FACTOR["black_holes"] == \
        pytest.approx(4.5 / morphology.SHADOW_RS_FACTOR)
    assert scene_runner.SCALE_JOURNEY_OPAQUE_FACTOR["galaxies"] == 0.0


def test_star_ladder_opening_is_crab_only():
    names, radii, is_home, cards = _ladder("star-types-ladder", "stars")
    assert names[0] == "Crab Pulsar" and radii[0] == pytest.approx(1.5)
    sun = names.index("Sun")
    assert radii[sun] == pytest.approx(7.108, abs=0.01)
    # Camera pullback as baked: 10.06 units at frame 0, inside the
    # Sun corona shell (1.45 * 7.108 = 10.31), out to 73.7.
    cam = [10.06 + (73.72 - 10.06) * (f / (N - 1)) ** 1.5
           for f in range(N)]
    assert cam[0] < 1.45 * radii[sun]
    iv = scale_journey_rung_intervals(
        names, radii, is_home, "stars", N,
        cam_distances=cam, featured_cards=cards)
    # Opening frame: Crab disc alone, no ghost Sun enclosing it or
    # the camera.
    assert _visible_at(iv, 0) == [0]
    # Sun enters at its own segment (rung 4 of 12, u 1/3), before
    # its card at u 0.41, and stays as the reference frame.
    assert iv[sun] == [(int(4 * N / 12), N - 1)]
    assert iv[sun][0][0] < int(0.41 * N)
    # Crab ghost stays drawn all film; Stephenson engulf entry
    # stays at u 0.58.
    assert iv[0] == [(0, N - 1)]
    assert iv[-1] == [(int(0.58 * N), N - 1)]


def test_black_hole_ladder_opening_is_gaia_bh2_only():
    names, radii, is_home, cards = _ladder(
        "black-holes-bh1-to-ton618", "black_holes")
    assert names[0] == "Gaia BH2"
    sgr = names.index("Sagittarius A*")
    cam = [10.06 + (73.72 - 10.06) * (f / (N - 1)) ** 1.5
           for f in range(N)]
    iv = scale_journey_rung_intervals(
        names, radii, is_home, "black_holes", N,
        cam_distances=cam, featured_cards=cards)
    # Same pattern as the stars: Sgr A* shadow no longer encloses
    # the opening rung.
    assert _visible_at(iv, 0) == [0]
    # Sgr A* enters at its named card (u 0.41), ahead of its
    # sequence segment (rung 9 of 12, u 0.75), so the card never
    # names an invisible rung; camera is outside its disc shell
    # (4.5/2.598 * 7.024 = 12.17) by then.
    assert iv[sgr] == [(int(0.41 * N), N - 1)]
    assert cam[int(0.41 * N)] > (4.5 / 2.598) * radii[sgr]
    # TON 618 engulf entry at u 0.58 is unchanged.
    assert iv[-1] == [(int(0.58 * N), N - 1)]
    assert iv[0] == [(0, N - 1)]


def test_galaxy_ghost_stays_all_film():
    # A galaxy rung is a point cloud plus a faint veil: it occludes
    # nothing, so the Milky Way ghost keeps the old all-film frame
    # while the camera stays outside its disc radius.
    names, radii, is_home, cards = _ladder(
        "galaxy-sizes-segue2-to-ic1101", "galaxies")
    mw = names.index("Milky Way")
    iv = scale_journey_rung_intervals(
        names, radii, is_home, "galaxies", N,
        cam_distances=[30.0] * N, featured_cards=cards)
    assert iv[mw] == [(0, N - 1)]
    assert iv[0] == [(0, N - 1)]


def test_ghost_hidden_while_camera_inside_shell():
    # Entry beat reached but camera still inside the corona shell:
    # the ghost waits until the pullback clears the shell.
    names = ["Small", "Home", "Big"]
    radii = [1.5, 7.0, 11.0]
    cam = [5.0] * 600 + [20.0] * (N - 600)
    iv = scale_journey_rung_intervals(
        names, radii, [False, True, False], "stars", N,
        cam_distances=cam, featured_cards=[("HOME", 0.21)])
    # Card beat at u 0.21, shell is 1.45 * 7 = 10.15, camera clears
    # it at frame 600.
    assert iv[1] == [(600, N - 1)]


def test_ghost_hidden_again_before_smaller_current_rung():
    # Non-monotonic radii: after its segment the sequence moves to
    # a smaller rung, which the ghost would enclose, so it hides
    # until a larger rung is current again.
    names = ["Small", "Home", "Tiny", "Big"]
    radii = [1.5, 7.0, 3.0, 11.0]
    iv = scale_journey_rung_intervals(
        names, radii, [False, True, False, False], "stars", 1200,
        cam_distances=[50.0] * 1200)
    assert iv[1] == [(300, 599), (900, 1199)]


def test_phase6_target_all_film_others_not_built():
    names, radii, is_home, cards = _ladder(
        "black-holes-bh1-to-ton618", "black_holes")
    iv = scale_journey_rung_intervals(
        names, radii, is_home, "black_holes", N,
        cam_distances=[7.81] * N, featured_cards=cards,
        phase6_target="TON 618")
    # Single-subject strands film: TON 618 from frame 0 even with
    # the camera inside its disc shell, no other rung drawn.
    assert iv[-1] == [(0, N - 1)]
    assert all(iv[i] == [] for i in range(len(names) - 1))


def test_middle_rung_windows_unchanged():
    names = [f"R{i}" for i in range(12)]
    radii = [1.5 + i for i in range(12)]
    iv = scale_journey_rung_intervals(
        names, radii, [False] * 12, "stars", N,
        cam_distances=[100.0] * N)
    assert iv[1] == [(135, 404)]
    assert iv[10] == [(1350, N - 1)]


def test_star_field_bodies_use_strength_band():
    src = (REPO / "blender_kit" / "scene_runner.py").read_text()
    assert "strength=5.0" not in src
    # The material default is the band, so dropping the explicit
    # strength is what applies it.
    sig = inspect.signature(materials.make_star_surface_material)
    assert sig.parameters["strength"].default is None
    lo, hi = materials.STAR_HDR_STRENGTH_RANGE
    assert (lo, hi) == (0.85, 1.45)
    assert lo <= materials.star_hdr_strength(5778.0) <= hi


def test_stage_anchor_not_shadowed_by_hidden_track():
    """Horizon/limb stage anchors replace hidden ephemeris tracks.

    Spark closure Dec 16, 2026: the horizon runner hid the cast
    and appended stage-disc anchors, but the anchor merge kept the
    hidden body tracks, so labels and the Earth home pin tracked
    bodies that are not drawn, all film. Earth must anchor only
    in its disc window, at the stage centre and disc radius; Sun
    (hidden, no stage anchor in the limb film) must not anchor.
    """
    import numpy as np

    from blender_kit.scene_runner import merge_frame_anchors

    static = [
        {"name": "Earth", "pos": (0.0, 0.0, 26.0), "radius": 0.117,
         "start_f": 100, "end_f": 199},
        {"name": "Jupiter", "pos": (0.0, 0.0, 26.0), "radius": 4.81,
         "start_f": 0, "end_f": 99},
    ]
    hidden = {"earth", "jupiter", "sun", "moon"}

    def frame(f_idx):
        pts = {"Earth": np.array([9.0, 9.0, 9.0]),
               "Jupiter": np.array([8.0, 8.0, 8.0]),
               "Sun": np.array([0.0, 0.0, 0.0]),
               "Moon": np.array([7.0, 7.0, 7.0]),
               "Mars": np.array([1.0, 2.0, 3.0])}
        rad = {"Earth": 0.22, "Jupiter": 0.22, "Sun": 1.0,
               "Moon": 0.22, "Mars": 0.22}
        merge_frame_anchors(pts, rad, static, f_idx, hidden)
        return pts, rad

    pts, rad = frame(50)
    assert list(pts["Jupiter"]) == [0.0, 0.0, 26.0]
    assert rad["Jupiter"] == 4.81
    assert "Earth" not in pts and "Sun" not in pts
    assert "Moon" not in pts
    assert list(pts["Mars"]) == [1.0, 2.0, 3.0]  # drawn track kept

    pts, rad = frame(150)
    assert list(pts["Earth"]) == [0.0, 0.0, 26.0]
    assert rad["Earth"] == 0.117
    assert "Jupiter" not in pts

    pts, _ = frame(500)
    assert "Earth" not in pts and "Jupiter" not in pts
