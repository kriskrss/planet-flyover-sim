"""Mac fails group 2 (Dec 16, 2026): clipped heroes, halo occupancy,
trail span, recut anchors, bridge card.

Geometry pins only; rendered occupancy and Gate B0/B3 bake results
are verified by baking each film locally, not in this suite.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _spec(slug: str):
    from sim_core.spec_schema import load_spec

    return load_spec(REPO / f"films/{slug}/spec.yaml")


def test_card_aware_uv_centres_disc_too_wide_for_icon_stack() -> None:
    from sim_core.shot_design import card_aware_screen_uv

    # Spin-race periapsis dip: fill about 0.81. At the thirds point
    # the disc clipped the left edge (r=410 px at u=410 px).
    u, _v = card_aware_screen_uv(0.81, "open")
    assert u == pytest.approx(0.5)
    assert u - 0.81 / 2 > 0.0
    assert u + 0.81 / 2 < 1.0
    # Right-handed and hook phases centre the same way.
    u_r, _ = card_aware_screen_uv(0.81, "open", handedness="right")
    assert u_r == pytest.approx(0.5)
    u_h, _ = card_aware_screen_uv(0.95, "hook")
    assert u_h == pytest.approx(0.5)
    # Discs that can clear the icon stack keep the thirds point.
    u_t, _ = card_aware_screen_uv(0.58, "open")
    assert u_t == pytest.approx(0.38)


def test_kerr_disc_fits_when_last_rung_is_featured() -> None:
    from sim_core.shot_design import (
        fov_x_deg_from_lens, periapsis_hyperbolic_dist, solve_distance)

    spec = _spec("ton618-kerr-strands-and-subrings")
    shot = spec.camera.shot
    fov = fov_x_deg_from_lens(35.0)
    dist_start = solve_distance(
        shot.hero_radius_units, shot.fill_frac, fov)
    # Gate B0 features the last ladder rung from u=0.58; its drawn
    # radius is 11 scene units. Centre u is the thirds point.
    dist_58 = periapsis_hyperbolic_dist(
        0.58 * spec.duration_sec, dist_start, shot.zoom_ratio,
        spec.duration_sec, shot.periapsis_u)
    r_px = 11.0 / (dist_58 * math.tan(math.radians(fov / 2))) * 540.0
    assert r_px < 0.38 * 1080.0 - 10.0


def test_halo_mid_film_distance_keeps_disk_area() -> None:
    from sim_core.shot_design import (
        log_exp_cruise_g, periapsis_hyperbolic_dist)

    spec = _spec("milky-way-halo-to-andromeda")
    shot = spec.camera.shot
    assert shot.zoom_curve == "periapsis_hyperbolic"
    mid_ratio = periapsis_hyperbolic_dist(
        0.5 * spec.duration_sec, 1.0, shot.zoom_ratio,
        spec.duration_sec, shot.periapsis_u)
    old_ratio = shot.zoom_ratio ** log_exp_cruise_g(
        0.5, 2.45 / spec.duration_sec)
    # Mac measured 3.1% mid occupancy on the old curve; area
    # scales with the square of the distance ratio.
    assert 0.031 * (old_ratio / mid_ratio) ** 2 > 0.045
    # The dip itself must not clip the disk: fill at periapsis
    # stays under the frame width.
    dip_ratio = periapsis_hyperbolic_dist(
        shot.periapsis_u * spec.duration_sec, 1.0, shot.zoom_ratio,
        spec.duration_sec, shot.periapsis_u)
    assert shot.fill_frac / dip_ratio < 0.95


def test_ton618_1000_stationary_sink_has_no_trails() -> None:
    spec = _spec("ton618-vs-1000-pulsars")
    sink = next(a for a in spec.actors if a.id == "ton618")
    assert sink.trails is False


def test_geometric_anchor_aliases_resolve_in_milkyway() -> None:
    from sim_core.milkyway import _resolve_anchor

    origin = np.zeros((4, 3))
    anchors = {"origin": origin, "Sun": np.ones((4, 3))}
    for name in ("focus", "centre", "center", "origin"):
        assert _resolve_anchor(anchors, name) is origin
    # Case-insensitive body lookup, exact body still wins.
    assert _resolve_anchor(anchors, "sun")[0, 0] == 1.0
    # A missing named body still raises; it never aims at origin.
    with pytest.raises(KeyError, match="not found"):
        _resolve_anchor(anchors, "Jupiter")


def test_halley_recut_actor_carries_classic_elements() -> None:
    spec = _spec("halley-turns-around-recut-v6")
    assert spec.camera.shot.hero == "origin"
    assert spec.camera.shot.secondary == "Sun"
    actor = next(a for a in spec.actors if a.kind == "kepler_bodies")
    bodies = {b["name"]: b for b in actor.bodies}
    assert bodies["Halley"]["semi_major_au"] == pytest.approx(17.834)
    assert bodies["Halley"]["eccentricity"] == pytest.approx(0.967143)
    assert bodies["Halley"]["m0_deg"] == pytest.approx(180.0)
    # Display radius enlarged 0.42 to 0.55 in the Dec 17, 2026
    # reframe (frame-0 occupancy 0.18 percent at the old framing);
    # still inside the 0.586 AU perihelion. Elements stay classic.
    assert bodies["Sun"]["radius_units"] == pytest.approx(0.55)


def test_same_stars_recut_actor_carries_tracked_stars() -> None:
    spec = _spec("same-stars-every-night-recut-v6")
    actor = next(a for a in spec.actors if a.kind == "star_field_6d")
    assert actor.tracked_stars == list(spec.subjects.tracked_stars)
    assert actor.r0_kpc == pytest.approx(spec.subjects.sun_galactic.r0_kpc)
