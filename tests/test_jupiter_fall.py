"""The fall into Jupiter: the thermometer follows the Galileo probe, and the picture and the fluid simulation hold up."""
from pathlib import Path

import numpy as np
import pytest

from sim_core import jupiter_film as jf
from sim_core.ground_film import camera_track
from sim_core.spec_schema import load_spec
from sim_core.swirls import swirl_map

SPEC = Path(__file__).resolve().parent.parent / "films" / "what-is-under-jupiters-clouds" / "spec.yaml"


@pytest.fixture(scope="module")
def film():
    spec = load_spec(SPEC)
    return spec, spec.actors[0]


def test_thermometer_follows_the_probe(film):
    spec, actor = film
    assert np.isclose(jf.celsius(0.0) + 273.15, 166, atol=0.5)       # at the one-bar level
    assert np.isclose(jf.celsius(-jf.PROBE_END_KM), 152, atol=1)      # its last reading
    track, truth = jf.bake_jupiter(spec, actor)
    assert jf.check(spec, actor, track["height_km"], track["celsius"])[0] == []
    beats = {b.id: b for b in spec.hud.minimal_beats}
    at = lambda b: track["celsius"][int(b.u_start * 960):int(b.u_end * 960)]
    assert at(beats["b_spring"]).min() > 8 and at(beats["b_spring"]).max() < 30      # a spring day when we say so
    assert at(beats["b_cold"]).max() < -90                                          # colder than anywhere on Earth


def test_check_refuses_climbing_and_a_wrong_thermometer(film):
    spec, actor = film
    track, _ = jf.bake_jupiter(spec, actor)
    assert any("thermometer" in e for e in jf.check(spec, actor, track["height_km"], track["celsius"] + 1)[0])
    up = [(t, x, y, z + (60 if t > 31 else 0)) for t, x, y, z in actor.guide]
    bad = actor.model_copy(update={"guide": up})
    assert any("climbs" in e for e in jf.check(spec.model_copy(update={"actors": [bad]}), bad, track["height_km"], track["celsius"])[0])


def test_altitude_is_exact_near_and_far():
    assert np.isclose(jf.altitude(np.array([0.0, 0.0, -100.0]))[0], -100)
    p = np.array([60000.0, -28000.0, 64000.0])
    assert np.isclose(jf.altitude(p)[0], np.linalg.norm(p + [0, 0, jf.RADIUS_KM]) - jf.RADIUS_KM)


def test_swirls_repeat_and_stay_steady(tmp_path):
    m = swirl_map(256, seed=2, steps=60, cache=tmp_path)
    assert m.shape == (256, 256, 2) and np.isfinite(m).all() and m.min() >= 0 and m.max() <= 1
    seam, inside = np.abs(m[:, 0] - m[:, -1]).mean(), np.abs(np.diff(m, axis=1)).mean()
    assert seam < 2 * inside                                     # no visible join
    assert np.array_equal(m, swirl_map(256, seed=2, steps=60, cache=tmp_path))


def test_pictures(film):
    spec, actor = film
    r = jf.JupiterFilmRenderer(spec, actor.model_copy(update={"samples": 2}), 270, 480)
    for t in (0.0, 14.0, 21.0, 31.0):
        img = r.frame(t, 0.0, 1, 0.0).astype(float)
        assert np.isfinite(img).all() and img.std() > 12, t
    assert (r.frame(0.0, 0.0, 1, 0.0).mean(axis=2) < 14).mean() > 0.4
    assert len(camera_track(spec, actor)) == 960
