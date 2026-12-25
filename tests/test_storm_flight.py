"""The flight into the blue storm world: true numbers, no glass before the answer, and glass that blows one way."""
from pathlib import Path

import numpy as np
import pytest

from sim_core import storm_film
from sim_core.spec_schema import load_spec
from sim_core.storm_flight_render import STAR_ANGLE, glass_at

SPEC = Path(__file__).resolve().parent.parent / "films" / "could-you-live-on-this-blue-planet" / "spec.yaml"


@pytest.fixture(scope="module")
def film():
    spec = load_spec(SPEC)
    return spec, spec.actors[0]


@pytest.fixture(scope="module")
def drawn(film):
    spec, actor = film
    return storm_film.StormFilmRenderer(spec, actor.model_copy(update={"samples": 4}), 270, 480)


def test_numbers(film):
    spec, actor = film
    track, truth = storm_film.bake_storm(spec, actor)
    assert truth["storm_wind_km_h"] == 7000
    assert 12 < truth["storm_wide_earths"] < 13.5
    assert 12 < np.degrees(2 * STAR_ANGLE) / 0.533 < 26        # the star looks many times wider than our Sun
    assert storm_film.check(spec, actor, track["height_km"], track["glass"])[0] == []


def test_check_refuses_early_glass_and_a_low_flight(film):
    spec, actor = film
    track, _ = storm_film.bake_storm(spec, actor)
    early = np.array([glass_at([(0, 0), (5, 0), (8, 1), (32, 1)], i / 30) for i in range(len(track["glass"]))])
    assert any("before the answer" in e for e in storm_film.check(spec, actor, track["height_km"], early)[0])
    low = actor.model_copy(update={"guide": [(t, x, y, z - 20) for t, x, y, z in actor.guide]})
    bad = spec.model_copy(update={"actors": [low]})
    sunk = storm_film.bake_storm(bad, low)[0]
    assert any("thick of the clouds" in e for e in storm_film.check(bad, low, sunk["height_km"], sunk["glass"])[0])


def test_glass_grows_smoothly():
    keys = [(0, 0), (10, 0), (12, 1), (20, 1.4)]
    v = np.array([glass_at(keys, t) for t in np.arange(0, 25, 0.05)])
    assert v[0] == 0 and v[-1] == 1.4 and (np.diff(v) >= 0).all() and np.diff(v).max() < 0.05


def test_pictures(film, drawn):
    space, dry, storm = (drawn.frame(t, 0.0, 1, 0.0).astype(float) for t in (0.0, 20.0, 30.0))
    for img in (space, dry, storm):
        assert np.isfinite(img).all() and img.max() > 150
    lit = space[space.max(axis=2) > 80]
    assert len(lit) > 3000 and (lit[:, 2] > lit[:, 0] + 20).mean() > 0.95            # a deep blue planet
    assert (dry[:90].mean(axis=2) < 25).mean() > 0.9                                 # black sky, where the words go
    # Streaks lie along the wind: brightness changes far more from row to row than along a row.
    sky = storm[20:150, 130:].mean(axis=2)
    assert np.abs(np.diff(sky, axis=0)).mean() > 1.5 * np.abs(np.diff(sky, axis=1)).mean()
    assert sky.mean() > 2 * dry[20:150, 130:].mean()
    assert np.array_equal(drawn.frame(30.0, 0.0, 1, 0.0), drawn.frame(30.0, 0.0, 1, 0.0))
