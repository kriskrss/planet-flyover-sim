"""The flight over the lava world: true numbers, a hidden star until the answer, and a picture that holds together."""
from pathlib import Path

import numpy as np
import pytest

from sim_core import lava_film
from sim_core.spec_schema import load_spec

SPEC = Path(__file__).resolve().parent.parent / "films" / "a-year-that-lasts-18-hours" / "spec.yaml"


@pytest.fixture(scope="module")
def film():
    spec = load_spec(SPEC)
    return spec, spec.actors[0]


@pytest.fixture(scope="module")
def drawn(film):
    spec, actor = film
    return lava_film.LavaFilmRenderer(spec, actor.model_copy(update={"samples": 4}), 270, 480)


def test_numbers(film, drawn):
    spec, actor = film
    track, truth = lava_film.bake_lava(spec, actor)
    assert 17.5 < truth["lava_year_hours"] < 18
    assert 59 < truth["lava_star_times_wider"] < 63
    # 65 times closer to a star 0.943 times as wide as the Sun.
    assert np.isclose(truth["lava_star_times_wider"], 0.943 * truth["lava_times_closer"], rtol=0.01)
    assert lava_film.check(spec, actor, track["height_km"], drawn.land)[0] == []


def test_check_refuses_an_early_sunrise_and_a_crash(film, drawn):
    spec, actor = film
    early = actor.model_copy(update={"sun": (0.0, 2.0)})
    height = lava_film.bake_lava(spec, actor)[0]["height_km"]
    assert any("already up" in e for e in lava_film.check(spec, early, height, drawn.land)[0])
    low = actor.model_copy(update={"guide": [(t, x, y, z - 1.7) for t, x, y, z in actor.guide]})
    bad = spec.model_copy(update={"actors": [low]})
    assert any("of the ground" in e for e in lava_film.check(bad, low, lava_film.bake_lava(bad, low)[0]["height_km"], drawn.land)[0])


def test_pictures(drawn):
    space, river, end = (drawn.frame(t, 0.0, 1, 0.0).astype(float) for t in (0.0, 20.0, 32.0))
    for img in (space, river, end):
        assert np.isfinite(img).all() and img.max() > 150
        assert (img[:90].mean(axis=2) < 20).mean() > 0.8          # real black above, where the words go
    # Lava glows red to yellow, never blue.
    bright = river[river.max(axis=2) > 200]
    assert len(bright) > 500 and (bright[:, 0] > bright[:, 2] + 20).mean() > 0.95
    # The star fills a good part of the width at the end, and is not there at the start.
    row = lambda img: (img[150:260].min(axis=2).max(axis=0) > 60).sum()
    assert row(end) > 100 and row(space) < 40
    assert np.array_equal(drawn.frame(20.0, 0.0, 1, 0.0), drawn.frame(20.0, 0.0, 1, 0.0))
