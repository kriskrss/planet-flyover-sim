"""The flight into Saturn's rings: true numbers, a clear way through, and a picture that holds together."""
from pathlib import Path

import numpy as np
import pytest

from sim_core import ring_film
from sim_core.ground_film import camera_track
from sim_core.spec_schema import load_spec

SPEC = Path(__file__).resolve().parent.parent / "films" / "how-thick-are-saturns-rings" / "spec.yaml"


@pytest.fixture(scope="module")
def film():
    spec = load_spec(SPEC)
    return spec, spec.actors[0]


def test_numbers_and_counter(film):
    spec, actor = film
    track, truth = ring_film.bake_rings(spec, actor)
    assert 21 < truth["rings_wide_earths"] < 22
    # A sheet of paper with the shape of the rings: same width for its thickness.
    assert np.isclose(truth["rings_paper_km"] * 1000 / 0.0001, ring_film.RING_WIDE_KM * 1000 / 10, rtol=0.01)
    assert np.allclose(track["height_km"], np.maximum(camera_track(spec, actor)[:, 2], 0))
    assert ring_film.check(spec, actor, track["height_km"])[0] == []


def test_check_refuses_a_flight_that_never_goes_in(film):
    spec, actor = film
    high = actor.model_copy(update={"guide": [(t, x, y, z + 0.05) for t, x, y, z in actor.guide]})
    bad = spec.model_copy(update={"actors": [high]})
    height = ring_film.bake_rings(bad, high)[0]["height_km"]
    assert any("inside the rings" in e for e in ring_film.check(bad, high, height)[0])


def test_pictures(film):
    spec, actor = film
    r = ring_film.RingFilmRenderer(spec, actor.model_copy(update={"samples": 4}), 270, 480)
    far, inside = (r.frame(t, 0.0, 1, 0.0).astype(float) for t in (0.0, 24.0))
    for img in (far, inside):
        assert np.isfinite(img).all() and img.max() > 150
    assert (far.mean(axis=2) < 14).mean() > 0.5              # real black around Saturn
    # Ice fills the lower half when we are among it, and nothing blocks the lens.
    assert inside[300:].std() > 15 and (inside.mean(axis=2) < 14).mean() > 0.2
    assert np.array_equal(r.frame(24.0, 0.0, 1, 0.0), r.frame(24.0, 0.0, 1, 0.0))
