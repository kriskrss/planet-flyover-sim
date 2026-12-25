"""The world with two suns: true numbers, the second sun hidden until the answer, then red light on the clouds."""
from pathlib import Path

import numpy as np
import pytest

from sim_core import storm_film
from sim_core.spec_schema import load_spec
from sim_core.storm_flight_render import LOOKS, SECOND_WIDE, suns_at

SPEC = Path(__file__).resolve().parent.parent / "films" / "why-does-this-planet-have-two-sunsets" / "spec.yaml"


@pytest.fixture(scope="module")
def film():
    spec = load_spec(SPEC)
    return spec, spec.actors[0]


def test_numbers(film):
    spec, actor = film
    track, truth = storm_film.bake_storm(spec, actor)
    assert truth["storm_stars_days"] == pytest.approx(41.08) and truth["storm_away_ly"] == 245
    assert 8 < truth["storm_wide_earths"] < 9 and "storm_wind_km_h" not in truth
    assert SECOND_WIDE == pytest.approx(0.349, abs=0.002)
    errors, seen = storm_film.check(spec, actor, track["height_km"], track["glass"])
    assert errors == [] and seen["second_sun_sec"] > 24


def test_check_refuses_an_early_second_sun(film):
    spec, actor = film
    track, _ = storm_film.bake_storm(spec, actor)
    early = actor.model_copy(update={"second_sun": [(0, 0, 0, 0), (5, 0, 0, 0), (9, -12, 3, 1), (32, -12, 5, 1)]})
    assert any("peeks out" in e for e in storm_film.check(spec, early, track["height_km"], track["glass"])[0])
    never = actor.model_copy(update={"second_sun": [(0, 0, 0, 0), (32, 0, 0, 0)]})
    assert any("stand clear" in e for e in storm_film.check(spec, never, track["height_km"], track["glass"])[0])


def test_the_two_settings_go_together(film):
    _, actor = film
    with pytest.raises(ValueError, match="second_sun"):
        type(actor)(**{**actor.model_dump(), "world": "glass"})


def test_pictures(film):
    spec, actor = film
    r = storm_film.StormFilmRenderer(spec, actor.model_copy(update={"samples": 4}), 270, 480)
    before, after = (r.frame(t, 0.0, 1, 0.0).astype(float) for t in (22.0, 31.0))
    for img in (before, after):
        assert np.isfinite(img).all() and img.max() > 150
        assert (img[:100].mean(axis=2) < 25).mean() > 0.9                       # black sky, where the words go

    def red_at_second(img, t):
        cam, (_, two, _) = r.camera(t), suns_at(actor.sun_path, actor.second_sun, t)
        x, y, z = cam["axes"] @ two
        u, v = int(135 - cam["f"] * x / z), int(240 + cam["f"] * y / z)
        return img[v - 2:v + 3, u - 2:u + 3].mean(axis=(0, 1))

    red = red_at_second(after, 31.0)
    assert red[0] > 200 and red[0] > 2 * red[2]
    ground = lambda img: img[300:].mean(axis=(0, 1))
    assert ground(before)[2] > ground(after)[2] and ground(after)[0] > 2 * ground(after)[2]      # violet turns to red
    assert LOOKS["two_suns"]["star"] > 0.05
