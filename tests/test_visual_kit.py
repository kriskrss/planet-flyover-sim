"""The visual kit, its starter film, preflight and the start file."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_core import kit_scene as ks
from sim_core.spec_schema import FilmSpec

ROOT = Path(__file__).resolve().parent.parent
RAW = yaml.safe_load((ROOT / "films/starter-kit-scene/spec.yaml").read_text())


def film(**changes) -> FilmSpec:
    d = copy.deepcopy(RAW)
    d["actors"][0].update(changes)
    return FilmSpec.model_validate(d)


def test_starter_film_is_clean_and_true_to_scale():
    s = film()
    assert ks.check_scene(s, 1080, 1920)[0] == []
    assert ks.true_sizes(s.actors[0])
    track, truth = ks.bake_kit(s, s.actors[0])
    assert truth["kit_sun_width_earths"] == pytest.approx(109.2, abs=0.1)
    assert track["width_km"][0] == pytest.approx(12742.0)
    assert track["width_km"][-1] == pytest.approx(1391400.0)


def test_orbit_keeps_its_radius_and_follows_a_moving_parent():
    a = film(bodies=[
        {"name": "S", "look": "sun", "radius": 1.0, "drift": [1.0, 0.0, 0.5]},
        {"name": "P", "look": "mars", "radius": 0.2,
         "orbit": {"around": "S", "radius": 4.0, "period_sec": 9.0, "tilt_deg": 35.0}},
    ]).actors[0]
    t = np.linspace(0.0, 20.0, 50)
    gap = ks.flat_position(a, a.bodies[1], t) - ks.flat_position(a, a.bodies[0], t)
    assert np.allclose(np.linalg.norm(gap, axis=1), 4.0)


@pytest.mark.parametrize("bodies, words", [
    ([{"name": "A", "look": "sun", "radius": 1.0, "real_radius_km": 5.0}], "source"),
    ([{"name": "A", "look": "sun", "radius": 1.0,
       "orbit": {"around": "B", "radius": 1.0, "period_sec": 5.0}}], "not a body"),
    ([{"name": "A", "look": "sun", "radius": 1.0,
       "orbit": {"around": "B", "radius": 1.0, "period_sec": 5.0}},
      {"name": "B", "look": "mars", "radius": 1.0,
       "orbit": {"around": "A", "radius": 1.0, "period_sec": 5.0}}], "orbiting itself"),
])
def test_bad_bodies_are_refused_in_plain_words(bodies, words):
    with pytest.raises(ValueError, match=words):
        film(bodies=bodies)


def test_scene_check_catches_common_mistakes():
    s = film()
    s.camera.keyframes[0].dist = 0.1
    s.actors[0].bodies[1].radius = 0.05
    text = " ".join(ks.check_scene(s, 1080, 1920)[0])
    assert "radii of Earth" in text and "drawn smaller" in text
    s = film()
    s.packaging.hero_object = "Pluto"
    assert "hero_object" in " ".join(ks.check_scene(s, 1080, 1920)[0])


def test_black_hole_in_a_kit_film_turns_on_the_black_hole_check():
    from tools.gate_results import _raw_has_black_hole
    from verify.verify_bh_shadow import spec_has_black_hole

    d = copy.deepcopy(RAW)
    assert not _raw_has_black_hole(d)
    d["actors"][0]["bodies"].append({"name": "Dark one", "look": "black_hole", "radius": 0.5})
    assert _raw_has_black_hole(d) and spec_has_black_hole(FilmSpec.model_validate(d))


def test_preflight_flags_text_on_a_body_and_ignores_hidden_ones():
    from tools.preflight import spans, text_hits

    s = film()
    where = lambda t: {"Mars": {"u": 200.0, "v": 1400.0, "r_px": 60.0, "in_frame": True}}  # noqa: E731
    truth = {"kit_width_km": np.full(900, 1.0)}
    bright, dark = np.full((60, 640, 360), 200), np.zeros((60, 640, 360))
    assert any("counter sits on Mars" in x for x in text_hits(s, truth, {}, where, bright))
    assert text_hits(s, truth, {}, where, dark) == []
    assert spans([1.0, 1.5, 4.0], 0.5) == [(1.0, 2.0), (4.0, 4.5)]


def test_preflight_measures_a_frozen_picture_and_a_moving_one():
    from tools.preflight import still_moments
    from verify.verify_motion import FREEZE_FLOW_THRESHOLD

    s = film()
    s.duration_sec = 3.0
    noise = np.random.default_rng(3).integers(0, 255, (60, 40), dtype=np.uint8)
    big = np.kron(noise, np.ones((16, 16), dtype=np.uint8))
    rgb = np.repeat(big[..., None], 3, axis=2)
    frozen = still_moments(lambda t: rgb[:, :540], s, 1080, 1920)
    moving = still_moments(lambda t: np.roll(rgb, int(round(t * 90)), 1)[:, :540], s, 1080, 1920)
    assert max(frozen.values()) < FREEZE_FLOW_THRESHOLD < min(moving.values())


def test_every_file_and_command_named_in_the_guides_exists():
    make = (ROOT / "Makefile").read_text()
    for doc in ("AGENTS.md", "VISUAL-KIT.md", "RIG-SCENE-GUIDE.md"):
        text = (ROOT / doc).read_text()
        for name in re.findall(r"`([\w./-]+\.(?:md|py|jpg))`", text):
            if name.startswith("out/") or name in ("SCRIPT.md", "GATE.md"):
                continue
            assert (ROOT / name).exists(), f"{doc} names {name}"
        for target in re.findall(r"make ([a-z-]+) SLUG", text):
            assert re.search(rf"^{target}:", make, re.M), f"{doc} names make {target}"
