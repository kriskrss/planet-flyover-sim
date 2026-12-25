"""The rule for films set under a bright sky: who may use it, and what it still refuses."""
import numpy as np
import pytest

from verify.verify_visual_craft import check_visual_craft, sky_metrics, sky_problems, under_bright_sky


def space():
    f = np.zeros((480, 270, 3), np.uint8)
    f[200:330, 60:210] = 210
    return f


def canyon():
    """Bright everywhere, with deep shadow and sunlit rock."""
    ramp = np.linspace(40, 190, 480)[:, None] + np.linspace(-15, 15, 270)[None]
    return np.repeat(ramp[..., None], 3, axis=2).astype(np.uint8)


@pytest.mark.parametrize("actors, yes", [
    ([{"kind": "jupiter_fall"}], True),
    ([{"kind": "ground_flight", "world": "mars_coprates"}], True),
    ([{"kind": "ground_flight", "world": "moon_tycho"}], False),
    ([{"kind": "ground_flight"}], False),
    ([{"kind": "storm_flight"}], False),
    ([{"kind": "kit_scene", "bright_sky": True}], False),
    (None, False),
])
def test_only_scenes_with_a_sky_get_the_rule(actors, yes):
    assert under_bright_sky(actors) is yes


def test_a_good_sky_passes_only_with_the_rule():
    assert not check_visual_craft(space(), canyon())["passed"]
    assert check_visual_craft(space(), canyon(), bright_sky=True)["passed"]


def test_the_first_frame_still_needs_black():
    report = check_visual_craft(canyon(), canyon(), bright_sky=True)
    assert any(e.startswith("frame_0000 scene occupancy") for e in report["errors"])


def test_haze_burnt_and_empty_pictures_still_fail():
    haze = (canyon() * 0.25 + 110).astype(np.uint8)
    burnt = np.clip(canyon() * 2.4 + 40.0, 0, 255).astype(np.uint8)
    for bad, word in ((haze, "hazy"), (burnt, "burnt white"), (np.full_like(haze, 120), "hazy")):
        assert any(word in p for p in sky_problems(sky_metrics(bad)))
        assert not check_visual_craft(space(), bad, bright_sky=True)["passed"]
    assert not check_visual_craft(space(), np.zeros_like(haze), bright_sky=True)["passed"]
