"""The short list of points in path.yaml really is the film's camera."""
import numpy as np
import pytest
import yaml

from tools.flight_path import ROOT, round_points, write

FILMS = sorted(p.parent.name for p in (ROOT / "films").glob("*/path.yaml"))


def _numbers(text: str) -> np.ndarray:
    s = yaml.safe_load(text)
    return np.array([[*g, *(k[q] for q in ("dist", "elev_deg", "azim_deg", "fov_x_deg", "roll_deg"))]
                     for g, k in zip(s["actors"][0]["guide"], s["camera"]["keyframes"], strict=True)], float)


@pytest.mark.parametrize("slug", FILMS)
def test_film_matches_its_path(slug):
    plan = yaml.safe_load((ROOT / "films" / slug / "path.yaml").read_text())
    radius = float(plan.get("radius_km", 0.0))
    points = round_points(plan["points"], radius) if plan["kind"] == "round" else plan["points"]
    old = (ROOT / "films" / slug / "spec.yaml").read_text()
    new = write(old, points, plan["reach"], plan["least_km"], radius, plan.get("centre", (0, 0, 0)))
    assert np.allclose(_numbers(old), _numbers(new), atol=1e-3)
    keep = lambda s: {k: v for k, v in yaml.safe_load(s).items() if k not in ("actors", "camera")}
    assert keep(old) == keep(new)


def test_round_path_keeps_its_height_and_refuses_the_ground():
    keys = [[0, -5000, 0, 100, 0, -10, 60, 0], [5, -2000, 0, 100, 0, -10, 60, 0], [10, 0, 0, 100, 0, -10, 60, 0]]
    for _t, x, y, z, *_ in round_points(keys, 6371.0):
        assert abs(np.hypot(np.hypot(x, y), z + 6371.0) - 6471.0) < 1e-6
    end = round_points(keys, 6371.0)[-1]
    assert np.allclose(end[1:6], [0, 0, 100, 0, -10], atol=1e-6)
    with pytest.raises(ValueError, match="above the ground"):
        round_points([[0, 0, 0, 1, 0, 0, 60, 0], [1, 0, 0, -1, 0, 0, 60, 0], [2, 0, 0, 1, 0, 0, 60, 0]], 6371.0)
