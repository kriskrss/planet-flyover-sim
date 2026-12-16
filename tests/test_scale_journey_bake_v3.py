"""Scale-journey bake truth: first rung, size ratio, actor meta.

Regression for review finding 1: BH/star sizes baked as all 1.0 with a
false 1.0 ratio, and headlines naming the wrong first rung.
"""

import json
from pathlib import Path

import pytest

from sim_core.bake import bake_film
from verify.verify_claims import check_packaging
from sim_core.spec_schema import load_spec

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "slug,ladder,first_name,first_size",
    [
        ("galaxy-sizes-segue2-to-ic1101", "galaxies", "Willman 1", 160.0),
        ("black-holes-bh1-to-ton618", "black_holes", "Gaia BH2", 8.9),
    ],
)
def test_scale_journey_bake_first_rung_and_ratio(tmp_path, slug, ladder, first_name, first_size):
    spec_path = REPO / "films" / slug / "spec.yaml"
    summary = bake_film(spec_path, tmp_path / "out")
    assert summary[f"{ladder}_first_rung_name"] == first_name
    assert summary[f"{ladder}_first_rung_size"] == pytest.approx(first_size)
    assert summary[f"{ladder}_size_ratio"] > 1000.0

    pkg = json.loads((tmp_path / "out" / "scene_package.json").read_text())
    actor = next(a for a in pkg["actors"] if a["kind"] == "scale_journey")
    assert actor["names"][0] == first_name
    assert actor["sizes"][0] == pytest.approx(first_size)
    assert len(actor["morphology"]) == len(actor["names"])
    assert all(actor["morphology"])
    assert len(actor["teff_k"]) == len(actor["names"])

    spec = load_spec(spec_path)
    errors, _warnings = check_packaging(spec.packaging.model_dump(), summary)
    assert errors == []


def test_black_hole_first_shadow_diameter(tmp_path):
    summary = bake_film(
        REPO / "films" / "black-holes-bh1-to-ton618" / "spec.yaml", tmp_path / "out"
    )
    # Gaia BH2, 8.9 Msun: shadow diameter 2 * 2.598 r_s, about 137 km.
    assert summary["black_holes_first_shadow_diameter_km"] == pytest.approx(136.6, abs=1.0)
