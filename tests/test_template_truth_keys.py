"""Truth-key drift guards and headless Blender 5.3 import checks (Phase 2 side item 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from blender_kit.truth_keys import (
    DENSE_ORBITING_BODY_KEYS,
    ORBITING_BODY_KEYS,
    load_orbiting_body_truth,
    pick_key,
)

REPO = Path(__file__).resolve().parents[1]


def test_pick_key_prefers_first_present() -> None:
    assert pick_key(["a", "b"], "x", "b", "a") == "b"
    assert pick_key(["planet_scene_xyz"], *ORBITING_BODY_KEYS) == "planet_scene_xyz"
    assert pick_key(["star_scene_xyz"], *ORBITING_BODY_KEYS) == "star_scene_xyz"


def test_pick_key_raises_with_context() -> None:
    with pytest.raises(KeyError, match="star_scene_xyz"):
        pick_key(["t_yr"], *ORBITING_BODY_KEYS)


def test_load_orbiting_body_truth_accepts_planet_and_star_spellings() -> None:
    kepler_truth = {
        "star_scene_xyz": np.ones((4, 3)),
        "dense_star_scene_xyz": np.ones((8, 3)),
        "dense_t_yr": np.linspace(0.0, 1.0, 8),
        "t_yr": np.linspace(0.0, 1.0, 4),
        "dist_au_frame": np.full(4, 1.7),
        "ellipse_scene_xyz": np.ones((12, 3)),
        "kepler_names": np.asarray(["S2"]),
    }
    res_k = load_orbiting_body_truth(kepler_truth)
    assert res_k["star_scene_xyz"].shape == (4, 3)
    assert res_k["dense_star_scene_xyz"].shape == (8, 3)
    assert res_k["body_name"] == "S2"

    planet_truth = {
        "planet_scene_xyz": np.ones((4, 8, 3)),
        "daily_planet_scene_xyz": np.ones((10, 8, 3)),
        "daily_t_yr": np.linspace(0.0, 1.0, 10),
        "t_yr": np.linspace(0.0, 1.0, 4),
        "planet_dist_au": np.ones((4, 8)),
        "planet_names": np.asarray(["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]),
        "sun_scene_xyz": np.zeros((4, 3)),
    }
    res_p = load_orbiting_body_truth(planet_truth)
    assert res_p["star_scene_xyz"].shape == (4, 3)
    assert res_p["dense_star_scene_xyz"].shape == (10, 3)
    assert res_p["body_name"] == "Mercury"
    assert res_p["sun_at_focus"] is True
    assert res_p["ellipse_scene_xyz"].shape[1] == 3


def test_all_blender_kit_modules_import_cleanly_in_blender53(tmp_path: Path) -> None:
    """Headless Blender 5.3 (--python-use-system-env) must import every blender_kit/**/*.py module."""
    import subprocess

    modules = sorted(
        ".".join(p.relative_to(REPO).with_suffix("").parts)
        for p in (REPO / "blender_kit").rglob("*.py")
        if p.name != "__init__.py"
    )
    script = tmp_path / "import_sweep.py"
    script.write_text(
        f"""
import importlib, sys
sys.path.insert(0, {str(REPO)!r})
for mod_name in {modules!r}:
    importlib.import_module(mod_name)
print(f"IMPORTED_ALL={{len({modules!r})}}")
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender 5.3 import sweep failed:\n{proc.stdout}\n{proc.stderr}"
    assert f"IMPORTED_ALL={len(modules)}" in proc.stdout
