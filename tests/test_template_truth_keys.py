"""Truth-key drift guards and headless Blender 5.3 import checks (Phase 2 side item 2)."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.blender_env import require_blender_ok
from blender_kit.truth_keys import (
    DENSE_ORBITING_BODY_KEYS,
    ORBITING_BODY_KEYS,
    load_orbiting_body_truth,
    pick_key,
)

REPO = Path(__file__).resolve().parents[1]
ALIAS_GROUPS = [set(ORBITING_BODY_KEYS), set(DENSE_ORBITING_BODY_KEYS)]


def _aliases_present(key: str, files: set[str]) -> bool:
    if key in files:
        return True
    for group in ALIAS_GROUPS:
        if key in group and group & files:
            return True
    return False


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


def _template_required_keys(template_path: Path) -> set[str]:
    tree = ast.parse(template_path.read_text(encoding="utf-8"))
    guarded: set[str] = set()
    read: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            isinstance(op, ast.In) for op in node.ops
        ):
            for left in [node.left]:
                if isinstance(left, ast.Constant) and isinstance(left.value, str):
                    guarded.add(left.value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "truth"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            read.add(node.slice.value)
    return read - guarded


def _declared_template(spec_path: Path) -> str | None:
    for line in spec_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^template:\s*(\S+)\s*$", line)
        if m:
            return m.group(1)
    return None


def test_every_films_template_keys_exist_in_its_truth() -> None:
    problems: list[str] = []
    films_dir = REPO / "films"
    for spec_path in sorted(films_dir.glob("*/spec.yaml")):
        slug = spec_path.parent.name
        template = _declared_template(spec_path)
        truth_path = spec_path.parent / "out" / "truth_frames.npz"
        if template is None or template == "composable" or not truth_path.exists():
            continue
        template_path = REPO / "blender_kit" / "templates" / f"{template}.py"
        if not template_path.exists():
            problems.append(f"{slug}: template file missing: {template}.py")
            continue
        required = _template_required_keys(template_path)
        with np.load(truth_path, allow_pickle=False) as truth:
            files = set(truth.files)
        missing = {k for k in required if not _aliases_present(k, files)}
        if missing:
            problems.append(
                f"{slug} (template {template}): truth lacks {sorted(missing)}"
            )
    assert not problems, "template/truth key drift:\n" + "\n".join(problems)


def test_all_blender_kit_modules_import_cleanly_in_blender53(tmp_path: Path) -> None:
    """Headless Blender 5.3 (--python-use-system-env) must import every blender_kit/**/*.py module."""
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


def test_kepler_orbit_dry_run_in_blender53(tmp_path: Path) -> None:
    """Direct kepler_orbit dry-run in headless Blender 5.3 against all three truths."""
    slugs = ("the-closest-planet", "sixteen-years-around-nothing", "halley-turns-around")
    script = tmp_path / "kepler_dry_run.py"
    script.write_text(
        f"""
import json, sys
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from blender_kit.templates.kepler_orbit import render_kepler_orbit_scene

repo = Path({str(REPO)!r})
out_root = Path({str(tmp_path)!r})
for slug in {slugs!r}:
    truth_p = repo / "films" / slug / "out" / "truth_frames.npz"
    manifest_p = repo / "films" / slug / "out" / "frame_manifest.json"
    out_dir = out_root / slug
    anchors_p = render_kepler_orbit_scene(
        truth_path=truth_p,
        out_dir=out_dir,
        manifest_path=manifest_p,
        preview=True,
        force=True,
        samples=2,
    )
    assert anchors_p.exists()
    data = json.loads(anchors_p.read_text(encoding="utf-8"))
    assert len(data["frames"]) > 0
    pngs = sorted((out_dir / "preview_3d").glob("frame_*.png"))
    assert len(pngs) >= 2
print("KEPLER_DRY_RUN_OK")
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, "Blender 5.3 kepler_orbit dry-run")
    assert "KEPLER_DRY_RUN_OK" in proc.stdout
