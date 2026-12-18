"""Rig v6 Phase 1 lighting/look tests (headless; no Blender render).

Covers: SunLight always present from true heliocentric sun direction
(bake ``sun_dir_scene`` + declared fallback), HYG starfield default on,
atmosphere rim masked by sun incidence NdotL, ambient emission down to
0.01, two-tier bloom, vignette, ladder-star smooth shading + emission
link, and ring backscatter readability. Blender node graphs are
asserted from source/AST; the pure bake/runner helpers run directly.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _func_src(rel: str, name: str) -> str:
    tree = ast.parse(_src(rel))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(_src(rel), node) or ""
    raise AssertionError(f"{name} not found in {rel}")


# ---------------------------------------------------------------- LookSpec

def test_look_spec_v6_defaults() -> None:
    from sim_core.spec_schema import LookSpec

    look = LookSpec()
    assert look.starfield is True
    assert look.ambient_emission == pytest.approx(0.01)
    # Two-tier bloom: tight core + wide halo.
    assert look.bloom_core_threshold == pytest.approx(0.7)
    assert look.bloom_core_strength == pytest.approx(0.5)
    assert look.bloom_halo_threshold == pytest.approx(0.9)
    assert look.bloom_halo_strength == pytest.approx(0.35)
    assert look.vignette_strength == pytest.approx(0.15)


def test_look_spec_legacy_bloom_alias_syncs_to_core() -> None:
    from sim_core.spec_schema import LookSpec

    legacy = LookSpec(bloom_threshold=0.9, bloom_strength=0.2)
    assert legacy.bloom_core_threshold == pytest.approx(0.9)
    assert legacy.bloom_core_strength == pytest.approx(0.2)
    core = LookSpec(bloom_core_threshold=0.8, bloom_core_strength=0.4)
    assert core.bloom_threshold == pytest.approx(0.8)
    assert core.bloom_strength == pytest.approx(0.4)


# ------------------------------------------------------------- sun direction

def test_sun_dir_scene_from_scene_anchor_without_drawn_sun() -> None:
    from sim_core.composable_bake import _sun_dir_scene

    # Saturn at heliocentric scene position, Sun not drawn (origin).
    anchor = {"saturn": np.array([[3.0, 4.0, 0.0], [0.0, -2.0, 0.0]])}
    unit, source = _sun_dir_scene(2, anchor, {}, np.zeros((2, 3)), ["Saturn"])
    assert source == "scene_anchor:saturn"
    assert unit[0] == pytest.approx([-0.6, -0.8, 0.0])
    assert unit[1] == pytest.approx([0.0, 1.0, 0.0])
    assert np.linalg.norm(unit, axis=-1) == pytest.approx([1.0, 1.0])


def test_sun_dir_scene_from_heliocentric_phys_and_fallback() -> None:
    from sim_core.composable_bake import SUN_FALLBACK_DIRECTION, _sun_dir_scene

    phys = {"earth": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}
    unit, source = _sun_dir_scene(2, {}, phys, np.zeros((2, 3)), ["Earth"])
    assert source == "heliocentric_phys:earth"
    assert unit[0] == pytest.approx([-1.0, 0.0, 0.0])

    unit, source = _sun_dir_scene(3, {}, {}, np.zeros((3, 3)), ["Europa"])
    assert source == "fallback_declared"
    assert unit == pytest.approx(np.tile(SUN_FALLBACK_DIRECTION, (3, 1)))


def test_runner_sun_dir_array_fallback_and_normalization() -> None:
    from blender_kit.scene_runner import _sun_dir_array

    assert _sun_dir_array({}, {}, 2) == pytest.approx(
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    arr = _sun_dir_array(
        {"sun_dir_scene": np.array([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0]])},
        {"lighting": {"sun_dir_key": "sun_dir_scene"}}, 2)
    assert arr[0] == pytest.approx([0.0, 0.6, 0.8])
    assert arr[1] == pytest.approx([1.0, 0.0, 0.0])  # declared fallback


def test_bake_exports_sun_dir_and_lighting_contract() -> None:
    bake = _src("sim_core/composable_bake.py")
    assert 'npz_payload["sun_dir_scene"]' in bake
    assert 'summary["sun_dir_source"]' in bake
    assert 'pkg["lighting"]' in bake
    assert '"sun_fallback_direction"' in bake
    assert "_write_default_bg_stars(spec, out_path, resolved_data, summary)" in bake


# ---------------------------------------------------------------- starfield

def _spec(starfield: bool = True, actors: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        look=SimpleNamespace(starfield=starfield), actors=actors or [])


def test_starfield_default_on_and_auto_disable() -> None:
    from sim_core.composable_bake import _starfield_enabled

    assert _starfield_enabled(_spec())[0] is True
    assert _starfield_enabled(_spec(starfield=False))[0] is False
    matte = [SimpleNamespace(kind="potential_sheet", palette="matte_grey")]
    assert _starfield_enabled(_spec(actors=matte))[0] is False
    neon = [SimpleNamespace(kind="potential_sheet", palette="neon")]
    assert _starfield_enabled(_spec(actors=neon))[0] is True


def test_default_bg_stars_written_on_far_sphere(tmp_path: Path) -> None:
    from sim_core.composable_bake import BG_STARS_RADIUS_UNITS, _write_default_bg_stars

    summary: dict = {"credits": []}
    _write_default_bg_stars(_spec(), tmp_path, REPO / "data", summary)
    assert summary["bg_stars_source"] == "hyg_default"
    assert summary["bg_stars_count"] > 150
    with np.load(tmp_path / "bg_stars_hyg.npz") as bg:
        xyz = bg["scene_xyz"].astype(np.float64)
        assert len(xyz) == summary["bg_stars_count"]
        assert np.linalg.norm(xyz, axis=-1) == pytest.approx(
            BG_STARS_RADIUS_UNITS, rel=1e-5)
        assert np.isfinite(bg["mag"]).all()


def test_runner_starfield_gate_respects_look() -> None:
    runner = _src("blender_kit/scene_runner.py")
    assert 'look_cfg.get("starfield", True)' in runner
    assert "HYG_Starfield" in runner


# ------------------------------------------------------- SunLight always on

def test_sun_light_always_created_directional_or_point() -> None:
    body = _func_src("blender_kit/scene_runner.py", "_ensure_sun_lights")
    # Drawn Sun: point light parented to it (true per-body direction).
    assert 'type="POINT"' in body and "sun_light.parent = sun_obj" in body
    # No drawn Sun: directional SUN from baked sun_dir_scene.
    assert 'type="SUN"' in body and "_orient_directional_light(sun_light, sun_dir0)" in body
    assert '"SunLight"' in body and '"SunFill"' in body
    runner = _src("blender_kit/scene_runner.py")
    # Called unconditionally after the actor loop, oriented per frame.
    assert "_ensure_sun_lights(" in runner
    assert "if sun_light_is_directional:" in runner
    assert "_orient_directional_light(sun_light_obj, sun_dir_f)" in runner
    # The old defect: light only inside the drawn-Sun branch.
    assert "sun_light_added" not in runner


# ------------------------------------------------------------- bloom/vignette

def test_two_tier_bloom_and_vignette_compositor() -> None:
    body = _func_src("blender_kit/scene_runner.py", "_setup_look_compositor")
    assert body.count("CompositorNodeGlare") == 2
    assert '"BloomCore"' in body and '"BloomHalo"' in body
    assert "bloom_core_threshold" in body and "bloom_halo_threshold" in body
    # Legacy single-tier package fields map to the core tier.
    assert 'look_cfg.get("bloom_threshold", 0.7)' in body
    assert "CompositorNodeEllipseMask" in body
    assert "vignette_strength" in body
    # Alpha preserved through the vignette.
    assert 'sep.outputs["Alpha"]' in body and 'combine.inputs["Alpha"]' in body


# ----------------------------------------------------------------- materials

def test_ambient_emission_defaults_at_most_001() -> None:
    from blender_kit import materials as m

    for fn in (m.make_planet_pbr_material, m.make_saturn_ring_material,
               m.make_uranus_ring_material, m.make_moon_material,
               m.make_regolith_material, m.make_hero_planet):
        default = inspect.signature(fn).parameters["ambient_emission"].default
        assert default <= 0.01, fn.__name__
    src = _src("blender_kit/materials.py")
    assert "ambient_emission=0.18" not in src  # schematic matte lifted too


def test_atmosphere_rim_masked_by_sun_incidence() -> None:
    body = _func_src("blender_kit/materials.py", "make_atmosphere_rim_material")
    assert "DOT_PRODUCT" in body                     # NdotL
    assert 'sun_xyz.name = "SunDirection"' in body   # runner-updatable
    assert "ShaderNodeMapRange" in body              # smooth terminator band
    assert "-0.15" in body and "0.35" in body
    # Rim strength is the fresnel term times the day mask, not fresnel alone.
    assert "rim_masked" in body
    hero = _func_src("blender_kit/materials.py", "make_hero_planet")
    assert "sun_direction=eff_sun_dir" in hero


def test_ring_readability_backscatter_umbra_cut() -> None:
    body = _func_src("blender_kit/materials.py", "_build_ring_material")
    assert "backscatter_emission" in body
    assert "float(ambient_emission) + float(backscatter_emission)" in body
    # Backscatter rides the same lit_fac umbra term as ambient.
    assert "emit_mul.inputs[1].default_value" in body
    from blender_kit import materials as m

    saturn = inspect.signature(m.make_saturn_ring_material).parameters
    assert saturn["backscatter_emission"].default > 0.0
    assert saturn["ambient_emission"].default <= 0.01


def test_sun_direction_nodes_updated_per_frame() -> None:
    runner = _src("blender_kit/scene_runner.py")
    assert '"SunDirection" in mat.node_tree.nodes' in runner
    # Body's own materials (Earth night mask) plus children (rim/ring).
    assert 'for holder in (bt["obj"], *bt["obj"].children)' in runner
    materials = _src("blender_kit/materials.py")
    assert materials.count('name = "SunDirection"') >= 3  # night, ring, rim


# ------------------------------------------------------------- ladder star

def test_ladder_star_smooth_shading_and_emission_link() -> None:
    star = _func_src("blender_kit/morphology.py", "build_star")
    assert "poly.use_smooth = True" in star
    mat = _func_src("blender_kit/morphology.py", "build_star_material")
    # No greyscale ramp into Emission Strength (the grey-ball defect).
    assert "ShaderNodeValToRGB" not in mat
    assert "MULTIPLY_ADD" in mat
    assert 'emit.inputs["Strength"]' in mat
    from blender_kit.morphology import build_star_material

    strength = inspect.signature(build_star_material).parameters["strength"].default
    assert strength is None  # resolves via star_hdr_strength(teff)
    from blender_kit.materials import star_hdr_strength

    # Above the 0.7 bloom core threshold, below the AgX white clip:
    # the old flat 6.5 default gave 92.0% whiteout on the ladder gate.
    assert 0.7 < star_hdr_strength(5778.0) < 1.5
