"""Rig v6 Phase 3 part C wiring tests (headless; no Blender render).

Covers the declarative Phase 3 actor features (solid cutaway walls,
hero world texture, DEM slope gain, aurora ovals, dipole loops,
magnetopause bow edge, solar wind streaks, eclipse umbra track):
schema defaults and guards, actor-to-look sync (look is the block
the scene package carries to the runner), the Gate A2 mirror with
the slope-gain SCRIPT disclosure, scene_runner package wiring, and
the three proof films (Europa oblique cutaway shot, script contract
Card 1 on each, slope gain disclosed in each SCRIPT.md).
Defaults are all off/neutral: existing films render unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]
PROOFS = ("inside-europa-ocean", "g5-solar-storm", "sky-eclipse-track")


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _raw(slug: str) -> dict:
    return yaml.safe_load(
        (REPO / f"films/{slug}/spec.yaml").read_text(encoding="utf-8"))


def _script(slug: str) -> str:
    return (REPO / f"films/{slug}/SCRIPT.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ schema

def test_phase3_defaults_are_off_and_backward_compatible() -> None:
    from sim_core.spec_schema import (
        EclipseActorSpec, InteriorActorSpec, LookSpec,
        MagnetosphereActorSpec, PHASE3_BOOL_FEATURES)

    look = LookSpec()
    for feature in PHASE3_BOOL_FEATURES:
        assert getattr(look, feature) is False, feature
    assert look.dem_slope_gain == 1.0
    interior = InteriorActorSpec(kind="interior", id="cut")
    assert interior.solid_cutaway_walls is False
    assert interior.hero_world_texture is False
    assert interior.dem_slope_gain == 1.0
    eclipse = EclipseActorSpec(kind="eclipse", id="cone")
    assert eclipse.eclipse_umbra_track is False
    assert eclipse.dem_slope_gain == 1.0
    mag = MagnetosphereActorSpec(kind="magnetosphere", id="shield")
    assert mag.aurora_ovals is False and mag.dipole_loops is False
    assert mag.magnetopause_bow_edge is False
    assert mag.solar_wind_streaks is False
    assert mag.dem_slope_gain == 1.0
    # Phase 1/2 defaults untouched.
    assert look.starfield is True and look.milky_way_band is False


def test_slope_gain_bounds_bind_even_when_unused() -> None:
    from sim_core.spec_schema import DEM_SLOPE_GAIN_MAX, LookSpec

    assert LookSpec(dem_slope_gain=DEM_SLOPE_GAIN_MAX).dem_slope_gain \
        == DEM_SLOPE_GAIN_MAX
    for bad in (0.0, -1.0, DEM_SLOPE_GAIN_MAX + 0.1):
        with pytest.raises(ValidationError, match="dem_slope_gain"):
            LookSpec(dem_slope_gain=bad)


def test_actor_declarations_sync_into_look() -> None:
    from sim_core.spec_schema import load_spec

    europa = load_spec(REPO / "films/inside-europa-ocean/spec.yaml")
    assert europa.look.solid_cutaway_walls is True
    assert europa.look.hero_world_texture is True
    assert europa.look.dem_slope_gain == 1.0
    g5 = load_spec(REPO / "films/g5-solar-storm/spec.yaml")
    assert g5.look.aurora_ovals is True and g5.look.dipole_loops is True
    assert g5.look.magnetopause_bow_edge is True
    assert g5.look.solar_wind_streaks is True
    assert g5.look.hero_world_texture is True
    assert g5.look.dem_slope_gain == 1.5
    sky = load_spec(REPO / "films/sky-eclipse-track/spec.yaml")
    assert sky.look.eclipse_umbra_track is True
    assert sky.look.hero_world_texture is True
    assert sky.look.dem_slope_gain == 1.5


def test_feature_without_drawing_actor_kind_fails_schema() -> None:
    from sim_core.spec_schema import FilmSpec, load_spec

    spec = load_spec(REPO / "films/inside-europa-ocean/spec.yaml")
    data = spec.model_dump()
    # Aurora ovals on an interior-only film draw nothing: hard error.
    data["look"]["aurora_ovals"] = True
    with pytest.raises(ValidationError, match="magnetosphere actor"):
        FilmSpec.model_validate(data)
    # Conflicting slope gains between look and actor are an error.
    data = load_spec(REPO / "films/g5-solar-storm/spec.yaml").model_dump()
    data["look"]["dem_slope_gain"] = 2.0
    with pytest.raises(ValidationError, match="dem_slope_gain"):
        FilmSpec.model_validate(data)


def test_existing_film_specs_still_load() -> None:
    from sim_core.spec_schema import load_spec

    for slug in ("probes-saturn-cassini", "voyager-light-day-v3",
                 "black-holes-bh1-to-ton618"):
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        assert spec.look.dem_slope_gain == 1.0
        assert spec.look.solid_cutaway_walls is False
        assert spec.look.eclipse_umbra_track is False


# ------------------------------------------------------------ verify guards

def test_verify_claims_phase3_guards() -> None:
    from verify.verify_claims import check_phase3_look_guards

    assert check_phase3_look_guards({}) == []
    clean = {"actors": [{"id": "shield", "kind": "magnetosphere",
                         "aurora_ovals": True, "dem_slope_gain": 1.5}]}
    assert check_phase3_look_guards(
        clean, "DEM slope gain 1.5: relief reads steeper.") == []

    # Slope gain other than 1.0 without the SCRIPT disclosure fails.
    errs = check_phase3_look_guards(clean, "No disclosure here.")
    assert any("slope gain 1.5" in e for e in errs)
    errs = check_phase3_look_guards(clean, None)
    assert any("not available" in e for e in errs)
    # A different gain in the script is not the declared disclosure.
    errs = check_phase3_look_guards(clean, "slope gain 2.0 applied")
    assert any("slope gain 1.5" in e for e in errs)
    # Neutral gain needs no disclosure.
    assert check_phase3_look_guards(
        {"look": {"dem_slope_gain": 1.0}}, "") == []
    # Over-cap and non-numeric gains fail raw, schema bypassed or not.
    assert check_phase3_look_guards({"look": {"dem_slope_gain": 9.0}}, "x")
    assert check_phase3_look_guards({"look": {"dem_slope_gain": "high"}}, "x")
    # Feature with no drawing actor kind fails.
    errs = check_phase3_look_guards({"look": {"aurora_ovals": True}}, "")
    assert any("magnetosphere actor" in e for e in errs)
    # Feature declared on the wrong actor kind fails.
    errs = check_phase3_look_guards(
        {"actors": [{"id": "cut", "kind": "interior",
                     "aurora_ovals": True}]}, "")
    assert any("does not draw" in e for e in errs)
    # Conflicting gains fail.
    errs = check_phase3_look_guards(
        {"look": {"dem_slope_gain": 2.0},
         "actors": [{"id": "cone", "kind": "eclipse",
                     "dem_slope_gain": 1.5}]},
        "slope gain 1.5 and slope gain 2.0")
    assert any("conflicting" in e for e in errs)


def test_verify_claims_main_wires_phase3_guards() -> None:
    assert "check_phase3_look_guards(spec, script_text=script_text)" \
        in _src("verify/verify_claims.py")


def test_phase3_constants_agree_across_modules() -> None:
    from blender_kit import scene_runner
    from sim_core import spec_schema
    from verify import verify_claims

    for mod in (spec_schema, scene_runner, verify_claims):
        assert mod.DEM_SLOPE_GAIN_MAX == pytest.approx(4.0)
        assert tuple(mod.PHASE3_BOOL_FEATURES) == \
            tuple(spec_schema.PHASE3_BOOL_FEATURES)
        assert dict(mod.PHASE3_FEATURE_ACTOR_KINDS) == \
            dict(spec_schema.PHASE3_FEATURE_ACTOR_KINDS)


# ------------------------------------------------------------- scene runner

def test_runner_phase3_config_defaults_and_guards() -> None:
    from blender_kit.scene_runner import _phase3_look_config

    cfg = _phase3_look_config({})
    assert cfg["dem_slope_gain"] == 1.0
    assert not any(cfg[f] for f in cfg if f != "dem_slope_gain")

    cfg = _phase3_look_config({"aurora_ovals": True,
                               "dem_slope_gain": 1.5})
    assert cfg["aurora_ovals"] is True and cfg["dem_slope_gain"] == 1.5
    with pytest.raises(ValueError, match="dem_slope_gain"):
        _phase3_look_config({"dem_slope_gain": 9.0})
    with pytest.raises(ValueError, match="dem_slope_gain"):
        _phase3_look_config({"dem_slope_gain": "high"})
    with pytest.raises(ValueError, match="aurora_ovals"):
        _phase3_look_config({"aurora_ovals": "yes"})


def test_phase3_builder_kwargs_explicit_and_fail_loud() -> None:
    from blender_kit.scene_runner import _phase3_builder_kwargs

    def builder(name="x", solid_walls=None, slope_gain=None):
        return name

    # Alias spellings resolve; undeclared stays explicit False / 1.0
    # so a builder auto-enabling on None cannot change legacy films.
    assert _phase3_builder_kwargs(
        builder, {"solid_cutaway_walls": True, "dem_slope_gain": 1.5},
        "interior actor cut") == {"solid_walls": True, "slope_gain": 1.5}
    assert _phase3_builder_kwargs(
        builder, {"solid_cutaway_walls": False, "dem_slope_gain": 1.0},
        "interior actor cut") == {"solid_walls": False, "slope_gain": 1.0}

    def legacy_builder(name="x"):
        return name

    # Undeclared feature the builder lacks: omitted, legacy render.
    assert _phase3_builder_kwargs(
        legacy_builder, {"solid_cutaway_walls": False,
                         "dem_slope_gain": 1.0},
        "interior actor cut") == {}
    # Declared feature the builder cannot draw: fail loud.
    with pytest.raises(RuntimeError, match="does not accept"):
        _phase3_builder_kwargs(
            legacy_builder, {"solid_cutaway_walls": True},
            "interior actor cut")
    with pytest.raises(RuntimeError, match="does not accept"):
        _phase3_builder_kwargs(
            legacy_builder, {"dem_slope_gain": 1.5},
            "interior actor cut")

    def kwargs_builder(name="x", **kwargs):
        return name

    assert _phase3_builder_kwargs(
        kwargs_builder, {"aurora_ovals": True},
        "magnetosphere actor shield") == {"aurora_ovals": True}


def test_phase3_actor_features_per_kind() -> None:
    from blender_kit.scene_runner import (
        _phase3_actor_features, _phase3_look_config)

    cfg = _phase3_look_config({"aurora_ovals": True,
                               "solid_cutaway_walls": True,
                               "dem_slope_gain": 1.5})
    mag = _phase3_actor_features("magnetosphere", {}, cfg)
    assert mag["aurora_ovals"] is True
    assert "solid_cutaway_walls" not in mag
    assert mag["dem_slope_gain"] == 1.5
    interior = _phase3_actor_features("interior", {}, cfg)
    assert interior["solid_cutaway_walls"] is True
    assert "aurora_ovals" not in interior
    # An actor record carrying its own declaration wins per feature.
    actor = {"aurora_ovals": False, "dem_slope_gain": 2.0}
    mag = _phase3_actor_features("magnetosphere", actor, cfg)
    assert mag["aurora_ovals"] is False and mag["dem_slope_gain"] == 2.0


def test_runner_wiring_call_sites() -> None:
    runner = _src("blender_kit/scene_runner.py")
    assert "phase3_cfg = _phase3_look_config(look_cfg)" in runner
    assert "_phase3_actor_features(str(kind), actor, phase3_cfg)" in runner
    assert runner.count("_phase3_builder_kwargs(") >= 5
    assert "phase3_kinds_seen" in runner
    assert "phase3_cfg=phase3_cfg" in runner


# ------------------------------------------------------------------- proofs

def test_europa_oblique_cutaway_shot() -> None:
    from sim_core.spec_schema import load_spec
    from verify.verify_visibility import check_shot_spec

    spec = load_spec(REPO / "films/inside-europa-ocean/spec.yaml")
    shot = spec.camera.shot
    assert shot is not None
    assert shot.preset == "oblique_cutaway_orbit"
    assert shot.hero == "origin"
    assert shot.secondary == "europa"
    assert shot.hero_radius_units == pytest.approx(6.0)
    assert spec.camera.raw_keyframe_waiver_reason is None
    # Oblique start, never top-down, cut never flattens to circles.
    kfs = spec.camera.keyframes
    assert kfs[0].azim_deg == pytest.approx(40.0)
    assert all(18.0 <= kf.elev_deg <= 45.0 for kf in kfs)
    assert all(kf.target == "origin" for kf in kfs)
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["shot_preset"] == "oblique_cutaway_orbit"
    assert metrics["shot_fill_frac_frame0"] == pytest.approx(0.63, abs=0.01)


@pytest.mark.parametrize("slug,hero,number,headline", [
    ("inside-europa-ocean", "Europa", 80,
     "Europa hides an ocean 80 km deep"),
    ("g5-solar-storm", "Earth", 5.7,
     "Earth shield shrinks to 5.7 radii"),
    ("sky-eclipse-track", "Moon shadow", 217,
     "Moon shadow spans 217 km of totality"),
])
def test_proof_script_contract_card1(slug, hero, number, headline) -> None:
    from verify.verify_claims import (
        check_phase3_look_guards, check_script_contract)

    raw = _raw(slug)
    packaging = raw["packaging"]
    assert packaging["script_contract"] == "v6"
    assert packaging["hero_object"] == hero
    assert packaging["hero_number"] == number
    assert packaging["comparison"] is False
    assert packaging["time_compression"]["factor"] > 1
    assert "times faster" in packaging["time_compression"]["disclosure"]
    card1 = " ".join(raw["hud"]["cards"][0]["headline"])
    assert card1 == headline
    assert len(headline.split()) < 8
    script = _script(slug)
    assert "times faster" in script
    assert "slope gain" in script.lower()
    errors, warnings = check_script_contract(raw, script)
    assert errors == [] and warnings == []
    assert check_phase3_look_guards(raw, script) == []


def test_proof_actor_declarations() -> None:
    europa = _raw("inside-europa-ocean")["actors"][0]
    assert europa["kind"] == "interior"
    assert europa["solid_cutaway_walls"] is True
    assert europa["hero_world_texture"] is True
    assert europa["dem_slope_gain"] == 1.0
    assert "slope gain 1.0" in _script("inside-europa-ocean").lower()

    g5 = _raw("g5-solar-storm")["actors"][0]
    assert g5["kind"] == "magnetosphere"
    for feature in ("aurora_ovals", "dipole_loops",
                    "magnetopause_bow_edge", "solar_wind_streaks",
                    "hero_world_texture"):
        assert g5[feature] is True, feature
    assert g5["dem_slope_gain"] == 1.5
    assert "slope gain 1.5" in _script("g5-solar-storm").lower()

    sky = [a for a in _raw("sky-eclipse-track")["actors"]
           if a["kind"] == "eclipse"][0]
    assert sky["eclipse_umbra_track"] is True
    assert sky["hero_world_texture"] is True
    assert sky["dem_slope_gain"] == 1.5
    assert "slope gain 1.5" in _script("sky-eclipse-track").lower()
