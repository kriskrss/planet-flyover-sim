"""Rig v6 Phase 6 wiring tests (headless; no Blender render).

Covers the Spark BLOCKED fix: Phase 6 declarations survive schema
load (look.phase6_*, scale_map.phase6, actor blocks), LookSpec
forbids unknown keys, T6.1 to T6.8 guards fail on negative cases
at schema, Gate A2 and runner level, bake emits the truth keys
the proof claims read, and the runner dispatches Phase 6 builders
with declared-but-not-drawn failures. The three heavy particle
proofs (geminids, three-body, tde) bake only with
PHASE6_FULL_PROOFS=1; the rest bake in the default run.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]

PROOFS = [
    "milky-way-halo-to-andromeda",
    "geminids-phaethon-stream",
    "earthset-over-lunar-limb",
    "planets-at-moon-distance-horizon",
    "planet-day-lengths-spin-race",
    "ton618-kerr-strands-and-subrings",
    "pulsar-lighthouse-light-cylinder",
    "three-body-bh-ns-wd-tidal-stream",
    "ton618-vs-1000-pulsars",
    "tde-jet-from-earth-night-sky",
    "gravity-no-down-prem-earth",
]
HEAVY = {
    "geminids-phaethon-stream",
    "three-body-bh-ns-wd-tidal-stream",
    "tde-jet-from-earth-night-sky",
}
FAST_PROOFS = [s for s in PROOFS if s not in HEAVY]


def _raw(slug: str) -> dict:
    return yaml.safe_load(
        (REPO / "films" / slug / "spec.yaml").read_text(
            encoding="utf-8"))


def _script(slug: str) -> str:
    path = REPO / "films" / slug / "SCRIPT.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ------------------------------------------------------------- schema load

@pytest.mark.parametrize("slug", PROOFS)
def test_proof_specs_load(slug: str) -> None:
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films" / slug / "spec.yaml")
    assert spec.slug == slug


def test_declarations_survive_load() -> None:
    from sim_core.spec_schema import load_spec

    def load(slug: str):
        return load_spec(REPO / "films" / slug / "spec.yaml")

    earthset = load("earthset-over-lunar-limb")
    limb = earthset.scale_map.phase6.limb_foreground
    assert limb is not None and limb.camera_altitude_km == 18.0
    assert limb.claim_real_topography is False

    planets = load("planets-at-moon-distance-horizon")
    horizon = planets.scale_map.phase6.horizon_landmark
    assert horizon is not None and horizon.sun_engulfment_reveal
    assert "Sun" in horizon.bodies

    spin = load("planet-day-lengths-spin-race")
    shape = spin.scale_map.phase6.script_shape
    assert shape is not None
    assert shape.script_shape == "simultaneous_spin_race"
    assert shape.layout_mode == "comparative_lineup"
    assert shape.caption_essay is not None
    grid = spin.scale_map.phase6.reference_grid
    assert grid is not None and len(grid.cells) == 8

    kerr = load("ton618-kerr-strands-and-subrings")
    assert kerr.look.phase6_disc_strands == "mri_filaments"
    assert kerr.look.phase6_spin_a_star == pytest.approx(0.6)
    assert kerr.look.phase6_spin_status == "assumed_model"
    assert kerr.look.phase6_geodesic_orders == [0, 1, 2, 3]

    pulsar = load("pulsar-lighthouse-light-cylinder")
    assert pulsar.look.phase6_pulsar_magnetosphere is True
    assert pulsar.look.phase6_period_s == pytest.approx(0.0337)
    assert pulsar.look.phase6_closed_loops == 12
    assert pulsar.look.phase6_open_lines == 16

    three = load("three-body-bh-ns-wd-tidal-stream")
    ensemble = next(a.ensemble for a in three.actors
                    if getattr(a, "ensemble", None))
    assert ensemble.selected_seed == 6103
    assert ensemble.pn_order == "1PN"
    tidal = next(a.tidal_disruption for a in three.actors
                 if getattr(a, "tidal_disruption", None))
    assert tidal.visible_before_breach is False
    assert three.score.sonification is not None

    capture_film = load("ton618-vs-1000-pulsars")
    capture = next(a.capture for a in capture_film.actors
                   if getattr(a, "capture", None))
    assert capture.capture_radius_rs == pytest.approx(2.598)
    assert capture.counter_keys == [
        "swallowed_count", "survived_count"]

    gravity = load("gravity-no-down-prem-earth")
    vector = next(a.vector_field for a in gravity.actors
                  if getattr(a, "vector_field", None))
    assert vector.shell_radii_re[0] == pytest.approx(1.0)
    assert "PREM" in vector.source_note

    geminids = load("geminids-phaethon-stream")
    meteor = next(a.meteor_stream for a in geminids.actors
                  if getattr(a, "meteor_stream", None))
    assert meteor.zhr == 150
    assert meteor.peak_month_day == "12-14"


def test_look_spec_forbids_unknown_keys() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(ValidationError):
        LookSpec(phase6_not_a_field=True)
    # Declared Phase 6 fields still load.
    look = LookSpec(phase6_spin_a_star=0.6,
                    phase6_spin_status="assumed_model")
    assert look.phase6_spin_a_star == pytest.approx(0.6)


def test_declaration_blocks_forbid_unknown_keys() -> None:
    from sim_core.spec_schema import CaptureSpec, EnsembleSpec

    with pytest.raises(ValidationError):
        CaptureSpec(capture_radius_rs=2.598, bogus_key=1)
    with pytest.raises(ValidationError):
        EnsembleSpec(ledger="x.json", selected_seed=1,
                     pn_order="1PN", bogus_key=1)


# ------------------------------------------------------- schema T6 guards

def test_schema_pulsar_undamped_spin_fails() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(ValidationError):
        LookSpec(phase6_pulsar_magnetosphere=True,
                 phase6_period_s=0.0337,
                 phase6_spin_mode="true",
                 phase6_visual_rev_per_sec=29.7)
    with pytest.raises(ValidationError):
        LookSpec(phase6_pulsar_magnetosphere=True,
                 phase6_period_s=0.0337,
                 phase6_spin_mode="damped_visual",
                 phase6_visual_rev_per_sec=6.0)


def test_schema_bh_strands_need_spin() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(ValidationError):
        LookSpec(phase6_disc_strands="mri_filaments")
    with pytest.raises(ValidationError):
        LookSpec(phase6_geodesic_orders=[0, 1, 1, 4],
                 phase6_spin_a_star=0.6,
                 phase6_spin_status="assumed_model")


def test_schema_capture_and_tidal_guards() -> None:
    from sim_core.spec_schema import FilmSpec

    raw = _raw("ton618-vs-1000-pulsars")
    bad = copy.deepcopy(raw)
    for actor in bad["actors"]:
        if actor.get("capture"):
            actor["capture"]["counter_keys"] = ["swallowed_count"]
    with pytest.raises(ValidationError):
        FilmSpec.model_validate(bad)

    raw = _raw("three-body-bh-ns-wd-tidal-stream")
    bad = copy.deepcopy(raw)
    for actor in bad["actors"]:
        if actor.get("tidal_disruption"):
            actor["tidal_disruption"]["visible_before_breach"] = True
    with pytest.raises(ValidationError):
        FilmSpec.model_validate(bad)

    bad = copy.deepcopy(raw)
    bad["packaging"]["hypothetical"] = False
    with pytest.raises(ValidationError):
        FilmSpec.model_validate(bad)


def test_schema_horizon_and_limb_guards() -> None:
    from sim_core.spec_schema import FilmSpec

    raw = _raw("planets-at-moon-distance-horizon")
    bad = copy.deepcopy(raw)
    bad["scale_map"]["phase6"]["horizon_landmark"][
        "sun_engulfment_reveal"] = False
    with pytest.raises(ValidationError):
        FilmSpec.model_validate(bad)

    raw = _raw("earthset-over-lunar-limb")
    bad = copy.deepcopy(raw)
    bad["scale_map"]["phase6"]["limb_foreground"][
        "claim_real_topography"] = True
    with pytest.raises(ValidationError):
        FilmSpec.model_validate(bad)


# ------------------------------------------------------------ A2 T6 guards

def test_a2_guards_pass_proofs() -> None:
    from verify.verify_claims import check_phase6_guards

    for slug in PROOFS:
        assert check_phase6_guards(
            _raw(slug), script_text=_script(slug)) == [], slug


def test_all_proofs_pass_gate_a() -> None:
    # Gate A is not opt-in: every proof spec and script passes
    # verify-spec, including attribution, scale and seed
    # disclosures, the halo D7 line, Mars in DE440s, and the
    # gravity beat-card word limit.
    from verify.verify_spec import verify_spec

    for slug in PROOFS:
        result = verify_spec(
            REPO / "films" / slug / "spec.yaml",
            script_path=REPO / "films" / slug / "SCRIPT.md")
        assert result.passed, (slug, result.errors)


def test_a2_tidal_bound_claim_is_not_opt_in() -> None:
    from verify.verify_claims import check_phase6_guards

    for slug in ("tde-jet-from-earth-night-sky",
                 "three-body-bh-ns-wd-tidal-stream"):
        raw = _raw(slug)
        raw["packaging"]["claims"] = [
            c for c in raw["packaging"]["claims"]
            if c.get("truth_key") != "tidal_bound_fraction"]
        errors = check_phase6_guards(
            raw, script_text=_script(slug))
        assert any("tidal_bound_fraction claim" in e
                   for e in errors), slug

        raw = _raw(slug)
        for claim in raw["packaging"]["claims"]:
            if claim.get("truth_key") == "tidal_bound_fraction":
                claim["tol"] = 0.5
        errors = check_phase6_guards(
            raw, script_text=_script(slug))
        assert any("tol must be" in e for e in errors), slug


def test_a2_t61_sun_without_reveal_fails() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("planets-at-moon-distance-horizon")
    raw["scale_map"]["phase6"]["horizon_landmark"][
        "sun_engulfment_reveal"] = False
    errors = check_phase6_guards(raw, script_text="")
    assert any("engulf" in e for e in errors)


def test_a2_t62_t63_spin_disclosure_fails() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("ton618-kerr-strands-and-subrings")
    # Strip cards and script: assumed and baseline wording vanish.
    raw["hud"]["cards"] = []
    raw["packaging"]["claims"] = []
    errors = check_phase6_guards(raw, script_text="")
    assert any("assumed" in e for e in errors)
    assert any("non-spinning baseline" in e for e in errors)
    raw["look"].pop("phase6_spin_a_star")
    errors = check_phase6_guards(raw, script_text="")
    assert any("declared together" in e for e in errors)


def test_a2_t64_ensemble_chain_fails() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("three-body-bh-ns-wd-tidal-stream")
    raw["packaging"]["hypothetical"] = False
    errors = check_phase6_guards(raw, script_text=_script(
        "three-body-bh-ns-wd-tidal-stream"))
    assert any("hypothetical" in e for e in errors)
    raw = _raw("three-body-bh-ns-wd-tidal-stream")
    for actor in raw["actors"]:
        if actor.get("ensemble"):
            actor["ensemble"]["pn_order"] = "2PN"
    errors = check_phase6_guards(raw, script_text="")
    assert any("pn_order" in e for e in errors)


def test_a2_t65_capture_accounting_fails() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("ton618-vs-1000-pulsars")
    for actor in raw["actors"]:
        if actor.get("capture"):
            actor["capture"]["counter_keys"] = ["swallowed_count"]
            actor["capture"]["expected_final"] = {
                "swallowed_count": 1, "survived_count": 1}
    errors = check_phase6_guards(raw, script_text="")
    assert any("counter_keys" in e for e in errors)
    assert any("does not sum" in e for e in errors)


def test_a2_t66_pulsar_damped_visual_fails() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("pulsar-lighthouse-light-cylinder")
    raw["look"]["phase6_spin_mode"] = "true"
    raw["look"]["phase6_visual_rev_per_sec"] = 29.7
    errors = check_phase6_guards(raw, script_text="")
    assert any("damped_visual" in e for e in errors)
    assert any("fps/6" in e for e in errors)


def test_a2_t67_caption_essay_and_source_note_fail() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("planet-day-lengths-spin-race")
    shape = raw["scale_map"]["phase6"]["script_shape"]
    shape["caption_essay"]["theoretical_interpretation"] = \
        "Giant impacts did it. Settled."
    shape["source_note_card_index"] = 0
    errors = check_phase6_guards(raw, script_text="")
    assert any("open or unresolved" in e for e in errors)
    assert any("Card 5" in e for e in errors)


def test_a2_t68_foreground_parallax_and_limb_fail() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("earthset-over-lunar-limb")
    raw["scale_map"]["phase6"]["foreground_parallax"] = {
        "context": "deep_space"}
    raw["scale_map"]["phase6"]["limb_foreground"][
        "claim_real_topography"] = True
    errors = check_phase6_guards(raw, script_text="")
    assert errors


def test_a2_meteor_and_vector_guards_fail() -> None:
    from verify.verify_claims import check_phase6_guards

    raw = _raw("geminids-phaethon-stream")
    for actor in raw["actors"]:
        if actor.get("meteor_stream"):
            actor["meteor_stream"]["zhr"] = 0
            actor["meteor_stream"]["citation"] = ""
    errors = check_phase6_guards(raw, script_text="")
    assert any("zhr" in e for e in errors)
    assert any("citation" in e for e in errors)

    raw = _raw("gravity-no-down-prem-earth")
    for actor in raw["actors"]:
        if actor.get("vector_field"):
            actor["vector_field"]["shell_radii_re"] = [0.5]
            actor["vector_field"]["source_note"] = ""
    errors = check_phase6_guards(raw, script_text="")
    assert any("shell radius" in e for e in errors)
    assert any("source_note" in e for e in errors)


# ------------------------------------------------------------------ runner

def test_runner_constants_mirror_schema() -> None:
    from blender_kit import scene_runner
    from sim_core import spec_schema

    assert scene_runner.PHASE6_PULSAR_CLOSED_LOOPS == \
        spec_schema.PHASE6_PULSAR_CLOSED_LOOPS
    assert scene_runner.PHASE6_PULSAR_OPEN_LINES == \
        spec_schema.PHASE6_PULSAR_OPEN_LINES
    assert scene_runner.PHASE6_FOREGROUND_CONTEXTS == \
        spec_schema.PHASE6_FOREGROUND_CONTEXTS
    assert scene_runner.PHASE6_SCRIPT_SHAPES == \
        spec_schema.PHASE6_SCRIPT_SHAPES


def test_runner_phase6_config_guards() -> None:
    from blender_kit.scene_runner import _phase6_config

    assert _phase6_config({})["black_hole"]["declared"] is False
    with pytest.raises(ValueError, match="damped_visual"):
        _phase6_config({
            "phase6_pulsar_magnetosphere": True,
            "phase6_period_s": 0.0337,
            "phase6_spin_mode": "true",
            "phase6_visual_rev_per_sec": 29.7})
    with pytest.raises(ValueError, match="declared together"):
        _phase6_config({"phase6_disc_strands": "mri_filaments"})
    with pytest.raises(ValueError, match="engulfs"):
        _phase6_config({}, {"phase6": {"horizon_landmark": {
            "bodies": ["Sun"], "sun_engulfment_reveal": False}}})
    with pytest.raises(ValueError, match="ring, belt or stream"):
        _phase6_config({}, {"phase6": {"foreground_parallax": {
            "context": "deep_space"}}})


def test_runner_bh_kwargs_target_rung_only() -> None:
    from blender_kit.scene_runner import _phase6_bh_kwargs, _phase6_config

    def builder(name, disc_strands=None, lensing_halo=False,
                geodesic_orders=(), spin_a_star=0.0):
        return name

    cfg = _phase6_config({
        "phase6_disc_strands": "mri_filaments",
        "phase6_spin_a_star": 0.6,
        "phase6_spin_status": "assumed_model",
        "phase6_lensing_halo": True,
        "phase6_geodesic_orders": [0, 1, 2, 3]})
    actor = {"phase6_black_hole": {
        "target_rung": "TON 618",
        "disc_strands": "mri_filaments",
        "lensing_halo": True,
        "geodesic_orders": [0, 1, 2, 3],
        "spin_a_star": 0.6}}
    kwargs = _phase6_bh_kwargs(builder, actor, "TON 618", cfg)
    assert kwargs["disc_strands"] == "mri_filaments"
    assert kwargs["geodesic_orders"] == (0, 1, 2, 3)
    assert kwargs["spin_a_star"] == pytest.approx(0.6)
    assert _phase6_bh_kwargs(builder, actor, "Sgr A*", cfg) == {}

    def bare_builder(name):
        return name

    with pytest.raises(RuntimeError, match="does not accept"):
        _phase6_bh_kwargs(bare_builder, actor, "TON 618", cfg)


def test_runner_dispatches_phase6_builders() -> None:
    src = (REPO / "blender_kit" / "scene_runner.py").read_text(
        encoding="utf-8")
    for needle in (
            "build_limb_foreground", "build_horizon_landmark_plate",
            "build_sky_disc", "build_sun_engulfment_reveal",
            "build_comparative_lineup",
            "build_pulsar_magnetosphere", "_build_vector_field",
            "visible_from_frame"):
        assert needle in src, needle


# ------------------------------------------------------------- Mars segment

def test_mars_ephemeris_fallback() -> None:
    from sim_core.composable_bake import _state_ssb
    from sim_core.constants import AU_TO_KM

    class FakeSegment:
        def compute_and_differentiate(self, jd):
            return (np.array([AU_TO_KM, 0.0, 0.0]),
                    np.array([0.0, AU_TO_KM, 0.0]))

    class FakeSpk:
        pairs = {(0, 4)}
        def __getitem__(self, seg):
            assert seg == (0, 4)
            return FakeSegment()

    class FakeJpl:
        _spk = FakeSpk()
        def state_ssb(self, body, jd):
            raise KeyError((4, 499))

    fallbacks: set[str] = set()
    pos, vel = _state_ssb(FakeJpl(), "Mars", 2461378.5, fallbacks)
    assert pos[0] == pytest.approx(1.0)
    assert vel[1] == pytest.approx(365.25)
    assert fallbacks


def test_mars_de440s_barycentre_fallback_real_kernel() -> None:
    # DE440s has no Mars-centre segment (4, 499). Gate A and the
    # bake read Mars through the same JPLEphemeris, so the
    # barycentre fallback lives there and both agree. The state
    # stays within a Mars radius scale of the DE421 centre state.
    from sim_core.catalogues import JPLEphemeris

    jd = 2461378.5
    jpl440 = JPLEphemeris(REPO / "data/de440s.bsp")
    jpl421 = JPLEphemeris(REPO / "data/de421.bsp")
    try:
        pos440, vel440 = jpl440.state_ssb("Mars", jd=jd)
        pos421, _ = jpl421.state_ssb("Mars", jd=jd)
    finally:
        jpl440.close()
        jpl421.close()
    assert np.all(np.isfinite(pos440))
    assert np.all(np.isfinite(vel440))
    assert np.linalg.norm(pos440 - pos421) < 1e-4  # AU, ~15,000 km


# -------------------------------------------------------------------- bake

def _bake_and_a2(slug: str, tmp_path: Path) -> dict:
    from sim_core.bake import bake_film
    from verify.verify_claims import main as a2_main

    out = tmp_path / slug
    bake_film(REPO / "films" / slug / "spec.yaml", out)
    rc = a2_main([
        str(REPO / "films" / slug / "spec.yaml"),
        str(out / "truth_summary.json")])
    assert rc == 0, slug
    return json.loads(
        (out / "truth_summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("slug", FAST_PROOFS)
def test_fast_proofs_bake_and_a2(slug: str, tmp_path: Path) -> None:
    summary = _bake_and_a2(slug, tmp_path)
    truth = summary.get("truth_summary", summary)
    assert truth


def test_bake_truth_keys(tmp_path: Path) -> None:
    halo = _bake_and_a2(
        "milky-way-halo-to-andromeda", tmp_path)
    halo = halo.get("truth_summary", halo)
    for key in ("milky_way_halo_display_radius_ly",
                "milky_way_halo_virial_radius_ly",
                "andromeda_distance_ly"):
        assert key in halo

    earthset = _bake_and_a2("earthset-over-lunar-limb", tmp_path)
    earthset = earthset.get("truth_summary", earthset)
    assert earthset["phase6_earth_moon_widths"] == pytest.approx(
        3.6671, abs=0.01)

    kerr = _bake_and_a2(
        "ton618-kerr-strands-and-subrings", tmp_path)
    kerr = kerr.get("truth_summary", kerr)
    assert kerr["ton618_subring_demagnification"] == pytest.approx(
        23.1407, abs=0.01)
    assert kerr["ton618_isco_rg"] == pytest.approx(3.829, abs=0.01)

    pulsar = _bake_and_a2(
        "pulsar-lighthouse-light-cylinder", tmp_path)
    pulsar = pulsar.get("truth_summary", pulsar)
    assert pulsar["crab_true_hz"] == pytest.approx(29.67, abs=0.1)
    assert pulsar["crab_light_cylinder_km"] == pytest.approx(
        1607.9, abs=1.0)

    gravity = _bake_and_a2("gravity-no-down-prem-earth", tmp_path)
    gravity = gravity.get("truth_summary", gravity)
    assert gravity["prem_g_surface_ms2"] == pytest.approx(
        9.82, abs=0.05)
    assert gravity["prem_g_centre_ms2"] == pytest.approx(0.0)
    with np.load(tmp_path / "gravity-no-down-prem-earth"
                 / "truth_frames.npz") as truth:
        sparkline = truth["prem_gravity_ms2"]
    spec = _raw("gravity-no-down-prem-earth")
    assert len(sparkline) == int(
        spec["duration_sec"] * spec["fps"])


def test_capture_conservation_baked(tmp_path: Path) -> None:
    summary = _bake_and_a2("ton618-vs-1000-pulsars", tmp_path)
    summary = summary.get("truth_summary", summary)
    assert summary["swallowed_count"] == 243
    assert summary["survived_count"] == 757
    assert summary["capture_radius_rs"] == pytest.approx(2.598)
    with np.load(tmp_path / "ton618-vs-1000-pulsars"
                 / "truth_frames.npz") as truth:
        swallowed = truth["swallowed_count"]
        survived = truth["survived_count"]
    assert np.all(swallowed + survived == 1000)


@pytest.mark.skipif(
    os.environ.get("PHASE6_FULL_PROOFS") != "1",
    reason="heavy particle proofs; set PHASE6_FULL_PROOFS=1")
@pytest.mark.parametrize("slug", sorted(HEAVY))
def test_heavy_proofs_bake_and_a2(slug: str, tmp_path: Path) -> None:
    summary = _bake_and_a2(slug, tmp_path)
    truth = summary.get("truth_summary", summary)
    if slug == "geminids-phaethon-stream":
        assert truth["meteor_stream_zhr"] == 150
        assert truth["meteor_stream_entry_speed_km_s"] == 35
        with np.load(tmp_path / slug / "truth_frames.npz") as data:
            dates = data["meteor_stream_date_jd"]
        assert len(dates) > 0 and dates[-1] > dates[0]
    if slug == "three-body-bh-ns-wd-tidal-stream":
        assert truth["ensemble_k"] == 20
        assert truth["ensemble_n"] == 246
        assert truth["tidal_breach_frame"] > 0
    if slug == "tde-jet-from-earth-night-sky":
        assert truth["fallback_time_days"] == pytest.approx(
            41.0, abs=1.0)
        assert truth["tidal_bound_fraction"] == pytest.approx(
            0.5, abs=0.2)
