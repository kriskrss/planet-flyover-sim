"""Rig v6 Phase 4 part C proof tests (headless; no Blender render).

Covers the two proof films and their declarations: the pulsar
flyby (single continuous 8.5x zoom, no picture in picture,
hypothetical on Card 1, live eccentricity counter, integrated
ejection), the Geminids stream (date counter, Earth night lights,
seasonal template), the schema declarations they ride on, the
Gate A2 hypothetical guard, and scene_runner Phase 4 wiring.
Defaults are all off: existing films render unchanged. The
sparkline and sim modules are other parts; these tests read the
truth keys those parts publish.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]
PULSAR = "pulsar-flyby-ejects-uranus"
GEMINIDS = "geminids-phaethon-stream"


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _raw(slug: str) -> dict:
    return yaml.safe_load(
        (REPO / f"films/{slug}/spec.yaml").read_text(encoding="utf-8"))


def _script(slug: str) -> str:
    return (REPO / f"films/{slug}/SCRIPT.md").read_text(encoding="utf-8")


def _merged(slug: str) -> dict:
    """Spec dict after series extends merge (what the gates see)."""
    from sim_core.spec_schema import load_spec

    return load_spec(REPO / f"films/{slug}/spec.yaml").model_dump()


# ------------------------------------------------------------------ schema

def test_phase4_defaults_are_off_and_backward_compatible() -> None:
    from sim_core.spec_schema import (
        HudCardSpec, LookSpec, PackagingSpec, ParticleSwarmActorSpec)

    look = LookSpec()
    assert look.earth_night_lights is False
    assert look.pulsar_beams is False
    assert look.pulsar_beams_citation == ""
    packaging = PackagingSpec()
    assert packaging.hypothetical is False
    assert packaging.hypothetical_basis == ""
    card = HudCardSpec(id="c1")
    assert card.counter_kind == "number"
    swarm = ParticleSwarmActorSpec(kind="particle_swarm", id="s")
    assert swarm.distribution == "ring"
    assert swarm.meteor_stream is None


def test_phase4_declaration_guards() -> None:
    from sim_core.spec_schema import (
        HudCardSpec, LookSpec, MeteorStreamSpec, ParticleSwarmActorSpec)

    # Beams without a citation do not load (D6).
    with pytest.raises(ValidationError, match="pulsar_beams_citation"):
        LookSpec(pulsar_beams=True)
    assert LookSpec(pulsar_beams=True,
                    pulsar_beams_citation="lighthouse model").pulsar_beams

    # Date counter needs its Julian-date truth key and a real format.
    with pytest.raises(ValidationError, match="counter_key"):
        HudCardSpec(id="c1", counter_kind="date")
    with pytest.raises(ValidationError, match="counter_date_format"):
        HudCardSpec(id="c1", counter_kind="date",
                    counter_key="meteor_stream_date_jd",
                    counter_date_format="%Y")
    card = HudCardSpec(id="c1", counter_kind="date",
                       counter_key="meteor_stream_date_jd")
    assert card.counter_date_format == "%b %d"

    # Meteor stream declaration and distribution must agree.
    stream = MeteorStreamSpec(
        shower_name="Geminids", parent_body="3200 Phaethon",
        peak_month_day="12-14", active_start_month_day="12-04",
        active_end_month_day="12-20", zhr=150, entry_speed_km_s=35,
        radiant_ra_deg=112, radiant_dec_deg=33,
        citation="IMO Meteor Shower Calendar 2026")
    with pytest.raises(ValidationError, match="meteor_stream"):
        ParticleSwarmActorSpec(kind="particle_swarm", id="s",
                               distribution="meteor_stream")
    with pytest.raises(ValidationError, match="meteor_stream"):
        ParticleSwarmActorSpec(kind="particle_swarm", id="s",
                               distribution="ring", meteor_stream=stream)
    swarm = ParticleSwarmActorSpec(
        kind="particle_swarm", id="s", distribution="meteor_stream",
        meteor_stream=stream)
    assert swarm.meteor_stream.zhr == 150
    # Dates are month-day, cited, and in range.
    bad = stream.model_dump()
    bad["peak_month_day"] = "2026-12-14"
    with pytest.raises(ValidationError, match="month-day"):
        MeteorStreamSpec(**bad)
    bad = stream.model_dump()
    bad["citation"] = ""
    with pytest.raises(ValidationError, match="citation"):
        MeteorStreamSpec(**bad)


def test_hypothetical_chain_enforced_at_load() -> None:
    from sim_core.spec_schema import FilmSpec, load_spec

    spec = load_spec(REPO / f"films/{PULSAR}/spec.yaml")
    data = spec.model_dump()
    # Perturber hypothetical but packaging silent: does not load.
    data["packaging"]["hypothetical"] = False
    with pytest.raises(ValidationError, match="packaging.hypothetical"):
        FilmSpec.model_validate(data)
    # Declared hypothetical with no basis: does not load.
    data = spec.model_dump()
    data["packaging"]["hypothetical_basis"] = ""
    with pytest.raises(ValidationError, match="hypothetical_basis"):
        FilmSpec.model_validate(data)
    # Night lights with no Earth, beams with no pulsar: no load.
    data = load_spec(REPO / f"films/{GEMINIDS}/spec.yaml").model_dump()
    data["look"]["pulsar_beams"] = True
    data["look"]["pulsar_beams_citation"] = "lighthouse model"
    with pytest.raises(ValidationError, match="pulsar"):
        FilmSpec.model_validate(data)
    data = spec.model_dump()
    data["look"]["earth_night_lights"] = True
    data["actors"][0]["bodies"] = [
        b for b in data["actors"][0]["bodies"] if b != "Earth"]
    data["actors"][0]["perturber"]["tracked_bodies"] = [
        b for b in data["actors"][0]["perturber"]["tracked_bodies"]
        if b != "Earth"]
    with pytest.raises(ValidationError, match="Earth"):
        FilmSpec.model_validate(data)


def test_existing_film_specs_still_load() -> None:
    from sim_core.spec_schema import load_spec

    for slug in ("probes-saturn-cassini", "voyager-light-day-v3",
                 "inside-europa-ocean"):
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        assert spec.look.earth_night_lights is False
        assert spec.look.pulsar_beams is False
        assert spec.packaging.hypothetical is False


# ------------------------------------------------------------ verify guard

def test_hypothetical_card1_guard() -> None:
    from verify.verify_claims import check_hypothetical_card1_guard

    # Ordinary film: clean. Card 1 word without declaration: error.
    assert check_hypothetical_card1_guard({}, None) == []
    ordinary = {"hud": {"format": "five_cards_v1", "cards": [
        {"headline": ["Hypothetical pulsar ejects Uranus"]}] + [{}] * 4}}
    errs = check_hypothetical_card1_guard(ordinary, "hypothetical")
    assert any("not declared" in e for e in errs)

    merged = _merged(PULSAR)
    script = _script(PULSAR)
    assert check_hypothetical_card1_guard(merged, script) == []

    # Word dropped from Card 1: the headline and the perturber
    # card1_text both stop matching the declaration chain.
    broken = copy.deepcopy(merged)
    broken["hud"]["cards"][0]["headline"] = [
        "A 1.4-solar-mass pulsar", "ejects Uranus"]
    errs = check_hypothetical_card1_guard(broken, script)
    assert any("Card 1 headline" in e for e in errs)
    assert any("does not match" in e for e in errs)

    # Packaging declaration dropped, basis dropped, script silent.
    broken = copy.deepcopy(merged)
    broken["packaging"]["hypothetical"] = False
    errs = check_hypothetical_card1_guard(broken, script)
    assert any("packaging.hypothetical" in e for e in errs)
    broken = copy.deepcopy(merged)
    broken["packaging"]["hypothetical_basis"] = ""
    errs = check_hypothetical_card1_guard(broken, script)
    assert any("hypothetical_basis" in e for e in errs)
    errs = check_hypothetical_card1_guard(merged, "No disclosure.")
    assert any("SCRIPT.md does not state" in e for e in errs)
    errs = check_hypothetical_card1_guard(merged, None)
    assert any("not available" in e for e in errs)

    # Geminids is a real shower: no hypothetical anywhere, clean.
    assert check_hypothetical_card1_guard(
        _merged(GEMINIDS), _script(GEMINIDS)) == []


def test_verify_claims_main_wires_hypothetical_guard() -> None:
    assert "check_hypothetical_card1_guard(\n        spec, script_text=script_text)" \
        in _src("verify/verify_claims.py")


def test_phase4_constants_agree_across_modules() -> None:
    from blender_kit import scene_runner
    from sim_core import spec_schema
    from verify import verify_claims

    assert tuple(scene_runner.PHASE4_BOOL_FEATURES) == \
        tuple(spec_schema.PHASE4_BOOL_FEATURES)
    assert verify_claims.HYPOTHETICAL_CARD1_WORD == \
        spec_schema.HYPOTHETICAL_CARD1_WORD


# ------------------------------------------------------------- scene runner

def test_runner_phase4_config_defaults_and_guards() -> None:
    from blender_kit.scene_runner import _phase4_look_config

    cfg = _phase4_look_config({})
    assert cfg["earth_night_lights"] is False
    assert cfg["pulsar_beams"] is False
    cfg = _phase4_look_config({
        "earth_night_lights": True, "pulsar_beams": True,
        "pulsar_beams_citation": "lighthouse model"})
    assert cfg["earth_night_lights"] is True
    assert cfg["pulsar_beams"] is True
    with pytest.raises(ValueError, match="earth_night_lights"):
        _phase4_look_config({"earth_night_lights": "yes"})
    with pytest.raises(ValueError, match="pulsar_beams_citation"):
        _phase4_look_config({"pulsar_beams": True})


def test_runner_phase4_wiring_call_sites() -> None:
    runner = _src("blender_kit/scene_runner.py")
    assert "phase4_cfg = _phase4_look_config(look_cfg)" in runner
    assert "_build_pulsar_beams(obj, rad, b_name)" in runner
    assert "phase4_bodies_seen" in runner
    assert "look.earth_night_lights is declared but no Earth" in runner
    assert "look.pulsar_beams is declared but no pulsar" in runner


# ------------------------------------------------------------ pulsar proof

def test_pulsar_single_continuous_8p5x_zoom_no_pip() -> None:
    from sim_core.spec_schema import load_spec
    from verify.verify_visibility import check_shot_spec

    spec = load_spec(REPO / f"films/{PULSAR}/spec.yaml")
    shot = spec.camera.shot
    assert shot is not None
    assert shot.zoom_ratio == pytest.approx(8.5)
    assert shot.hero == "Uranus"
    assert spec.camera.raw_keyframe_waiver_reason is None
    # One continuous pullback: compiled distances never step back
    # in, end/start is the declared 8.5x, one camera rig, and no
    # picture-in-picture declaration anywhere in the spec.
    dists = [kf.dist for kf in spec.camera.keyframes]
    assert dists[-1] / dists[0] == pytest.approx(8.5, rel=0.02)
    assert max(dists) / min(dists) == pytest.approx(8.5, rel=0.02)
    assert dists == sorted(dists)  # monotonic: one zoom move, no dip
    assert spec.camera.rig == "continuous_orbit"
    raw_text = _src(f"films/{PULSAR}/spec.yaml").lower()
    for pip in ("picture_in_picture", "picture-in-picture", "pip:",
                "inset"):
        assert pip not in raw_text.replace("no picture in\n# picture", "")
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["shot_zoom_ratio"] == pytest.approx(8.5, rel=0.02)


def test_pulsar_hypothetical_card1_and_counter() -> None:
    from verify.verify_claims import check_script_contract

    raw = _raw(PULSAR)
    packaging = raw["packaging"]
    assert packaging["hypothetical"] is True
    assert "No known pulsar" in packaging["hypothetical_basis"]
    assert packaging["hero_object"] == "Uranus"
    assert packaging["hero_number"] == 1.4
    card1 = raw["hud"]["cards"][0]
    headline = " ".join(card1["headline"])
    assert headline == "Hypothetical 1.4-solar-mass pulsar ejects Uranus"
    assert len(headline.split()) < 8
    # Live escape counter: Uranus eccentricity, threshold at 1.
    assert card1["counter_key"] == "actor_main_eccentricity_uranus"
    perturber = raw["actors"][0]["perturber"]
    assert perturber["hypothetical"] is True
    assert perturber["card1_text"] == headline
    assert perturber["mass_msun"] == 1.4
    assert perturber["tracked_bodies"] == [
        "Earth", "Jupiter", "Saturn", "Uranus", "Neptune"]
    script = _script(PULSAR)
    assert "hypothetical" in script.lower()
    assert "11,439,630 times faster" in script
    assert "no picture in picture" in script.lower()
    errors, warnings = check_script_contract(raw, script)
    assert errors == [] and warnings == []
    # Claims read the part A truth keys.
    keys = {c["truth_key"] for c in packaging["claims"]}
    assert keys == {
        "nbody_main_perturber_mass_msun",
        "nbody_main_eccentricity_uranus_final",
        "nbody_main_eccentricity_neptune_final",
        "nbody_main_escape_count_live_final",
        "atnf_pulsar_count",
    }


def test_pulsar_encounter_actually_ejects_only_uranus() -> None:
    """Integrate the spec's own initial conditions end to end."""
    from sim_core.catalogues import JPLEphemeris
    from sim_core.constants import PLANET_MASSES_MSUN
    from sim_core.integrators import integrate_adaptive_at_times
    from sim_core.pulsar_perturber import escape_truth
    from sim_core.spec_schema import load_spec
    from sim_core.time_curves import build_time_curve

    spec = load_spec(REPO / f"films/{PULSAR}/spec.yaml")
    actor = spec.actors[0]
    names = ["Sun"] + list(actor.bodies)
    jpl = JPLEphemeris(REPO / "data/de440s.bsp")
    pos, vel, masses = [], [], []
    sun_p, sun_v = jpl.state_ssb("Sun", jd=actor.epoch_jd)
    for body in names:
        p, v = jpl.state_ssb(body, jd=actor.epoch_jd)
        pos.append(p)
        vel.append(v)
        masses.append(PLANET_MASSES_MSUN[body])
    jpl.close()
    pert = actor.perturber
    pos.append(sun_p + np.asarray(pert.pos_au))
    vel.append(sun_v + np.asarray(pert.vel_au_yr))
    masses.append(pert.mass_msun)
    names.append(pert.name)

    tc = build_time_curve(spec.duration_sec, spec.fps, 0.0,
                          spec.timeline.clock_schedule)
    t_yr = tc["t_yr"]
    assert t_yr[-1] == pytest.approx(15.9, abs=0.2)
    sim = integrate_adaptive_at_times(
        np.asarray(pos), np.asarray(vel), np.asarray(masses), t_yr,
        method="dop853", rtol=1e-11, atol=1e-13)
    esc = escape_truth(
        sim["pos"], sim["vel"], masses, names,
        tracked_indices=[names.index(b) for b in pert.tracked_bodies])
    summary = esc["summary"]
    assert summary["escaped_final"] == ["Uranus"]
    assert summary["escape_count_live_final"] == 1
    assert summary["eccentricity_final"]["Uranus"] == \
        pytest.approx(1.158, abs=0.02)
    assert summary["eccentricity_final"]["Neptune"] == \
        pytest.approx(0.237, abs=0.02)
    assert summary["eccentricity_final"]["Earth"] < 0.05
    # Eccentricity crosses the escape threshold during the film.
    iu = list(pert.tracked_bodies).index("Uranus")
    ecc = esc["eccentricity"][:, iu]
    assert ecc[0] < 0.1 and ecc.max() > 1.0
    # Closest pulsar-Uranus pass matches the card (5.9 AU).
    ip = names.index("Pulsar")
    iu_all = names.index("Uranus")
    dist = np.linalg.norm(
        sim["pos"][:, ip] - sim["pos"][:, iu_all], axis=1)
    assert dist.min() == pytest.approx(5.9, abs=0.15)


# ---------------------------------------------------------- geminids proof

def test_geminids_date_counter_and_night_lights() -> None:
    from sim_core.spec_schema import load_spec
    from verify.verify_claims import check_script_contract

    spec = load_spec(REPO / f"films/{GEMINIDS}/spec.yaml")
    assert spec.series_id == "meteor_shower_season"
    assert spec.look.earth_night_lights is True
    assert spec.look.surface_style == "observatory_physical"
    assert spec.timeline.kind == "calendar_utc"
    assert spec.timeline.start_utc.startswith("2026-12-04")
    assert spec.timeline.end_utc.startswith("2026-12-20")
    card1 = spec.hud.cards[0]
    assert " ".join(card1.headline) == \
        "Earth crosses the 150-per-hour Geminid stream"
    assert card1.counter_kind == "date"
    assert card1.counter_key == "meteor_stream_date_jd"
    assert card1.counter_date_format == "%b %d"
    assert spec.packaging.hero_object == "Earth"
    assert spec.packaging.hero_number == 150
    stream_actor = [a for a in spec.actors
                    if a.kind == "particle_swarm"][0]
    assert stream_actor.distribution == "meteor_stream"
    stream = stream_actor.meteor_stream
    assert stream.shower_name == "Geminids"
    assert stream.parent_body == "3200 Phaethon"
    assert stream.peak_month_day == "12-14"
    assert stream.zhr == 150
    assert stream.entry_speed_km_s == 35
    script = _script(GEMINIDS)
    assert "30,720 times faster" in script
    assert "night-side city lights" in script
    errors, warnings = check_script_contract(_merged(GEMINIDS), script)
    assert errors == [] and warnings == []


def test_seasonal_template_reuses_for_perseids_quadrantids() -> None:
    from sim_core.spec_schema import FilmSpec, MeteorStreamSpec, load_spec

    template = yaml.safe_load(
        _src("series/meteor_shower_season.yaml"))
    showers = template["seasonal_template"]["showers"]
    assert set(showers) == {"geminids", "perseids", "quadrantids"}
    # Every shower block is a valid meteor_stream declaration.
    for name, block in showers.items():
        decl = MeteorStreamSpec(**{
            k: v for k, v in block.items()
            if k != "parent_orbit_note"})
        assert decl.zhr > 0 and decl.citation
    assert showers["perseids"]["parent_body"] == "109P/Swift-Tuttle"
    assert showers["perseids"]["peak_month_day"] == "08-13"
    assert showers["quadrantids"]["parent_body"] == "2003 EH1"
    assert showers["quadrantids"]["peak_month_day"] == "01-03"

    # Swap the Geminids declaration for Perseids and Quadrantids:
    # the same film shape validates with only the shower block,
    # window and hero number changed.
    base = load_spec(REPO / f"films/{GEMINIDS}/spec.yaml").model_dump()
    windows = {
        "perseids": ("2027-07-17T00:00:00", "2027-08-24T00:00:00"),
        "quadrantids": ("2026-12-28T00:00:00", "2027-01-12T00:00:00"),
    }
    for name, (start, end) in windows.items():
        data = copy.deepcopy(base)
        block = {k: v for k, v in showers[name].items()
                 if k != "parent_orbit_note"}
        for actor in data["actors"]:
            if actor["kind"] == "particle_swarm":
                actor["meteor_stream"] = block
        data["timeline"]["start_utc"] = start
        data["timeline"]["end_utc"] = end
        data["packaging"]["hero_number"] = block["zhr"]
        spec = FilmSpec.model_validate(data)
        stream = [a for a in spec.actors
                  if a.kind == "particle_swarm"][0].meteor_stream
        assert stream.shower_name == block["shower_name"]
        assert spec.look.earth_night_lights is True
        assert spec.hud.cards[0].counter_kind == "date"
