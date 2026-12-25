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
    # A freeze only two thirds of a second long is found too, between the usual looks.
    pause = lambda t: min(t, 1.45) + max(t - 2.1, 0.0)
    short = still_moments(lambda t: np.roll(rgb, int(round(pause(t) * 90)), 1)[:, :540],
                          s, 1080, 1920)
    assert any(1.4 < t < 2.2 for t, v in short.items() if v < FREEZE_FLOW_THRESHOLD)
    assert all(v > FREEZE_FLOW_THRESHOLD for t, v in short.items() if t < 1.1 or t > 2.6)


def test_counter_stays_readable_over_something_bright():
    from hud_overlay.minimal_narrated import (_draw_feathered_text_layer, _load_font,
                                              detect_rounded_rect_panels)

    cmds = [{"xy": (68, 100), "text": "19.4", "font": _load_font(48, bold=True),
             "fill": (255, 209, 128, 255), "tabular": True}]
    usual, strong = (_draw_feathered_text_layer((400, 260), cmds, 1.0, strong=v)
                     for v in (False, True))
    a, b = (np.asarray(i)[..., 3].astype(float) for i in (usual, strong))
    glyph = np.asarray(usual)[..., 0] > 60
    near = (np.asarray(strong)[..., 0] < 20) & np.pad(glyph, 8)[16:, 8:-8]
    assert b[near].mean() > 1.15 * a[near].mean()
    assert detect_rounded_rect_panels(strong)["panel_pixels"] == 0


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


MOONS = [
    {"name": "Saturn", "look": "saturn", "radius": 1.0, "drift": [0.5, 0.2, 0.0], "tag": {}},
    {"name": "Titan", "look": "titan", "radius": 0.14, "minor": True, "trail_sec": 8.0,
     "ahead_sec": 3.0, "tag": {"note": "Its largest moon"},
     "orbit": {"around": "Saturn", "radius": 7.0, "period_sec": 7.0, "tilt_deg": 5.0}},
    {"name": "Rhea", "look": "enceladus", "radius": 0.08, "minor": True, "tag": {},
     "orbit": {"around": "Saturn", "radius": 4.0, "period_sec": 3.0, "tilt_deg": 5.0}}]


def tagged(bodies=None, limit=3, **extra) -> FilmSpec:
    d = copy.deepcopy(RAW)
    d["actors"][0] = {"id": "kit", "kind": "kit_scene", "samples": 1, "studio_light": True,
                      "bodies": bodies or MOONS, **extra}
    d["packaging"]["hero_object"] = "Saturn"
    d["hud"].pop("live_counter")
    d["hud"]["max_callouts"] = limit
    d["camera"]["keyframes"] = [
        {"t_sec": t, "target": "Saturn", "dist": r, "elev_deg": 25.0, "azim_deg": 4.0 * t,
         "screen_uv": [0.5, 0.5]} for t, r in ((0.0, 14.0), (30.0, 40.0))]
    return FilmSpec.model_validate(d)


def test_oval_orbit_follows_keplers_laws():
    t = np.linspace(0.0, 10.0, 4001)
    p = ks.orbit_offset(t, 4.0, 10.0, 0.3, 0.6, 0.7, 1.1, 0.4)
    r = np.linalg.norm(p, axis=1)
    assert r.min() == pytest.approx(4.0 * 0.3, rel=1e-4)
    assert r.max() == pytest.approx(4.0 * 1.7, rel=1e-4)
    assert np.allclose(p[0], p[-1], atol=1e-6)
    area = np.linalg.norm(np.cross(p[:-1], p[1:]), axis=1)  # equal areas in equal times
    assert np.ptp(area) / area.mean() < 1e-3
    assert np.allclose(ks.orbit_offset(t, 4.0, 10.0, 0.3, 0.6, 1e-12),
                       ks.orbit_offset(t, 4.0, 10.0, 0.3, 0.6), atol=1e-6)


def test_tags_stay_clear_and_never_jump_or_pop():
    from hud_overlay.minimal_narrated import minimal_frame_layout, tag_box
    from hud_overlay.safe_zones import BBox, is_box_in_safe_zone
    from sim_core.kit_tags import plan

    s = tagged()
    a = s.actors[0]
    track = ks.screen_track(s, a, 1080, 1920)
    tags = plan(s, a, track, 1080, 1920)
    assert set(tags) == {"Saturn", "Titan", "Rhea"}
    for v in tags.values():
        assert np.abs(np.diff(v["alpha"])).max() < 0.2
    for f in range(0, len(track["x"]), 5):
        boxes = [b for _n, b in minimal_frame_layout(s, f / 30, f, size=(1080, 1920))["boxes"]]
        for i, b in enumerate(a.bodies):
            v = tags[b.name]
            if v["alpha"][f] > 0:
                box = tag_box(v["text"], v["note"], v["side"], track["x"][f, i],
                              track["y"][f, i], track["r_px"][f, i] * v["reach"], 1.0)
                assert is_box_in_safe_zone(BBox(*box))[0]
                assert not any(BBox(*box).intersects(BBox(*o)) for o in boxes)
                boxes.append(box)


def test_a_tag_that_blinks_is_found_and_avoided():
    from sim_core.kit_tags import blinks, plan
    from tools.preflight import tag_blinks

    alpha = np.ones(300)
    alpha[100:140] = 0.0
    assert blinks(alpha, 30.0) == [(100 / 30, 140 / 30)]
    alpha[100:220] = 0.0                                   # a long break reads as a new tag
    assert blinks(alpha, 30.0) == [] and blinks(np.zeros(300), 30.0) == []

    def anchors(t):
        on = 0.0 if 4.0 <= t < 5.0 else 1.0
        return {"Home": {"label_alpha": on, "tag": {"text": "You are here"}}, "Dust": {}}

    said = tag_blinks(anchors, 10.0)
    assert len(said) == 1 and "You are here" in said[0] and "4.0 to 5.0 s" in said[0]
    # Something crosses on the right for a second. The other sides are clear without a
    # break but end sooner, so on time alone the right would win.
    from types import SimpleNamespace as NS

    n, t = 300, np.arange(300) / 30.0
    late = t > 7.95
    where = {"hero": (np.full(n, 540.0), np.full(n, 1000.0)),
             "crosser": (np.where((t > 4) & (t < 5), 700.0, 100.0), np.where((t > 4) & (t < 5), 1000.0, 1750.0))}
    for name, x, y in (("left", 390.0, 1000.0), ("above", 540.0, 890.0), ("below", 540.0, 1110.0)):
        where[name] = np.where(late, x, 100.0), np.where(late, y, 1750.0)
    bodies = [NS(name=k, look="x", tag=NS(text="Hero", note="", start_sec=0.0, end_sec=None) if k == "hero" else None)
              for k in where]
    track = {"x": np.stack([v[0] for v in where.values()], 1), "y": np.stack([v[1] for v in where.values()], 1),
             "z": np.ones((n, 5)), "r_px": np.full((n, 5), 30.0), "top": np.zeros(n), "bottom": np.full(n, 1920.0)}
    s = tagged()
    s.duration_sec = 10.0
    tag = plan(s, NS(bodies=bodies), track, 1080, 1920)["hero"]
    assert tag["side"] != "right" and blinks(tag["alpha"], 30.0) == [] and (tag["alpha"] > 0.5).sum() > 200


def test_tag_ring_shows_only_while_a_tag_arrives():
    from hud_overlay.minimal_narrated import render_minimal_frame

    s = tagged()

    def ring(alpha, on):
        s.hud.tag_ring = on
        rec = {"u": 540.0, "v": 900.0, "z_cam": 5.0, "r_px": 60.0, "in_frame": True, "label_alpha": alpha,
               "label_side": "right", "tag": {"text": "Titan", "note": "", "r_px": 60.0}}
        img = np.asarray(render_minimal_frame(s, 8.0, 240, anchors_frame={"anchors": {"Titan": rec}},
                                              size=(1080, 1920)))
        assert img[895:905, 609:640, 3].max() > 40                 # the short line to the words
        return img[800:1000, 440:535, 3].max(), img[880:920, 520:560, 3].max()

    assert ring(0.5, True)[0] > 100 and ring(0.5, True)[1] == 0    # round the body, not on it
    assert ring(1.0, True)[0] == 0 and ring(0.5, False)[0] == 0


def test_drawing_jobs_take_turns_and_keep_their_result(tmp_path):
    import os
    import subprocess

    env = {**os.environ, "FILM_CHIP_LOCK": str(tmp_path / "lock"), "FILM_CHIP_ONLY_LOCK": "1", "FILM_CHIP_WAIT": "0.1"}
    log = tmp_path / "log"
    jobs = [subprocess.Popen(["bash", "tools/with_chip.sh", "bash", "-c",
                              f"echo in >> {log}; sleep 0.4; echo out >> {log}; exit {code}"], env=env)
            for code in (0, 7)]
    assert [j.wait(timeout=20) for j in jobs] == [0, 7]
    assert log.read_text().split() == ["in", "out", "in", "out"]
    assert not (tmp_path / "lock").exists()


def test_tag_mistakes_are_named_in_plain_words():
    assert "max_callouts" in ks.check_scene(tagged(limit=0), 1080, 1920)[0][0]
    extra = [{**copy.deepcopy(MOONS[2]), "name": n, "orbit": {
        **MOONS[2]["orbit"], "radius": r, "phase_deg": p}}
        for n, r, p in (("Dione", 9.0, 90.0), ("Tethys", 11.0, 180.0))]
    assert any("at once" in e for e in ks.check_scene(tagged(MOONS + extra), 1080, 1920)[0])
    bad = copy.deepcopy(MOONS)
    bad[1]["tag"]["note"] = "5,150 km wide"
    with pytest.raises(ValueError, match="needs a source"):
        tagged(bad)


def test_swarm_is_repeatable_stays_in_range_and_is_disclosed():
    a = tagged(swarms=[{"name": "Outer moons", "around": "Saturn", "count": 50,
                        "radius": [10, 20], "period_sec": 20, "eccentricity": [0.0, 0.5],
                        "tilt_deg": [0, 40]}]).actors[0]
    s = a.swarms[0]
    orbits, t = ks.swarm_orbits(s), np.linspace(0.0, 60.0, 200)
    p = ks.swarm_paths(a, s, orbits, t)
    assert np.array_equal(p, ks.swarm_paths(a, s, ks.swarm_orbits(s), t))
    r = np.linalg.norm(p - ks.flat_position(a, a.bodies[0], t)[None], axis=2)
    assert r.min() >= 5.0 - 1e-6 and r.max() <= 30.0 + 1e-6
    assert "made-up orbits" in str(ks.disclosure(a))
    with pytest.raises(ValueError, match="not a body"):
        tagged(belts=[{"around": "Nobody", "radius": [2, 3]}])


def test_every_moving_part_draws_and_tags_show_in_preflight():
    from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX
    from sim_core.kit_scene_render import KitRenderer
    from tools.preflight import with_text

    s = tagged(backdrop="milky_way", belts=[{"around": "Saturn", "radius": [9, 11]}],
               swarms=[{"name": "M", "around": "Saturn", "count": 40, "radius": [12, 20],
                        "period_sec": 20}])
    r = KitRenderer(s, s.actors[0], 270, 480, KerrRaytracerMLX())
    img = r.frame(6.0, 0.01, 1, 1.0)
    assert img.std() > 3
    t = next(f / 30 for f, v in enumerate(r.tags["Saturn"]["alpha"]) if v == 1.0)
    plain = with_text(img, s, t, {}, {})
    assert np.abs(with_text(img, s, t, {}, {}, r.anchors(t)).astype(int) - plain).max() > 60


def test_labels_outside_the_safe_area_are_refused():
    from hud_overlay.minimal_narrated import _place_minimal_callouts
    from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

    frame = {"anchors": {"Edge": {"u": 1015.0, "v": 900.0, "r_px": 8.0, "in_frame": True,
                                 "label_alpha": 1.0}}}
    for c in _place_minimal_callouts(frame, size=(1080, 1920), max_callouts=3,
                                     avoid_boxes=[]):
        assert is_box_in_safe_zone(BBox(*c["box"]))[0]


def saturn_film(**changes) -> FilmSpec:
    d = yaml.safe_load((ROOT / "films/saturns-backward-moons/spec.yaml").read_text())
    d["actors"][0].update(changes)
    return FilmSpec.model_validate(d)


def test_real_moons_match_published_orbits():
    s = saturn_film()
    a = s.actors[0]
    axis = ks.axis(a.bodies[0])
    titan, phoebe = (ks.real_orbit(a, b) for b in a.bodies[1:3])
    assert titan["radius"] == pytest.approx(20.27, abs=0.01)  # Saturn radii
    assert np.degrees(phoebe["tilt"]) == pytest.approx(175.0, abs=0.5)
    day = np.linspace(0.0, 16.0, 200)
    p, q = (ks.on_day(a, b, day) for b in a.bodies[1:3])
    spin = [np.cross(v[0], v[1]) / np.linalg.norm(np.cross(v[0], v[1])) for v in (p, q)]
    assert spin[0] @ axis > 0.999  # Titan circles in the plane of the rings
    assert spin[1] @ axis < -0.8   # Phoebe goes the other way
    truth = ks.bake_kit(s, a)[1]
    assert [truth[f"kit_moons_{k}"] for k in ("confirmed", "inner", "forward", "backward")] \
        == [293, 24, 58, 210]
    assert "to scale" in ks.disclosure(a) and "made-up" not in ks.disclosure(a)


def test_clock_speeds_up_smoothly_and_quick_moons_become_rings():
    a = saturn_film().actors[0]
    t = np.linspace(0.0, 32.0, 961)
    rate = np.diff(ks.days(a, t)) * 30
    assert ks.days(a, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert rate[0] == pytest.approx(0.30, rel=0.02) and rate[-1] == pytest.approx(110, rel=0.02)
    assert (np.diff(rate) > -1e-6).all()
    assert ks.blur(a, 0.0, 0.942, 30.0) == 0.0 and ks.blur(a, 30.0, 0.942, 30.0) == 1.0
    assert ks.blur(a, 30.0, 550.0, 30.0) == 0.0


@pytest.mark.parametrize("changes, words", [
    ({"clock": []}, "need a clock"),
    ({"swarms": [{"name": "X", "around": "Saturn", "real": "inner", "count": 5}]}, "own orbits"),
    ({"swarms": [{"name": "X", "around": "Saturn"}]}, "needs count"),
])
def test_real_moon_mistakes_are_named_in_plain_words(changes, words):
    with pytest.raises(ValueError, match=words):
        saturn_film(**changes)


def galaxy_film(**galaxy) -> FilmSpec:
    d = yaml.safe_load((ROOT / "films/rippling-galaxy/spec.yaml").read_text())
    d["actors"][0]["galaxy"].update(galaxy)
    return FilmSpec.model_validate(d)


def test_galaxy_bends_as_measured():
    from sim_core import rippling_galaxy as rg

    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    warp = rg.warp_kpc(np.full(721, 14.0), phi, 0.0)
    assert warp.max() == pytest.approx(0.64, abs=0.01)
    # Up on the side the Sun is moving toward, down on the other.
    assert 90.0 < np.degrees(phi[warp.argmax()]) < 110.0
    r = np.linspace(10.5, 14.5, 401)
    crest = [r[rg.wave_kpc(r, 0.0 * r, myr).argmax()] for myr in (0.0, 100.0)]
    assert crest[0] == pytest.approx(12.3, abs=0.02)
    assert crest[1] - crest[0] == pytest.approx(1.02, abs=0.03)  # 10 km/s outward
    assert abs(rg.wave_kpc(np.array([7.9]), 0.0, 0.0)).max() == 0.0


def test_the_sun_rides_the_disc_and_heights_stretch_on_cue():
    from sim_core import rippling_galaxy as rg

    s = galaxy_film()
    a = s.actors[0]
    p = ks.positions(a, np.array([0.0, 0.1, 5.9, 12.0]))[0]
    assert p[0, 0] == pytest.approx(-8.277 * rg.UNITS_PER_KPC, rel=1e-6)
    assert p[1, 1] > p[0, 1]  # clockwise seen from the north
    assert rg.gain(a.galaxy, 5.9) == 1.0 and rg.gain(a.galaxy, 12.0) == 5.0
    for t, at in ((5.9, p[2]), (12.0, p[3])):
        phi = np.pi - np.arctan2(at[1], at[0])
        assert rg.surface(a.galaxy, 8.277, phi, t) == pytest.approx(at, abs=1e-6)
    assert "exaggerated 5 times" in ks.disclosure(a)


def test_galaxy_film_must_say_height_exaggerated():
    s = galaxy_film()
    assert ks.check_scene(s, 1080, 1920)[0] == []
    s.hud.minimal_beats = [b for b in s.hud.minimal_beats if "exaggerated" not in b.text]
    assert any("Height exaggerated" in e for e in ks.check_scene(s, 1080, 1920)[0])
    s = galaxy_film()
    s.camera.keyframes[-1].target = "Edge"
    s.camera.keyframes[-1].dist = 60.0
    assert any("milky way must stay" in e for e in ks.check_scene(s, 1080, 1920)[0])
    with pytest.raises(ValueError, match="later end"):
        galaxy_film(stretch_sec=[9.0, 6.0])


def split_film(**changes) -> FilmSpec:
    d = yaml.safe_load((ROOT / "films/starter-kit-scene/spec.yaml").read_text())
    keys = [{"t_sec": t, "target": "Sun", "dist": 46.0, "elev_deg": 22.0, "azim_deg": a}
            for t, a in ((0.0, -60.0), (30.0, -85.0))]
    d["actors"][0] = {
        "id": "kit", "kind": "kit_scene", "samples": 1, "trails_from": "Sun",
        "bodies": [
            {"name": "Sun", "look": "sun", "radius": 2.0, "drift": [3.0, 0.0, 0.0]},
            {"name": "Earth", "look": "earth", "radius": 0.5, "trail_sec": 6.0, "minor": True,
             "orbit": {"around": "Sun", "radius": 5.0, "period_sec": 6.0, "tilt_deg": 60.0}}],
        "split": {"start_sec": 4.0, "end_sec": 20.0, "then": "second",
                  "labels": ["Riding with the Sun", "From outside"], "keyframes": keys, **changes}}
    d["camera"]["keyframes"] = keys
    d["packaging"]["claims"] = []
    return FilmSpec.model_validate(d)


def test_split_slides_in_shares_the_frame_and_hands_over():
    s = split_film().actors[0].split
    assert ks.spans(s, 0.0) == ((0.0, 1.0), (1.0, 1.0))
    assert ks.spans(s, 10.0) == ((0.0, 0.5), (0.5, 1.0))
    assert ks.spans(s, 25.0) == ((0.0, 0.0), (0.0, 1.0))
    back = split_film(then="first", put="top").actors[0].split
    assert ks.spans(back, 10.0) == ((0.5, 1.0), (0.0, 0.5))
    assert ks.spans(back, 25.0)[0] == (0.0, 1.0)


def test_each_picture_keeps_its_own_camera_scene_and_half():
    s = split_film(scene={"grid": False, "backdrop": "milky_way"})
    a = s.actors[0]
    (one, first, e1), (two, second, e2) = ks.views(s, a)
    assert first.trails_from == "Sun" and second.trails_from == ""
    assert second.backdrop == "milky_way" and first.backdrop == "stars"
    t1, t2 = (ks.screen_track(v, x, 1080, 1920, e) for v, x, e in
              ((one, first, e1), (two, second, e2)))
    assert t1["y"][300, 0] == pytest.approx(480.0, abs=1.0)   # the Sun, mid top half
    assert t2["y"][300, 0] == pytest.approx(1440.0, abs=1.0)  # and mid bottom half
    assert t2["y"][-1, 0] == pytest.approx(960.0, abs=1.0)    # full frame at the end
    assert ks.check_scene(s, 1080, 1920)[0] == []
    a.split.keyframes[1].azim_deg = 500.0
    a.split.keyframes[1].elev_deg = 75.0
    text = " ".join(ks.check_scene(s, 1080, 1920)[0])
    assert "second camera swings" in text and "second camera climbs" in text


def test_split_example_passes_its_checks():
    s = FilmSpec.model_validate(yaml.safe_load(
        (ROOT / "films/split-view-example/spec.yaml").read_text()))
    assert ks.check_scene(s, 1080, 1920)[0] == []


def test_split_frame_is_two_pictures_joined():
    from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX
    from sim_core.kit_scene_render import KitRenderer

    s = split_film()
    r = KitRenderer(s, s.actors[0], 270, 480, KerrRaytracerMLX())
    whole = r.frame(10.0, 0.0, 1, 0.0)
    top, low = r.picture(10.0, 0.0, 1, 0.0), r.other.picture(10.0, 0.0, 1, 0.0)
    assert (whole[:238] == top[:238]).all() and (whole[242:] == low[242:]).all()
    names = r.anchors(10.0)
    assert names["Sun"]["v"] < 240 < names["Sun (second picture)"]["v"]
    # From the Sun, Earth's path closes on itself; from outside it does not.
    at = np.linspace(10.0, 4.0, 50)
    path = ks.flat_position(r.actor, r.actor.bodies[1], at)
    ring = r.seen_from(path, at)
    assert ring[-1] == pytest.approx(ring[0], abs=1e-6)
    assert np.linalg.norm(r.other.seen_from(path, at)[-1] - path[0]) == pytest.approx(18.0)


@pytest.mark.parametrize("changes, words", [
    ({"end_sec": 6.0}, "too soon"),
    ({"end_sec": None}, "needs an end_sec"),
    ({"scene": {"bodies": []}}, "at least 1"),
])
def test_split_mistakes_are_named_in_plain_words(changes, words):
    with pytest.raises(ValueError, match=words):
        split_film(**changes)


def voyager_film(**changes) -> FilmSpec:
    d = yaml.safe_load((ROOT / "films/voyagers-escape/spec.yaml").read_text())
    d["actors"][0].update(changes)
    return FilmSpec.model_validate(d)


def test_real_paths_match_history():
    from datetime import datetime

    from sim_core import solar_paths as sp

    def year(text):
        return 2000.0 + (datetime.fromisoformat(text) - datetime(2000, 1, 1, 12)
                         ).total_seconds() / 86400.0 / 365.25

    for planet, day, most_km in (("Jupiter", "1979-03-05T12:00", 360_000),
                                 ("Saturn", "1980-11-12T23:00", 200_000)):
        t = year(day) + np.linspace(-20.0, 20.0, 40001) / 365.25
        gap = np.linalg.norm(sp.place_au("Voyager 1", t) - sp.place_au(planet, t), axis=1)
        assert gap.min() * sp.AU_KM < most_km
        assert abs(t[gap.argmin()] - year(day)) * 365.25 < 1.0
    assert np.linalg.norm(sp.place_au("Voyager 1", year("2012-08-25"))) == pytest.approx(
        121.6, abs=0.1)
    now = year("2026-11-18T10:16:07")  # NASA's minute for one light-day
    far = np.linalg.norm(sp.place_au("Voyager 1", now) - sp.place_au("Earth", now))
    assert far / sp.LIGHT_DAY_AU == pytest.approx(1.0, abs=1e-5)


def test_voyager_film_is_clean_and_its_numbers_come_from_the_table():
    s = voyager_film()
    a = s.actors[0]
    assert ks.check_scene(s, 1080, 1920)[0] == []
    track, truth = ks.bake_kit(s, a)
    assert (np.diff(track["year"]) >= 0).all() and track["year"][-1] == 2026
    assert truth["kit_voyager_1_sun_au"] == pytest.approx(172.7, abs=0.1)
    assert truth["kit_voyager_1_kms"] == pytest.approx(16.9, abs=0.05)
    assert truth["kit_sun_s_bubble_pierced_year"] == pytest.approx(2012.65, abs=0.02)
    star = ks.flat_position(a, next(b for b in a.bodies if b.sky), 0.0)
    assert np.linalg.norm(star) / a.units_per_au == pytest.approx(268_553, abs=10)
    text = ks.disclosure(a)
    assert "Horizons" in text and "debated" in text and "enlarged" in text


@pytest.mark.parametrize("changes, words", [
    ({"dates": []}, "need dates"),
    ({"dates": [[0, 1990], [5, 1980]]}, "must rise"),
    ({"dates": [[0, 1970], [5, 1980]]}, "real places run from"),
    ({"grid": True}, "cannot be used"),
])
def test_dated_mistakes_are_named_in_plain_words(changes, words):
    with pytest.raises(ValueError, match=words):
        voyager_film(**changes)


def test_spacecraft_and_shells_draw_and_fade():
    from sim_core import kit_probe as kp
    from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX
    from sim_core.kit_scene_render import KitRenderer

    s = voyager_film(samples=1)
    r = KitRenderer(s, s.actors[0], 270, 480, KerrRaytracerMLX())
    cam = r.camera(1.0)
    craft = next(b for b in r.bodies_at(1.0, cam) if b["look"] == "voyager")
    light, cover = (np.array(v) for v in kp.draw_craft(r, craft, cam, np.zeros(3), 0.3))
    assert 0.01 < (cover > 0.5).mean() < 0.2 and light.max() > 0.5
    axes = kp.craft_axes(np.array([1.0, 2.0, 0.5]), 0.7)
    assert np.allclose(axes @ axes.T, np.eye(3))
    bubble, cloud = (x[0] for x in r.shells)
    assert kp.shown(bubble, bubble.show_sec) == 0.0 and kp.shown(bubble, 17.0) == 1.0
    cam = r.camera(17.4)
    glow = np.array(r.shell_light(17.4, cam, r.bodies_at(17.4, cam)))
    assert glow.max() > 0.3 and np.median(glow[:120, 200:]) < 0.02  # black outside the bubble
    assert cloud.look == "grains"
