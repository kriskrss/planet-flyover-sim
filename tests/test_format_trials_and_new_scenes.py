"""Format trials, planned cuts, the zoom ladder and the Sun's voyage."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_core.spec_schema import FilmSpec

ROOT = Path(__file__).resolve().parent.parent


def raw(slug: str) -> dict:
    return yaml.safe_load((ROOT / "films" / slug / "spec.yaml").read_text())


def spec(slug: str) -> FilmSpec:
    return FilmSpec.model_validate(raw(slug))


def test_silent_minimal_film_still_needs_the_trial_flag():
    d = raw("sun-around-milky-way")
    d.pop("format_trial")
    with pytest.raises(ValueError):
        FilmSpec.model_validate(d)


def test_approved_formats_are_recorded_and_do_not_block_publishing():
    from tools.gate_record import compile_pack

    pack = compile_pack(ROOT / "films" / "trial-cuts-halo-three-angles")
    assert pack["optional_formats"] == ["text_only", "planned_cuts"]
    assert not [b for b in pack["publish_blockers"] if "format" in b]


def test_cut_needs_the_trial_flag_and_long_enough_shots():
    d = raw("trial-cuts-halo-three-angles")
    FilmSpec.model_validate(copy.deepcopy(d))
    no_flag = copy.deepcopy(d)
    no_flag["format_trial"].pop("planned_cuts")
    with pytest.raises(ValueError):
        FilmSpec.model_validate(no_flag)
    short = copy.deepcopy(d)
    for k in short["camera"]["keyframes"][3:5]:
        k["t_sec"] = 8.0
    with pytest.raises(ValueError):
        FilmSpec.model_validate(short)


def test_cut_jumps_at_once_and_never_blends():
    from blender_kit.camera_rigs import ContinuousOrbitRig

    s = spec("trial-cuts-halo-three-angles")
    rig = ContinuousOrbitRig.from_spec_camera(s.camera, width=1080, height=1920)
    before, after = rig.evaluate_spherical(7.0 - 1e-6), rig.evaluate_spherical(7.0)
    assert before[1] == pytest.approx(42.0, abs=1e-3)
    assert after[1] == pytest.approx(22.0, abs=1e-3)


def test_ladder_sizes_match_the_counter():
    from sim_core.zoom_ladder import bake_ladder

    s = spec("zoom-earth-to-ton618")
    arrays, truth = bake_ladder(s, s.actors[0])
    width = arrays["screen_width_km"]
    assert np.all(np.diff(width) > 0)
    assert width[0] == pytest.approx(s.camera.keyframes[0].dist, rel=1e-9)
    assert truth["zoom_neptune_orbit_width_km"] == pytest.approx(9.0e9, rel=0.01)
    assert 88 < truth["zoom_shadow_to_neptune_orbit"] < 92


def test_sun_path_is_real_where_it_claims_to_be():
    from sim_core import sun_voyage as v

    assert v.LAP_MYR == pytest.approx(217.0, abs=1.5)
    lap = 2 * np.pi * v.R0_UNITS
    a, b = v.sun_position(0.0, 9.0), v.sun_position(lap, 9.0)
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-9)
    # Today: Sun on the -x side, moving toward +y, just above the disc.
    step = v.sun_position(0.01, 1.0) - v.sun_position(0.0, 1.0)
    assert a[0] < 0 and step[1] > 0 and a[2] > 0 and step[2] > 0
    tilt = np.degrees(np.arccos(v.ecliptic_axes()[2, 2]))
    assert tilt == pytest.approx(60.2, abs=0.2)


def test_planets_keep_order_and_plane():
    from sim_core import sun_voyage as v

    s = np.linspace(0.0, 300.0, 400)
    sun = v.sun_position(s, 9.0)
    last = v.SUN_RADIUS
    for name, (radius, _loop, body) in v.PLANETS.items():
        d = v.planet_position(name, s, 9.0) - sun
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), radius, rtol=1e-9)
        np.testing.assert_allclose(d @ v.ecliptic_axes()[2], 0.0, atol=1e-9)
        assert radius - body > last
        last = radius + body


def test_voyage_check_catches_a_lost_sun(tmp_path):
    from sim_core.sun_voyage import bake_voyage
    from verify.verify_visibility import _check_sun_voyage

    s = spec("sun-around-milky-way")
    track, _ = bake_voyage(s, s.actors[0])
    good = tmp_path / "good.npz"
    np.savez(good, voyage_positions=track["positions"])
    assert _check_sun_voyage(s, good, 1080, 1920)[0] == []
    moved = track["positions"].copy()
    moved[600:, 0] += 1e5
    bad = tmp_path / "bad.npz"
    np.savez(bad, voyage_positions=moved)
    assert _check_sun_voyage(s, bad, 1080, 1920)[0]


def test_galaxy_is_repeatable_and_finite():
    from sim_core.sun_voyage_render import make_galaxy

    a, b = make_galaxy(20000), make_galaxy(20000)
    for k in a:
        assert np.isfinite(a[k]).all()
        np.testing.assert_array_equal(a[k], b[k])


def test_voyage_frames_are_not_black_or_blown_out():
    mlx = pytest.importorskip("mlx.core")
    if not mlx.metal.is_available():
        pytest.skip("needs a Metal GPU")
    from sim_core.sun_voyage_render import VoyageRenderer

    s = spec("sun-around-milky-way")
    actor = s.actors[0].model_copy(update={"star_count": 60000, "samples": 2})
    r = VoyageRenderer(s, actor, 180, 320)
    for t in (0.0, 12.0, 29.0):
        f = r.frame(t, 1 / 60, 1, 0.0)
        assert f.shape == (320, 180, 3)
        assert 0.004 < float((f / 255.0).mean()) < 0.6


def test_wells_follow_escape_speed_not_size():
    from sim_core import well_grid as g

    depth, size = g.drawn_depth, g.drawn_radius
    assert g.escape_speed_kms("Earth") == pytest.approx(11.19, abs=0.02)
    assert g.escape_speed_kms("Sagittarius A*") == pytest.approx(g.C_KMS)
    # Same weight: the small one sinks deepest, the wide one least.
    assert depth("Sirius B") > depth("Sun") > depth("Arcturus")
    assert size("Sirius B") < size("Earth") < size("Sun") < size("Arcturus")


def test_well_grid_balls_touch_their_dents():
    from sim_core import well_grid as g

    for c, row in zip(g.body_centres(), g.well_table()):
        if row[6]:
            continue
        ring = c[2] - row[5] * np.sqrt(1.0 - g.CONTACT ** 2)
        angles = np.linspace(0.0, 6.28, 9)
        edge = g.sheet_height(c[0] + row[2] * np.cos(angles), c[1] + row[2] * np.sin(angles))
        assert np.abs(edge - ring).max() < 0.2 * row[5]


def test_well_grid_film_shows_every_body_and_catches_a_bad_ending():
    from verify.verify_visibility import _check_well_grid

    s = spec("weight-grid-ladder")
    assert _check_well_grid(s, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 20.0
    assert any("final view" in e for e in _check_well_grid(s, 1080, 1920)[0])


def test_merger_centres_follow_the_published_path():
    from sim_core import galaxy_merger as g

    m = g.milestones()
    assert np.linalg.norm(g.M31_POS) == pytest.approx(774.0, abs=5.0)
    assert m["first_pass_myr"] == pytest.approx(3870.0, abs=300.0)
    assert m["first_pass_kpc"] == pytest.approx(35.0, abs=5.0)
    assert m["first_pass_myr"] < m["widest_myr"] < m["second_pass_myr"] < m["merged_myr"]
    assert m["merged_myr"] == pytest.approx(6290.0, abs=400.0)


def test_merger_disc_is_stable_alone_and_pull_falls_off():
    pytest.importorskip("mlx.core")
    from sim_core import galaxy_merger as g

    pack = g.make_particles(40000)
    mv = g.Mover()
    m = mv.m
    if not m.metal.is_available():
        pytest.skip("needs a Metal GPU")
    x, v, p = (m.array(pack[k]) for k in ("pos", "vel", "parent"))
    x, v = mv.move(x, v, p, 1000.0, 1800.0)
    x2, _ = mv.move(x, v, p, 1800.0, g.CONTACT_MYR)
    for name, gal in (("mw_disc", g.MW), ("m31_disc", g.M31)):
        a, b = pack["spans"][name]
        e = g.basis(gal)
        q1, q2 = (np.array(q)[a:b] @ e.T for q in (x, x2))
        r1, r2 = (np.hypot(q[:, 0], q[:, 1]) for q in (q1, q2))
        np.testing.assert_allclose(np.percentile(r2, [25, 50, 90]),
                                   np.percentile(r1, [25, 50, 90]), rtol=0.03)
        assert np.median(np.abs(q2[:, 2])) < 1.1 * np.median(np.abs(q1[:, 2]))


def test_merger_gpu_step_matches_the_plain_formula():
    pytest.importorskip("mlx.core")
    from sim_core import galaxy_merger as g

    mv = g.Mover()
    m = mv.m
    if not m.metal.is_available():
        pytest.skip("needs a Metal GPU")
    rng = np.random.default_rng(1)
    x0 = rng.normal(0.0, 8.0, (64, 3)).astype(np.float32)
    for k, gal in enumerate(g.GALAXIES):
        x, v = mv.move(m.array(x0), m.zeros((64, 3)), m.array(np.full(64, k, np.int32)),
                       100.0, 100.01, 0.01)
        np.testing.assert_allclose(np.array(v) / 0.01, g.pull_of(gal, x0), rtol=2e-3, atol=1e-6)


def test_merger_film_needs_a_forward_clock():
    d = raw("milky-way-meets-andromeda")
    FilmSpec.model_validate(copy.deepcopy(d))
    d["actors"][0]["clock_keys"][2][1] = 0.1
    with pytest.raises(ValueError):
        FilmSpec.model_validate(d)


def test_merger_check_catches_a_lost_galaxy(tmp_path):
    from sim_core import galaxy_merger as g
    from verify.verify_visibility import _check_galaxy_merger

    s = spec("milky-way-meets-andromeda")
    clock = g.film_clock(s.actors[0], s.duration_sec)
    t = np.arange(int(s.duration_sec * s.fps)) / s.fps
    myr = np.interp(t, clock["t"], clock["clock"])
    c = g.centres(myr)
    pos = np.stack([c[:, 0], c[:, 0], c[:, 1], 0.5 * (c[:, 0] + c[:, 1])], 1)
    done = {"merger_done_gyr": g.milestones()["merged_myr"] / 1000.0}
    path = tmp_path / "t.npz"
    np.savez(path, merger_positions=pos, merger_clock_gyr=myr / 1000.0)
    assert _check_galaxy_merger(s, path, done, 1080, 1920)[0] == []
    pos[300:, 2] += 4000.0
    np.savez(path, merger_positions=pos, merger_clock_gyr=myr / 1000.0)
    assert any("Andromeda" in e for e in _check_galaxy_merger(s, path, done, 1080, 1920)[0])


def test_star_orbits_match_the_published_laps_and_s2_pass():
    from sim_core import star_orbits as so

    assert len(so.NAMES) == 39
    for i, name in enumerate(so.NAMES):
        published = so.ORBITS[name][6]
        if published:
            assert so.EL["period"][i] == pytest.approx(published, rel=0.03), name
    closest = so.EL["a"][so.HERO] * (1.0 - so.EL["e"][so.HERO])
    assert closest == pytest.approx(120.0, abs=1.0)
    assert float(so.speed_kms(closest, so.HERO)) == pytest.approx(7700.0, abs=100.0)
    # Speed along our line of sight around the 2018 pass: about +4,000 km/s
    # just before it and -2,000 after, as the telescopes saw.
    yr = np.linspace(2017.5, 2019.0, 3001)
    away = -np.gradient(so.positions(yr)[:, so.HERO, 2], yr) * so.KMS_PER_AU_YR
    assert away.max() == pytest.approx(4000.0, abs=150.0)
    assert away.min() == pytest.approx(-2000.0, abs=250.0)
    assert yr[away.argmax()] < 2018.3789 < yr[away.argmin()]


def test_star_orbits_kepler_solution_is_exact():
    from sim_core import star_orbits as so

    m = np.linspace(-9.0, 9.0, 4001)[:, None]
    e = so.EL["e"]
    ecc = so.eccentric_anomaly(m, e)
    wrap = (m + np.pi) % (2.0 * np.pi) - np.pi
    np.testing.assert_allclose(ecc - e * np.sin(ecc), np.broadcast_to(wrap, ecc.shape), atol=1e-12)
    # Position and speed agree with each other along the way.
    yr = np.array([2016.0, 2018.3, 2022.0])
    step = 1e-5
    v = (so.positions(yr + step) - so.positions(yr - step)) / (2.0 * step) * so.KMS_PER_AU_YR
    r = np.linalg.norm(so.positions(yr), axis=2)
    for i in range(len(so.NAMES)):
        np.testing.assert_allclose(np.linalg.norm(v[:, i], axis=1), so.speed_kms(r[:, i], i),
                                   rtol=1e-4)


def test_star_orbits_film_rejects_backward_time_and_other_actors():
    d = raw("stars-around-our-black-hole")
    FilmSpec.model_validate(copy.deepcopy(d))
    bad = copy.deepcopy(d)
    bad["actors"][0]["rate_keys"][2][1] = 0.0
    with pytest.raises(ValueError):
        FilmSpec.model_validate(bad)
    bad = copy.deepcopy(d)
    bad["actors"][0]["trail_keys"][-1][1] = 1.5
    with pytest.raises(ValueError):
        FilmSpec.model_validate(bad)


def test_star_orbits_check_catches_an_early_hole_and_a_lost_star(tmp_path):
    from sim_core import star_orbits as so
    from verify.verify_visibility import _check_star_orbits

    s = spec("stars-around-our-black-hole")
    track, _ = so.bake_orbits(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"orbits_{k}": v for k, v in track.items()})
    assert _check_star_orbits(s, path, 1080, 1920)[0] == []
    s.actors[0].hole_keys = [(0.0, 1.0)]
    assert any("before the ride ends" in e for e in _check_star_orbits(s, path, 1080, 1920)[0])
    track["positions"][:, so.HERO] += 5.0
    np.savez(path, **{f"orbits_{k}": v for k, v in track.items()})
    assert any("off their measured orbits" in e
               for e in _check_star_orbits(s, path, 1080, 1920)[0])


def test_torn_star_facts_and_half_the_gas_escapes():
    from sim_core import torn_star as ts

    assert ts.TIDAL_M / 1e9 == pytest.approx(69.6, abs=0.5)
    assert ts.TIDAL_M > 2.0 * ts.RG_M
    assert ts.real_return_days() == pytest.approx(41.0, abs=0.5)
    g = ts.gas(200_000)
    assert float((~g["bound"]).mean()) == pytest.approx(0.5, abs=0.02)


def test_torn_star_gas_leaves_the_star_whole_and_keeps_its_energy():
    from sim_core import torn_star as ts

    g = ts.gas(20_000)
    start, _ = ts.orbit_positions(g, ts.T_BREAK)
    np.testing.assert_allclose(start, ts.centre(ts.T_BREAK) + g["offset"], atol=1e-2)
    # Kepler's equation is solved closely, also next to a parabola.
    from sim_core.torn_star_kepler import solve

    mean = np.linspace(-3.1, 3.1, 2001)
    for e in (0.962, 0.999999, 1.000001, 1.038):
        x = solve(mean, np.full(len(mean), e))
        back = x - e * np.sin(x) if e < 1 else e * np.sinh(x) - x
        np.testing.assert_allclose(back, mean, atol=1e-9)


def test_torn_star_film_rejects_backward_time_and_checks_its_ending(tmp_path):
    from sim_core import torn_star as ts
    from verify.verify_visibility import _check_torn_star

    d = raw("star-torn-apart")
    FilmSpec.model_validate(copy.deepcopy(d))
    bad = copy.deepcopy(d)
    bad["actors"][0]["clock_keys"][3][1] = -900.0
    with pytest.raises(ValueError):
        FilmSpec.model_validate(bad)
    s = spec("star-torn-apart")
    track, _ = ts.bake_torn(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"tde_{k}": v for k, v in track.items()})
    assert _check_torn_star(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 900.0
    s.camera.keyframes[-2].dist = 900.0
    assert any("disc is only" in e for e in _check_torn_star(s, path, 1080, 1920)[0])


def test_torn_star_stream_narrows_only_after_it_is_long():
    from sim_core import torn_star as ts

    g = ts.gas(20_000)
    free, _ = ts.orbit_positions(g, 100.0)
    held, _ = ts.stream_positions(g, 100.0)
    np.testing.assert_allclose(held, free)
    free, _ = ts.orbit_positions(g, 12000.0)
    held, _ = ts.stream_positions(g, 12000.0)
    s = ts.spine()
    line, _ = ts.orbit_positions(s, 12000.0)
    mid = np.stack([np.interp(ts.orbit_energy(g), ts.orbit_energy(s), line[:, k])
                    for k in range(3)], axis=1)
    np.testing.assert_allclose(held - mid, ts.STREAM_WIDTH * (free - mid), atol=1e-6)


def test_planet_birth_gaps_follow_the_giants_and_gas_clears_outward():
    from sim_core import planet_birth as pb

    for name in pb.GIANTS:
        r = np.array([pb.orbit_r(name)])
        assert pb.gap(r, 10.0)[0] > 0.99
        assert pb.gap(r, 25.0)[0] < 0.1
    near, far = pb.gas_left(np.array([5.0, 40.0]), 27.0)
    assert near < 0.1 < 0.9 < far
    # Kepler's third law in the drawn distances.
    a, b = pb.orbit_r("Earth"), pb.orbit_r("Neptune")
    assert pb.omega(a) / pb.omega(b) == pytest.approx((b / a) ** 1.5)
    # A wake meets its planet and trails it outside the orbit.
    r = np.array([0.8, 1.0, 1.25]) * pb.orbit_r("Jupiter")
    inside, at, outside = pb.wake_angle("Jupiter", r)
    assert at == pytest.approx(0.0, abs=1e-9)
    assert inside > 0.0 > outside


def test_planet_birth_film_checks_its_clock_and_its_ending(tmp_path):
    from sim_core import planet_birth as pb
    from verify.verify_visibility import _check_planet_birth

    d = raw("birth-of-the-solar-system")
    FilmSpec.model_validate(copy.deepcopy(d))
    bad = copy.deepcopy(d)
    bad["actors"][0]["clock_keys"][-1][1] = 0.0
    with pytest.raises(ValueError):
        FilmSpec.model_validate(bad)
    s = spec("birth-of-the-solar-system")
    track, _ = pb.bake_birth(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"birth_{k}": v for k, v in track.items()})
    assert _check_planet_birth(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 400.0
    assert any("Jupiter is only" in e for e in _check_planet_birth(s, path, 1080, 1920)[0])


def test_planet_birth_reports_the_cloud_first_and_the_planets_last():
    pytest.importorskip("mlx.core")
    from sim_core.planet_birth_render import PlanetBirthRenderer

    s = spec("birth-of-the-solar-system")
    s.actors[0].grain_count = 1_000_000
    r = PlanetBirthRenderer(s, s.actors[0], 270, 480)
    first, last = r.anchors(0.0), r.anchors(34.9)
    assert set(first) == {"Cloud"} and first["Cloud"]["in_frame"]
    assert "Cloud" not in last and len(last) == 9
    for t in (3.0, 12.0, 18.0, 34.0):
        img = r.frame(t, 0.01, 1, 0.0)
        assert img.shape == (480, 270, 3) and img.max() > 120


def test_bitten_star_orbit_repeats_and_its_countdown_is_real():
    from sim_core import repeat_bites as rb

    near = np.linalg.norm(rb.star(np.arange(3) * rb.LAP)[0], axis=1)
    np.testing.assert_allclose(near, rb.R_PERI, rtol=1e-9)
    tau = np.linspace(-0.5, 0.5, 2001) * rb.LAP * 0.999
    pos, vel = rb.star(tau)
    r = np.linalg.norm(pos, axis=1)
    assert r.min() >= rb.R_PERI - 1e-9
    energy = 0.5 * (vel ** 2).sum(1) - 1.0 / r
    np.testing.assert_allclose(energy, -0.5 / rb.A_ORBIT, atol=1e-9)
    np.testing.assert_allclose(rb.days_to_bite([1e-6, 0.5 * rb.LAP, rb.LAP - 1e-6]),
                               [114.2, 57.1, 0.0], atol=1e-3)


def test_bitten_gas_starts_on_the_star_and_goes_both_ways():
    from sim_core import repeat_bites as rb
    from sim_core import torn_star as ts

    g = rb.gas(30_000, 3)
    for k in (0, 7, 11_111, 29_999):
        at, _ = ts.orbit_positions(g, float(g["left"][k]), np.array([k]))
        assert np.linalg.norm(at[0] - rb.centre(float(g["left"][k]))) < 1.45 * rb.STAR_R
    # Gas from the end facing the hole falls back; most of the rest is flung away.
    assert g["bound"][g["side"] > 0].mean() > 0.9
    assert (~g["bound"])[g["side"] < 0].mean() > 0.5


def test_bites_film_rejects_backward_time_and_checks_every_pass(tmp_path):
    from sim_core import repeat_bites as rb
    from verify.verify_visibility import _check_repeat_bites

    slug = "the-star-that-keeps-coming-back"
    for i, wrong in ((3, [8.0, 0, 10.0]), (5, [11.6, 5, -1500.0])):
        bad = copy.deepcopy(raw(slug))
        bad["actors"][0]["clock_keys"][i] = wrong
        with pytest.raises(ValueError):
            FilmSpec.model_validate(bad)
    s = spec(slug)
    track, facts = rb.bake_bites(s, s.actors[0])
    assert facts["bites_shown"] == 3
    path = tmp_path / "b.npz"
    np.savez(path, **{f"bites_{k}": v for k, v in track.items()})
    assert _check_repeat_bites(s, path, 1080, 1920)[0] == []
    track["days"] = track["days"] + 3.0
    np.savez(path, **{f"bites_{k}": v for k, v in track.items()})
    assert any("countdown" in e for e in _check_repeat_bites(s, path, 1080, 1920)[0])
    for key in s.camera.keyframes:
        key.dist = 300.0
    assert any("the star is only" in e for e in _check_repeat_bites(s, path, 1080, 1920)[0])


def test_ring_rain_uses_real_orbits_and_lands_at_middle_latitudes():
    from sim_core import saturn_rain as sr

    # The B ring's ice circles in about 8 to 11 hours; the A ring's edge in about 14.
    assert 7.5 < float(sr.period_hours(1.527)) < 8.5
    assert 13.5 < float(sr.period_hours(sr.RING_OUT)) < 14.8
    lat = sr.landing_latitude(np.array([1.3, 1.5, 1.9]))
    assert np.all(np.diff(lat) > 0) and 28 < lat[0] and lat[-1] < 48
    assert float(sr.tonnes(32.0)) == pytest.approx(320.0)
    assert sr.ring_left(0.0) == 1.0 and 0.0 < sr.ring_left(32.0) < 0.2


def test_ring_rain_film_checks_its_camera_and_ending(tmp_path):
    from sim_core import saturn_rain as sr
    from verify.verify_visibility import _check_saturn_rain

    s = spec("saturns-rings-are-falling")
    track, _facts = sr.bake_rain(s, s.actors[0])
    path = tmp_path / "r.npz"
    np.savez(path, **{f"rain_{k}": v for k, v in track.items()})
    assert _check_saturn_rain(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 40.0
    assert any("only" in e for e in _check_saturn_rain(s, path, 1080, 1920)[0])


def test_neutron_star_spiral_matches_the_real_signal():
    from sim_core import neutron_stars as ns

    # At 24 waves a second (12 laps) the real pair had about 100 seconds left.
    sep = ns.RG_KM * (2.0 * np.pi * 12.0 * ns.T_M) ** (-2.0 / 3.0)
    assert float(ns.laps_per_sec(sep)) == pytest.approx(12.0, rel=1e-6)
    assert float(ns.time_left(sep)) == pytest.approx(100.0, abs=3.0)
    # Laps are the running total of laps per second.
    left = np.geomspace(ns.LEFT_START, ns.LEFT_TOUCH, 200_001)
    rate = ns.laps_per_sec(ns.separation_km(left))
    assert float(-np.trapezoid(rate, left)) == pytest.approx(ns.LAPS, rel=1e-5)
    # The film shows every one of those laps, and none is skipped.
    assert float(ns.turned(ns.TOUCH_SEC)) == pytest.approx(ns.LAPS, rel=1e-9)
    t = np.linspace(0.0, 32.0, 3000)
    assert np.all(np.diff(ns.angle(t)) > 0) and np.all(np.diff(ns.left_at(t)) < 0)
    assert np.diff(ns.angle(t)).max() / np.diff(t)[0] / (2 * np.pi) / 30.0 < 0.12


def test_neutron_star_film_checks_its_stars_and_its_cloud(tmp_path):
    from sim_core import neutron_stars as ns
    from verify.verify_visibility import _check_neutron_stars

    s = spec("neutron-stars-collide")
    track, facts = ns.bake_stars(s, s.actors[0])
    assert 150 < facts["ns_slowed_times"] < 250
    path = tmp_path / "n.npz"
    np.savez(path, **{f"ns_{k}": v for k, v in track.items()})
    assert _check_neutron_stars(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 4000.0
    assert any("cloud is only" in e for e in _check_neutron_stars(s, path, 1080, 1920)[0])
    s.camera.keyframes[0].dist = 6.0
    assert any("leaves the picture" in e for e in _check_neutron_stars(s, path, 1080, 1920)[0])


def test_station_laps_give_sixteen_real_sunrises_in_a_day():
    from sim_core import earth_laps as el

    assert 92.0 < el.LAP_MIN < 93.5
    t = np.linspace(0.0, 32.0, 6401)
    minute, count = el.minutes(t), el.sunrises(t)
    assert np.all(np.diff(minute) > 0) and count[-1] == 16 and minute[-1] < 1440.0
    # At each counted sunrise the Sun really crosses the station's horizon.
    for lap in range(16):
        up = el.on_orbit(el.phase(lap * el.LAP_MIN))
        assert float(np.degrees(np.arccos(up @ el.SUN))) == pytest.approx(90.0 + np.degrees(el.DIP), abs=1e-6)
    assert 23.0 < -np.degrees(np.arcsin(el.SUN[2])) < 23.6             # December
    lat, lon = el.latlon(np.array([0.0, el.LAP_MIN]))
    assert lat[0] == pytest.approx(lat[1], abs=0.01)
    assert (lon[0] - lon[1]) % 360.0 == pytest.approx(23.3, abs=0.3)   # each lap shifts west


def test_station_film_checks_its_height_sun_and_ending(tmp_path):
    from sim_core import earth_laps as el
    from verify.verify_visibility import _check_earth_laps

    s = spec("sixteen-sunrises")
    track, _facts = el.bake_laps(s, s.actors[0])
    path = tmp_path / "e.npz"
    np.savez(path, **{f"laps_{k}": v for k, v in track.items()})
    assert _check_earth_laps(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 30.0
    assert any("whole and large" in e for e in _check_earth_laps(s, path, 1080, 1920)[0])
    s.camera.keyframes[0].elev_deg = 40.0
    assert any("km up" in e for e in _check_earth_laps(s, path, 1080, 1920)[0])


def test_station_film_names_a_real_city_that_rides_with_the_ground():
    from sim_core import earth_laps as el

    for t in (0.0, 1.0, 20.0):
        spot, minute = el.place(48.86, 2.35, t), float(el.minutes(t))
        back = el.ground(el.frame_axes(t).T @ spot, minute)      # undo the picture's frame
        assert np.degrees(np.arcsin(back[2])) == pytest.approx(48.86, abs=1e-6)
        assert np.degrees(np.arctan2(back[1], back[0])) == pytest.approx(2.35, abs=1e-6)


def test_trojans_follow_their_listed_orbits():
    from sim_core import trojans as tj

    o = tj.orbits()
    assert o["lead"].size == 17009 and int(o["lead"].sum()) == 10949
    # An asteroid is back where it started after one lap, and never strays past its orbit.
    one = {k: v[:1] for k, v in o.items()}
    lap = 2 * np.pi / float(one["rate"][0]) / tj.DAY
    assert np.allclose(tj._still(one, 0.0), tj._still(one, lap), atol=1e-6)
    r = np.linalg.norm(tj._still(o, 5.0), axis=1)
    assert np.all(r <= o["a"] * (1 + o["e"]) + 1e-9) and np.all(r >= o["a"] * (1 - o["e"]) - 1e-9)
    # Jupiter's distance stays between its closest and farthest, and a lap takes 11.86 years.
    j = np.linalg.norm(tj.jupiter_still(np.linspace(0, 12, 500)), axis=1)
    assert 4.93 < j.min() < 4.97 and 5.43 < j.max() < 5.47
    # The picture's frame rides with Jupiter, then stops.
    assert tj.jupiter(3.0)[0] > 4.8 and np.allclose(tj.turn(29.0), tj.turn(31.0))


def test_trojan_film_checks_both_swarms_in_the_answer(tmp_path):
    from sim_core import trojans as tj
    from verify.verify_visibility import _check_trojan_swarms

    s = spec("jupiters-two-swarms")
    track, _facts = tj.bake_trojans(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"trojans_{k}": v for k, v in track.items()})
    assert _check_trojan_swarms(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[-1].dist = 7.0
    assert any("in the picture" in e for e in _check_trojan_swarms(s, path, 1080, 1920)[0])
    s.hook_opening.reveal_u = 0.6
    assert any("light up" in e for e in _check_trojan_swarms(s, path, 1080, 1920)[0])


def _need_galaxy_map():
    from sim_core import cosmic_web as cw

    if not cw.TABLE.exists():
        pytest.skip(cw.GET_IT)
    return cw


def test_real_galaxies_land_where_the_famous_clusters_are():
    cw = _need_galaxy_map()
    g = cw.galaxies()
    assert int(g["listed"]) == 43533 and len(g["d"]) > 39000
    for name in ("Virgo", "Great Attractor", "Perseus", "Coma"):
        assert (np.linalg.norm(g["p"] - cw.PLACES[name], axis=1) < 8.0).sum() > 100, name
    # The strip our own galaxy hides really is empty.
    assert np.mean(np.abs(g["b"]) < 5.0) < 0.01


def test_calculated_pull_agrees_with_our_measured_motion():
    cw = _need_galaxy_map()
    v = cw.speed_at(np.zeros((1, 3)))[0]
    fast = np.linalg.norm(v)
    assert 400 < fast < 800 and np.degrees(np.arccos(v @ cw.HEADING / fast)) < 30
    ours = cw.streams()["p"][0]
    assert np.linalg.norm(ours - cw.PLACES["Virgo"], axis=1).min() < 9.0          # past Virgo
    assert np.linalg.norm(ours - cw.PLACES["Great Attractor"], axis=1).min() > 25.0  # never arrives


def test_our_supercluster_is_about_as_big_as_published():
    cw = _need_galaxy_map()
    ours = cw.our_galaxies()
    q = cw.galaxies()["p"][ours]
    long = np.ptp(np.percentile(q, [2, 98], axis=0), axis=0).max()
    assert ours.sum() > 4000 and 110 < long < 210            # Laniakea: about 160 Mpc
    assert cw.is_ours(np.array([cw.PLACES["Virgo"]]))[0]
    assert not cw.is_ours(np.array([cw.PLACES["Perseus"], cw.PLACES["Coma"]])).any()
    s = cw.streams()
    assert s["ours"][0] and s["ours"].sum() > 1000 and np.allclose(s["p"][0, 0], 0.0)


def test_web_film_keeps_named_crowds_in_the_picture(tmp_path):
    cw = _need_galaxy_map()
    from verify.verify_visibility import _check_cosmic_web

    s = spec("what-pulls-our-galaxy")
    track, _facts = cw.bake_web(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"web_{k}": v for k, v in track.items()})
    assert _check_cosmic_web(s, path, 1080, 1920)[0] == []
    s.hook_opening.reveal_u = 0.6
    s.camera.keyframes[-1].dist = 90.0
    errors = _check_cosmic_web(s, path, 1080, 1920)[0]
    assert any("answer" in e for e in errors) and any("out of the picture" in e or "end inside" in e for e in errors)


def test_star_river_matches_known_directions_and_speeds():
    from sim_core import star_river as sr

    _track, facts = sr.bake_river(spec("stars-ride-with-us"), None)
    # The Sun heads for Cygnus (Deneb), and Arcturus falls behind it.
    s = sr.stars()
    deneb = sr.places(0.0, np.flatnonzero(s["name"] == "Deneb"))[0]
    assert sr.AHEAD @ deneb / np.linalg.norm(deneb) > np.cos(np.radians(10.0))
    arc = s["famous"]["Arcturus"]
    assert s["vel"][arc] @ sr.AHEAD < 0.0
    assert facts["river_arcturus_past_us_kms"] == pytest.approx(122.0, abs=1.0)
    assert facts["river_same_way"] > 0.9 and facts["river_dipper_shift_100yr_deg"] < 0.005
    # Catalogue places agree with the listed sky position of Sirius (RA 6.7525 h, Dec -16.716).
    eq = sr.SCENE.T @ sr.places(0.0, [s["famous"]["Sirius"]])[0]
    assert np.degrees(np.arcsin(eq[2] / np.linalg.norm(eq))) == pytest.approx(-16.716, abs=0.01)
    assert np.linalg.det(sr.SCENE) == pytest.approx(1.0, abs=1e-6)       # never a mirror image
    # Five Dipper stars drift together; the two at the ends go another way.
    v = s["vel"][s["dipper"]]
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    assert (u[1:6] @ u[1:6].T).min() > 0.9 and max(u[0] @ u[2], u[6] @ u[2]) < 0.0


def test_star_river_clock_passes_today_and_arms_trail():
    from sim_core import star_river as sr
    from sim_core.sun_voyage_render import make_galaxy

    assert float(sr.years(sr.NOW)) == pytest.approx(0.0, abs=1.0)
    assert float(sr.years(sr.CENTURY)) == pytest.approx(100.0, abs=1.0)
    assert float(sr.years(34.0)) == 100_000.0
    assert np.all(np.diff(sr.years(np.linspace(0, 34, 2000))) >= 0.0)
    # Mirrored, the outer part of an arm lags behind the way the galaxy turns
    # (angles fall with time), so arm angle must grow outwards.
    p = make_galaxy(400_000)["gas"] * [1.0, -1.0, 1.0]
    r, a = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
    ring = lambda lo: np.angle(np.exp(4j * a[(r > lo) & (r < lo + 12)]).mean()) / 4  # noqa: E731
    step = [(ring(q + 12) - ring(q) + np.pi / 4) % (np.pi / 2) - np.pi / 4 for q in range(200, 440, 12)]
    assert np.median(step) > 0.0


def test_star_river_check_catches_a_lost_dipper_and_early_answer(tmp_path):
    from sim_core import star_river as sr
    from verify.verify_visibility import _check_star_river

    s = spec("stars-ride-with-us")
    track, _facts = sr.bake_river(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"river_{k}": v for k, v in track.items()})
    assert _check_star_river(s, path, 1080, 1920)[0] == []
    s.hook_opening.reveal_u = 0.6
    assert any("must follow" in e for e in _check_star_river(s, path, 1080, 1920)[0])
    s.camera.keyframes[-1].azim_deg = 90.0
    assert any("Dipper" in e for e in _check_star_river(s, path, 1080, 1920)[0])


def _needs_galaxy_map():
    from sim_core import norma as nm

    if not nm.TABLE.exists():
        pytest.skip("the 2MASS galaxy map is kept on the owner's computer only")
    return nm


def test_spiral_passes_the_cluster_at_its_measured_speed():
    from sim_core import norma as nm

    speed = np.linalg.norm(nm.spiral_speed(0.0)) / nm.KMS
    assert speed == pytest.approx(2010.0, abs=5.0)
    assert speed * nm.MPH / 1e6 == pytest.approx(4.5, abs=0.05)
    r = np.linalg.norm(nm.spiral(np.arange(-120.0, 121.0, 5.0)), axis=1)
    assert r.min() == pytest.approx(nm.CLOSEST, abs=1.0)
    # Energy is kept along the orbit, so the pull and the steps agree.
    rs = nm.R200 / nm.CONC
    full = np.log1p(nm.CONC) - nm.CONC / (1 + nm.CONC)
    when = np.arange(-120.0, 1200.0, 40.0)
    r = np.linalg.norm(nm.spiral(when), axis=1)
    e = 0.5 * np.sum(nm.spiral_speed(when) ** 2, axis=1) - nm.G * nm.M200 / full * np.log1p(r / rs) / r
    assert np.ptp(e) < 0.01 * abs(e.mean())


def test_wind_takes_the_thin_outer_gas_first_and_leaves_the_stars():
    from sim_core import norma as nm

    g = nm.Gas(clouds=700, each=8, sites=60, brood=3)
    before = np.array(g.to(-50.0)[0])[: g.n_gas]
    assert np.mean(np.abs(before[:, 2]) < 1.6) > 0.98            # calm until the wind starts
    x, _v, born = g.to(90.0)
    x, born = np.array(x), np.array(born)
    held = np.linalg.norm(x[: g.n_gas], axis=1) < 14.0
    inner, outer = g.r0[: g.n_gas] < 3.0, g.r0[: g.n_gas] > 7.0
    assert held[inner].mean() > held[outer].mean() + 0.4
    wind = nm.DISC_AXES @ -nm.spiral_speed(90.0)
    along = x @ (wind / np.linalg.norm(wind))
    assert np.percentile(along[: g.n_gas], 80) > 40.0
    assert (born[: g.n_gas] > 1e8).all() and (born[g.n_gas:] < 1e8).mean() > 0.5
    # Going back in time gives the same picture again.
    again = np.array(g.to(-50.0)[0])[: g.n_gas]
    assert np.allclose(before, again, atol=1e-4)


def test_gas_film_checks_speed_tail_and_last_view(tmp_path):
    nm = _needs_galaxy_map()
    from verify.verify_visibility import _check_gas_stripping

    s = spec("into-the-great-attractor")
    track, _facts = nm.bake_norma(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"norma_{k}": v for k, v in track.items()})
    assert _check_gas_stripping(s, path, 1080, 1920)[0] == []
    s.camera.keyframes[4].screen_uv = (0.9, 0.9)
    assert any("tail" in e for e in _check_gas_stripping(s, path, 1080, 1920)[0])
    s.camera.keyframes[-1].dist = 90.0
    assert any("crowd" in e for e in _check_gas_stripping(s, path, 1080, 1920)[0])


def test_steady_dark_energy_carries_the_attractor_away():
    from sim_core import far_future as ff

    # Our own sum: about 730 million light years in 20 billion years, 2.4 billion in 40.
    assert ff.stretch(0.0) == pytest.approx(1.0) and np.all(np.diff(ff.stretch(np.arange(0.0, 100.0))) > 0.0)
    assert 3.1 < ff.stretch(20.0) < 3.7 and 10.0 < ff.stretch(40.0) < 12.5
    # Nagamine and Loeb 2003: 210 times larger about 88 billion years from now.
    assert 150.0 < ff.stretch(88.0) < 260.0


def test_small_galaxies_follow_published_paths():
    from sim_core import far_future as ff

    assert 2.2 < ff.cloud_merges_myr() / 1000.0 < 2.6                       # Cautun et al. 2019: 2.4
    s = ff.dwarfs()["Sagittarius"]
    d = np.linalg.norm(s["x"], axis=1)[np.abs(s["t"]) < 1000.0]
    assert 12.0 < d.min() < 22.0 and 50.0 < d.max() < 80.0                   # about 16 and 60 kpc
    assert np.allclose(ff.dwarf_at("Sagittarius", 0.0), ff.flip(ff.SGR["x"]))
    assert np.allclose(ff.dwarf_at("Large Magellanic Cloud", 0.0), ff.flip(ff.LMC["x"]))
    assert s["gm"][-1] == 0.0                                               # all of it is spread out by then


def test_far_future_clocks_agree_until_the_merged_galaxy_settles():
    from sim_core import far_future as ff

    s = spec("will-we-reach-the-great-attractor")
    a, end = s.actors[0], float(s.duration_sec)
    c = ff.gm.film_clock(ff.sim_actor(a, end), end)
    settled = next(k[0] for k in a.clock_keys if k[1] == ff.SETTLED_GYR)
    t = np.arange(0.0, end, 0.25)
    sim, gyr = np.interp(t, c["t"], c["clock"]) / 1000.0, ff.counter_gyr(a, t)
    assert np.abs(sim - gyr)[t < settled - 1.5].max() < 0.02
    late = t > settled + 1.5                     # it eases into the slower pace
    assert np.diff(sim)[late[1:]].max() < 0.09 * 0.25 and sim[-1] < 9.0 and ff.counter_gyr(a, end) == pytest.approx(100.0)


def test_far_future_film_shows_each_event_when_it_is_named(tmp_path):
    _need_galaxy_map()
    from sim_core import far_future as ff
    from verify.verify_visibility import _check_far_future

    s = spec("will-we-reach-the-great-attractor")
    track, _facts = ff.bake_future(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, **{f"future_{k}": v for k, v in track.items()})
    assert _check_far_future(s, path, 1080, 1920)[0] == []
    s.hook_opening.reveal_u = 0.5
    s.camera.keyframes[0].screen_uv = (0.5, 1.4)
    errors = _check_far_future(s, path, 1080, 1920)[0]
    assert any("before the pull back" in e for e in errors) and any("out of the picture" in e for e in errors)


def test_santa_sled_is_real_where_it_claims_to_be():
    from sim_core import santa_sled as ss

    s = spec("santa-sled-milky-way")
    track, truth = ss.bake_santa(s, s.actors[0])
    assert truth["santa_bubble_ly"] == pytest.approx(25000.0)
    assert truth["santa_lap_myr"] == pytest.approx(217.0, abs=1.5)
    # Every planet has one reindeer, and the order from the Sun is kept.
    assert list(ss.TEAM) == list(ss.PLANETS)
    ahead = [v[0] for v in ss.TEAM.values()]
    assert ahead == sorted(ahead) and min(ahead) > ss.SUN_AT[0]
    # Clockwise seen from galactic north, like the real Sun.
    sun = track["positions"][:, 0]
    ang = np.unwrap(np.arctan2(sun[:, 1], sun[:, 0]))
    assert np.all(np.diff(ang) < 0.0)
    # Snowman, then the real bubbles, then the snowman again for the punchline.
    assert track["melt"][0] == track["melt"][-1] == 0.0 and track["melt"].max() == 1.0


def test_santa_galaxy_arms_trail():
    from sim_core.sun_voyage_render import make_galaxy

    g = make_galaxy(200000)
    p = g["stars"] * np.array([1.0, -1.0, 1.0])
    r, ang = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
    ok = (r > 250) & (r < 700)
    pitch = np.tan(np.radians(13.0))

    def tightness(sign):
        return abs(np.exp(2j * (ang[ok] - sign * np.log(r[ok] / 230.0) / pitch)).mean())
    # The spin is clockwise, so a trailing arm turns counter-clockwise outward.
    assert tightness(1.0) > 3.0 * tightness(-1.0)


def test_santa_check_catches_a_missing_melt(tmp_path):
    from sim_core.santa_sled import bake_santa
    from verify.verify_visibility import _check_santa_sled

    s = spec("santa-sled-milky-way")
    track, _ = bake_santa(s, s.actors[0])
    path = tmp_path / "t.npz"
    np.savez(path, santa_positions=track["positions"], santa_melt=track["melt"])
    assert _check_santa_sled(s, path, 1080, 1920)[0] == []
    np.savez(path, santa_positions=track["positions"], santa_melt=0.0 * track["melt"])
    assert any("bubbles" in e for e in _check_santa_sled(s, path, 1080, 1920)[0])
    np.savez(path, santa_positions=track["positions"] + 1e5, santa_melt=track["melt"])
    assert any("sled" in e for e in _check_santa_sled(s, path, 1080, 1920)[0])


def test_santa_frames_are_not_black_or_blown_out():
    mlx = pytest.importorskip("mlx.core")
    if not mlx.metal.is_available():
        pytest.skip("needs a Metal GPU")
    from sim_core.santa_sled_render import SantaRenderer

    s = spec("santa-sled-milky-way")
    actor = s.actors[0].model_copy(update={"star_count": 60000, "samples": 2})
    r = SantaRenderer(s, actor, 180, 320)
    for t in (0.0, 14.0, 32.0):
        f = r.frame(t, 1 / 60, 1, 0.0)
        assert f.shape == (320, 180, 3)
        assert 0.004 < float((f / 255.0).mean()) < 0.6
