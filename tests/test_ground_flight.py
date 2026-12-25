"""The ground flights: real maps, carved detail, honest shadows, and a camera that never hits the ground."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from sim_core import carve
from sim_core.ground_flight_render import WORLDS, Flight, GroundFlightRenderer, look
from tools import fetch_ground, ground_flight

ROOT = Path(__file__).resolve().parent.parent
FLIGHTS = sorted((ROOT / "data" / "flights").glob("*.json"))


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A made-up site: a flat plain with one straight cliff running north."""
    n = 400
    x = (np.arange(n) + 0.5) / n * 100 - 50
    h = np.tile(4000 / (1 + np.exp(-x / 1.5)), (n, 1)).astype(np.int16)
    monkeypatch.setattr(carve, "GROUND", tmp_path)
    np.savez(tmp_path / "made_up.npz", lat=0.0, lon=0.0, outer_km=100.0, inner_km=100.0, outer_height=h, inner_height=h)
    world = {**WORLDS["mars_coprates"], "site": "made_up", "taller": 1.0,
             "mid": {"side_km": 60.0, "centre": [0.0, 0.0], "top": 512}, "near": {"side_km": 30.0, "centre": [0.0, 0.0], "top": 512}}
    return tmp_path, world


def test_noise_with_no_room_for_bumps_is_zero_not_broken():
    assert np.all(carve.noise(16, 400, 1, 1) == 0)


def test_carved_land_keeps_the_measured_shape_and_repeats(place):
    folder, _ = place
    kw = dict(site="made_up", side_km=30.0, centre=[0.0, 0.0], top=512)
    a = carve.land("real_place", folder / "lands", **kw)
    assert np.isfinite(a).all() and np.array_equal(a, carve.land("real_place", folder / "lands", **kw))
    assert abs(np.median(a[:, :60]) - 0) < 60 and abs(np.median(a[:, -60:]) - 4000) < 60
    plain = carve.real_place(**kw, craters=0, layers=0, deep=0.0)
    wall = (slice(None), slice(200, 312))
    assert (a - plain)[wall].std() > 20                       # gullies on the cliff
    bare = carve.real_place(**kw, craters=0, layers=0)
    assert np.abs(bare - plain)[:, :80].max() < 1             # and none on the plain


def test_a_place_outside_the_map_is_refused(place):
    with pytest.raises(ValueError, match="outside"):
        carve.real_place(site="made_up", side_km=30.0, centre=[45.0, 0.0], top=64)


def test_open_ground_is_lit_and_ground_behind_the_cliff_is_dark(place):
    folder, world = place
    r = GroundFlightRenderer(world, (90, 20), 64, 64, samples=1, cache=folder / "lands")   # Sun in the east, beyond the cliff
    side, n = r.table[2][1], int(r.table[2][0])
    shade = np.array(r.maps[2]).reshape(n, n, 3)
    gap = (shade[..., 0] - shade[..., 2]) / (side / n)
    col = lambda km: int((km / side + 0.5) * n)
    # Shadow from a 4 km cliff under a 20 degree Sun reaches about 11 km.
    assert np.median(gap[:, col(-6)]) < 0 and np.median(gap[:, col(13)]) > 0
    # Sunlit level ground must count as fully lit: its gap is about one cell's climb of the Sun.
    assert np.median(gap[:, col(13)]) > 0.8 * np.tan(np.radians(20))


def test_pictures_are_finite_and_repeat(place):
    folder, world = place
    r = GroundFlightRenderer(world, (240, 20), 96, 96, samples=2, cache=folder / "lands")
    for pos, aim in (((-8, 0, 2), (0, 0, 1)), ((0, -900, 700), (0, 0, 0)), ((-8, 0, 2), (-8, 5, 9))):
        cam = look(pos, aim, 60, 96)
        hdr = np.array(r.light(cam, 0.0, (0, 0), 1))
        assert np.isfinite(hdr).all() and hdr.max() > 0.01
        assert np.array_equal(r.frame(lambda _: cam, 1.0, 0.0, 2), r.frame(lambda _: cam, 1.0, 0.0, 2))


def test_flight_passes_through_its_keys_without_jumps():
    keys = [[0, 500, -900, 800, 350, -40, 46, 0], [2, 60, -50, 30, 10, -20, 55, 3], [4, 10, 5, 2, 20, 0, 62, -3], [6, 0, 20, 3, 5, 2, 60, 0]]
    f = Flight(keys)
    for k in keys:
        got = f.values(k[0])
        assert np.allclose(got[:3], k[1:4], rtol=1e-6) and np.isclose((got[3] - k[4]) % 360 % 360, 0, atol=1e-6) or np.isclose((got[3] - k[4]) % 360, 360, atol=1e-6)
    turn = np.diff([f.values(t)[3] for t in np.arange(0, 6, 1 / 30)])
    assert np.abs(turn).max() < 3                              # goes from 350 to 10 the short way
    with pytest.raises(ValueError):
        Flight(keys[::-1])


@pytest.mark.parametrize("file", FLIGHTS, ids=lambda f: f.stem)
def test_every_flight_is_complete_and_honest(file):
    plan = json.loads(file.read_text())
    world = WORLDS[plan["world"]]
    site = json.loads(fetch_ground.SITES.read_text())["sites"][world["site"]]
    assert "simulated" in plan["note_on_screen"] and (world["taller"] == 1 or "stretched" in plan["note_on_screen"])
    for part in ("mid", "near"):
        assert max(map(abs, world[part]["centre"])) + world[part]["side_km"] / 2 <= site["inner_km"] / 2
    if not (carve.GROUND / f"{world['site']}.npz").exists():
        pytest.skip("ground not fetched on this computer")
    r = GroundFlightRenderer(world, tuple(plan["sun"]), 32, 32, samples=1)
    room, _ = ground_flight.clearance(r, Flight(plan["keys"], plan["anchor"]), 1 / 30)
    assert room > 0.05


def _tiff(a: np.ndarray) -> bytes:
    h, w = a.shape
    rows, tags = 8, []
    data = a.astype("<i2").tobytes()
    at = rows + len(data)
    offsets = struct.pack(f"<{h}I", *(rows + y * w * 2 for y in range(h)))
    for tag, kind, count, value in ((256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, 16), (259, 3, 1, 1), (273, 4, h, at), (277, 3, 1, 1), (278, 4, 1, 1), (339, 3, 1, 2)):
        tags.append(struct.pack("<HHI", tag, kind, count) + (struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)))
    return b"II*\0" + struct.pack("<I", at + len(offsets)) + data + offsets + struct.pack("<H", len(tags)) + b"".join(tags) + b"\0" * 4


def test_fetch_reads_the_right_piece_even_across_the_map_edge(monkeypatch):
    a = np.arange(360 * 180).reshape(180, 360) % 30000
    raw = _tiff(a)

    class Local:
        def __init__(self, url):
            pass

        def read(self, start, size):
            return raw[start:start + size]

    monkeypatch.setattr(fetch_ground, "Remote", Local)
    m = fetch_ground.Map("x")
    assert (m.w, m.h, m.bands) == (360, 180, 1)
    assert np.array_equal(m.patch(10, 13, 1, 350, 20)[0], np.concatenate([a[10:13, 350:], a[10:13, :10]], axis=1))


def test_seen_from_above_north_is_up_and_east_is_right(monkeypatch):
    lat = 90 - (np.arange(180) + 0.5)
    lon = np.arange(360) + 0.5 - 180
    about = {"radius_km": 1000.0, "left_lon": -180}
    for values, axis in ((np.tile(lat[:, None] * 100, (1, 360)), 0), (np.tile(lon * 100, (180, 1)), 1)):
        raw = _tiff(values)
        monkeypatch.setattr(fetch_ground, "Remote", lambda url, raw=raw: type("L", (), {"read": lambda self, s, n: raw[s:s + n]})())
        got = fetch_ground.from_above(fetch_ground.Map("x"), about, 10.0, 40.0, 400.0, 41)[..., 0] / 100
        assert abs(got[20, 20] - (10 if axis == 0 else 40)) < 0.6
        assert (got[-1, 20] > got[0, 20] + 10) if axis == 0 else (got[20, -1] > got[20, 0] + 10)


CANYON = ROOT / "films" / "how-deep-is-the-mars-canyon" / "spec.yaml"
needs_mars = pytest.mark.skipif(not (carve.GROUND / "mars_coprates.npz").exists(), reason="ground not fetched on this computer")


@needs_mars
def test_canyon_film_numbers_come_from_the_map_and_the_real_camera(tmp_path):
    from sim_core import ground_film as gf
    from sim_core.spec_schema import load_spec
    from verify.verify_visibility import _check_ground_flight

    spec = load_spec(CANYON)
    actor = spec.actors[0]
    track, truth = gf.bake_ground(spec, actor)
    assert 8.85 < truth["ground_canyon_deep_km"] < 9.4         # Everest really fits
    p = gf.camera_track(spec, actor)[700]
    real = gf.height_over_datum(p, 3396.19) / WORLDS[actor.world]["taller"]
    assert np.isclose(track["below_rim_km"][700], gf.measured(actor)["rim_km"] - real)
    grand = next(b for b in spec.hud.minimal_beats if b.id == "b_arizona")
    assert track["below_rim_km"][int(grand.u_start * 960)] > 1.6     # true when we say it
    down = track["below_rim_km"][int(spec.hud.live_counter.u_start * 960):690]
    under = down[np.argmax(down > 0):]                               # it waits at 0.0 until we pass the rim
    assert len(under) > 240 and (np.diff(under) > 0).all()

    path = tmp_path / "truth.npz"
    np.savez(path, ground_below_rim_km=track["below_rim_km"])
    assert _check_ground_flight(spec, path, 1080, 1920)[0] == []
    low = actor.model_copy(update={"guide": [(t, x, y, z - 2.0) for t, x, y, z in actor.guide]})
    bad = spec.model_copy(update={"actors": [low]})
    assert any("from the ground" in e for e in _check_ground_flight(bad, path, 1080, 1920)[0])


def test_ground_film_takes_no_other_actors_and_ordered_guides():
    import yaml

    from sim_core.spec_schema import FilmSpec

    raw = yaml.safe_load(CANYON.read_text())
    two = {**raw, "actors": [*raw["actors"], {**raw["actors"][0], "id": "b"}]}
    with pytest.raises(ValueError, match="no other actors"):
        FilmSpec.model_validate(two)
    back = {**raw, "actors": [{**raw["actors"][0], "guide": raw["actors"][0]["guide"][::-1]}]}
    with pytest.raises(ValueError, match="order of time"):
        FilmSpec.model_validate(back)
