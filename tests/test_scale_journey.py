"""Rig v3 F4.1 and F4.2: pinned ladders and scale journey math."""

import math

import pytest

from sim_core.scale_journey import (
    home_ghost,
    home_rung,
    journey_keyframes,
    ladder_rungs,
    load_ladders,
    pairwise_ratio_check,
    rung_size,
    rung_visibility,
)


def test_catalogue_counts_and_homes():
    data = load_ladders()
    assert len(data["galaxies"]) == 12
    assert len(data["black_holes"]) == 12
    assert len(data["stars"]) == 13
    assert home_rung(data["galaxies"])["name"] == "Milky Way"
    assert home_rung(data["stars"])["name"] == "Sun"
    for kind in ("galaxies", "black_holes", "stars"):
        for rec in data[kind]:
            assert rec["citation"]
            assert rec["display_range_text"]
            assert rec["morphology"]


def test_range_honesty_records():
    data = load_ladders()
    ic = next(r for r in data["galaxies"] if r["name"] == "IC 1101")
    assert ic["diameter_core_range_ly"] == [400000.0, 550000.0]
    assert ic["diameter_halo_range_ly"] == [2000000.0, 4000000.0]
    ton = next(r for r in data["black_holes"] if r["name"] == "TON 618")
    assert ton["mass_range_msun"] == [40e9, 66e9]
    assert "about" in ton["display_range_text"]
    bet = next(r for r in data["stars"] if r["name"] == "Betelgeuse")
    assert bet["radius_range_rsun"] == [700.0, 760.0]


@pytest.mark.parametrize("kind,last", [
    ("galaxies", "ESO 383-76"),
    ("black_holes", "TON 618"),
    ("stars", "Stephenson 2-18"),
])
def test_ladders_sorted_ascending(kind, last):
    rungs = ladder_rungs(kind)
    sizes = [rung_size(r) for r in rungs]
    assert sizes == sorted(sizes)
    assert rungs[-1]["name"] == last


def test_ladder_alias_and_bad_kind():
    assert ladder_rungs("galaxy")[0]["name"] == "Willman 1"
    with pytest.raises(ValueError):
        ladder_rungs("planets")


def test_pairwise_ratios_exact():
    rungs = ladder_rungs("galaxies")
    checks = pairwise_ratio_check(rungs)
    assert len(checks) == 11
    assert all(c["ascending"] and c["ratio"] > 1.0 for c in checks)
    mw = next(c for c in checks if c["from"] == "Milky Way")
    # Rig v5 catalogue reconciliation: M87 stellar diameter 132,000 ly
    # now sits between the Milky Way and M31 in size order.
    assert mw["to"] == "M87"
    assert mw["ratio"] == pytest.approx(1.32)
    total = math.prod(c["ratio"] for c in checks)
    assert total == pytest.approx(rung_size(rungs[-1]) / rung_size(rungs[0]))


def test_journey_keyframes_log_spaced_with_holds():
    rungs = ladder_rungs("galaxies")
    frames = journey_keyframes(rungs, duration_sec=54.0)
    assert frames[0]["t_sec"] == 0.0
    assert frames[-1]["t_sec"] == pytest.approx(54.0)
    dists = [f["camera_distance"] for f in frames if f["phase"] == "hold_start"]
    assert len(dists) == 12
    log_steps = [math.log(b / a) for a, b in zip(dists, dists[1:])]
    assert log_steps == pytest.approx([log_steps[0]] * len(log_steps))
    # Holds plateau: hold_start and hold_end share one distance.
    for i in range(0, len(frames), 2):
        assert frames[i]["camera_distance"] == frames[i + 1]["camera_distance"]
        assert frames[i + 1]["t_sec"] > frames[i]["t_sec"]


def test_journey_keyframes_rejects_bad_input():
    with pytest.raises(ValueError):
        journey_keyframes([], 54.0)
    with pytest.raises(ValueError):
        journey_keyframes(ladder_rungs("stars"), 0.0)


def test_home_ghost_scale():
    rungs = ladder_rungs("galaxies")
    home = home_rung(rungs)
    ic = rungs[-1]
    ghost = home_ghost(ic, home)
    assert ghost["scale_ratio"] == pytest.approx(100000.0 / 540000.0)
    assert ghost["visible_as_silhouette"] is True
    assert home_ghost(home, home)["scale_ratio"] == 1.0
    tiny = home_ghost(rungs[0], home)
    assert tiny["scale_ratio"] > 1.0


def test_rung_visibility_windows():
    n = 12
    # First and last full at the edges.
    assert rung_visibility(0.0, 0, n) == 1.0
    assert rung_visibility(1.0, n - 1, n) == 1.0
    # Center of each segment is full.
    for i in range(n):
        assert rung_visibility((i + 0.5) / n, i, n) == 1.0
    # Adjacent rungs coexist at a segment boundary.
    u = 5 / n
    assert 0.0 < rung_visibility(u, 4, n) < 1.0
    assert 0.0 < rung_visibility(u, 5, n) < 1.0
    # Far rungs are invisible.
    assert rung_visibility(0.0, 8, n) == 0.0
    with pytest.raises(ValueError):
        rung_visibility(0.5, 12, n)
