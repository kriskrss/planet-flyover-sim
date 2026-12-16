import numpy as np
import pytest

from audio_kit.slow_swell import (SwellParams, boundary_dip_db,
                                  circular_loop_fold, cutoff_hz,
                                  swell_envelope)
from hud_overlay.sparkline import cursor_pixel, render_sparkline
from sim_core.mission_segments import (MissionSegment, active_segment,
                                       episode_footer, validate_registry,
                                       validate_segments)
from sim_core.spec_schema import load_spec
from sim_core.stellar_color import (blackbody_linear_rgb, chromaticity,
                                    clamp_teff, night_side_factor,
                                    sun_direction, terminator_brightness)


def test_teff_cap_and_blue_order():
    assert clamp_teff(1_500_000) == 45000.0
    assert clamp_teff(100) == 1200.0
    # 25,200 K white dwarf bluer than 10,000 K A star: more blue share.
    assert chromaticity(25200)[2] > chromaticity(10000)[2]
    # Sun is warm: red share beats blue.
    assert chromaticity(5778)[0] > chromaticity(5778)[2]
    assert all(0.0 <= c <= 1.0 for c in blackbody_linear_rgb(3600))
    with pytest.raises(ValueError):
        clamp_teff(-1)


def test_terminator_distance_invariant_and_night_lights():
    near = sun_direction((3, 0, 0), (0, 0, 0))
    far = sun_direction((25, 0, 0), (0, 0, 0))
    assert near == far == (-1.0, 0.0, 0.0)
    day = terminator_brightness((-1, 0, 0), near)
    night = terminator_brightness((1, 0, 0), near)
    assert day / night >= 10
    for phase_deg in (0, 90, 180, 270):
        a = np.radians(phase_deg)
        sun = (np.cos(a), np.sin(a), 0.0)
        assert night_side_factor(sun, sun) == 0.0
        assert night_side_factor((-sun[0], -sun[1], 0), sun) == 1.0


def test_swell_envelope_and_cutoff():
    t = np.linspace(0, 45, 451)
    env = swell_envelope(t, 45, 30)
    assert env.max() == pytest.approx(1.0, abs=0.01)
    assert env[0] == pytest.approx(0.25)
    assert cutoff_hz(30, 45, 30) == pytest.approx(3800, rel=0.02)
    assert cutoff_hz(0, 45, 30) == pytest.approx(420, rel=0.02)
    SwellParams().validate()
    with pytest.raises(ValueError):
        SwellParams(texture="beat").validate()


def test_circular_loop_fold_no_notch():
    sr = 8000
    rng = np.random.default_rng(7)
    t = np.arange(sr * 13) / sr
    x = 0.5 * np.sin(2 * np.pi * 110 * t)
    x[sr * 10:] = 0.05 * rng.standard_normal(sr * 3) * np.exp(-np.arange(sr * 3) / sr)
    looped = circular_loop_fold(x, sr, 10.0, 3.0)
    assert len(looped) == sr * 10
    assert boundary_dip_db(looped, sr) < 3.0
    with pytest.raises(ValueError):
        circular_loop_fold(x[:100], sr, 10.0, 3.0)


def test_sparkline_cursor_tracks_truth():
    values = np.linspace(0, 10, 101) ** 2
    for idx in (0, 50, 100):
        img = render_sparkline(values, idx)
        assert img.size == (440, 96)
        cx, cy = cursor_pixel(values, idx)
        assert 0 <= cx <= 440 and 0 <= cy <= 96
    # Rising trace: cursor moves right and up.
    assert cursor_pixel(values, 100)[0] > cursor_pixel(values, 0)[0]
    assert cursor_pixel(values, 100)[1] < cursor_pixel(values, 0)[1]
    with pytest.raises(ValueError):
        render_sparkline(values, 101)


def test_mission_segments_and_registry():
    segs = validate_segments([
        MissionSegment("Cruise", "#3FA7FF", t_end_sec=20),
        MissionSegment("Ring dive", "#FFC85A", t_end_sec=45),
    ], duration_sec=45)
    assert active_segment(segs, 10).label == "Cruise"
    assert active_segment(segs, 30).label == "Ring dive"
    with pytest.raises(ValueError):
        validate_segments([MissionSegment("Bad", "gold", t_end_sec=1)])
    registry = validate_registry({"planet_probes": {"episodes": [
        {"episode": 1, "slug": "probes-mercury", "title": "Mercury"},
        {"episode": 2, "slug": "probes-venus", "title": "Venus"},
    ]}})
    assert episode_footer(registry, "planet_probes", "probes-mercury") == \
        "EPISODE 1 OF 2 · NEXT: VENUS"
    with pytest.raises(ValueError):
        validate_registry({"x": {"episodes": [
            {"episode": 2, "slug": "a"}]}})


def test_star_types_proof_spec_loads():
    spec = load_spec("films/star-types-ladder/spec.yaml")
    assert spec.slug == "star-types-ladder"
    assert len(spec.hud.cards) == 5
    assert spec.packaging.claims
