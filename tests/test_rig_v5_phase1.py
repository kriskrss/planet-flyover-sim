"""Rig v5 Phase 1: wire what v4 built."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def test_stellar_single_source_values():
    from blender_kit.materials import blackbody_rgb as mat_rgb
    from blender_kit.morphology import blackbody_rgb as morph_rgb
    from sim_core.stellar_color import blackbody_linear_rgb

    for teff in (2400.0, 5778.0, 9940.0, 45000.0):
        assert mat_rgb(teff) == blackbody_linear_rgb(teff)
        assert morph_rgb(teff) == blackbody_linear_rgb(teff)


def test_terminator_helper_drives_materials_mask():
    from blender_kit.materials import night_side_mask
    from sim_core.stellar_color import night_side_factor

    for dot in (-1.0, -0.08, 0.0, 0.08, 1.0):
        d = min(max(dot, -1.0), 1.0)
        rest = (1.0 - d * d) ** 0.5
        assert night_side_mask(dot) == pytest.approx(
            night_side_factor((1.0, 0.0, 0.0), (d, rest, 0.0)))
    assert night_side_mask(1.0) == 0.0
    assert night_side_mask(-1.0) == 1.0


def test_swell_synthesis_sample_level():
    from audio_kit.score_gen import apply_slow_swell, swell_params_from_spec
    from audio_kit.slow_swell import SwellParams, boundary_dip_db

    sr = 48000
    dur, peak = 4.0, 3.28
    t = np.arange(int(dur * sr)) / sr
    tone = np.column_stack([np.sin(2 * np.pi * 220 * t)] * 2) * 0.4
    params = SwellParams()
    out = apply_slow_swell(tone, dur, peak, params, sample_rate=sr)
    assert out.shape == tone.shape
    assert np.all(np.isfinite(out))
    # Envelope peaks near t_peak: late RMS beats early RMS.
    early = float(np.sqrt(np.mean(out[:sr] ** 2)))
    late = float(np.sqrt(np.mean(out[2 * sr:3 * sr] ** 2)))
    assert late > early
    assert boundary_dip_db(out[:, 0], sr) < 6.0

    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/star-types-ladder/spec.yaml")
    got = swell_params_from_spec(spec)
    assert got is not None and got[1] == pytest.approx(0.82 * 54.0)
    plain = load_spec(REPO / "films/voyager-light-day-v3/spec.yaml")
    if plain.score.swell is None:
        assert swell_params_from_spec(plain) is None


def test_sparkline_schema_render_composite_path():
    from hud_overlay.five_cards import sparkline_layer
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/star-types-ladder/spec.yaml")
    assert spec.hud.sparkline is not None
    assert spec.hud.sparkline.truth_key == "actor_ladder_sizes"
    card = spec.hud.cards[3].model_dump()
    arrays = {"actor_ladder_sizes": np.linspace(11.0, 1.5e9, 12)}
    layer = sparkline_layer(card, spec.hud.sparkline.model_dump(), arrays,
                            frame_idx=800, total_frames=1620)
    assert layer.size == (1080, 1920)
    assert np.asarray(layer.split()[3]).max() > 0
    with pytest.raises(ValueError, match="missing"):
        sparkline_layer(card, {"truth_key": "nope", "height_px": 96},
                        arrays, frame_idx=0)


def test_phrase_captions_narrated_only(tmp_path: Path):
    from hud_overlay.composite import _phrase_caption_layers
    from hud_overlay.phrase_captions import validate_mode

    with pytest.raises(ValueError):
        validate_mode("silent_sim")
    phrases = [{"start_sec": 0.0, "end_sec": 5.0, "text": "HELLO WORLD"}]
    cards = [{"id": "c1", "preset": "hook_payoff_card", "u_start": 0.0,
              "u_end": 0.16, "headline": ["X"]}]
    layers = _phrase_caption_layers(phrases, type("S", (), {"duration_sec": 54.0})(),
                                    cards, 1.0, 0, 1080, 1920)
    assert len(layers) == 1
    assert _phrase_caption_layers([], None, cards, 1.0, 0, 1080, 1920) == []


def test_sky_and_mission_bake_callers(tmp_path: Path):
    import yaml

    from sim_core.bake import bake_film

    spec_dict = {
        "schema_version": 2, "slug": "test-sky-mission",
        "template": "composable", "mode": "silent_sim",
        "duration_sec": 2.0, "fps": 24, "resolution": [540, 960],
        "timeline": {"kind": "calendar_utc", "start_yr": 2025.0,
                     "start_utc": "2025-01-01T00:00:00",
                     "end_utc": "2025-03-01T00:00:00", "label": "2025 SKY"},
        "actors": [{"id": "sol", "kind": "ephemeris_bodies",
                    "bodies": ["Sun", "Earth", "Mars"], "kernel": "de421"}],
        "scale_map": {"scheme": "solar_system_log_v1",
                      "inner_scale": 4.0, "log_base": 1.0},
        "camera": {"rig": "continuous_orbit_pullback", "keyframes": [
            {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0,
             "azim_deg": -90.0, "target": "earth"},
            {"t_sec": 2.0, "dist": 15.0, "elev_deg": 40.0,
             "azim_deg": -70.0, "target": "earth"}]},
        "hud": {"mode": "minimal_readout"},
        "sky_dome": {"target": "Mars", "lat_deg": 51.5, "lon_deg": 0.0},
        "mission_segments": [
            {"label": "CRUISE", "color_hex": "#4CC9F0", "t_end_sec": 1.0},
            {"label": "ENCOUNTER", "color_hex": "#FFD27D", "t_end_sec": 2.0}],
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    bake_film(spec_path, tmp_path / "out")
    with np.load(tmp_path / "out/truth_frames.npz") as z:
        assert "sky_alt_deg" in z.files and "mission_segment_index" in z.files
        assert np.all(np.isfinite(z["sky_alt_deg"]))
        assert set(np.unique(z["mission_segment_index"]).tolist()) <= {0, 1}
    summary = json.loads((tmp_path / "out/truth_summary.json").read_text())
    assert summary["sky_target"] == "Mars"
    assert summary["mission_segment_count"] == 2


def test_gate_c2_and_gc_in_makefile():
    mk = (REPO / "Makefile").read_text(encoding="utf-8")
    build = mk.split("\nbuild:", 1)[1].split("\nverify:", 1)[0]
    verify = mk.split("\nverify:", 1)[1].split("\nsync:", 1)[0]
    # Pixel gate runs inside tools.gate_results (publish-gate
    # binding), which build and verify both invoke.
    assert "tools.gate_results" in build and "tools.gate_results" in verify
    gate_results = (REPO / "tools/gate_results.py").read_text(
        encoding="utf-8")
    assert "verify.verify_pixel_gate" in gate_results
    assert "scratch_gc --slug $(SLUG) --immediate --apply" in build


def test_timed_bake_line(tmp_path: Path):
    out = subprocess.run(
        [str(REPO / ".venv/bin/python"), "-m", "sim_core.bake",
         str(REPO / "films/star-types-ladder/spec.yaml"),
         "--out", str(tmp_path / "out")],
        capture_output=True, text=True, cwd=REPO, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "BAKE slug=star-types-ladder frames=1620 wall_sec=" in out.stdout


def test_scoped_gc_only_touches_named_film(tmp_path: Path):
    import os
    import time

    from tools.scratch_gc import scan

    old = time.time() - 100 * 3600
    for slug in ("film-a", "film-b"):
        d = tmp_path / "films" / slug / "out" / "frames_3d"
        d.mkdir(parents=True)
        f = d / "f.png"
        f.write_bytes(b"x" * 10)
        os.utime(f, (old, old))
    got = scan(tmp_path, slug="film-a")
    assert [c["slug"] for c in got] == ["film-a"]
