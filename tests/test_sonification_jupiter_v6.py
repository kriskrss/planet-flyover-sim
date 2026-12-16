"""Rig v6 sonification unit: Jupiter moons Laplace resonance proof.

One phase-crossing event list drives the drum audio, the hit
marker flash and the Lissajous figure. These tests pin the shared
timestamp, the drum-to-pitch frequencies with their honest cents
offset, the top-down to side-view shot, and the schema, bake,
Gate A and Gate A2 wiring of the proof film.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
FILM_DIR = REPO_ROOT / "films" / "jupiter-moons-laplace-resonance"
SPEC_PATH = FILM_DIR / "spec.yaml"
SCRIPT_PATH = FILM_DIR / "SCRIPT.md"


def _bodies():
    from sim_core.orbit_events import OrbitEventBody

    return [
        OrbitEventBody("Io", 1.769137786, 2.35, 0.16, "#FFBE5A",
                       phase0_cycles=0.75,
                       mass_ratio_to_primary=4.70e-5),
        OrbitEventBody("Europa", 3.551181041, 3.74, 0.15, "#96D2FF",
                       phase0_cycles=0.25,
                       mass_ratio_to_primary=2.53e-5),
        OrbitEventBody("Ganymede", 7.15455296, 5.96, 0.20, "#BEAAFF",
                       phase0_cycles=0.25,
                       mass_ratio_to_primary=7.81e-5),
    ]


def _tempo():
    from sim_core.orbit_events import TempoSchedule

    return TempoSchedule(speedup_start=302400.0,
                         speedup_final=50930000.0,
                         hold_until_sec=14.0, ramp_end_sec=34.0)


def _bake():
    from sim_core.orbit_events import bake_orbit_events

    t_sec = np.arange(45 * 30, dtype=np.float64) / 30.0
    return bake_orbit_events(
        primary_name="Jupiter", bodies=_bodies(), tempo=_tempo(),
        t_sec=t_sec, fps=30, duration_sec=45.0,
        lissajous_pairs=[["Io", "Europa"], ["Europa", "Ganymede"]],
        lissajous_fade_start_sec=25.0, lissajous_fade_end_sec=32.0)


def test_periods_give_task_frequencies_at_50_9m_speedup() -> None:
    tempo = _tempo()
    freqs = {b.name: b.final_freq_hz(tempo) for b in _bodies()}
    assert freqs["Ganymede"] == pytest.approx(82.4, abs=0.05)
    assert freqs["Europa"] == pytest.approx(166.0, abs=0.05)
    assert freqs["Io"] == pytest.approx(333.2, abs=0.05)
    assert tempo.speedup_final == pytest.approx(50.9e6, rel=0.001)
    # Start rates: 1 film second = 3.5 days, near 2/1/0.5 Hz.
    starts = {b.name: float(b.rate_hz(tempo, 0.0))
              for b in _bodies()}
    assert starts["Io"] == pytest.approx(1.979, abs=0.01)
    assert starts["Europa"] == pytest.approx(0.986, abs=0.01)
    assert starts["Ganymede"] == pytest.approx(0.489, abs=0.01)


def test_octaves_are_near_not_exact_and_cents_are_stated() -> None:
    baked = _bake()
    truth = baked.truth
    # Europa and Io run sharp against octaves of Ganymede.
    assert truth["europa_cents_sharp_vs_octave"] == \
        pytest.approx(12.68, abs=0.5)
    assert truth["io_cents_sharp_vs_octave"] == \
        pytest.approx(18.98, abs=0.5)
    assert truth["ganymede_cents_sharp_vs_octave"] == 0.0
    assert truth["io_freq_ratio_to_ganymede"] == \
        pytest.approx(4.045, abs=0.01)
    assert truth["laplace_angle_deg"] == pytest.approx(180.0)
    # Lock holds across ALL frames with full JPL periods; the
    # 3-decimal periods drifted -56.9 deg by the final frame
    # while passing a t=0-only check (H2).
    assert truth["laplace_angle_deg_final"] == pytest.approx(
        180.0, abs=0.01)
    assert truth["laplace_angle_max_deviation_deg"] < 0.01
    assert abs(truth["laplace_angle_drift_deg"]) < 0.01
    script = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "not exact octaves" in script
    assert "13 cents" in script and "19 cents" in script


def test_phase_crossings_are_exact_and_shared() -> None:
    baked = _bake()
    tempo = _tempo()
    bodies = _bodies()
    assert len(baked.events) == 247
    counts = {name: sum(1 for e in baked.events if e.body == name)
              for name in ("Io", "Europa", "Ganymede")}
    assert counts == {"Io": 95, "Europa": 79, "Ganymede": 73}
    # Every event sits on its phase crossing and in the drum
    # regime, and its frame contains its timestamp.
    for ev in baked.events:
        body = bodies[ev.body_index]
        phase = body.phase0_cycles + tempo.sim_seconds(ev.t_sec) \
            / body.period_seconds
        assert phase == pytest.approx(ev.cycle, abs=1e-6)
        assert ev.rate_hz <= 24.0
        assert ev.frame == math.floor(ev.t_sec * 30)
        # Hit marker peaks on the event frame.
        assert baked.hit_strength[ev.frame, ev.body_index] > 0.9
    # First hits: Io, then Europa, then Ganymede.
    first = {name: min(e.t_sec for e in baked.events
                       if e.body == name)
             for name in counts}
    assert first["Io"] < first["Europa"] < first["Ganymede"]
    assert first["Io"] == pytest.approx(0.126, abs=0.01)


def test_drum_bursts_land_on_event_samples_and_pitch_merges() -> None:
    from audio_kit.sonification import synthesize_orbit_event_stem

    baked = _bake()
    stem = synthesize_orbit_event_stem(
        _bodies(), _tempo(), baked.events, duration_sec=45.0)
    assert stem.mode == "orbit_event_drum_pitch"
    assert stem.transpose_octaves == 0
    assert stem.peak_dbtp <= -1.0 + 0.01
    sr = stem.sample_rate
    # First Io drum: energy starts at the event sample, silence
    # before it (tone envelope is still closed in the drum regime).
    first_io = min((e for e in baked.events if e.body == "Io"),
                   key=lambda e: e.t_sec)
    start = int(round(first_io.t_sec * sr))
    assert np.max(np.abs(stem.samples[:start])) < 1e-6
    burst = stem.samples[start:start + int(0.05 * sr)]
    assert np.max(np.abs(burst)) > 0.1
    # Final pitch: FFT of the last 4 seconds peaks near the three
    # true frequencies, sharp octaves and all.
    tail = stem.samples[-4 * sr:] * np.hanning(4 * sr)
    spectrum = np.abs(np.fft.rfft(tail))
    freqs = np.fft.rfftfreq(len(tail), 1.0 / sr)
    for target in (82.4, 166.0, 333.2):
        band = (freqs > target - 6) & (freqs < target + 6)
        peak = freqs[band][np.argmax(spectrum[band])]
        assert peak == pytest.approx(target, abs=1.0)


def test_lissajous_ratios_and_figure() -> None:
    from sim_core.orbit_events import lissajous_points

    bodies = {b.name: b for b in _bodies()}
    tempo = _tempo()
    pts = lissajous_points(bodies["Io"], bodies["Europa"], tempo)
    assert pts.shape == (720, 2)
    assert np.max(np.abs(pts)) <= 1.0
    baked = _bake()
    assert baked.truth["lissajous_io_europa_ratio"] == \
        pytest.approx(2.007, abs=0.005)
    assert baked.truth["lissajous_europa_ganymede_ratio"] == \
        pytest.approx(2.015, abs=0.005)
    # Alpha fades in over the declared window.
    alpha = baked.lissajous_alpha
    assert alpha[int(24 * 30)] == 0.0
    assert alpha[int(33 * 30)] == pytest.approx(1.0)


def test_dot_fades_when_rate_outruns_frame_rate() -> None:
    baked = _bake()
    # Frame 0: all dots full. End: all faded, rings carry it.
    assert np.all(baked.dot_alpha[0] == pytest.approx(1.0))
    assert np.all(baked.dot_alpha[-1] == pytest.approx(0.0))
    # Io fades first, Ganymede last.
    def fade_frame(col: int) -> int:
        return int(np.argmax(baked.dot_alpha[:, col] < 0.5))
    assert fade_frame(0) < fade_frame(1) < fade_frame(2)


def test_top_down_to_side_shot_compiles_locked_on_jupiter() -> None:
    from sim_core.shot_design import compile_shot
    from sim_core.spec_schema import load_spec

    spec = load_spec(SPEC_PATH)
    shot = spec.camera.shot
    assert shot.preset == "top_down_to_side_tracking"
    assert shot.hero == "Jupiter"
    assert shot.top_down_reason
    compiled = compile_shot(shot.model_dump(), duration_sec=45.0)
    kfs = compiled.keyframes
    assert kfs[0]["elev_deg"] == pytest.approx(82.0)
    assert kfs[-1]["elev_deg"] == pytest.approx(8.0)
    elevs = [k["elev_deg"] for k in kfs]
    assert elevs == sorted(elevs, reverse=True)
    assert all(k["target"] == "Jupiter" for k in kfs)
    assert compiled.metrics["zoom_ratio"] >= 1.5
    assert compiled.metrics["orbit_deg"] == pytest.approx(72.0)


def test_schema_pairing_guards() -> None:
    from sim_core.spec_schema import FilmSpec

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    FilmSpec.model_validate(raw)
    # Actor without the stem mode fails.
    broken = json.loads(json.dumps(raw))
    broken["score"]["sonification"]["mode"] = "orbital_true_pitch"
    with pytest.raises(ValidationError, match="orbit_event"):
        FilmSpec.model_validate(broken)
    # Stem mode without the actor fails.
    broken = json.loads(json.dumps(raw))
    broken["actors"] = []
    with pytest.raises(ValidationError, match="orbit_event"):
        FilmSpec.model_validate(broken)
    # Top-down shot without its reason fails.
    broken = json.loads(json.dumps(raw))
    broken["camera"]["shot"]["top_down_reason"] = ""
    with pytest.raises(ValidationError, match="top_down_reason"):
        FilmSpec.model_validate(broken)


_FILM_BAKE: dict = {}


def _film_bake() -> tuple[Path, dict]:
    """One shared proof bake for the bake and HUD tests."""
    if "path" not in _FILM_BAKE:
        import tempfile

        from sim_core.bake import bake_film
        from sim_core.spec_schema import load_spec

        out = Path(tempfile.mkdtemp(prefix="jupiter-sonification-"))
        summary = bake_film(load_spec(SPEC_PATH), out)
        _FILM_BAKE.update(path=out, summary=summary)
    return _FILM_BAKE["path"], _FILM_BAKE["summary"]


def test_proof_film_bake_gate_a_and_a2() -> None:
    from verify.verify_claims import (
        check_phase6_guards, check_packaging, check_script_contract)
    from verify.verify_spec import verify_spec
    from verify.verify_visibility import verify_visibility

    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, gate_a.errors

    tmp_path, summary = _film_bake()
    assert summary["orbit_drum_event_count"] == 247
    assert len(summary["orbit_events"]) == 247
    assert summary["io_final_freq_hz"] == pytest.approx(333.2,
                                                         abs=0.1)
    package = json.loads(
        (tmp_path / "scene_package.json").read_text(
            encoding="utf-8"))
    actor = next(a for a in package["actors"]
                 if a["kind"] == "orbit_event_trigger")
    assert actor["names"] == ["Jupiter", "Io", "Europa",
                              "Ganymede"]
    assert len(actor["orbit_events"]["events"]) == 247
    assert len(actor["orbit_events"]["lissajous"]) == 2
    with np.load(tmp_path / "truth_frames.npz") as truth:
        for key in ("actor_jupiter_moons_scene_xyz",
                    "actor_jupiter_moons_hit_strength",
                    "actor_jupiter_moons_dot_alpha",
                    "actor_jupiter_moons_speedup",
                    "actor_jupiter_moons_phase_cycles"):
            assert key in truth.files
            assert np.all(np.isfinite(truth[key]))

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    errors, _warnings = check_packaging(raw["packaging"], summary)
    assert errors == []
    contract_errors, _ = check_script_contract(
        raw, script_text=SCRIPT_PATH.read_text(encoding="utf-8"))
    assert contract_errors == []
    assert check_phase6_guards(
        raw, script_text=SCRIPT_PATH.read_text(
            encoding="utf-8")) == []

    b0 = verify_visibility(tmp_path, SPEC_PATH)
    assert b0.passed, b0.errors
    assert b0.metrics["shot_preset"] == "top_down_to_side_tracking"
    assert b0.metrics["shot_anchor_resolved"] is True


def test_hud_lissajous_inset_renders_from_bake() -> None:
    from hud_overlay.lissajous import (
        lissajous_config, render_lissajous_layer)
    from sim_core.spec_schema import load_spec

    spec = load_spec(SPEC_PATH)
    tmp_path, _summary = _film_bake()
    arrays = {}
    with np.load(tmp_path / "truth_frames.npz") as truth:
        for key in truth.files:
            arr = truth[key]
            if arr.ndim >= 1 and arr.shape[0] > 1 \
                    and arr.dtype.kind in "fiu":
                arrays[key] = arr
    config = lissajous_config(spec, {}, arrays)
    assert config is not None
    assert len(config["curves"]) == 2
    # Before the fade the inset is absent; after it, drawn.
    assert render_lissajous_layer(config, arrays, 30) is None
    layer = render_lissajous_layer(config, arrays, 40 * 30)
    assert layer is not None
    assert layer.size == (1080, 1920)
    assert np.asarray(layer)[:, :, 3].max() > 0


def test_reference_reel_recorded_in_script() -> None:
    script = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "instagram.com/reel/DfGEeI5j35z" in script
    assert "ordomirabilis" in script
    assert "58.3 seconds" in script
    assert "planet.flyover" in script
