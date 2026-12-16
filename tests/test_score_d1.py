"""Phase 3 D1 tests: textures, keys, reverb, warmth, sync events."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_kit.loudness import measure_loudness, normalize_audio
from audio_kit.score_gen import (
    TEXTURES,
    _KEY_PROGRESSIONS,
    _apply_velocity_warmth,
    apply_hall_reverb,
    generate_score,
    generate_score_from_spec,
)

SR = 48000


def _rms(path: Path) -> float:
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    assert sr == SR
    return float(np.sqrt(np.mean(audio * audio)))


def test_eight_keys_render(tmp_path: Path):
    assert len(_KEY_PROGRESSIONS) == 8
    for key in _KEY_PROGRESSIONS:
        out = generate_score(tmp_path / f"k-{key}.wav", duration_sec=4.0, key=key)
        assert _rms(out) > 0.005


def test_six_textures_render(tmp_path: Path):
    assert len(TEXTURES) == 6
    for texture in TEXTURES:
        out = generate_score(
            tmp_path / f"t-{texture}.wav", duration_sec=8.0, texture=texture
        )
        audio, sr = sf.read(out, dtype="float64", always_2d=True)
        assert abs(len(audio) / sr - 8.0) < 0.05
        assert float(np.sqrt(np.mean(audio * audio))) > 0.003


def test_classic_default_byte_identical(tmp_path: Path):
    a = generate_score(tmp_path / "a.wav", duration_sec=8.0)
    b = generate_score(
        tmp_path / "b.wav", duration_sec=8.0, texture="minimalist_piano_organ"
    )
    assert a.read_bytes() == b.read_bytes()


def test_reverb_tail_and_speed(tmp_path: Path):
    # Unit level: a burst followed by silence gains a real tail.
    x = np.zeros((2 * SR, 2))
    x[1000:2000] = 0.5
    y = apply_hall_reverb(x, decay_sec=2.5, wet=0.5)
    tail = float(np.sqrt(np.mean(y[int(1.5 * SR) :] ** 2)))
    assert tail > 1e-4
    # Full score with reverb differs from dry and stays finite.
    dry = generate_score(tmp_path / "dry.wav", duration_sec=8.0)
    wetp = generate_score(tmp_path / "wet.wav", duration_sec=8.0, reverb=True)
    assert dry.read_bytes() != wetp.read_bytes()
    assert _rms(wetp) > 0.003


def test_warmth_darkens_loud_passages_only():
    t = np.arange(SR, dtype=np.float64) / SR
    loud = np.column_stack([0.8 * np.sin(2.0 * np.pi * 6000.0 * t)] * 2)
    quiet = np.column_stack([0.03 * np.sin(2.0 * np.pi * 6000.0 * t)] * 2)
    out_loud = _apply_velocity_warmth(loud)
    out_quiet = _apply_velocity_warmth(quiet)
    e = lambda a: float(np.mean(a * a))
    assert e(out_loud) < 0.85 * e(loud)
    assert e(out_quiet) > 0.90 * e(quiet)


def test_sync_event_lands_on_the_exact_frame(tmp_path: Path):
    base = generate_score(tmp_path / "base.wav", duration_sec=8.0, pulse_tick=False)
    synced = generate_score(
        tmp_path / "sync.wav", duration_sec=8.0, pulse_tick=False, sync_events=[3.0]
    )
    a, _ = sf.read(base, dtype="float64", always_2d=True)
    b, _ = sf.read(synced, dtype="float64", always_2d=True)
    diff = np.max(np.abs(b - a), axis=1)
    idx = int(3.0 * SR)
    # Nothing before the event; the onset lands within one 30 fps frame.
    assert float(np.max(diff[: idx - 10])) < 1e-6
    onset = int(np.argmax(diff > 1e-3))
    assert idx - 10 <= onset <= idx + SR // 30


def test_turnaround_and_spec_wiring(tmp_path: Path):
    plain = generate_score(tmp_path / "plain.wav", duration_sec=12.0)
    turned = generate_score(
        tmp_path / "turned.wav", duration_sec=12.0, loop_turnaround=True
    )
    assert plain.read_bytes() != turned.read_bytes()
    assert _rms(turned) > 0.003
    # Spec route: a real film spec with D1 options switched on.
    repo_spec = Path(__file__).resolve().parents[1] / "films" / "halley-turns-around" / "spec.yaml"
    text = repo_spec.read_text(encoding="utf-8")
    assert "style:" in text
    import re

    text = re.sub(r"style:.*", "style: pericenter_ostinato", text, count=1)
    text = re.sub(r"key:.*", "key: D_dorian", text, count=1)
    if "reverb:" not in text:
        text = text.replace("intensity_build:", "reverb: true\n    loop_turnaround: true\n    intensity_build:")
    spec_copy = tmp_path / "spec.yaml"
    spec_copy.write_text(text, encoding="utf-8")
    out = generate_score_from_spec(spec_copy, tmp_path / "spec-score.wav")
    assert _rms(out) > 0.003


def test_score_pipeline_timing_and_loudness(tmp_path: Path):
    t0 = time.perf_counter()
    raw = generate_score(
        tmp_path / "raw.wav", duration_sec=26.0, reverb=True, warmth=True
    )
    gen_sec = time.perf_counter() - t0
    assert gen_sec < 1.5, f"score generation took {gen_sec:.2f}s"
    norm = tmp_path / "norm.wav"
    normalize_audio(raw, norm)
    m = measure_loudness(norm)
    assert abs(m.integrated_lufs - (-16.0)) < 0.6
    assert m.true_peak_dbtp <= -1.2 + 0.15


def test_orbital_triple_6_8_meter_and_organ_tick_sync(tmp_path: Path):
    from audio_kit.score_gen import (
        _add_sync_events,
        _build_minimalist_midi,
        _synthesize_clock_ticks,
        _synthesize_organ_pad,
    )

    prog = _KEY_PROGRESSIONS["D_minor"]  # bar 0: Dm (D2=38 -> 73.42 Hz), bar 1: Bb (Bb1=34 -> 58.27 Hz)
    bpm = 72
    # At 72 BPM in 6/8 (beats_per_bar=3.0), bar_sec = 2.50 s -> bar 1 (Bb) spans [2.50, 5.00] s.
    pad = _synthesize_organ_pad(prog, duration_sec=6.0, bpm=bpm, beats_per_bar=3.0)
    ch_l = pad[:, 0]

    def _band_power(seg: np.ndarray, target_hz: float) -> float:
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / SR)
        mask = np.abs(freqs - target_hz) <= 3.0
        return float(np.max(spec[mask]))

    # Bar 0 [0.4, 2.1] s is Dm (root D3 = 146.83 Hz); bar 1 [2.7, 4.6] s is Bb (root Bb2 = 116.54 Hz).
    seg0 = ch_l[int(0.4 * SR) : int(2.1 * SR)]
    seg1 = ch_l[int(2.7 * SR) : int(4.6 * SR)]
    assert _band_power(seg0, 146.83) > 5.0 * _band_power(seg0, 116.54)
    assert _band_power(seg1, 116.54) > 5.0 * _band_power(seg1, 146.83)

    # 6/8 clock ticks accent compound duple (step % 6 == 0 > step % 6 == 3 > step % 6 == 1).
    ticks_6_8 = _synthesize_clock_ticks(duration_sec=4.0, bpm=bpm, texture="orbital_triple_6_8")
    step_sec = 60.0 / bpm / 2.0
    peaks_6_8 = [
        float(np.max(np.abs(ticks_6_8[int(round(s * step_sec * SR)) : int(round(s * step_sec * SR)) + int(0.028 * SR)])))
        for s in range(6)
    ]
    assert peaks_6_8[0] > peaks_6_8[3] * 1.25
    assert peaks_6_8[3] > peaks_6_8[1] * 1.35

    # Default 4/4 clock ticks keep step % 2 == 0 > step % 2 == 1.
    ticks_4_4 = _synthesize_clock_ticks(duration_sec=4.0, bpm=bpm)
    peaks_4_4 = [
        float(np.max(np.abs(ticks_4_4[int(round(s * step_sec * SR)) : int(round(s * step_sec * SR)) + int(0.028 * SR)])))
        for s in range(4)
    ]
    assert peaks_4_4[0] > peaks_4_4[1] * 1.5
    assert abs(peaks_4_4[0] - peaks_4_4[2]) < 1e-6

    # Sync events honor beats_per_bar=3.0 and turnaround_sec=1.5.
    base_zeros = np.zeros((int(8.0 * SR), 2), dtype=np.float64)
    # t=3.0 s falls in bar 1 (Bb1=58.27 Hz) under 3.0 beats/bar (vs bar 0 Dm under 4/4).
    ev_bar1 = _add_sync_events(
        base_zeros, prog, [3.0], bpm=bpm, beats_per_bar=3.0, duration_sec=8.0, turnaround_sec=1.5
    )
    seg_s = ev_bar1[int(3.05 * SR) : int(3.85 * SR), 0]
    freqs_s = np.fft.rfftfreq(len(seg_s), 1.0 / SR)
    spec_s = np.abs(np.fft.rfft(seg_s * np.hanning(len(seg_s))))
    peak_hz = float(freqs_s[int(np.argmax(spec_s))])
    assert abs(peak_hz - 58.27) < 3.0, f"Expected Bb1 (58.3 Hz) at t=3.0s in 6/8, got {peak_hz:.1f} Hz"

    # t=7.0 s falls inside turnaround_sec=1.5 of 8.0 s -> must resolve to progression[0] (D2=73.42 Hz).
    ev_turn = _add_sync_events(
        base_zeros, prog, [7.0], bpm=bpm, beats_per_bar=3.0, duration_sec=8.0, turnaround_sec=1.5
    )
    seg_t = ev_turn[int(7.05 * SR) : int(7.85 * SR), 0]
    freqs_t = np.fft.rfftfreq(len(seg_t), 1.0 / SR)
    spec_t = np.abs(np.fft.rfft(seg_t * np.hanning(len(seg_t))))
    peak_turn = float(freqs_t[int(np.argmax(spec_t))])
    assert abs(peak_turn - 73.42) < 3.0, f"Expected turnaround root D2 (73.4 Hz), got {peak_turn:.1f} Hz"

    # All four new MIDI textures scale velocities when intensity_build=True (rising early -> late).
    for tex in (
        "sparse_felt_fifths",
        "harmonic_celesta_glass",
        "pedal_drone_swell",
        "pericenter_ostinato",
    ):
        mid_flat = tmp_path / f"{tex}_flat.mid"
        mid_build = tmp_path / f"{tex}_build.mid"
        _build_minimalist_midi(mid_flat, prog, duration_sec=12.0, bpm=bpm, bar_levels=None, texture=tex)
        _build_minimalist_midi(
            mid_build, prog, duration_sec=12.0, bpm=bpm, bar_levels=[0.0, 0.2, 0.6, 1.0], texture=tex
        )
        assert mid_flat.read_bytes() != mid_build.read_bytes(), f"{tex} ignored bar_levels"


def test_score_spec_validation_and_sync_events_end_to_end(tmp_path: Path):
    import json
    import math
    import pytest
    import yaml
    from pydantic import ValidationError
    from sim_core.bake import bake_film
    from sim_core.constants import G_AU_YR_MSUN
    from sim_core.spec_schema import ScoreSpec

    with pytest.raises(ValidationError):
        ScoreSpec(style="nonexistent_texture")
    with pytest.raises(ValidationError):
        ScoreSpec(key="Z_major")

    # Bake a v2 composable film passing through periastron + co-rotating blend_start_sec.
    a_orb, ecc = 1.0, 0.65
    period = 2.0 * math.pi * math.sqrt(a_orb**3 / G_AU_YR_MSUN)
    spec_dict = {
        "schema_version": 2,
        "slug": "test-d1-sync-e2e",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 6.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": period / 6.0, "label": "ORBIT CLOCK"},
                {"t_sec": 6.0, "rate_yr_per_sec": period / 6.0, "label": "ORBIT CLOCK"},
            ],
        },
        "frame": {
            "kind": "corotating",
            "primary": "Sun",
            "secondary": "Earth",
            "blend_start_sec": 1.5,
            "blend_end_sec": 2.5,
        },
        "actors": [
            {"id": "sol", "kind": "ephemeris_bodies", "bodies": ["Sun", "Earth"], "kernel": "de421"},
            {
                "id": "comet",
                "kind": "kepler_bodies",
                "bodies": [
                    {
                        "name": "PeriComet",
                        "semi_major_au": a_orb,
                        "eccentricity": ecc,
                        "period_yr": period,
                        "m0_deg": 180.0,
                    }
                ],
            },
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
                {"t_sec": 6.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
        "score": {
            "style": "orbital_triple_6_8",
            "key": "D_minor",
            "bpm": 72,
            "pulse_tick": False,
            "sync_events": True,
        },
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    bake_film(spec_path, out_dir)

    summary = json.loads((out_dir / "truth_summary.json").read_text(encoding="utf-8"))
    events = summary.get("events", [])
    kinds = {ev["kind"] for ev in events}
    assert "periastron" in kinds
    assert "corotating_blend_start" in kinds

    # Generate score with sync_events=True vs sync_events=False and verify physical timestamps stamped.
    wav_sync = generate_score_from_spec(spec_path, tmp_path / "score_sync.wav")
    spec_nosync = dict(spec_dict)
    spec_nosync["score"] = dict(spec_dict["score"], sync_events=False)
    spec_nosync_path = tmp_path / "spec_nosync.yaml"
    spec_nosync_path.write_text(yaml.safe_dump(spec_nosync), encoding="utf-8")
    wav_nosync = generate_score_from_spec(spec_nosync_path, tmp_path / "score_nosync.wav")

    a, _ = sf.read(wav_nosync, dtype="float64", always_2d=True)
    b, _ = sf.read(wav_sync, dtype="float64", always_2d=True)
    diff = np.max(np.abs(b - a), axis=1)
    first_t = min(float(ev["t_sec"]) for ev in events)
    first_idx = int(round(first_t * SR))
    assert float(np.max(diff[: first_idx - 10])) < 1e-6
    for ev in events:
        idx = int(round(float(ev["t_sec"]) * SR))
        win_max = float(np.max(diff[max(0, idx - 5) : min(len(diff), idx + SR // 30)]))
        assert win_max > 1e-3, f"Missing audio onset near event {ev}"

    # Explicit ScoreSpec.event_times_sec also stamps when sync_events=False.
    spec_explicit = dict(spec_dict)
    spec_explicit["score"] = dict(
        spec_dict["score"], sync_events=False, event_times_sec=[4.5]
    )
    spec_exp_path = tmp_path / "spec_exp.yaml"
    spec_exp_path.write_text(yaml.safe_dump(spec_explicit), encoding="utf-8")
    wav_exp = generate_score_from_spec(spec_exp_path, tmp_path / "score_exp.wav")
    c_aud, _ = sf.read(wav_exp, dtype="float64", always_2d=True)
    diff_exp = np.max(np.abs(c_aud - a), axis=1)
    idx_exp = int(round(4.5 * SR))
    assert float(np.max(diff_exp[: idx_exp - 10])) < 1e-6
    assert float(np.max(diff_exp[idx_exp - 5 : idx_exp + SR // 30])) > 1e-3
