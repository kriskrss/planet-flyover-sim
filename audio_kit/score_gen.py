"""Original minimalist piano, warm organ pad, and subtle clock pulse score generator."""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from midiutil import MIDIFile
from scipy.signal import butter, sosfiltfilt

from sim_core.spec_schema import load_spec

SAMPLE_RATE = 48000

# Original minimalist 4-bar chord voicings (MIDI notes): [bass, fifth, third_up, octave_up].
_KEY_PROGRESSIONS: dict[str, list[tuple[int, int, int, int]]] = {
    "D_minor": [
        (38, 45, 53, 62),  # Dm
        (34, 41, 50, 58),  # Bb
        (36, 43, 52, 60),  # C
        (33, 40, 48, 57),  # Am
    ],
    "A_minor": [
        (33, 40, 48, 57),  # Am
        (29, 36, 45, 53),  # F
        (36, 43, 52, 60),  # C
        (31, 38, 47, 55),  # G
    ],
    "C_minor": [
        (36, 43, 51, 60),  # Cm
        (32, 39, 48, 56),  # Ab
        (34, 41, 50, 58),  # Bb
        (31, 38, 46, 55),  # Gm
    ],
    "E_minor": [
        (40, 47, 55, 64),  # Em
        (36, 43, 52, 60),  # C
        (38, 45, 54, 62),  # D
        (35, 42, 50, 59),  # Bm
    ],
    "F_minor": [
        (29, 36, 44, 53),  # Fm
        (37, 44, 52, 61),  # Db
        (39, 46, 54, 63),  # Eb
        (36, 43, 51, 60),  # Cm
    ],
    "G_minor": [
        (31, 38, 46, 55),  # Gm
        (39, 46, 54, 63),  # Eb
        (41, 48, 56, 65),  # F
        (38, 45, 53, 62),  # Dm
    ],
    "B_minor": [
        (35, 42, 50, 59),  # Bm
        (31, 38, 47, 55),  # G
        (33, 40, 49, 57),  # A
        (30, 37, 45, 54),  # F#m
    ],
    "D_dorian": [
        (38, 45, 53, 62),  # Dm
        (31, 38, 47, 55),  # G
        (36, 43, 52, 60),  # C
        (40, 47, 55, 64),  # Em
    ],
}

# Phase 3 D1: selectable score textures. "minimalist_piano_organ" is the
# original house texture and stays the default everywhere.
TEXTURES = (
    "minimalist_piano_organ",
    "sparse_felt_fifths",
    "orbital_triple_6_8",
    "harmonic_celesta_glass",
    "pedal_drone_swell",
    "pericenter_ostinato",
)


def default_soundfont_path() -> Path:
    """Return the path to the CC0 UprightPianoKW SoundFont."""
    return (
        Path(__file__).resolve().parent.parent
        / "data"
        / "soundfonts"
        / "UprightPianoKW-20220221.sf2"
    )


def _midi_to_hz(note: int) -> float:
    return 440.0 * (2.0 ** ((float(note) - 69.0) / 12.0))


def _synthesize_organ_pad(
    progression: list[tuple[int, int, int, int]],
    duration_sec: float,
    bpm: int,
    sample_rate: int = SAMPLE_RATE,
    turnaround_sec: float = 0.0,
    beats_per_bar: float = 4.0,
) -> np.ndarray:
    """Synthesize a warm stereo pipe-organ pad aligned to bar boundaries."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    bar_sec = float(beats_per_bar) * 60.0 / float(bpm)

    out_l = np.zeros(n_samples, dtype=np.float64)
    out_r = np.zeros(n_samples, dtype=np.float64)

    n_bars = max(1, int(math.ceil(duration_sec / bar_sec)))
    crossfade_samples = min(int(0.18 * sample_rate), n_samples // 4)

    for bar_idx in range(n_bars):
        start_s = int(round(bar_idx * bar_sec * sample_rate))
        end_s = min(n_samples, int(round((bar_idx + 1) * bar_sec * sample_rate)))
        if start_s >= n_samples:
            break

        ext_start = max(0, start_s - crossfade_samples)
        ext_end = min(n_samples, end_s + crossfade_samples)
        seg_t = t[ext_start:ext_end]

        if turnaround_sec > 0.0 and (bar_idx + 1) * bar_sec > duration_sec - turnaround_sec:
            chord = progression[0]
        else:
            chord = progression[bar_idx % len(progression)]
        # Warm root + fifth + upper third (shifted into warm mid-low register).
        freqs = [_midi_to_hz(chord[0] + 12), _midi_to_hz(chord[1] + 12), _midi_to_hz(chord[2] + 12)]

        seg_l = np.zeros(len(seg_t), dtype=np.float64)
        seg_r = np.zeros(len(seg_t), dtype=np.float64)
        for f_idx, f0 in enumerate(freqs):
            detune = 0.16 if f_idx % 2 == 0 else -0.14
            for harmonic, amp in ((1.0, 0.55), (2.0, 0.28), (3.0, 0.12), (4.0, 0.05)):
                seg_l += amp * np.sin(2.0 * math.pi * (f0 * harmonic + detune) * seg_t)
                seg_r += amp * np.sin(2.0 * math.pi * (f0 * harmonic - detune) * seg_t)

        # Envelope for smooth bar transitions.
        env = np.ones(len(seg_t), dtype=np.float64)
        fade_in_n = start_s - ext_start
        if fade_in_n > 0:
            env[:fade_in_n] = 0.5 - 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, fade_in_n))
        fade_out_n = ext_end - end_s
        if fade_out_n > 0:
            env[-fade_out_n:] = 0.5 + 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, fade_out_n))

        out_l[ext_start:ext_end] += seg_l * env
        out_r[ext_start:ext_end] += seg_r * env

    pad = np.column_stack([out_l, out_r])
    sos = butter(4, 820.0 / (0.5 * sample_rate), btype="low", output="sos")
    pad = sosfiltfilt(sos, pad, axis=0)
    # Slow breath modulation so sustained harmony stays organic.
    breath = 0.85 + 0.15 * np.sin(2.0 * math.pi * (1.0 / (2.0 * bar_sec)) * t - math.pi * 0.5)
    pad *= breath[:, None]

    peak = max(float(np.max(np.abs(pad))), 1e-9)
    return (pad / peak) * 0.22


def _synthesize_clock_ticks(
    duration_sec: float,
    bpm: int,
    sample_rate: int = SAMPLE_RATE,
    texture: str = "minimalist_piano_organ",
) -> np.ndarray:
    """Synthesize a soft, subtle clock pulse aligned to eighth-note subdivisions."""
    n_samples = int(round(duration_sec * sample_rate))
    mono = np.zeros(n_samples, dtype=np.float64)
    step_sec = 60.0 / float(bpm) / 2.0  # Eighth-note pulse.
    tick_len = int(0.028 * sample_rate)
    t_tick = np.arange(tick_len, dtype=np.float64) / float(sample_rate)

    # Short soft percussive chime-tick with clean onset and exponential decay.
    tick_wave = (
        np.sin(2.0 * math.pi * 1760.0 * t_tick)
        + 0.45 * np.sin(2.0 * math.pi * 2640.0 * t_tick)
    ) * np.exp(-t_tick / 0.0055)
    attack = min(int(0.0015 * sample_rate), tick_len)
    if attack > 0:
        tick_wave[:attack] *= np.linspace(0.0, 1.0, attack)

    is_triple_6_8 = texture == "orbital_triple_6_8"
    step_idx = 0
    while True:
        pos_sec = step_idx * step_sec
        if pos_sec >= duration_sec - 0.08:
            break
        idx = int(round(pos_sec * sample_rate))
        end_idx = min(n_samples, idx + tick_len)
        if is_triple_6_8:
            accent = 1.0 if (step_idx % 6 == 0) else (0.72 if (step_idx % 6 == 3) else 0.45)
        else:
            accent = 1.0 if (step_idx % 2 == 0) else 0.55
        mono[idx:end_idx] += tick_wave[: end_idx - idx] * (0.045 * accent)
        step_idx += 1

    return np.column_stack([mono, mono])


def _sparse_iir(
    x: np.ndarray,
    b_taps: list[tuple[int, float]],
    a_taps: list[tuple[int, float]],
) -> np.ndarray:
    """Run y[n] = sum b_taps x[n-d] - sum a_taps y[n-d] in delay blocks.

    scipy.signal.lfilter is O(N * len(a)) and a feedback comb's dense
    denominator is thousands of taps long, which made a 26 s reverb
    take ~15 s. Here every feedback delay is >= the block size, so each
    block depends only on already-computed output and the whole filter
    runs as a handful of vectorized slice operations per block.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x.copy()
    max_d = max([d for d, _ in b_taps + a_taps] + [0])
    block = min([d for d, _ in a_taps] + [n])
    xp = np.concatenate([np.zeros(max_d), x])
    yp = np.zeros(max_d + n, dtype=np.float64)
    for s in range(0, n, block):
        e = min(n, s + block)
        seg = np.zeros(e - s, dtype=np.float64)
        for d, c in b_taps:
            seg += c * xp[max_d + s - d : max_d + e - d]
        for d, c in a_taps:
            seg -= c * yp[max_d + s - d : max_d + e - d]
        yp[max_d + s : max_d + e] = seg
    return yp[max_d:]


def apply_hall_reverb(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    decay_sec: float = 3.0,
    wet: float = 0.30,
    room: float = 1.0,
) -> np.ndarray:
    """Stereo algorithmic hall reverb (Schroeder-Moorer), pure NumPy.

    Eight parallel low-passed feedback combs per channel feed two series
    allpass diffusers. Comb gains are set so every comb's RT60 equals
    decay_sec; the right channel's delays are stretched by ~3 percent
    plus a few samples so the tail decorrelates. Returns the dry+wet mix.
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    comb_ms = np.array([29.7, 31.1, 32.5, 33.9, 35.3, 36.7, 38.1, 39.5]) * room
    damping = 0.25
    wet_sig = np.zeros_like(x)
    for ch in range(x.shape[1]):
        stretch = 1.0 if ch == 0 else 1.031
        acc = np.zeros(len(x), dtype=np.float64)
        for i, ms in enumerate(comb_ms):
            delay = int(round(ms * stretch * sample_rate / 1000.0)) + (7 * i if ch else 0)
            g = 10.0 ** (-3.0 * delay / (decay_sec * sample_rate))
            acc += _sparse_iir(
                x[:, ch],
                [(0, 1.0)],
                [(delay, -g * (1.0 - damping)), (delay + 1, -g * damping)],
            )
        acc /= len(comb_ms)
        for ap_ms, ap_g in ((5.0, 0.5), (1.7, 0.5)):
            delay = max(1, int(round(ap_ms * sample_rate / 1000.0)))
            acc = _sparse_iir(acc, [(0, ap_g), (delay, 1.0)], [(delay, -ap_g)])
        wet_sig[:, ch] = acc
    # Normalize the wet path to a sane level before mixing.
    peak = float(np.max(np.abs(wet_sig))) if wet_sig.size else 0.0
    if peak > 1e-9:
        wet_sig *= min(1.0, 0.9 / peak)
    return (1.0 - wet) * x + wet * wet_sig


def _apply_velocity_warmth(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Velocity-dependent low-pass warmth on a rendered piano stem.

    The signal is split at 1.2 kHz; the high band's gain follows the
    short-time envelope, dipping to 0.55 at the loudest hits and staying
    at 1.0 in quiet passages, so hard strikes read warmer and soft
    passages keep their air. Envelope-smoothed, so there are no
    block-edge artifacts.
    """
    x = np.asarray(audio, dtype=np.float64)
    mono = np.mean(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
    # One-pole low band at ~1.2 kHz.
    alpha = 1.0 - math.exp(-2.0 * math.pi * 1200.0 / float(sample_rate))
    low = np.zeros_like(x)
    state = np.zeros(x.shape[1], dtype=np.float64)
    # Vectorized per-channel one-pole via lfilter for speed.
    from scipy.signal import lfilter

    b_lp = np.array([alpha])
    a_lp = np.array([1.0, -(1.0 - alpha)])
    for ch in range(x.shape[1]):
        low[:, ch] = lfilter(b_lp, a_lp, x[:, ch])
    high = x - low
    env = np.zeros(len(x), dtype=np.float64)
    env_state = 0.0
    # Smoothed envelope (5 ms attack, 120 ms release) via lfilter on |x|.
    a_att = math.exp(-1.0 / (0.005 * sample_rate))
    a_rel = math.exp(-1.0 / (0.120 * sample_rate))
    env_fast = lfilter([1.0 - a_att], [1.0, -a_att], mono)
    env_slow = lfilter([1.0 - a_rel], [1.0, -a_rel], mono)
    env = np.maximum(env_fast, env_slow)
    # Absolute reference: warmth answers the strike velocity itself, so
    # a quiet file is not darkened just for being the loudest it gets.
    ref = 0.45
    drive = np.clip(env / ref, 0.0, 1.0)
    high_gain = 1.0 - 0.45 * drive
    return low + high * high_gain[:, None]


def _add_sync_events(
    mixed: np.ndarray,
    progression: list[tuple[int, int, int, int]],
    sync_events: list[float],
    bpm: int,
    sample_rate: int = SAMPLE_RATE,
    beats_per_bar: float = 4.0,
    duration_sec: float | None = None,
    turnaround_sec: float = 0.0,
) -> np.ndarray:
    """Stamp score events at exact physical timestamps.

    At each event time: a soft chime tick starts on the exact sample,
    and a sub-bass swell on the current bar's chord root rises and
    falls over 0.9 s. Used to land musical accents on the exact frame
    of physical action (periastron, impact, horizon crossing).
    """
    out = np.array(mixed, dtype=np.float64, copy=True)
    bar_sec = float(beats_per_bar) * 60.0 / float(bpm)
    dur = float(duration_sec) if duration_sec is not None else len(out) / float(sample_rate)
    tick_len = int(0.028 * sample_rate)
    t_tick = np.arange(tick_len, dtype=np.float64) / float(sample_rate)
    tick_wave = (
        np.sin(2.0 * math.pi * 1568.0 * t_tick)
        + 0.4 * np.sin(2.0 * math.pi * 2350.0 * t_tick)
    ) * np.exp(-t_tick / 0.006)
    swell_len = int(0.9 * sample_rate)
    t_swell = np.arange(swell_len, dtype=np.float64) / float(sample_rate)
    swell_env = 0.5 - 0.5 * np.cos(2.0 * math.pi * t_swell / 0.9)
    for t_ev in sync_events:
        idx = int(round(float(t_ev) * sample_rate))
        if idx < 0 or idx >= len(out):
            continue
        end = min(len(out), idx + tick_len)
        out[idx:end] += (0.10 * tick_wave[: end - idx])[:, None]
        bar_idx = int(float(t_ev) / bar_sec)
        if turnaround_sec > 0.0 and (bar_idx + 1) * bar_sec > dur - turnaround_sec:
            chord = progression[0]
        else:
            chord = progression[bar_idx % len(progression)]
        root_hz = _midi_to_hz(chord[0])
        swell = 0.10 * np.sin(2.0 * math.pi * root_hz * t_swell) * swell_env
        end = min(len(out), idx + swell_len)
        out[idx:end] += swell[: end - idx][:, None]
    return out


def _intensity_curve(
    duration_sec: float,
    segment_times: list[float] | None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Per-sample intensity 0..1 for an intensity-build score.

    One step up per segment (the film's camera stops), smoothed over
    1.5 s so the steps read as swells, quietest in the first segment
    and fullest in the last, with no release before the end.
    """
    n = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    if segment_times:
        bounds = sorted(
            {0.0}
            | {float(s) for s in segment_times if 0.0 < float(s) < duration_sec}
            | {float(duration_sec)}
        )
    else:
        bounds = [0.0, float(duration_sec)]
    n_seg = len(bounds) - 1
    level = np.zeros(n, dtype=np.float64)
    for i in range(n_seg):
        frac = (i / (n_seg - 1)) ** 1.15 if n_seg > 1 else 1.0
        seg_level = 0.18 + 0.82 * frac
        lo, hi = bounds[i], bounds[i + 1]
        m = (t >= lo) & (t < hi if i + 1 < len(bounds) else t <= hi)
        level[m] = seg_level
    win = max(1, int(1.5 * sample_rate))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    padded = np.pad(level, (win // 2, win // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:n]


def _build_minimalist_midi(
    midi_path: Path,
    progression: list[tuple[int, int, int, int]],
    duration_sec: float,
    bpm: int,
    bar_levels: list[float] | None = None,
    rng: np.random.Generator | None = None,
    texture: str = "minimalist_piano_organ",
    turnaround_sec: float = 0.0,
) -> None:
    """Create a 2-track original minimalist arpeggiated piano MIDI file.

    Optional intensity build: bar_levels gives each bar's intensity
    (0..1); higher bars play louder, gain a low octave under the bass
    from level 0.38, and gain upper colour tones from level 0.62.
    rng (seeded by the caller) picks one of three arpeggio voicing
    variants per bar; with rng None every bar uses the base voicing,
    which is the pre-existing behaviour for all other films.
    """
    midi = MIDIFile(2, deinterleave=False)
    midi.addTempo(0, 0.0, int(bpm))
    midi.addTempo(1, 0.0, int(bpm))
    midi.addProgramChange(0, 0, 0.0, 0)
    midi.addProgramChange(1, 1, 0.0, 0)

    total_beats = duration_sec * (float(bpm) / 60.0)
    beats_per_bar = 3.0 if texture == "orbital_triple_6_8" else 4.0
    steps_per_bar = 6 if texture == "orbital_triple_6_8" else 8
    n_bars = max(1, int(math.ceil(total_beats / beats_per_bar)))
    # Minimalist 8-step eighth-note arpeggio pattern per 4/4 bar.
    arp_offsets = [0, 12, 19, 24, 15, 24, 19, 12]

    for bar in range(n_bars):
        bar_start = float(bar) * beats_per_bar
        if bar_start >= total_beats - 0.1:
            break
        if turnaround_sec > 0.0 and (bar_start + beats_per_bar) * 60.0 / float(bpm) > duration_sec - turnaround_sec:
            chord = progression[0]
        else:
            chord = progression[bar % len(progression)]
        room = total_beats - bar_start
        level = float(bar_levels[bar]) if bar_levels is not None and bar < len(bar_levels) else 0.0
        vel_scale = 0.72 + 0.38 * level
        tex_scale = vel_scale if bar_levels is not None else 1.0
        variant = int(rng.integers(0, 3)) if rng is not None else 0

        def _sv(v: int) -> int:
            return max(1, min(127, int(round(v * tex_scale))))

        if texture == "sparse_felt_fifths":
            midi.addNote(1, 1, chord[0], bar_start, min(beats_per_bar - 0.05, room), _sv(46))
            midi.addNote(1, 1, chord[1], bar_start + beats_per_bar / 2.0, min(beats_per_bar / 2.0 - 0.05, room - beats_per_bar / 2.0), _sv(40))
            if bar % 4 == 2 and room > 1.2:
                midi.addNote(0, 0, chord[1] + 24, bar_start + 1.0, min(2.0, room - 1.05), _sv(36))
            continue
        if texture == "harmonic_celesta_glass":
            for k, pitch in enumerate((chord[0] + 24, chord[1] + 24, chord[2] + 24, chord[3] + 24)):
                t_k = bar_start + float(k)
                if t_k < total_beats - 0.2:
                    midi.addNote(0, 0, pitch, t_k, min(2.6, total_beats - t_k - 0.05), _sv(50))
            midi.addNote(1, 1, chord[0], bar_start, min(3.8, room), _sv(36))
            continue
        if texture == "pedal_drone_swell":
            if bar % 2 == 0:
                midi.addNote(1, 1, chord[0], bar_start, min(2.0 * beats_per_bar - 0.05, room), _sv(52))
            midi.addNote(1, 1, chord[1], bar_start, min(3.6, room), _sv(42))
            for step in (0, 4):
                t_k = bar_start + step * 0.5
                if t_k < total_beats - 0.15:
                    midi.addNote(0, 0, chord[0] + 12 + (12 if step == 4 else 0), t_k, 0.8, _sv(46))
            continue
        if texture == "pericenter_ostinato":
            pattern = (0, 0, 12, 0, 0, 12, 7, 12)
            vels = (70, 52, 64, 52, 70, 52, 64, 58)
            midi.addNote(1, 1, chord[0], bar_start, min(1.8, room), _sv(60))
            if bar_start + 2.0 < total_beats - 0.2:
                midi.addNote(1, 1, chord[1], bar_start + 2.0, min(1.8, room - 2.05), _sv(50))
            for step in range(8):
                t_k = bar_start + step * 0.5
                if t_k >= total_beats - 0.15:
                    break
                midi.addNote(0, 0, chord[0] + 12 + pattern[step], t_k, 0.42, _sv(vels[step]))
            continue

        # Left-hand resonant bass root + fifth.
        bass_dur = min(3.8, max(0.4, total_beats - bar_start - 0.05))
        midi.addNote(1, 1, chord[0], bar_start, bass_dur, int(round(62 * vel_scale)))
        if bar_start + beats_per_bar / 2.0 < total_beats - 0.2:
            midi.addNote(1, 1, chord[1], bar_start + beats_per_bar / 2.0, min(1.8, total_beats - bar_start - beats_per_bar / 2.0 - 0.05), int(round(54 * vel_scale)))
        # Intensity build: a low octave under the bass adds weight.
        if level >= 0.38 and chord[0] - 12 >= 24:
            midi.addNote(1, 1, chord[0] - 12, bar_start, bass_dur, int(round(58 * vel_scale)))

        # Right-hand flowing eighth-note arpeggio.
        for step in range(steps_per_bar):
            note_time = bar_start + step * 0.5
            if note_time >= total_beats - 0.15:
                break
            root = chord[0] + 12
            if step in (2, 6):
                pitch = chord[2] + 12 if variant == 2 else chord[1] + 12
            elif step == 4:
                pitch = chord[1] + 12 if variant == 2 else chord[2] + 12
            elif step in (3, 5):
                pitch = chord[3] + (24 if variant == 1 else 12)
            else:
                pitch = root + (12 if step == 7 else 0)
                if variant == 1 and step == 7:
                    pitch = root + 24
            vel = 72 if step in (0, 4) else (64 if step % 2 == 0 else 56)
            dur = min(0.85, max(0.25, total_beats - note_time - 0.05))
            midi.addNote(0, 0, pitch, note_time, dur, int(round(vel * vel_scale)))

        # Gentle upper color tone on bar 2 and bar 4.
        if bar % 2 == 1 and bar_start + beats_per_bar * 0.375 < total_beats - 0.3:
            accent_pitch = chord[2] + 24
            midi.addNote(0, 0, accent_pitch, bar_start + beats_per_bar * 0.375, min(1.6, total_beats - bar_start - beats_per_bar * 0.375 - 0.05), int(round(60 * vel_scale)))
        # Intensity build: extra upper colour tones near the top.
        if level >= 0.62:
            for off in (0.5, 2.5):
                if bar_start + off < total_beats - 0.3:
                    midi.addNote(0, 0, chord[3] + 24, bar_start + off, 1.1, int(round(52 * vel_scale)))

    with midi_path.open("wb") as fh:
        midi.writeFile(fh)


def generate_score(
    out_wav: Path | str,
    duration_sec: float = 26.0,
    key: str = "D_minor",
    bpm: int = 72,
    pulse_tick: bool = True,
    soundfont_path: Path | str | None = None,
    organ_level: float = 0.34,
    tick_level: float = 0.35,
    intensity_build: bool = False,
    seed: int | None = None,
    segment_times: list[float] | None = None,
    texture: str = "minimalist_piano_organ",
    reverb: bool = False,
    warmth: bool = False,
    sync_events: list[float] | None = None,
    loop_turnaround: bool = False,
    swell_params: Any = None,
    swell_peak_sec: float | None = None,
    sonification_stem: Any = None,
    sonification_gain_db_below_score: float = 8.0,
) -> Path:
    """Render an original minimalist piano + warm organ pad (+ optional pulse tick) 48 kHz WAV.

    With intensity_build, the piece is one continuous build across
    segment_times (a film's camera stop boundaries): per-bar piano
    layers and velocities follow the intensity curve, and the piano
    and organ mix gains ride the same curve, quiet at the start and
    fullest in the final segment, with no release before the end.
    seed makes the per-bar voicing variants deterministic; both
    options are off by default and leave other films' scores
    byte-identical in structure.
    """
    if key not in _KEY_PROGRESSIONS:
        raise ValueError(f"Unknown score key '{key}'. Available: {sorted(_KEY_PROGRESSIONS)}")
    if texture not in TEXTURES:
        raise ValueError(f"Unknown score texture '{texture}'. Available: {list(TEXTURES)}")
    sf2 = Path(soundfont_path) if soundfont_path is not None else default_soundfont_path()
    if not sf2.exists():
        raise FileNotFoundError(f"SoundFont not found: {sf2}")

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progression = _KEY_PROGRESSIONS[key]
    target_samples = int(round(float(duration_sec) * SAMPLE_RATE))

    curve = (
        _intensity_curve(float(duration_sec), segment_times)
        if intensity_build
        else None
    )
    bar_levels: list[float] | None = None
    if curve is not None:
        bar_sec = (3.0 if texture == "orbital_triple_6_8" else 4.0) * 60.0 / float(bpm)
        n_bars = max(1, int(math.ceil(float(duration_sec) / bar_sec)))
        bar_levels = [
            float(curve[min(target_samples - 1, int(round((b + 0.5) * bar_sec * SAMPLE_RATE)))])
            for b in range(n_bars)
        ]
    rng = np.random.default_rng(seed) if seed is not None else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        midi_path = tmp / "score.mid"
        piano_wav = tmp / "piano.wav"
        _build_minimalist_midi(
            midi_path,
            progression,
            duration_sec=float(duration_sec),
            bpm=int(bpm),
            bar_levels=bar_levels,
            rng=rng,
            texture=texture,
            turnaround_sec=1.5 if loop_turnaround else 0.0,
        )

        cmd = [
            "fluidsynth",
            "-ni",
            "-g",
            "0.85",
            "-r",
            str(SAMPLE_RATE),
            "-T",
            "wav",
            "-F",
            str(piano_wav),
            str(sf2),
            str(midi_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FluidSynth failed ({proc.returncode}): {proc.stderr}")

        piano_audio, sr = sf.read(piano_wav, dtype="float64", always_2d=True)
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"Expected {SAMPLE_RATE} Hz from FluidSynth, got {sr}")

    if warmth:
        piano_audio = _apply_velocity_warmth(piano_audio)

    if piano_audio.shape[1] == 1:
        piano_audio = np.repeat(piano_audio, 2, axis=1)

    if len(piano_audio) < target_samples:
        pad_n = target_samples - len(piano_audio)
        piano_audio = np.vstack([piano_audio, np.zeros((pad_n, 2), dtype=np.float64)])
    else:
        piano_audio = piano_audio[:target_samples, :2]

    beats_per_bar = 3.0 if texture == "orbital_triple_6_8" else 4.0
    turnaround_sec = 1.5 if loop_turnaround else 0.0
    organ = _synthesize_organ_pad(
        progression,
        duration_sec=float(duration_sec),
        bpm=int(bpm),
        turnaround_sec=turnaround_sec,
        beats_per_bar=beats_per_bar,
    )
    if curve is not None:
        # Ride both stems on the intensity curve: the organ gains the
        # most weight, the piano a steadier climb. No release: the
        # curve holds its final level to the last sample.
        n_curve = min(len(curve), len(piano_audio))
        piano_gain = (0.62 + 0.50 * curve[:n_curve])[:, None]
        organ_gain = float(organ_level) * (0.45 + 1.05 * curve[:n_curve])[:, None]
        mixed = piano_audio[:n_curve] * piano_gain + organ[:n_curve] * organ_gain
        if len(piano_audio) > n_curve:
            mixed = np.vstack([mixed, piano_audio[n_curve:]])
    else:
        mixed = piano_audio + float(organ_level) * organ

    if pulse_tick:
        ticks = _synthesize_clock_ticks(
            duration_sec=float(duration_sec),
            bpm=int(bpm),
            texture=texture,
        )
        mixed = mixed + float(tick_level) * ticks

    if sync_events:
        mixed = _add_sync_events(
            mixed,
            progression,
            list(sync_events),
            bpm=int(bpm),
            beats_per_bar=beats_per_bar,
            duration_sec=float(duration_sec),
            turnaround_sec=turnaround_sec,
        )

    if reverb:
        mixed = apply_hall_reverb(mixed)

    if swell_params is not None:
        peak = float(swell_peak_sec) if swell_peak_sec is not None else 0.82 * float(duration_sec)
        mixed = apply_slow_swell(mixed, float(duration_sec), peak, swell_params)

    # Fade the musical bed only; the stem onset (frame-0 drum)
    # must not be muted by the bed fade-in.
    # Looping scores keep only a 2 ms de-click at each edge: a normal
    # fade would put back the volume dip the loop fold removes.
    loops = bool(loop_turnaround) or swell_params is not None
    fade_in = min(int((0.002 if loops else 0.025) * SAMPLE_RATE),
                  target_samples // 8)
    fade_out = min(int((0.002 if loops else 0.100) * SAMPLE_RATE),
                   target_samples // 4)
    if fade_in > 0:
        ramp_in = 0.5 - 0.5 * np.cos(
            math.pi * np.linspace(0.0, 1.0, fade_in))
        mixed[:fade_in] *= ramp_in[:, None]
    if fade_out > 0:
        ramp_out = 0.5 + 0.5 * np.cos(
            math.pi * np.linspace(0.0, 1.0, fade_out))
        mixed[-fade_out:] *= ramp_out[:, None]

    if sonification_stem is not None:
        # Calibrated sonification stem (audio_kit.sonification),
        # mixed at the declared gain below the score. Added after
        # reverb/swell so drum onsets stay sample-exact and dry;
        # the stem carries its own end fade.
        stem = np.asarray(sonification_stem, dtype=np.float64)
        if stem.ndim == 2:
            stem = stem[:, 0]
        gain = 10.0 ** (-float(sonification_gain_db_below_score)
                        / 20.0)
        n_mix = min(len(mixed), len(stem))
        mixed[:n_mix] += (gain * stem[:n_mix])[:, None]

    # Headroom scale before loudness pass.
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.90:
        mixed *= 0.90 / peak

    sf.write(out_path, mixed, SAMPLE_RATE, subtype="PCM_24")
    return out_path


def generate_continuous_score(
    out_wav: Path | str,
    duration_sec: float,
    climax_timestamps_sec: list[float] | tuple[float, ...] = (),
    segment_times_sec: list[float] | tuple[float, ...] = (),
    key: str = "D_minor",
    bpm: int = 72,
    seed: int | None = None,
    texture: str = "minimalist_piano_organ",
) -> Path:
    """Render one continuous score for a whole compilation.

    A single piece covers the full duration instead of chopping
    per-episode stems together. Sync accents land on each climax
    timestamp, and the intensity build steps up at each segment
    start (the episode starts), so the score carries across the
    bridge cards without a break. Loudness mastering is separate:
    master the result with audio_kit.loudness.master_continuous_score
    to -16 LUFS before muxing.
    """
    duration = float(duration_sec)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec!r}")
    if int(bpm) <= 0:
        raise ValueError(f"bpm must be positive, got {bpm!r}")
    climaxes = sorted({float(t) for t in climax_timestamps_sec})
    if any(not math.isfinite(t) or not 0.0 < t < duration for t in climaxes):
        raise ValueError(
            f"climax timestamps must lie inside (0, {duration}), got {climaxes}")
    segments = sorted({float(t) for t in segment_times_sec})
    if any(not math.isfinite(t) or not 0.0 <= t < duration for t in segments):
        raise ValueError(
            f"segment times must lie inside [0, {duration}), got {segments}")
    return generate_score(
        out_wav=out_wav,
        duration_sec=duration,
        key=key,
        bpm=int(bpm),
        pulse_tick=True,
        intensity_build=bool(segments),
        seed=seed,
        segment_times=segments or None,
        texture=texture,
        sync_events=climaxes or None,
    )


def apply_slow_swell(
    audio: np.ndarray,
    duration_sec: float,
    t_peak_sec: float,
    params: Any,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply the slow-swell envelope, filter sweep, and loop-tail fold.

    Uses audio_kit/slow_swell.py helpers (Rig v5 Phase 1 wiring). The
    envelope rides the mix, a one-pole lowpass sweeps from
    cutoff_start_hz to cutoff_peak_hz, and the reverb tail folds onto
    the start so the score loops without an amplitude notch.
    """
    from scipy.signal import lfilter

    from audio_kit.slow_swell import circular_loop_fold, cutoff_hz, swell_envelope

    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    n = len(x)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    env = swell_envelope(t, float(duration_sec), float(t_peak_sec))
    cut = cutoff_hz(t, float(duration_sec), float(t_peak_sec), params)
    alpha = 1.0 - np.exp(-2.0 * math.pi * cut / float(sample_rate))
    out = np.zeros_like(x)
    block = 1024
    for ch in range(x.shape[1]):
        col = x[:, ch] * env
        y = np.zeros(n, dtype=np.float64)
        acc = 0.0
        for s in range(0, n, block):
            e = min(n, s + block)
            a = float(alpha[min(e - 1, n - 1)])
            # One-pole lowpass, state carried across blocks.
            y[s:e], _ = lfilter([a], [1.0, a - 1.0], col[s:e],
                                zi=[(1.0 - a) * acc])
            acc = float(y[e - 1])
        out[:, ch] = y
    # Loop-tail fold: extend with a decaying echo of the ending, then
    # fold the tail onto the opening (no end fade, no notch).
    tail = int(round(float(params.reverb_decay_sec) * sample_rate))
    if 0 < tail < n:
        decay = np.exp(-np.arange(tail, dtype=np.float64) / float(sample_rate) / 1.0)
        for ch in range(out.shape[1]):
            ext = np.concatenate([out[:, ch], out[-tail:, ch] * decay])
            out[:, ch] = circular_loop_fold(ext, sample_rate,
                                            float(duration_sec),
                                            float(params.reverb_decay_sec))
    return out


def swell_params_from_spec(spec: Any) -> tuple[Any, float] | None:
    """(SwellParams, t_peak_sec) from a loaded spec, or None.

    None means the spec declares no swell block and the score keeps
    the current behaviour exactly (Rig v5 D3 default).
    """
    swell = getattr(getattr(spec, "score", None), "swell", None)
    if swell is None:
        return None
    from audio_kit.slow_swell import SwellParams

    params = SwellParams(
        texture=str(swell.texture),
        pulse_tick=bool(swell.pulse_tick),
        cutoff_start_hz=float(swell.cutoff_start_hz),
        cutoff_peak_hz=float(swell.cutoff_peak_hz),
        reverb_decay_sec=float(swell.reverb_decay_sec),
        target_lufs=float(swell.target_lufs),
    ).validate()
    return params, float(swell.peak_u) * float(spec.duration_sec)


def _summary_candidates(spec_path, summary_path=None, out_dir=None):
    """Summary lookup order: explicit --summary, variant out dir,
    then the legacy out/ beside the spec. An explicit path that is
    missing fails loud in the caller, never silently falls back to
    a stale default-out summary (VARIANT builds)."""
    cands = []
    if summary_path is not None:
        cands.append(Path(summary_path))
    if out_dir is not None:
        cands.append(Path(out_dir) / "truth_summary.json")
    base = Path(spec_path).parent
    cands += [base / "out" / "truth_summary.json",
              base / "truth_summary.json"]
    return cands


def _read_truth_events(spec_path: Path | str,
                       summary_path: Path | str | None = None,
                       out_dir: Path | str | None = None) -> list[float]:
    """Read physical event timestamps (seconds) from truth_summary.json.

    Explicit summary_path / out_dir win over the legacy out/ folder
    beside the spec, so a VARIANT build never syncs to the default
    cut's events. Events may be plain numbers or objects with a
    t_sec field. Returns an empty list when no summary or events
    exist; an explicit summary_path that is missing raises.
    """
    import json

    if summary_path is not None and not Path(summary_path).exists():
        raise FileNotFoundError(
            f"--summary {summary_path} does not exist; run make bake "
            "for this variant first")
    for candidate in _summary_candidates(spec_path, summary_path,
                                         out_dir):
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            events = data.get("events", [])
            out: list[float] = []
            for ev in events:
                if isinstance(ev, (int, float)):
                    out.append(float(ev))
                elif isinstance(ev, dict) and "t_sec" in ev:
                    out.append(float(ev["t_sec"]))
            return out
    return []


def _orbit_event_stem_from_spec(spec: Any, spec_path: Path | str,
                                out_wav: Path | str,
                                summary_path: Path | str | None = None,
                                out_dir: Path | str | None = None) -> Any:
    """Build the orbit-event drum-pitch stem for a loaded spec.

    Events come from the bake's truth_summary.json (the explicit
    --summary / variant out dir when given, else out/ beside the
    spec); bodies and tempo come from the spec actor. The two
    must agree on body names or the score fails loud instead of
    stamping drums for a stale bake. The solo stem is written
    beside the score as sonification_stem.wav.
    """
    import json

    from audio_kit.sonification import synthesize_orbit_event_stem
    from sim_core.orbit_events import OrbitEventBody, TempoSchedule

    actor = next((a for a in spec.actors
                  if getattr(a, "kind", "") == "orbit_event_trigger"),
                 None)
    if actor is None:
        raise ValueError(
            "score.sonification orbit_event_drum_pitch needs an "
            "orbit_event_trigger actor")
    if summary_path is not None and not Path(summary_path).exists():
        raise FileNotFoundError(
            f"--summary {summary_path} does not exist; run make bake "
            "for this variant first")
    summary = None
    for candidate in _summary_candidates(spec_path, summary_path,
                                         out_dir):
        if candidate.exists():
            summary = json.loads(
                candidate.read_text(encoding="utf-8"))
            break
    if summary is None or not summary.get("orbit_events"):
        raise FileNotFoundError(
            "orbit_event_drum_pitch needs the bake first: no "
            "orbit_events in truth_summary.json beside the spec "
            "(run make bake)")
    events = summary["orbit_events"]
    bodies = [OrbitEventBody(
        name=b.name, period_days=float(b.period_days),
        orbit_radius_units=float(b.orbit_radius_units),
        radius_units=float(b.radius_units), color_hex=b.color_hex,
        phase0_cycles=float(b.phase0_cycles),
        mass_ratio_to_primary=float(b.mass_ratio_to_primary))
        for b in actor.bodies]
    names = [b.name for b in bodies]
    for ev in events:
        idx = int(ev.get("body_index", -1))
        if not 0 <= idx < len(names) or ev.get("body") != names[idx]:
            raise ValueError(
                f"baked orbit event body {ev.get('body')!r} at "
                f"index {idx} disagrees with spec bodies {names}; "
                "re-bake before scoring")
    tempo = TempoSchedule(
        speedup_start=float(actor.speedup_start),
        speedup_final=float(actor.speedup_final),
        hold_until_sec=float(actor.hold_until_sec),
        ramp_end_sec=float(actor.ramp_end_sec))
    stem = synthesize_orbit_event_stem(
        bodies, tempo, events, duration_sec=float(spec.duration_sec),
        drum_max_rate_hz=float(actor.drum_max_rate_hz))
    stem_path = Path(out_wav).parent / "sonification_stem.wav"
    stem.write_wav(stem_path)
    return stem


def _sonification_stem_from_truth(spec: Any, mode: str,
                                  truth_path: Path | None,
                                  out_dir: Path | None,
                                  out_wav: Path | str):
    """Orbital/pulsar stem from baked sonification series.

    Fails loud when the bake series is absent: a declared mode
    never renders silent. Writes solo stem WAV + metadata JSON.
    """
    import json

    import numpy as _np

    from audio_kit.sonification import (
        synthesize_orbital_stem, synthesize_pulsar_stem)

    candidates = []
    if truth_path is not None:
        candidates.append(Path(truth_path))
    if out_dir is not None:
        candidates.append(Path(out_dir) / "truth_frames.npz")
    candidates.append(Path(out_wav).parent / "truth_frames.npz")
    truth_file = next((c for c in candidates if c.exists()), None)
    if truth_file is None:
        raise FileNotFoundError(
            f"score.sonification {mode} needs the bake first: no "
            "truth_frames.npz (run make bake, pass --truth)")
    with _np.load(truth_file) as z:
        data = {k: z[k] for k in z.files}
    if "sonification_t_sec" not in data:
        raise ValueError(
            f"bake carries no sonification series for {mode}; "
            "re-bake with the current bake")
    t = data["sonification_t_sec"].astype(float)
    son = spec.score.sonification
    if mode == "orbital_true_pitch":
        if "sonification_omega_rad_s" not in data:
            raise ValueError(
                "bake carries no sonification_omega_rad_s; re-bake")
        stem = synthesize_orbital_stem(
            t, data["sonification_omega_rad_s"].astype(float),
            duration_sec=float(spec.duration_sec),
            transpose_octaves=(int(son.pitch_transpose_octaves)
                               if son.pitch_transpose_octaves else None))
    else:
        for key in ("sonification_pulsar_periods_s",
                    "sonification_pulsar_radii_rs",
                    "sonification_pulsar_beta",
                    "sonification_pulsar_pos_scene"):
            if key not in data:
                raise ValueError(f"bake carries no {key}; re-bake")
        beta_vec = data["sonification_pulsar_beta"].astype(float)
        beta = _np.linalg.norm(beta_vec, axis=2)
        pos = data["sonification_pulsar_pos_scene"].astype(float)
        # beta . n_cam from the baked camera poses: direction
        # from each pulsar to the camera, per sonification frame.
        manifest = truth_file.parent / "frame_manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(
                "pulsar_doppler_gr needs frame_manifest.json "
                "camera poses beside the truth")
        poses = json.loads(manifest.read_text(
            encoding="utf-8")).get("frames") or []
        cam = _np.array([
            p.get("cam_pos") or p.get("position") or [0, 0, 0]
            for p in poses], dtype=float)
        if len(cam) < 2:
            raise ValueError("frame manifest carries no camera poses")
        cam_t = _np.linspace(0.0, float(spec.duration_sec), len(cam))
        cam_at = _np.stack([
            _np.interp(t, cam_t, cam[:, i]) for i in range(3)],
            axis=1)
        to_cam = cam_at[:, None, :] - pos
        norm = _np.maximum(
            _np.linalg.norm(to_cam, axis=2, keepdims=True), 1e-9)
        beta_dot_n = _np.einsum(
            "ijk,ijk->ij", beta_vec, to_cam / norm)
        stem = synthesize_pulsar_stem(
            t, data["sonification_pulsar_periods_s"].astype(float),
            data["sonification_pulsar_radii_rs"].astype(float),
            beta_dot_n, _np.clip(beta, 0.0, 0.999),
            duration_sec=float(spec.duration_sec),
            transpose_octaves=int(son.pitch_transpose_octaves))
    stem_dir = Path(out_dir) if out_dir is not None else Path(
        out_wav).parent
    stem.write_wav(stem_dir / "sonification_stem.wav")
    (stem_dir / "sonification_stem.json").write_text(json.dumps({
        "mode": stem.mode,
        "transpose_octaves": stem.transpose_octaves,
        "gain_db_below_score": float(son.gain_db_below_score),
        "peak_dbtp": stem.peak_dbtp,
        "duration_sec": stem.duration_sec,
    }, indent=2) + "\n", encoding="utf-8")
    return stem


def generate_score_from_spec(
    spec_path: Path | str,
    out_wav: Path | str,
    soundfont_path: Path | str | None = None,
    truth_path: Path | str | None = None,
    summary_path: Path | str | None = None,
    out_dir: Path | str | None = None,
) -> Path:
    """Generate the score WAV configured by a film's spec.yaml."""
    spec = load_spec(spec_path)
    segment_times: list[float] | None = None
    if spec.score.intensity_build:
        # Segment boundaries are the first keyframe of each camera
        # target group (each rung's stop, then the pull-back).
        bounds: list[float] = []
        last_target: str | None = None
        for kf in spec.camera.keyframes:
            if kf.target != last_target:
                bounds.append(float(kf.t_sec))
                last_target = kf.target
        segment_times = bounds
    raw_sync: list[float] = []
    if spec.score.sync_events:
        raw_sync.extend(_read_truth_events(spec_path, summary_path,
                                           out_dir))
    if spec.score.event_times_sec:
        raw_sync.extend(float(t) for t in spec.score.event_times_sec)
    sync_list: list[float] | None = None
    if raw_sync:
        deduped: list[float] = []
        for t_ev in sorted(raw_sync):
            if not deduped or abs(t_ev - deduped[-1]) > 1e-6:
                deduped.append(t_ev)
        sync_list = deduped
    swell = swell_params_from_spec(spec)
    son_stem = None
    son_gain_db = 8.0
    son = getattr(spec.score, "sonification", None)
    if son is not None and son.mode == "orbit_event_drum_pitch":
        stem = _orbit_event_stem_from_spec(
            spec, spec_path, out_wav, summary_path, out_dir)
        son_stem = stem.samples
        son_gain_db = float(son.gain_db_below_score)
    elif son is not None and son.mode in (
            "orbital_true_pitch", "pulsar_doppler_gr"):
        stem = _sonification_stem_from_truth(
            spec, son.mode,
            Path(truth_path) if truth_path else None,
            Path(out_dir) if out_dir else None, out_wav)
        son_stem = stem.samples
        son_gain_db = float(son.gain_db_below_score)
    return generate_score(
        out_wav=out_wav,
        duration_sec=spec.duration_sec,
        key=spec.score.key,
        bpm=spec.score.bpm,
        pulse_tick=spec.score.pulse_tick,
        soundfont_path=soundfont_path,
        intensity_build=spec.score.intensity_build,
        seed=spec.score.seed,
        segment_times=segment_times,
        texture=spec.score.style,
        reverb=spec.score.reverb,
        warmth=spec.score.warmth,
        sync_events=sync_list,
        loop_turnaround=spec.score.loop_turnaround,
        swell_params=swell[0] if swell else None,
        swell_peak_sec=swell[1] if swell else None,
        sonification_stem=son_stem,
        sonification_gain_db_below_score=son_gain_db,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate original minimalist piano/organ score WAV.")
    parser.add_argument("--spec", type=Path, default=None, help="Optional spec.yaml to read duration/key/bpm")
    parser.add_argument("--duration", type=float, default=26.0, help="Score duration in seconds")
    parser.add_argument("--key", type=str, default="D_minor", help="Musical key (D_minor, A_minor, C_minor, E_minor)")
    parser.add_argument("--bpm", type=int, default=72, help="Tempo in beats per minute")
    parser.add_argument("--no-tick", action="store_true", help="Disable subtle clock pulse tick")
    parser.add_argument("--texture", type=str, default="minimalist_piano_organ", help="Score texture (see TEXTURES)")
    parser.add_argument("--reverb", action="store_true", help="Apply the algorithmic hall reverb")
    parser.add_argument("--out", type=Path, required=True, help="Output 48 kHz WAV file path")
    parser.add_argument("--truth", type=Path, default=None,
                        help="truth_frames.npz for sonification series")
    parser.add_argument("--summary", type=Path, default=None,
                        help="truth_summary.json beside the truth")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="variant out dir (stem/metadata home)")
    args = parser.parse_args()

    if args.spec is not None:
        generate_score_from_spec(args.spec, args.out, truth_path=args.truth, summary_path=args.summary, out_dir=args.out_dir)
    else:
        generate_score(
            out_wav=args.out,
            duration_sec=args.duration,
            key=args.key,
            bpm=args.bpm,
            pulse_tick=not args.no_tick,
            texture=args.texture,
            reverb=args.reverb,
        )
    print(f"Wrote score WAV: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
