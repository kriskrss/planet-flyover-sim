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
}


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
) -> np.ndarray:
    """Synthesize a warm stereo pipe-organ pad aligned to bar boundaries."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    bar_sec = 4.0 * 60.0 / float(bpm)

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

    step_idx = 0
    while True:
        pos_sec = step_idx * step_sec
        if pos_sec >= duration_sec - 0.08:
            break
        idx = int(round(pos_sec * sample_rate))
        end_idx = min(n_samples, idx + tick_len)
        accent = 1.0 if (step_idx % 2 == 0) else 0.55
        mono[idx:end_idx] += tick_wave[: end_idx - idx] * (0.045 * accent)
        step_idx += 1

    return np.column_stack([mono, mono])


def _build_minimalist_midi(
    midi_path: Path,
    progression: list[tuple[int, int, int, int]],
    duration_sec: float,
    bpm: int,
) -> None:
    """Create a 2-track original minimalist arpeggiated piano MIDI file."""
    midi = MIDIFile(2, deinterleave=False)
    midi.addTempo(0, 0.0, int(bpm))
    midi.addTempo(1, 0.0, int(bpm))
    midi.addProgramChange(0, 0, 0.0, 0)
    midi.addProgramChange(1, 1, 0.0, 0)

    total_beats = duration_sec * (float(bpm) / 60.0)
    n_bars = max(1, int(math.ceil(total_beats / 4.0)))
    # Minimalist 8-step eighth-note arpeggio pattern per 4/4 bar.
    arp_offsets = [0, 12, 19, 24, 15, 24, 19, 12]

    for bar in range(n_bars):
        chord = progression[bar % len(progression)]
        bar_start = float(bar * 4)
        if bar_start >= total_beats - 0.1:
            break

        # Left-hand resonant bass root + fifth.
        bass_dur = min(3.8, max(0.4, total_beats - bar_start - 0.05))
        midi.addNote(1, 1, chord[0], bar_start, bass_dur, 62)
        if bar_start + 2.0 < total_beats - 0.2:
            midi.addNote(1, 1, chord[1], bar_start + 2.0, min(1.8, total_beats - bar_start - 2.05), 54)

        # Right-hand flowing eighth-note arpeggio.
        for step in range(8):
            note_time = bar_start + step * 0.5
            if note_time >= total_beats - 0.15:
                break
            root = chord[0] + 12
            if step in (2, 6):
                pitch = chord[1] + 12
            elif step == 4:
                pitch = chord[2] + 12
            elif step in (3, 5):
                pitch = chord[3] + 12
            else:
                pitch = root + (12 if step == 7 else 0)
            vel = 72 if step in (0, 4) else (64 if step % 2 == 0 else 56)
            dur = min(0.85, max(0.25, total_beats - note_time - 0.05))
            midi.addNote(0, 0, pitch, note_time, dur, vel)

        # Gentle upper color tone on bar 2 and bar 4.
        if bar % 2 == 1 and bar_start + 1.5 < total_beats - 0.3:
            accent_pitch = chord[2] + 24
            midi.addNote(0, 0, accent_pitch, bar_start + 1.5, min(1.6, total_beats - bar_start - 1.55), 60)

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
) -> Path:
    """Render an original minimalist piano + warm organ pad (+ optional pulse tick) 48 kHz WAV."""
    if key not in _KEY_PROGRESSIONS:
        raise ValueError(f"Unknown score key '{key}'. Available: {sorted(_KEY_PROGRESSIONS)}")
    sf2 = Path(soundfont_path) if soundfont_path is not None else default_soundfont_path()
    if not sf2.exists():
        raise FileNotFoundError(f"SoundFont not found: {sf2}")

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progression = _KEY_PROGRESSIONS[key]
    target_samples = int(round(float(duration_sec) * SAMPLE_RATE))

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        midi_path = tmp / "score.mid"
        piano_wav = tmp / "piano.wav"
        _build_minimalist_midi(midi_path, progression, duration_sec=float(duration_sec), bpm=int(bpm))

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

    if piano_audio.shape[1] == 1:
        piano_audio = np.repeat(piano_audio, 2, axis=1)

    if len(piano_audio) < target_samples:
        pad_n = target_samples - len(piano_audio)
        piano_audio = np.vstack([piano_audio, np.zeros((pad_n, 2), dtype=np.float64)])
    else:
        piano_audio = piano_audio[:target_samples, :2]

    organ = _synthesize_organ_pad(progression, duration_sec=float(duration_sec), bpm=int(bpm))
    mixed = piano_audio + float(organ_level) * organ

    if pulse_tick:
        ticks = _synthesize_clock_ticks(duration_sec=float(duration_sec), bpm=int(bpm))
        mixed = mixed + float(tick_level) * ticks

    # Clean loop-friendly fade-in (25 ms) and fade-out (100 ms) so there are zero edge clicks.
    fade_in = min(int(0.025 * SAMPLE_RATE), target_samples // 8)
    fade_out = min(int(0.100 * SAMPLE_RATE), target_samples // 4)
    if fade_in > 0:
        ramp_in = 0.5 - 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, fade_in))
        mixed[:fade_in] *= ramp_in[:, None]
    if fade_out > 0:
        ramp_out = 0.5 + 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, fade_out))
        mixed[-fade_out:] *= ramp_out[:, None]

    # Headroom scale before loudness pass.
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.90:
        mixed *= 0.90 / peak

    sf.write(out_path, mixed, SAMPLE_RATE, subtype="PCM_24")
    return out_path


def generate_score_from_spec(
    spec_path: Path | str,
    out_wav: Path | str,
    soundfont_path: Path | str | None = None,
) -> Path:
    """Generate the score WAV configured by a film's spec.yaml."""
    spec = load_spec(spec_path)
    return generate_score(
        out_wav=out_wav,
        duration_sec=spec.duration_sec,
        key=spec.score.key,
        bpm=spec.score.bpm,
        pulse_tick=spec.score.pulse_tick,
        soundfont_path=soundfont_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate original minimalist piano/organ score WAV.")
    parser.add_argument("--spec", type=Path, default=None, help="Optional spec.yaml to read duration/key/bpm")
    parser.add_argument("--duration", type=float, default=26.0, help="Score duration in seconds")
    parser.add_argument("--key", type=str, default="D_minor", help="Musical key (D_minor, A_minor, C_minor, E_minor)")
    parser.add_argument("--bpm", type=int, default=72, help="Tempo in beats per minute")
    parser.add_argument("--no-tick", action="store_true", help="Disable subtle clock pulse tick")
    parser.add_argument("--out", type=Path, required=True, help="Output 48 kHz WAV file path")
    args = parser.parse_args()

    if args.spec is not None:
        generate_score_from_spec(args.spec, args.out)
    else:
        generate_score(
            out_wav=args.out,
            duration_sec=args.duration,
            key=args.key,
            bpm=args.bpm,
            pulse_tick=not args.no_tick,
        )
    print(f"Wrote score WAV: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
