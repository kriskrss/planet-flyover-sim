"""Calibrated physical sonification stem (Rig v6 Phase 6, P6.4).

Two modes, both honest about pitch:

``orbital_true_pitch``
    A compact binary's gravitational-wave frequency is
    f_GW = Omega_orb / pi. During a close relativistic pericentre
    passage that lands in the audible band, so the film plays it at
    true pitch (``pitch_transpose_octaves = 0``). When it falls
    outside [24, 1400] Hz the voice is transposed by whole octaves
    and the transpose is declared, never hidden.

``pulsar_doppler_gr``
    Each pulsar's spin frequency is shifted by special-relativistic
    Doppler and gravitational redshift on its way to the camera:

        f_obs = (2^k / P) * sqrt(1 - r_s / r)
                / (gamma * (1 - beta . n_cam))

    A pulsar falling toward the horizon audibly redshifts down and
    fades to silence at r = r_s. Only the top 24 voices by
    inverse-square proximity weight are synthesized per frame, so
    1,000 asynchronous pulse trains never sum into white noise.

The stem is synthesized as phase-integrated sine voices with a
soft overtone, peak-limited to -1.0 dBTP, and exported solo as a
WAV beside the score. Mixing under the house score at a declared
gain is the score generator's job; this module owns the physics
and the stem.
"""
from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUDIBLE_MIN_HZ = 24.0
AUDIBLE_MAX_HZ = 1400.0
MAX_VOICES = 24
PEAK_CEILING_DBTP = -1.0
SAMPLE_RATE = 48000


def choose_transpose_octaves(freq_hz: float) -> int:
    """Whole-octave transpose bringing a frequency into the band.

    Returns 0 when the true pitch is already audible: that is the
    whole point of the orbital mode, and the film says so.
    """
    if freq_hz <= 0:
        raise ValueError("frequency must be positive")
    k = 0
    f = float(freq_hz)
    while f < AUDIBLE_MIN_HZ:
        f *= 2.0
        k += 1
    while f > AUDIBLE_MAX_HZ:
        f /= 2.0
        k -= 1
    return k


def gw_frequency_hz(omega_orb_rad_s: float | np.ndarray) -> np.ndarray:
    """f_GW = Omega_orb / pi (twice the orbital frequency)."""
    return np.asarray(omega_orb_rad_s, dtype=np.float64) / math.pi


def orbital_omega_rad_s(separation: float | np.ndarray,
                        total_mass: float, g: float = 1.0) -> np.ndarray:
    """Keplerian orbital angular frequency sqrt(G M / r^3)."""
    r = np.asarray(separation, dtype=np.float64)
    if np.any(r <= 0) or total_mass <= 0:
        raise ValueError("separation and mass must be positive")
    return np.sqrt(g * total_mass / r ** 3)


def gr_redshift_factor(r_over_rs: float | np.ndarray) -> np.ndarray:
    """sqrt(1 - r_s / r): 0 at the horizon, 1 far away."""
    x = np.asarray(r_over_rs, dtype=np.float64)
    return np.sqrt(np.clip(1.0 - 1.0 / np.maximum(x, 1.0), 0.0, None))


def doppler_factor(beta_dot_n: float | np.ndarray,
                   beta: float | np.ndarray) -> np.ndarray:
    """1 / (gamma * (1 - beta . n_cam)).

    ``beta_dot_n`` is the velocity component toward the camera in
    units of c (positive approaching, pitch up); ``beta`` is the
    total speed in units of c for the transverse gamma term.
    """
    b = np.asarray(beta, dtype=np.float64)
    if np.any(b >= 1.0) or np.any(b < 0):
        raise ValueError("beta must be in [0, 1)")
    gamma = 1.0 / np.sqrt(1.0 - b * b)
    return 1.0 / (gamma * (1.0 - np.asarray(beta_dot_n, dtype=np.float64)))


def pulsar_observed_hz(period_s: float | np.ndarray,
                       r_over_rs: float | np.ndarray,
                       beta_dot_n: float | np.ndarray = 0.0,
                       beta: float | np.ndarray = 0.0,
                       transpose_octaves: int = 0) -> np.ndarray:
    """Observed spin frequency with Doppler + GR shift, as declared."""
    period = np.asarray(period_s, dtype=np.float64)
    if np.any(period <= 0):
        raise ValueError("pulsar period must be positive")
    return ((2.0 ** transpose_octaves) / period
            * gr_redshift_factor(r_over_rs)
            * doppler_factor(beta_dot_n, beta))


def proximity_weights(radii: np.ndarray, r0: float = 3.0) -> np.ndarray:
    """Inverse-square voice weights w proportional to 1 / (r^2 + r0^2)."""
    r = np.asarray(radii, dtype=np.float64)
    return 1.0 / (r * r + r0 * r0)


def select_voices(weights: np.ndarray,
                  max_voices: int = MAX_VOICES) -> np.ndarray:
    """Indices of the dominant voices, loudest first."""
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(-w)
    return order[:max_voices]


@dataclass
class SonificationStem:
    samples: np.ndarray        # (n,) mono float64 in [-1, 1]
    sample_rate: int
    mode: str
    transpose_octaves: int
    peak_dbtp: float

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate

    def write_wav(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(self.samples, -1.0, 1.0)
        frames = (pcm * 32767.0).astype("<i2").tobytes()
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(frames)
        return out


def _limit_peak(samples: np.ndarray,
                ceiling_dbtp: float = PEAK_CEILING_DBTP) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    if peak > ceiling:
        return samples * (ceiling / peak)
    return samples


def _phase_integrate(freq_hz: np.ndarray, sample_rate: int) -> np.ndarray:
    return 2.0 * math.pi * np.cumsum(freq_hz) / sample_rate


def synthesize_orbital_stem(
    times_sec: np.ndarray,
    omega_orb_rad_s: np.ndarray,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    transpose_octaves: int | None = None,
) -> SonificationStem:
    """Warm sine + overtone voice at f_GW(t), true pitch when audible.

    ``times_sec`` / ``omega_orb_rad_s`` are the bake's orbital
    frequency series on film time; the stem interpolates it to audio
    rate and integrates phase, so pitch glides are exact.
    """
    t = np.asarray(times_sec, dtype=np.float64)
    f_gw = gw_frequency_hz(omega_orb_rad_s)
    if len(t) < 2 or f_gw.shape != t.shape:
        raise ValueError("times and omega series must match, length >= 2")
    median_f = float(np.median(f_gw[f_gw > 0])) if np.any(f_gw > 0) else 0.0
    k = (choose_transpose_octaves(median_f)
         if transpose_octaves is None else int(transpose_octaves))
    n = int(round(duration_sec * sample_rate))
    audio_t = np.arange(n) / sample_rate
    freq = np.interp(audio_t, t, f_gw) * (2.0 ** k)
    # Gentle 80 ms fades so the stem never clicks against the score.
    fade = min(int(0.08 * sample_rate), n // 4)
    envelope = np.ones(n)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade))
        envelope[:fade] = ramp
        envelope[-fade:] = ramp[::-1]
    phase = _phase_integrate(freq, sample_rate)
    samples = envelope * (np.sin(phase) + 0.35 * np.sin(2.0 * phase + 0.4))
    samples = _limit_peak(samples * 0.6)
    peak = float(np.max(np.abs(samples))) if n else 0.0
    return SonificationStem(
        samples=samples, sample_rate=sample_rate,
        mode="orbital_true_pitch", transpose_octaves=k,
        peak_dbtp=20.0 * math.log10(peak) if peak > 0 else -math.inf)


def synthesize_pulsar_stem(
    times_sec: np.ndarray,
    periods_s: np.ndarray,
    radii_over_rs: np.ndarray,
    beta_dot_n: np.ndarray,
    beta: np.ndarray,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    transpose_octaves: int = 0,
    max_voices: int = MAX_VOICES,
) -> SonificationStem:
    """Top-24 pulsar voices with Doppler + GR pitch, fading at r_s.

    Series are (frames, n_pulsars) on film time. Voice selection is
    recomputed every 50 ms from proximity weights; amplitudes carry
    the GR factor so a swallowed pulsar's voice dies at the horizon
    instead of cutting out.
    """
    t = np.asarray(times_sec, dtype=np.float64)
    radii = np.asarray(radii_over_rs, dtype=np.float64)
    periods = np.asarray(periods_s, dtype=np.float64)
    bdn = np.asarray(beta_dot_n, dtype=np.float64)
    bet = np.asarray(beta, dtype=np.float64)
    if radii.ndim != 2 or radii.shape[0] != len(t):
        raise ValueError("radii_over_rs must be (frames, n_pulsars)")
    if bdn.shape != radii.shape or bet.shape != radii.shape:
        raise ValueError("beta series must match radii shape")
    if periods.shape != (radii.shape[1],):
        raise ValueError("periods_s must be one per pulsar")
    n = int(round(duration_sec * sample_rate))
    audio_t = np.arange(n) / sample_rate
    frame_idx = np.clip(np.searchsorted(t, audio_t) - 1, 0, len(t) - 1)
    samples = np.zeros(n)
    hop = max(1, int(0.05 * sample_rate))          # 50 ms voice frames
    crossfade = max(1, int(0.015 * sample_rate))   # 15 ms cosine fades
    phases = np.zeros(len(periods))
    prev_gain = np.zeros(len(periods))
    for start in range(0, n, hop):
        end = min(n, start + hop)
        f = int(frame_idx[start])
        weights = proximity_weights(radii[f])
        voices = select_voices(weights, max_voices)
        gain = np.zeros(len(periods))
        gr = gr_redshift_factor(radii[f])
        gain[voices] = weights[voices] * gr[voices]
        if np.max(gain) > 0:
            gain = gain / np.max(gain)
        # Interpolate gains across the hop (the crossfade), then
        # integrate each active voice at its shifted frequency.
        ramp = np.linspace(0.0, 1.0, end - start)
        gain_t = prev_gain[None, :] + ramp[:, None] * (gain - prev_gain)[None, :]
        freq = pulsar_observed_hz(
            periods, radii[f], bdn[f], bet[f],
            transpose_octaves=transpose_octaves)
        active = np.nonzero(np.max(gain_t, axis=0) > 1e-4)[0]
        for i in active:
            step = 2.0 * math.pi * float(freq[i]) / sample_rate
            phase = phases[i] + step * np.arange(1, end - start + 1)
            samples[start:end] += gain_t[:, i] * (
                np.sin(phase) + 0.25 * np.sin(2.0 * phase))
            phases[i] = float(phase[-1] % (2.0 * math.pi))
        prev_gain = gain
    # One-pole low-pass: gentle overtone roll-off above ~3.2 kHz.
    alpha = 1.0 - math.exp(-2.0 * math.pi * 3200.0 / sample_rate)
    filtered = np.empty_like(samples)
    acc = 0.0
    for i, x in enumerate(samples):
        acc += alpha * (x - acc)
        filtered[i] = acc
    samples = _limit_peak(filtered)
    peak = float(np.max(np.abs(samples))) if n else 0.0
    return SonificationStem(
        samples=samples, sample_rate=sample_rate,
        mode="pulsar_doppler_gr", transpose_octaves=int(transpose_octaves),
        peak_dbtp=20.0 * math.log10(peak) if peak > 0 else -math.inf)


@dataclass(frozen=True)
class SonificationSpec:
    """Declared score.sonification block (schema wiring is the parent's)."""

    mode: str = "none"  # none | pulsar_doppler_gr | orbital_true_pitch
    gain_db_below_score: float = 8.0
    pitch_transpose_octaves: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("none", "pulsar_doppler_gr",
                             "orbital_true_pitch"):
            raise ValueError(f"unknown sonification mode {self.mode!r}")
        if self.gain_db_below_score < 0:
            raise ValueError("gain_db_below_score must be non-negative")

    @property
    def disclosure(self) -> str:
        if self.mode == "none":
            return "No sonification stem."
        pitch = ("true pitch" if self.pitch_transpose_octaves == 0
                 else f"transposed {self.pitch_transpose_octaves:+d} octaves")
        return (f"Sonification: {self.mode}, {pitch}, "
                f"{self.gain_db_below_score:.1f} dB below the score, "
                f"peak ceiling {PEAK_CEILING_DBTP:.1f} dBTP.")
