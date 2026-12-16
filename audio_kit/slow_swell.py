"""Slow-swell score parameters and circular loop tail (Rig v4 F2.2).

Pure math. Synthesis wiring into score_gen is a follow-up edit; these
helpers pin the envelope, filter sweep, and loop-tail fold so the
wiring lands tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SwellParams:
    texture: str = "cathedral_swell_pad"  # or glass_choir_drone
    pulse_tick: bool = False
    cutoff_start_hz: float = 420.0
    cutoff_peak_hz: float = 3800.0
    reverb_decay_sec: float = 3.0
    target_lufs: float = -16.0

    def validate(self) -> "SwellParams":
        if self.texture not in ("cathedral_swell_pad", "glass_choir_drone"):
            raise ValueError(f"unknown swell texture {self.texture!r}")
        if not 0 < self.cutoff_start_hz < self.cutoff_peak_hz:
            raise ValueError("cutoff sweep must rise")
        return self


def swell_envelope(t_sec, duration_sec: float, t_peak_sec: float):
    """C2-smooth envelope, peak 1.0 at t_peak, low at both ends."""
    t = np.asarray(t_sec, dtype=np.float64)
    if duration_sec <= 0 or not 0 < t_peak_sec < duration_sec:
        raise ValueError("need 0 < t_peak < duration")
    x = np.where(t <= t_peak_sec, t / t_peak_sec,
                 1.0 - (t - t_peak_sec) / (duration_sec - t_peak_sec))
    x = np.clip(x, 0.0, 1.0)
    smooth = x * x * x * (x * (x * 6 - 15) + 10)  # smootherstep, C2
    return 0.25 + 0.75 * smooth


def cutoff_hz(t_sec, duration_sec: float, t_peak_sec: float,
              params: SwellParams = SwellParams()):
    env = swell_envelope(t_sec, duration_sec, t_peak_sec)
    frac = (env - 0.25) / 0.75
    ratio = params.cutoff_peak_hz / params.cutoff_start_hz
    return params.cutoff_start_hz * ratio ** frac


def circular_loop_fold(samples, sample_rate: int, duration_sec: float,
                       reverb_decay_sec: float = 3.0):
    """Fold the reverb tail past T back onto [0, decay], no end fade.

    Input holds duration+decay seconds. Output holds exactly duration
    seconds and loops with no amplitude notch at the boundary.
    """
    x = np.asarray(samples, dtype=np.float64)
    n = int(round(duration_sec * sample_rate))
    tail = int(round(reverb_decay_sec * sample_rate))
    if len(x) < n + tail:
        raise ValueError(f"need {n + tail} samples, got {len(x)}")
    out = x[:n].copy()
    out[:tail] += x[n:n + tail]
    return out


def boundary_dip_db(looped, sample_rate: int, window_sec: float = 0.1) -> float:
    """RMS dip across the loop boundary vs the window before it, in dB."""
    x = np.asarray(looped, dtype=np.float64)
    w = int(round(window_sec * sample_rate))
    before = np.sqrt(np.mean(x[-w:] ** 2)) or 1e-12
    across = np.sqrt(np.mean(np.concatenate([x[-w // 2:], x[:w // 2]]) ** 2)) or 1e-12
    return abs(20 * math.log10(across / before))
