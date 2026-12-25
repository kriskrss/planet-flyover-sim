"""Clouds stirred by a real fluid simulation: spinning eddies, long filaments and streaming bands.

``swirl_map`` solves the flow of a thin sheet of gas (the 2D vorticity equation, on the GPU) and
lets it carry colour along, the way Jupiter's winds stretch its clouds. The result wraps around at
the edges, so one map can be repeated. Kept in out/lands under a key made from this file and the settings.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sim_core.kerr_raytracer_mlx import require_mlx


def _smooth_noise(n: int, low: float, high: float, seed: int, stretch: float = 1.0) -> np.ndarray:
    """Noise that repeats, holding only waves between low and high per map width. Mean 0, spread 1."""
    rng = np.random.default_rng(seed)
    ky, kx = np.meshgrid(np.fft.fftfreq(n, 1 / n), np.fft.rfftfreq(n, 1 / n), indexing="ij")
    k = np.hypot(kx * stretch, ky)
    keep = np.exp(-(np.log(np.maximum(k, 0.1) / math.sqrt(low * high)) / (0.5 * math.log(high / low) + 0.2)) ** 2) / np.maximum(k, 1.0)
    f = keep * np.exp(2j * np.pi * rng.random(k.shape))
    f[0, 0] = 0
    a = np.fft.irfft2(f, s=(n, n))
    return (a / a.std()).astype(np.float32)


def swirl_map(n: int = 2048, *, seed: int = 1, steps: int = 400, jets: float = 0.8, bands: int = 3, eddies: tuple[float, float] = (6, 26),
              cache: Path | None = None) -> np.ndarray:
    """n x n x 2: how bright the cloud is, and how high it stands. Both 0 to 1."""
    settings = [n, seed, steps, jets, bands, list(eddies)]
    key = hashlib.sha256((Path(__file__).read_text() + json.dumps(settings)).encode()).hexdigest()[:16]
    file = (cache or Path(__file__).resolve().parent.parent / "out" / "lands") / f"swirl-{key}.npy"
    if file.exists():
        return np.load(file)
    import cv2

    mx = require_mlx()
    # The wind is solved on a coarser grid than the colour: it is smooth, and small steps keep it steady.
    k = 512
    ky, kx = np.meshgrid(np.fft.fftfreq(k, 1 / k), np.fft.rfftfreq(k, 1 / k), indexing="ij")
    k2 = kx ** 2 + ky ** 2
    inv = np.where(k2 > 0, 1.0 / np.maximum(k2, 1e-9), 0.0)
    cut = np.exp(-36.0 * (np.sqrt(k2) / (k / 2.4)) ** 10)
    KX, KY, INV, CUT = (mx.array(a.astype(np.float32)) for a in (kx, ky, inv, cut))
    y = np.arange(k) / k * 2 * np.pi
    turn = -jets * (bands * np.cos(bands * y) + 0.45 * (2 * bands + 1) * np.cos((2 * bands + 1) * y + 1.0))[:, None]
    spin = _smooth_noise(k, *eddies, seed)
    spin /= math.sqrt(np.mean(np.fft.irfft2(np.fft.rfft2(spin) * np.sqrt(inv), s=(k, k)) ** 2))      # eddy speed about 1
    w = mx.fft.rfft2(mx.array((spin + turn).astype(np.float32))) * CUT

    def real(a):
        return mx.fft.irfft2(a, s=(k, k))

    def speed(w):
        psi = w * INV
        return real(1j * KY * psi), real(-1j * KX * psi)

    def change(w):
        u, v = speed(w)
        return -mx.fft.rfft2(u * real(1j * KX * w) + v * real(1j * KY * w)) * CUT

    y = (np.arange(n) + 0.5) / n * 2 * np.pi
    dye = np.dstack([0.75 * np.sin(2 * bands * y + 0.6)[:, None] + 0.55 * _smooth_noise(n, 3, 14, seed + 1, 0.4),
                     _smooth_noise(n, 4, 24, seed + 2)]).astype(np.float32)
    fresh = dye.copy()
    at = np.stack(np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32)), axis=-1)
    dx = 2 * np.pi / n
    dt = 0.0022
    for i in range(steps):
        for _ in range(4):
            a = change(w)
            b = change(w + 0.5 * dt * a)
            c = change(w + 0.5 * dt * b)
            w = (w + dt / 6 * (a + 2 * b + 2 * c + change(w + dt * c))) * CUT
        wind = mx.stack(speed(w), axis=-1)
        mx.eval(w, wind)
        wide = np.pad(np.array(wind), ((1, 1), (1, 1), (0, 0)), mode="wrap")
        scale = k / n
        step = cv2.remap(wide, at[..., 0] * scale + 1, at[..., 1] * scale + 1, cv2.INTER_LINEAR) * (4 * dt / dx)
        where = (at - step) % n
        big, mx_, my_ = np.pad(dye, ((3, 3), (3, 3), (0, 0)), mode="wrap"), where[..., 0] + 3, where[..., 1] + 3
        # Sharp, but never beyond the colours that were already there.
        low, high = (cv2.remap(op(big, np.ones((3, 3), np.uint8)), mx_, my_, cv2.INTER_NEAREST) for op in (cv2.erode, cv2.dilate))
        dye = np.clip(cv2.remap(big, mx_, my_, cv2.INTER_CUBIC), low, high)
        dye += 0.0050 * (fresh - dye)                      # new cloud keeps welling up
    if not np.isfinite(dye).all() or np.abs(dye).max() > 12:
        raise RuntimeError("the fluid simulation went unstable: use a smaller step")
    pad, out = n // 16, np.empty_like(dye)
    for c, soft in ((0, n / 1700), (1, n / 200)):          # heights are smoother than colours, or towers become needles
        a = cv2.GaussianBlur(np.pad(dye[..., c], pad, mode="wrap"), (0, 0), soft)[pad:-pad, pad:-pad]
        lo, hi = np.quantile(a, [0.005, 0.995])
        out[..., c] = np.clip((a - lo) / (hi - lo), 0, 1)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, out)
    return out
