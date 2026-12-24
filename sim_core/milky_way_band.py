"""The soft band of the Milky Way seen from inside, with dark lanes.

An illustrative model, drawn as a cloud of far points so it turns with the sky.
"""
from __future__ import annotations

import math

import numpy as np

from sim_core.kerr_raytracer_mlx import _resize_linear


def band_axes(azim_deg: float = 330.0, slant_deg: float = 58.0, elev_deg: float = 2.0
              ) -> np.ndarray:
    """Rows: the band's bright centre, the direction along it, and its pole."""
    az, el, slant = (math.radians(v) for v in (azim_deg, elev_deg, slant_deg))
    out = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    side = np.array([-math.sin(az), math.cos(az), 0.0])
    up = np.cross(out, side)
    along = math.cos(slant) * side + math.sin(slant) * up
    return np.stack([out, along, np.cross(out, along)])


def make_band(rng: np.random.Generator, axes: np.ndarray, n: int = 420_000
              ) -> tuple[np.ndarray, np.ndarray]:
    lon = rng.uniform(-math.pi, math.pi, n)
    lat = rng.normal(0.0, 0.12, n)
    k = rng.normal(size=(26, 2)) * np.linspace(2.0, 26.0, 26)[:, None]
    ph = rng.uniform(0, 2 * math.pi, 26)
    amp = 1.0 / (1.0 + np.linspace(0.0, 4.5, 26))
    noise = sum(a * np.sin(q[0] * lon + 2.2 * q[1] * lat + p) for a, q, p in zip(amp, k, ph))
    noise = noise / math.sqrt(0.5 * float((amp ** 2).sum()))
    lane = np.exp(-((lat - 0.030 * noise) / 0.040) ** 2)
    w = np.exp(0.95 * noise - 0.45) * (1.0 - 0.92 * lane) * (0.55 + 0.45 * np.cos(lon))
    p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    warm = np.exp(-(lat / 0.10) ** 2)[:, None]
    rgb = np.array([0.42, 0.58, 1.0]) * (1 - warm) + np.array([1.0, 0.66, 0.42]) * warm
    return ((p @ axes).astype(np.float32),
            (rgb * np.maximum(w, 0.0)[:, None]).astype(np.float32))


def draw_band(r, cam, band: np.ndarray, band_rgb: np.ndarray, level: float):
    """The band's light at full size, drawn small and softened by renderer ``r``."""
    m, k = r.m, 4
    w, h = -(-r.w // k), -(-r.h // k)
    q = band @ cam["axes"].T.astype(np.float32)
    ok = q[:, 2] < -0.2
    q, rgb = q[ok], band_rgb[ok]
    x = (cam["cx"] - cam["f"] * q[:, 0] / q[:, 2]) / k
    y = (cam["cy"] + cam["f"] * q[:, 1] / q[:, 2]) / k
    soft = r.splat(m.array(x.astype(np.float32)), m.array(y.astype(np.float32)),
                   m.array(rgb), 1.0, w, h)
    soft = r._blur(soft, 1.5 * max(r.sc, 0.5)) * level * 0.022 * r.sc ** 2
    return _resize_linear(soft, h * k, w * k)[: r.h, : r.w]
