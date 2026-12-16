"""Stellar color and terminator lighting math (Rig v4 F2.1).

Pure helpers, no Blender. Blackbody color caps at 45,000 K: hotter
surfaces (pulsar 1.5M K) render at the cap color, disclosed in specs.
Output is linear RGB for ShaderNodeEmission.
"""
from __future__ import annotations

import math

TEFF_MIN_K = 1200.0
TEFF_MAX_K = 45000.0


def clamp_teff(teff_k: float) -> float:
    if not math.isfinite(teff_k) or teff_k <= 0:
        raise ValueError(f"teff_k must be positive, got {teff_k!r}")
    return min(max(float(teff_k), TEFF_MIN_K), TEFF_MAX_K)


def _srgb_to_linear(c: float) -> float:
    c = min(max(c, 0.0), 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def blackbody_srgb(teff_k: float) -> tuple[float, float, float]:
    """Tanner Helland approximation, valid across the capped range."""
    t = clamp_teff(teff_k) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    if t <= 66:
        g = 99.4708025861 * math.log(t) - 161.1195681661
    else:
        g = 288.1221695283 * (t - 60) ** -0.0755148492
    if t >= 66:
        b = 255.0
    elif t <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(t - 10) - 305.0447927307
    return tuple(min(max(v, 0.0), 255.0) / 255.0 for v in (r, g, b))  # type: ignore[return-value]


def blackbody_linear_rgb(teff_k: float) -> tuple[float, float, float]:
    return tuple(_srgb_to_linear(c) for c in blackbody_srgb(teff_k))  # type: ignore[return-value]


def chromaticity(teff_k: float) -> tuple[float, float, float]:
    rgb = blackbody_linear_rgb(teff_k)
    total = sum(rgb) or 1.0
    return tuple(v / total for v in rgb)  # type: ignore[return-value]


def _norm(v) -> tuple[float, float, float]:
    x, y, z = (float(v[0]), float(v[1]), float(v[2]))
    n = math.sqrt(x * x + y * y + z * z)
    if n == 0:
        raise ValueError("zero vector has no direction")
    return (x / n, y / n, z / n)


def sun_direction(body_pos, star_pos) -> tuple[float, float, float]:
    """Unit vector from body toward its host star, distance invariant."""
    return _norm(tuple(float(star_pos[i]) - float(body_pos[i]) for i in range(3)))


def terminator_brightness(normal, sun_dir, *, ambient: float = 0.02) -> float:
    """Lambert term in [ambient, 1]. No 1/r^2 starvation."""
    n, s = _norm(normal), _norm(sun_dir)
    lambert = max(0.0, sum(n[i] * s[i] for i in range(3)))
    return ambient + (1.0 - ambient) * lambert


def night_side_factor(normal, sun_dir, *, softness: float = 0.08) -> float:
    """1 on the night side, 0 on the day side, smooth at terminator.

    Multiply Earth night-lights emission by this so city lights never
    bleed onto the sunlit hemisphere at any orbital phase.
    """
    n, s = _norm(normal), _norm(sun_dir)
    d = sum(n[i] * s[i] for i in range(3))
    x = min(max((softness - d) / (2 * softness), 0.0), 1.0)
    return x * x * (3 - 2 * x)
