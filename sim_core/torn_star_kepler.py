"""Kepler's equation for millions of near-parabolic orbits, in double precision."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False, fastmath=False)
def solve(mean: np.ndarray, e: np.ndarray) -> np.ndarray:
    """E with E - e sin E = M (e < 1), or F with e sinh F - F = M (e > 1)."""
    out = np.empty(mean.shape[0])
    for i in prange(mean.shape[0]):
        m, k = mean[i], e[i]
        s = 1.0 if m >= 0.0 else -1.0
        am = abs(m)
        if k < 1.0:
            lo, hi = 0.0, np.pi
            am = min(am, np.pi)
        else:
            lo, hi = 0.0, np.arcsinh(am / k) + np.cbrt(6.0 * am) + 1.0
        x = min(np.cbrt(6.0 * am), hi)
        for _ in range(60):
            if k < 1.0:
                f = x - k * np.sin(x) - am
                d = 1.0 - k * np.cos(x)
            else:
                f = k * np.sinh(x) - x - am
                d = k * np.cosh(x) - 1.0
            if f < 0.0:
                lo = x
            else:
                hi = x
            step = x - f / d if d > 0.0 else 0.5 * (lo + hi)
            new = step if lo <= step <= hi else 0.5 * (lo + hi)
            done = abs(new - x) < 1e-11
            x = new
            if done:
                break
        out[i] = s * x
    return out
