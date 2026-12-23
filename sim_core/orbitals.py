"""Hydrogen electron orbitals: exact |psi_nlm|^2 on a 3D grid.

Lengths are in Bohr radii. Real (chemistry) orbitals are used, so a
transition is a real superposition cos(a)*psi_A + sin(a)*psi_B, itself a
valid wavefunction, rather than a cross-fade of two pictures. NumPy only:
this also runs inside Blender's Python.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

State = tuple[int, int, int]
# Room around the 99 percent radius so faint lobe edges are not cut off.
GRID_MARGIN = 1.6


def check_state(state: Sequence[int]) -> State:
    n, l, m = (int(v) for v in state)
    if not (1 <= n <= 6 and 0 <= l < n and abs(m) <= l):
        raise ValueError(
            f"invalid orbital (n, l, m) = {(n, l, m)}: need 1 <= n <= 6, "
            "0 <= l < n, |m| <= l")
    return n, l, m


def radial(n: int, l: int, r: np.ndarray) -> np.ndarray:
    """Normalized R_nl(r) for hydrogen."""
    rho = 2.0 * np.asarray(r, dtype=np.float64) / n
    k, alpha = n - l - 1, 2 * l + 1
    prev, lag = np.zeros_like(rho), np.ones_like(rho)
    for i in range(k):
        prev, lag = lag, ((2 * i + 1 + alpha - rho) * lag
                          - (i + alpha) * prev) / (i + 1)
    norm = math.sqrt((2.0 / n) ** 3 * math.factorial(k)
                     / (2 * n * math.factorial(n + l)))
    return norm * np.exp(-rho / 2.0) * rho ** l * lag


def _legendre(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """Associated Legendre P_l^m(x) for m >= 0, without the (-1)^m phase."""
    pmm = np.ones_like(x)
    for i in range(1, m + 1):
        pmm = pmm * (2 * i - 1) * np.sqrt(np.maximum(1.0 - x * x, 0.0))
    if l == m:
        return pmm
    p1 = x * (2 * m + 1) * pmm
    for ll in range(m + 2, l + 1):
        pmm, p1 = p1, ((2 * ll - 1) * x * p1 - (ll + m - 1) * pmm) / (ll - m)
    return p1


def psi(state: Sequence[int], x, y, z) -> np.ndarray:
    """Real orbital amplitude at Cartesian points in Bohr radii."""
    n, l, m = check_state(state)
    r = np.sqrt(x * x + y * y + z * z)
    cos_t = np.divide(z, r, out=np.zeros_like(r), where=r > 0)
    am = abs(m)
    norm = math.sqrt((2 * l + 1) / (4 * math.pi)
                     * math.factorial(l - am) / math.factorial(l + am))
    ang = norm * _legendre(l, am, cos_t)
    if m:
        phi = np.arctan2(y, x)
        ang = ang * math.sqrt(2.0) * (np.cos(am * phi) if m > 0
                                      else np.sin(am * phi))
    return radial(n, l, r) * ang


@lru_cache(maxsize=None)
def radius_enclosing(state: State, prob: float = 0.99) -> float:
    """Radius (Bohr radii) holding ``prob`` of the electron."""
    n, l, _ = check_state(state)
    r = np.linspace(0.0, 6.0 * n * n + 20.0, 20001)
    cdf = np.cumsum((radial(n, l, r) * r) ** 2) * (r[1] - r[0])
    return float(np.interp(prob, cdf, r))


def orbital_schedule(states: Sequence[State], n_frames: int,
                     morph_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (state index, mix 0..1 toward the next state)."""
    count = len(states)
    if count == 1:
        return np.zeros(n_frames, dtype=np.int32), np.zeros(n_frames)
    # count holds and count-1 morphs share the film; morphs take morph_frac.
    morph = morph_frac / (count - 1)
    hold = (1.0 - morph_frac) / count
    u = np.linspace(0.0, 1.0, n_frames)
    index = np.minimum((u / (hold + morph)).astype(np.int32), count - 1)
    s = np.clip((u - index * (hold + morph) - hold) / morph, 0.0, 1.0)
    s = np.where(index == count - 1, 0.0, s)
    return index, s * s * (3.0 - 2.0 * s)


def shown_radius(states: Sequence[State], index: int, mix: float) -> float:
    """Bohr radii mapped to the display radius (log blend in a morph)."""
    a = radius_enclosing(tuple(states[index]))
    if mix <= 0.0:
        return a
    b = radius_enclosing(tuple(states[index + 1]))
    return math.exp((1.0 - mix) * math.log(a) + mix * math.log(b))


def orbital_grid(states: Sequence[State], index: int, mix: float,
                 resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """(probability density / its maximum, sign of psi), a cube grid.

    The cube half-width is GRID_MARGIN times shown_radius.
    """
    half = GRID_MARGIN * shown_radius(states, index, mix)
    axis = np.linspace(-half, half, int(resolution))
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    amp = psi(states[index], x, y, z)
    if mix > 0.0:
        angle = 0.5 * math.pi * float(mix)
        amp = math.cos(angle) * amp + math.sin(angle) * psi(
            states[index + 1], x, y, z)
    dens = amp * amp
    return dens / dens.max(), np.sign(amp)
