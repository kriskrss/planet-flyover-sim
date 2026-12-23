"""Render polish pass (Dec 17, 2026): spiral depth and final color grade.

Pure-NumPy helpers plus thin Blender wiring. Every function is
opt-in: identity defaults keep pre-polish films byte-identical.

- Dense particle spiral depth: per-particle size/alpha falloff
  with depth from the camera, so a spiral reads as a volume, not
  a flat disc of equal dots.
- Final color grade: shadow lift, gamma, gain, saturation in
  float32 before dither. Defaults are identity.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def spiral_particle_depth(
    positions: np.ndarray,
    camera_pos: Sequence[float],
    near_dist: float,
    far_dist: float,
    size_range: tuple[float, float] = (0.55, 1.45),
    alpha_range: tuple[float, float] = (0.35, 1.0),
) -> dict[str, np.ndarray]:
    """Per-particle size/alpha scale by camera depth.

    Near particles draw larger and brighter, far ones smaller and
    dimmer, both smoothly (log-depth), so dense spiral arms keep
    depth ordering cues instead of flattening into one plane.
    Returns depth, size_scale, alpha_scale arrays.
    """
    pos = np.asarray(positions, dtype=np.float64)
    cam = np.asarray(camera_pos, dtype=np.float64)
    depth = np.linalg.norm(pos - cam[None, :], axis=1)
    lo, hi = float(near_dist), float(far_dist)
    if not 0.0 < lo < hi:
        raise ValueError("need 0 < near_dist < far_dist")
    t = np.clip(
        (np.log(np.maximum(depth, 1e-9)) - math.log(lo))
        / (math.log(hi) - math.log(lo)),
        0.0, 1.0,
    )
    # t=0 near, t=1 far. Smoothstep so mid-depth has no kink.
    w = t * t * (3.0 - 2.0 * t)
    size_scale = size_range[1] + (size_range[0] - size_range[1]) * w
    alpha_scale = alpha_range[1] + (alpha_range[0] - alpha_range[1]) * w
    return {
        "depth": depth.astype(np.float32),
        "size_scale": size_scale.astype(np.float32),
        "alpha_scale": alpha_scale.astype(np.float32),
    }


def dense_spiral_particles(
    n_particles: int = 24000,
    radius_units: float = 10.0,
    arms: int = 2,
    pitch_deg: float = 16.0,
    thickness_units: float = 0.35,
    seed: int = 17,
) -> dict[str, np.ndarray]:
    """Dense logarithmic-spiral particle volume with depth attributes.

    Denser and thicker than the legacy star cloud: arm density
    falls with radius, vertical thickness flares outward, and each
    particle carries norm_r so builders can shade core-to-arm.
    Deterministic for a seed.
    """
    rng = np.random.default_rng(int(seed))
    n = int(n_particles)
    if n < 100:
        raise ValueError("dense spiral needs at least 100 particles")
    # Radius biased inward (surface density ~1/r) with a floor.
    u = rng.uniform(0.0, 1.0, size=n)
    r = radius_units * (0.04 + 0.96 * u ** 1.6)
    arm_idx = rng.integers(0, max(1, int(arms)), size=n)
    pitch_tan = math.tan(math.radians(float(pitch_deg)))
    theta = (
        2.0 * math.pi * arm_idx / max(1, int(arms))
        + np.log(np.maximum(r / (0.08 * radius_units), 1.0)) / max(pitch_tan, 0.05)
        + rng.normal(0.0, 0.16, size=n) * (0.5 + r / radius_units)
    )
    z = rng.normal(0.0, 1.0, size=n) * thickness_units * (0.35 + 0.65 * r / radius_units)
    positions = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
    return {
        "positions": positions.astype(np.float32),
        "norm_r": np.clip(r / radius_units, 0.0, 1.0).astype(np.float32),
        "arm": arm_idx.astype(np.int32),
    }


def apply_final_grade(
    rgb_f32: np.ndarray,
    shadow_lift: float = 0.0,
    gamma: float = 1.0,
    gain: float = 1.0,
    saturation: float = 1.0,
) -> np.ndarray:
    """Final grade in float, before TPDF dither. Identity by default.

    Shadow lift is a soft floor: out = lift + (1-lift)*in, which
    raises near-black sky gradients off the quantization floor
    where banding starts, without clipping highlights.
    """
    arr = np.clip(np.asarray(rgb_f32, dtype=np.float64), 0.0, 1.0)
    if float(shadow_lift):
        lift = float(shadow_lift)
        arr = lift + (1.0 - lift) * arr
    if float(gamma) != 1.0:
        arr = arr ** (1.0 / float(gamma))
    if float(gain) != 1.0:
        arr = arr * float(gain)
    if float(saturation) != 1.0:
        luma = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1]
                + 0.0722 * arr[..., 2])[..., None]
        arr = luma + (arr - luma) * float(saturation)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)
