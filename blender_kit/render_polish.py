"""Render polish pass (Dec 17, 2026): glow, spiral depth, sorting, grade.

Pure-NumPy helpers plus thin Blender wiring. Every function is
opt-in: identity defaults keep pre-polish films byte-identical.

- Soft volumetric glow: a smoothstep-falloff sprite with no hard
  edge, composited in float and TPDF-dithered at encode (the
  existing composite contract), so the gradient cannot band. The
  Mach banding gate (verify_pixel_gate, ceiling 0.02) is the check.
- Dense particle spiral depth: per-particle size/alpha falloff
  with depth from the camera, so a spiral reads as a volume, not
  a flat disc of equal dots.
- Transparency sorting: translucent shells/waves composite
  back-to-front by camera depth. EEVEE sorts blended objects by
  origin distance; assign_transparency_sort puts each shell's
  origin at its centroid and records the draw order, and
  sort_transparent_back_to_front is the same rule for float
  compositing and tests.
- Final color grade: shadow lift, gamma, gain, saturation in
  float32 before dither. Defaults are identity.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def volumetric_glow_alpha(
    r_norm: np.ndarray | float,
    strength: float = 1.0,
    power: float = 2.2,
) -> np.ndarray:
    """Glow alpha for normalized radius r in [0, 1].

    (1 - r^2)^power with a smoothstep shoulder: derivative is zero
    at the rim, so there is no visible sprite edge to band. Alpha
    is exactly 0 at and beyond r=1.
    """
    r = np.clip(np.asarray(r_norm, dtype=np.float64), 0.0, 1.0)
    base = np.clip(1.0 - r * r, 0.0, 1.0) ** float(power)
    shoulder = 1.0 - (3.0 * r * r - 2.0 * r * r * r) * 0.35
    return (float(strength) * base * shoulder).astype(np.float32)


def volumetric_glow_sprite(
    size_px: int,
    color_rgb: Sequence[float],
    strength: float = 0.6,
    power: float = 2.2,
) -> np.ndarray:
    """RGBA float32 glow sprite, premultiplied color, alpha falloff."""
    n = int(size_px)
    if n < 8:
        raise ValueError("glow sprite size_px must be at least 8")
    axis = (np.arange(n, dtype=np.float64) + 0.5) / n * 2.0 - 1.0
    xx, yy = np.meshgrid(axis, axis)
    r = np.hypot(xx, yy)
    alpha = volumetric_glow_alpha(r, strength=strength, power=power)
    sprite = np.zeros((n, n, 4), dtype=np.float32)
    for c in range(3):
        sprite[..., c] = float(color_rgb[c]) * alpha
    sprite[..., 3] = alpha
    return sprite


def apply_volumetric_glow(
    rgb_f32: np.ndarray,
    center_uv: tuple[float, float],
    radius_frac: float,
    color_rgb: Sequence[float],
    strength: float = 0.6,
    power: float = 2.2,
) -> np.ndarray:
    """Additive soft glow over a float frame, before HUD and dither."""
    arr = np.asarray(rgb_f32, dtype=np.float32)
    if float(strength) <= 0.0 or float(radius_frac) <= 0.0:
        return arr
    height, width = arr.shape[0], arr.shape[1]
    cx, cy = float(center_uv[0]) * width, float(center_uv[1]) * height
    radius_px = float(radius_frac) * width
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    r = np.hypot(xx - cx, yy - cy) / max(radius_px, 1e-6)
    alpha = volumetric_glow_alpha(r, strength=strength, power=power)
    out = arr.astype(np.float64)
    for c in range(3):
        out[..., c] += float(color_rgb[c]) * alpha
    return np.clip(out, 0.0, 1.0).astype(np.float32)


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


def sort_transparent_back_to_front(
    items: Iterable[Mapping[str, Any]],
    camera_pos: Sequence[float],
) -> list[Mapping[str, Any]]:
    """Translucent items sorted far-to-near by centroid depth.

    Each item needs a ``centroid`` (x, y, z). Ties keep input
    order, so nested shells declared outer-first stay stable.
    """
    cam = np.asarray(camera_pos, dtype=np.float64)
    indexed = list(enumerate(items))

    def _depth(pair: tuple[int, Mapping[str, Any]]) -> tuple[float, int]:
        centroid = np.asarray(pair[1]["centroid"], dtype=np.float64)
        return (-float(np.linalg.norm(centroid - cam)), pair[0])

    return [item for _i, item in sorted(indexed, key=_depth)]


def composite_transparent_layers(
    base_rgb_f32: np.ndarray,
    layers: Iterable[Mapping[str, Any]],
    camera_pos: Sequence[float],
) -> np.ndarray:
    """Alpha-composite RGBA float layers back-to-front by depth.

    Each layer: ``rgba`` HxWx4 float in [0, 1] and ``centroid``.
    Sorting is the point: a near shell over a far wave must blend
    in that order or the overlap colour is wrong.
    """
    out = np.asarray(base_rgb_f32, dtype=np.float64).copy()
    for layer in sort_transparent_back_to_front(layers, camera_pos):
        rgba = np.asarray(layer["rgba"], dtype=np.float64)
        alpha = rgba[..., 3:4]
        out = rgba[..., :3] * alpha + out * (1.0 - alpha)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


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


def assign_transparency_sort(objects: Sequence[Any], camera_pos: Sequence[float]) -> list[str]:
    """Blender wiring: record back-to-front order on shell objects.

    EEVEE blended transparency sorts by object origin distance, so
    each object's origin must sit at its geometry centroid for the
    sort to mean anything. Callers build shells centred on their
    origin; this records the expected draw order as a custom
    property for gate/debug reads and returns names far-to-near.
    """
    items = [
        {"name": str(obj.name), "centroid": tuple(float(v) for v in obj.location),
         "obj": obj}
        for obj in objects
    ]
    ordered = sort_transparent_back_to_front(items, camera_pos)
    for rank, item in enumerate(ordered):
        try:
            item["obj"]["pf_transparency_sort_rank"] = rank
        except Exception:
            pass
    return [str(item["name"]) for item in ordered]
