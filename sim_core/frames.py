"""Reference-frame algebra (Phase 2, proposal A4).

A frame is a time-dependent origin plus a time-dependent rotation
whose columns are the frame's basis vectors expressed in the inertial
(ICRF) frame. Points transform as

    p_inertial = origin(t) + R(t) @ p_frame
    p_frame    = R(t)^T @ (p_inertial - origin(t))

Constructors cover the inertial frame, pure translations (SSB,
heliocentric, planetocentric origins supplied as position callables),
and the two-body co-rotating synodic frame whose x-axis stays locked
on the primary-to-secondary line and whose z-axis follows the pair's
orbital angular momentum. blended_frame() interpolates two frames
with a C2 quintic smoothstep on the origin and quaternion slerp on the
rotation, so a shot can move from an inertial view into a co-rotating
view mid-flight without a velocity or acceleration jump.

Honesty rule (decision 2B): a co-rotating view must be labelled on
screen. badge_text() returns the exact card text for a frame so the
bake and the HUD draw the same string.

Pure NumPy; time is in whatever unit the position callables use, as
long as transforms and blends share it.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

VecFn = Callable[[float], np.ndarray]


def _vec(fn: VecFn, t: float) -> np.ndarray:
    v = np.asarray(fn(float(t)), dtype=np.float64)
    if v.shape != (3,):
        raise ValueError(f"position callable must return shape (3,), got {v.shape}")
    return v


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    tr = float(np.trace(m))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
        elif i == 1:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def _matrix_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(theta)
    return (np.sin((1.0 - u) * theta) * q0 + np.sin(u * theta) * q1) / s


def _quintic(u: float) -> float:
    """C2 smoothstep: 6u^5 - 15u^4 + 10u^3, clamped to [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


class Frame:
    """A time-dependent origin and orientation in the inertial frame."""

    def __init__(
        self,
        origin_fn: VecFn,
        rotation_fn: Callable[[float], np.ndarray],
        name: str = "frame",
        co_rotating_with: str | None = None,
    ) -> None:
        self._origin_fn = origin_fn
        self._rotation_fn = rotation_fn
        self.name = name
        self.co_rotating_with = co_rotating_with

    def origin(self, t: float) -> np.ndarray:
        return _vec(self._origin_fn, t)

    def rotation(self, t: float) -> np.ndarray:
        r = np.asarray(self._rotation_fn(float(t)), dtype=np.float64)
        if r.shape != (3, 3):
            raise ValueError(f"rotation callable must return shape (3, 3), got {r.shape}")
        return r

    def to_inertial(self, points: np.ndarray, t: float) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        return self.origin(t) + p @ self.rotation(t).T

    def to_frame(self, points: np.ndarray, t: float) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        return (p - self.origin(t)) @ self.rotation(t)


def inertial_frame() -> Frame:
    return Frame(lambda t: np.zeros(3), lambda t: np.eye(3), name="inertial")


def translated_frame(origin_fn: VecFn, name: str) -> Frame:
    """A frame that follows an origin (SSB, heliocentric, planetocentric)
    without rotating."""
    return Frame(origin_fn, lambda t: np.eye(3), name=name)


def co_rotating_frame(
    primary_fn: VecFn,
    secondary_fn: VecFn,
    name: str = "synodic",
    secondary_name: str | None = None,
    dt: float = 1e-3,
    *,
    primary_name: str | None = None,
    origin_mode: str = "primary",
    mass_ratio: float = 0.0,
) -> Frame:
    """Synodic frame: x-axis from primary toward secondary, z-axis along orbital angular momentum.

    ``secondary_name`` is the badge target (for a Sun-Earth synodic frame,
    ``secondary_name="earth"`` produces ``"FRAME: EARTH CO-ROTATING"``).
    ``primary_name`` is accepted as a backward-compatible alias when
    ``secondary_name`` is omitted. ``origin_mode`` selects ``"primary"``,
    ``"secondary"``, or ``"barycenter"`` (with ``mass_ratio = m2 / (m1 + m2)``).
    """
    badge_body = secondary_name if secondary_name is not None else primary_name
    if badge_body is None or not str(badge_body).strip():
        raise ValueError("co_rotating_frame requires secondary_name (or primary_name alias)")
    if origin_mode not in ("primary", "secondary", "barycenter"):
        raise ValueError(f"Unsupported origin_mode {origin_mode!r}")

    def origin_fn(t: float) -> np.ndarray:
        if origin_mode == "secondary":
            return _vec(secondary_fn, t)
        if origin_mode == "barycenter":
            mu = float(mass_ratio)
            return (1.0 - mu) * _vec(primary_fn, t) + mu * _vec(secondary_fn, t)
        return _vec(primary_fn, t)

    def rotation(t: float) -> np.ndarray:
        rel = _vec(secondary_fn, t) - _vec(primary_fn, t)
        rel_next = _vec(secondary_fn, t + dt) - _vec(primary_fn, t + dt)
        rel_prev = _vec(secondary_fn, t - dt) - _vec(primary_fn, t - dt)
        vel = (rel_next - rel_prev) / (2.0 * dt)
        x = rel / np.linalg.norm(rel)
        h = np.cross(rel, vel)
        hn = np.linalg.norm(h)
        if hn < 1e-12:
            raise ValueError("co-rotating frame undefined for radial motion (zero angular momentum)")
        z = h / hn
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    return Frame(origin_fn, rotation, name=name, co_rotating_with=str(badge_body))


def _corotating_basis_sequence(
    r_primary: np.ndarray,
    r_secondary: np.ndarray,
    v_primary: np.ndarray,
    v_secondary: np.ndarray,
) -> np.ndarray:
    """Compute per-frame (N, 3, 3) co-rotating basis matrices from pair states."""
    rp = np.asarray(r_primary, dtype=np.float64)
    rs = np.asarray(r_secondary, dtype=np.float64)
    vp = np.asarray(v_primary, dtype=np.float64)
    vs = np.asarray(v_secondary, dtype=np.float64)
    n_frames = len(rp)
    rots = np.zeros((n_frames, 3, 3), dtype=np.float64)
    for f_idx in range(n_frames):
        rel = rs[f_idx] - rp[f_idx]
        rn = float(np.linalg.norm(rel))
        if rn < 1e-12:
            rots[f_idx] = np.eye(3, dtype=np.float64)
            continue
        x = rel / rn
        vel = vs[f_idx] - vp[f_idx]
        h = np.cross(rel, vel)
        hn = float(np.linalg.norm(h))
        if hn < 1e-12:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(x, fallback))) > 0.99:
                fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            z = fallback - float(np.dot(fallback, x)) * x
            z /= float(np.linalg.norm(z))
        else:
            z = h / hn
        y = np.cross(z, x)
        rots[f_idx] = np.column_stack([x, y, z])
    return rots


def blend_inertial_to_corotating(
    pos_in: np.ndarray,
    r_primary: np.ndarray,
    r_secondary: np.ndarray,
    v_primary: np.ndarray,
    v_secondary: np.ndarray,
    t_sec: np.ndarray,
    blend_start_sec: float = 0.0,
    blend_end_sec: float = 0.0,
    origin_mode: str = "primary",
    scale_positions: bool = False,
    origin_primary: np.ndarray | None = None,
    origin_secondary: np.ndarray | None = None,
    mass_primary: float = 1.0,
    mass_secondary: float = 0.0,
) -> dict[str, np.ndarray]:
    """Transform inertial scene positions into a co-rotating synodic frame with C2 quintic blend."""
    if origin_mode not in ("primary", "secondary", "barycenter"):
        raise ValueError(f"Unsupported origin_mode {origin_mode!r}")

    _ = scale_positions
    pts = np.asarray(pos_in, dtype=np.float64)
    t_arr = np.asarray(t_sec, dtype=np.float64)
    n_frames = len(t_arr)
    if pts.shape[0] != n_frames:
        raise ValueError(f"pos_in frame count {pts.shape[0]} does not match t_sec {n_frames}")

    r_co = _corotating_basis_sequence(r_primary, r_secondary, v_primary, v_secondary)
    op = np.asarray(origin_primary if origin_primary is not None else r_primary, dtype=np.float64)
    os_ = np.asarray(origin_secondary if origin_secondary is not None else r_secondary, dtype=np.float64)
    if origin_mode == "primary":
        origin_co = op
    elif origin_mode == "secondary":
        origin_co = os_
    else:
        m_tot = float(mass_primary) + float(mass_secondary)
        w_s = (float(mass_secondary) / m_tot) if m_tot > 0.0 else 0.5
        origin_co = (1.0 - w_s) * op + w_s * os_

    q_ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    blend_w = np.zeros(n_frames, dtype=np.float64)
    r_all = np.zeros((n_frames, 3, 3), dtype=np.float64)
    o_all = np.zeros((n_frames, 3), dtype=np.float64)

    has_window = float(blend_end_sec) > float(blend_start_sec)
    for f_idx in range(n_frames):
        t_val = float(t_arr[f_idx])
        if has_window:
            u = _quintic((t_val - float(blend_start_sec)) / (float(blend_end_sec) - float(blend_start_sec)))
        else:
            u = 1.0 if t_val >= float(blend_start_sec) - 1e-12 else 0.0
        blend_w[f_idx] = u
        o_all[f_idx] = u * origin_co[f_idx]
        if u <= 0.0:
            r_all[f_idx] = np.eye(3, dtype=np.float64)
        elif u >= 1.0:
            r_all[f_idx] = r_co[f_idx]
        else:
            q_target = _quat_from_matrix(r_co[f_idx])
            r_all[f_idx] = _matrix_from_quat(_slerp(q_ident, q_target, u))

    pos_out = np.zeros_like(pts, dtype=np.float64)
    if pts.ndim == 2:
        for f_idx in range(n_frames):
            pos_out[f_idx] = (pts[f_idx] - o_all[f_idx]) @ r_all[f_idx]
    elif pts.ndim == 3:
        for f_idx in range(n_frames):
            pos_out[f_idx] = (pts[f_idx] - o_all[f_idx][None, :]) @ r_all[f_idx]
    else:
        raise ValueError(f"Expected 2D or 3D pos_in array, got shape {pts.shape}")

    return {
        "pos_out": pos_out,
        "blend": blend_w,
        "rotations": r_all,
        "origins": o_all,
    }


def transform_vectors_with_rotations(dirs_in: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Rotate (N, 3) direction vectors into the target frame without origin translation."""
    dirs = np.asarray(dirs_in, dtype=np.float64)
    rots = np.asarray(rotations, dtype=np.float64)
    out = np.zeros_like(dirs, dtype=np.float64)
    for f_idx in range(len(dirs)):
        out[f_idx] = dirs[f_idx] @ rots[f_idx]
    return out


def blended_frame(a: Frame, b: Frame, blend_start: float, blend_end: float, name: str = "blend") -> Frame:
    """Frame that equals a before blend_start and b after blend_end, with a
    C2 quintic blend of origins and slerp of orientations in between."""
    if not blend_end > blend_start:
        raise ValueError("blend_end must be after blend_start")

    def origin(t: float) -> np.ndarray:
        u = _quintic((float(t) - blend_start) / (blend_end - blend_start))
        return (1.0 - u) * a.origin(t) + u * b.origin(t)

    def rotation(t: float) -> np.ndarray:
        u = _quintic((float(t) - blend_start) / (blend_end - blend_start))
        if u <= 0.0:
            return a.rotation(t)
        if u >= 1.0:
            return b.rotation(t)
        q = _slerp(_quat_from_matrix(a.rotation(t)), _quat_from_matrix(b.rotation(t)), u)
        return _matrix_from_quat(q)

    co = b.co_rotating_with if float(blend_end) > float(blend_start) else a.co_rotating_with
    return Frame(origin, rotation, name=name, co_rotating_with=co)


def badge_text(frame: Frame) -> str | None:
    """On-screen frame label required by decision 2B, or None.

    Only a co-rotating frame needs a badge: inertial and translated
    views show true inertial paths and need no label.
    """
    if frame.co_rotating_with:
        return f"FRAME: {frame.co_rotating_with.upper()} CO-ROTATING"
    return None
