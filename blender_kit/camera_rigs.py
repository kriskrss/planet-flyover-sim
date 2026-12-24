"""Continuous one-shot camera spline rig with smooth target tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:
    bpy = None  # type: ignore[assignment]
    Matrix = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CameraWaypoint:
    """One spherical waypoint along the continuous camera path."""

    t_sec: float
    dist: float
    elev_deg: float
    azim_deg: float
    target: str
    screen_uv: tuple[float, float] = (0.5, 0.5)
    # Render polish: per-waypoint animated FOV / authored roll.
    fov_x_deg: float | None = None
    roll_deg: float = 0.0
    cut: bool = False


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Fritsch-Carlson monotone piecewise cubic Hermite slopes."""
    n = len(x)
    d = np.zeros(n, dtype=np.float64)
    if n < 2:
        return d
    h = np.diff(x)
    # A repeated time is a hard cut: each shot is its own spline.
    cuts = np.where(h == 0.0)[0] + 1
    if len(cuts):
        return np.concatenate([_pchip_slopes(xs, ys) for xs, ys in zip(
            np.split(x, cuts), np.split(y, cuts))])
    delta = np.diff(y) / np.maximum(h, 1e-12)
    if n == 2:
        d[:] = delta[0]
        return d

    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] <= 0.0:
            d[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    d[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / max(h[0] + h[1], 1e-12)
    if d[0] * delta[0] <= 0.0:
        d[0] = 0.0
    elif abs(d[0]) > 3.0 * abs(delta[0]):
        d[0] = 3.0 * delta[0]

    d[-1] = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / max(h[-1] + h[-2], 1e-12)
    if d[-1] * delta[-1] <= 0.0:
        d[-1] = 0.0
    elif abs(d[-1]) > 3.0 * abs(delta[-1]):
        d[-1] = 3.0 * delta[-1]
    return d


def _eval_pchip(x: np.ndarray, y: np.ndarray, slopes: np.ndarray, t: float) -> float:
    """Evaluate a 1D PCHIP spline at scalar t (clamped at endpoints)."""
    if t <= x[0]:
        return float(y[0])
    if t >= x[-1]:
        return float(y[-1])
    idx = int(np.searchsorted(x, t, side="right")) - 1
    idx = max(0, min(len(x) - 2, idx))
    h = float(x[idx + 1] - x[idx])
    if h <= 1e-12:
        return float(y[idx])
    u = (t - float(x[idx])) / h
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return float(
        h00 * y[idx] + h10 * h * slopes[idx] + h01 * y[idx + 1] + h11 * h * slopes[idx + 1]
    )


def _quintic_smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def compute_fov_xy(
    lens_mm: float = 30.0,
    sensor_width_mm: float = 36.0,
    width: int = 1080,
    height: int = 1920,
    sensor_fit: str = "HORIZONTAL",
    fov_x_deg: float | None = None,
) -> tuple[float, float]:
    """Compute exact (fov_x_rad, fov_y_rad) matching Blender's camera sensor fit."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    fit = str(sensor_fit).upper()
    if fov_x_deg is not None:
        fov_x = math.radians(float(fov_x_deg))
        tan_hx = math.tan(fov_x * 0.5)
        tan_hy = tan_hx * (h / w)
        return fov_x, 2.0 * math.atan(tan_hy)

    half_sensor = 0.5 * float(sensor_width_mm)
    f_mm = max(1e-3, float(lens_mm))
    if fit == "HORIZONTAL" or (fit == "AUTO" and w >= h):
        tan_hx = half_sensor / f_mm
        tan_hy = tan_hx * (h / w)
    else:
        tan_hy = half_sensor / f_mm
        tan_hx = tan_hy * (w / h)
    return 2.0 * math.atan(tan_hx), 2.0 * math.atan(tan_hy)


def resolve_effective_lens_mm(
    lens_mm: float,
    sensor_fit: str,
    fov_x_deg: float | None,
    width: int,
    height: int,
    lens_explicit: bool = False,
) -> float:
    """Resolve the lens that preserves authored framing under a sensor-fit lock.

    Brief 45 v1 cameras ran lens_mm = 30.0 with Blender's default AUTO fit on
    1080x1920 portrait frames: AUTO fits the 36 mm sensor to the tall axis, so
    tan(fov_x / 2) = 0.3375 and fov_x = 37.30 deg. Locking
    sensor_fit = "HORIZONTAL" at the same 30 mm would set tan(fov_x / 2) =
    0.6000 (fov_x = 61.93 deg) and shrink every subject by 1.78x on re-render.
    Unless the spec set fov_x_deg or lens_mm explicitly, scale the lens by
    height / width on portrait frames so the horizontal FOV is preserved
    (30.0 * 1920 / 1080 = 53.333 for the v1 portrait specs).
    """
    if fov_x_deg is not None or lens_explicit:
        return float(lens_mm)
    if str(sensor_fit).upper() == "HORIZONTAL" and int(height) > int(width):
        return float(lens_mm) * float(height) / float(width)
    return float(lens_mm)


def camera_settings_from_manifest(
    manifest: Mapping[str, Any] | None,
    fallback_lens_mm: float = 30.0,
) -> dict[str, Any]:
    """Return create_camera kwargs from a frame manifest's camera block.

    Manifests baked after the Fix 6 wiring carry the resolved camera settings
    (sensor_fit, fov_x_deg, effective lens_mm). Legacy Brief 45 manifests have
    no camera block: fall back to the exact v1 render behaviour (Blender AUTO
    fit at the CLI lens, 30 mm by default).
    """
    cam = (manifest or {}).get("camera") or {}
    if cam:
        return {
            "sensor_fit": str(cam.get("sensor_fit", "HORIZONTAL")),
            "fov_x_deg": cam.get("fov_x_deg"),
            "lens_mm": float(cam.get("lens_mm", fallback_lens_mm)),
        }
    return {"sensor_fit": "AUTO", "fov_x_deg": None, "lens_mm": float(fallback_lens_mm)}


def spherical_camera_basis(
    elev_deg: float,
    azim_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return singularity-free orthonormal right-handed (x_right, y_up, z_back) camera axes."""
    el = math.radians(float(elev_deg))
    az = math.radians(float(azim_deg))
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    z_back = np.array([ce * ca, ce * sa, se], dtype=np.float64)
    x_right = np.array([-sa, ca, 0.0], dtype=np.float64)
    y_up = np.array([-se * ca, -se * sa, ce], dtype=np.float64)
    return x_right, y_up, z_back


def parallel_transport_up(
    prev_forward: np.ndarray,
    cur_forward: np.ndarray,
    prev_up: np.ndarray,
) -> np.ndarray:
    """Transport prev_up along the minimal rotation from prev_forward to cur_forward."""
    f0 = np.asarray(prev_forward, dtype=np.float64)
    f1 = np.asarray(cur_forward, dtype=np.float64)
    u0 = np.asarray(prev_up, dtype=np.float64)
    f0 /= max(float(np.linalg.norm(f0)), 1e-12)
    f1 /= max(float(np.linalg.norm(f1)), 1e-12)
    u0 /= max(float(np.linalg.norm(u0)), 1e-12)

    dot = max(-1.0, min(1.0, float(np.dot(f0, f1))))
    axis = np.cross(f0, f1)
    sin_a = float(np.linalg.norm(axis))
    if sin_a > 1e-9:
        k = axis / sin_a
        # Rodrigues' rotation formula
        u1 = u0 * dot + np.cross(k, u0) * sin_a + k * float(np.dot(k, u0)) * (1.0 - dot)
    elif dot < -0.999999:
        # 180-degree flip: reflect through plane orthogonal to prev_up
        u1 = -u0
    else:
        u1 = u0

    # Gram-Schmidt orthogonalize against cur_forward
    u1 = u1 - float(np.dot(u1, f1)) * f1
    n_u1 = float(np.linalg.norm(u1))
    if n_u1 < 1e-9:
        ref = np.array([0.0, 0.0, 1.0]) if abs(f1[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u1 = ref - float(np.dot(ref, f1)) * f1
        n_u1 = max(float(np.linalg.norm(u1)), 1e-12)
    return u1 / n_u1


def basis_to_quaternion_wxyz(
    x_right: np.ndarray,
    y_up: np.ndarray,
    z_back: np.ndarray,
) -> tuple[float, float, float, float]:
    """Convert orthonormal camera basis columns [x_right, y_up, z_back] to (w, x, y, z)."""
    m00, m01, m02 = float(x_right[0]), float(y_up[0]), float(z_back[0])
    m10, m11, m12 = float(x_right[1]), float(y_up[1]), float(z_back[1])
    m20, m21, m22 = float(x_right[2]), float(y_up[2]), float(z_back[2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        return ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    if m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        return ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
    return ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)


def project_points_numpy(
    points_xyz: np.ndarray,
    cam_pos: np.ndarray,
    x_right: np.ndarray,
    y_up: np.ndarray,
    z_back: np.ndarray,
    fov_x_rad: float,
    fov_y_rad: float,
    width: int = 1080,
    height: int = 1920,
) -> dict[str, np.ndarray]:
    """Vectorized pure-NumPy 3D-to-2D projection matching Blender world_to_camera_view."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    rel = pts - np.asarray(cam_pos, dtype=np.float64)[None, :]
    cx = rel @ x_right
    cy = rel @ y_up
    z_cam = -(rel @ z_back)

    tan_hx = math.tan(float(fov_x_rad) * 0.5)
    tan_hy = math.tan(float(fov_y_rad) * 0.5)
    safe_z = np.where(np.abs(z_cam) > 1e-9, z_cam, 1e-9)
    ndc_x = cx / (safe_z * tan_hx)
    ndc_y = cy / (safe_z * tan_hy)
    u = (0.5 + 0.5 * ndc_x) * float(width)
    v = (0.5 - 0.5 * ndc_y) * float(height)
    in_frame = (z_cam > 0.0) & (u >= 0.0) & (u <= float(width)) & (v >= 0.0) & (v <= float(height))
    return {"u": u, "v": v, "z_cam": z_cam, "in_frame": in_frame}


class ContinuousOrbitRig:
    """C1 continuous spherical camera rig with log-distance, framing offset, and parallel transport."""

    def __init__(
        self,
        waypoints: list[CameraWaypoint | Mapping[str, Any]],
        dist_interp: str = "linear",
        sensor_fit: str = "HORIZONTAL",
        fov_x_deg: float | None = None,
        lens_mm: float = 30.0,
        width: int = 1080,
        height: int = 1920,
        lens_explicit: bool = False,
    ) -> None:
        if len(waypoints) < 2:
            raise ValueError("ContinuousOrbitRig requires at least 2 waypoints")
        if dist_interp not in ("linear", "log"):
            raise ValueError(f"Unsupported dist_interp '{dist_interp}' (expected 'linear' or 'log')")
        parsed = [
            wp
            if isinstance(wp, CameraWaypoint)
            else CameraWaypoint(
                t_sec=float(wp["t_sec"]),
                dist=float(wp["dist"]),
                elev_deg=float(wp["elev_deg"]),
                azim_deg=float(wp["azim_deg"]),
                target=str(wp["target"]),
                screen_uv=tuple(float(c) for c in wp.get("screen_uv", (0.5, 0.5))),  # type: ignore[arg-type]
                fov_x_deg=(float(wp["fov_x_deg"]) if wp.get("fov_x_deg") is not None else None),
                roll_deg=float(wp.get("roll_deg") or 0.0),
                cut=bool(wp.get("cut", False)),
            )
            for wp in waypoints
        ]
        for idx in range(len(parsed) - 1):
            if parsed[idx + 1].t_sec == parsed[idx].t_sec and parsed[idx + 1].cut:
                continue
            if parsed[idx + 1].t_sec <= parsed[idx].t_sec:
                raise ValueError("Camera waypoints must have strictly ascending t_sec")

        self.waypoints = parsed
        self.dist_interp = str(dist_interp)
        self.sensor_fit = str(sensor_fit)
        self.fov_x_deg = fov_x_deg
        # Fix 5: a HORIZONTAL fit lock on portrait frames must not widen the
        # authored horizontal FOV; resolve the effective lens (53.333 mm for
        # untouched v1 portrait specs) unless the spec set the lens itself.
        self.lens_mm = resolve_effective_lens_mm(
            float(lens_mm),
            self.sensor_fit,
            fov_x_deg,
            int(width),
            int(height),
            lens_explicit=bool(lens_explicit),
        )
        self.width = int(width)
        self.height = int(height)
        self._fov_x_rad, self._fov_y_rad = compute_fov_xy(
            lens_mm=self.lens_mm,
            width=self.width,
            height=self.height,
            sensor_fit=self.sensor_fit,
            fov_x_deg=self.fov_x_deg,
        )

        self._t = np.array([wp.t_sec for wp in parsed], dtype=np.float64)
        self._dist = np.array([wp.dist for wp in parsed], dtype=np.float64)
        self._log_dist = np.log(np.maximum(self._dist, 1e-6))
        self._elev = np.array([wp.elev_deg for wp in parsed], dtype=np.float64)
        # Unwrap azimuth degrees to avoid 360-degree jumps.
        azim_rad = np.unwrap(np.radians([wp.azim_deg for wp in parsed]))
        self._azim = np.degrees(azim_rad)
        self._suv_u = np.array([wp.screen_uv[0] for wp in parsed], dtype=np.float64)
        self._suv_v = np.array([wp.screen_uv[1] for wp in parsed], dtype=np.float64)

        self._d_dist = _pchip_slopes(self._t, self._dist)
        self._d_log_dist = _pchip_slopes(self._t, self._log_dist)
        self._d_elev = _pchip_slopes(self._t, self._elev)
        self._d_azim = _pchip_slopes(self._t, self._azim)
        self._d_suv_u = _pchip_slopes(self._t, self._suv_u)
        self._d_suv_v = _pchip_slopes(self._t, self._suv_v)
        # Animated FOV interpolates in log-tan space (equal apparent
        # zoom per second); absent waypoint FOVs fall back to the
        # static rig FOV, so legacy rigs are unchanged.
        _static_fov = math.degrees(self._fov_x_rad)
        self._log_tan_fov = np.log(np.tan(np.radians(
            [wp.fov_x_deg if wp.fov_x_deg is not None else _static_fov
             for wp in parsed]) * 0.5))
        self._d_log_tan_fov = _pchip_slopes(self._t, self._log_tan_fov)
        self._roll = np.array([wp.roll_deg for wp in parsed], dtype=np.float64)
        self._d_roll = _pchip_slopes(self._t, self._roll)
        self.has_animated_fov = any(wp.fov_x_deg is not None for wp in parsed)
        self.has_authored_roll = any(abs(wp.roll_deg) > 1e-9 for wp in parsed)

    @classmethod
    def from_spec_keyframes(
        cls,
        keyframes: list[Any],
        dist_interp: str = "linear",
        sensor_fit: str = "HORIZONTAL",
        fov_x_deg: float | None = None,
        lens_mm: float = 30.0,
        width: int = 1080,
        height: int = 1920,
        lens_explicit: bool = False,
    ) -> ContinuousOrbitRig:
        """Build a rig directly from FilmSpec.camera.keyframes."""
        wps = []
        for kf in keyframes:
            if isinstance(kf, Mapping):
                wps.append(kf)
            else:
                wps.append(
                    CameraWaypoint(
                        t_sec=float(kf.t_sec),
                        dist=float(kf.dist),
                        elev_deg=float(kf.elev_deg),
                        azim_deg=float(kf.azim_deg),
                        target=str(kf.target),
                        screen_uv=tuple(float(c) for c in getattr(kf, "screen_uv", (0.5, 0.5))),  # type: ignore[arg-type]
                        fov_x_deg=getattr(kf, "fov_x_deg", None),
                        roll_deg=float(getattr(kf, "roll_deg", 0.0) or 0.0),
                        cut=bool(getattr(kf, "cut", False)),
                    )
                )
        return cls(
            wps,
            dist_interp=dist_interp,
            sensor_fit=sensor_fit,
            fov_x_deg=fov_x_deg,
            lens_mm=lens_mm,
            width=width,
            height=height,
            lens_explicit=lens_explicit,
        )

    @classmethod
    def from_spec_camera(
        cls,
        camera_spec: Any,
        width: int = 1080,
        height: int = 1920,
    ) -> ContinuousOrbitRig:
        """Build a rig directly from FilmSpec.camera including v2 projection options."""
        return cls.from_spec_keyframes(
            list(camera_spec.keyframes),
            dist_interp=str(getattr(camera_spec, "dist_interp", "linear")),
            sensor_fit=str(getattr(camera_spec, "sensor_fit", "HORIZONTAL")),
            fov_x_deg=getattr(camera_spec, "fov_x_deg", None),
            lens_mm=float(getattr(camera_spec, "lens_mm", 30.0)),
            width=width,
            height=height,
            lens_explicit="lens_mm" in getattr(camera_spec, "model_fields_set", set()),
        )

    def evaluate_spherical(self, t_sec: float) -> tuple[float, float, float]:
        """Return interpolated (dist, elev_deg, azim_deg) at t_sec."""
        t = float(t_sec)
        if self.dist_interp == "log":
            dist = math.exp(_eval_pchip(self._t, self._log_dist, self._d_log_dist, t))
        else:
            dist = _eval_pchip(self._t, self._dist, self._d_dist, t)
        elev = _eval_pchip(self._t, self._elev, self._d_elev, t)
        azim = _eval_pchip(self._t, self._azim, self._d_azim, t)
        return max(0.05, dist), elev, azim

    def evaluate_fov_x_deg(self, t_sec: float) -> float:
        """Animated horizontal FOV at t_sec (static FOV if unauthored)."""
        tan_h = math.exp(_eval_pchip(
            self._t, self._log_tan_fov, self._d_log_tan_fov, float(t_sec)))
        return math.degrees(2.0 * math.atan(tan_h))

    def evaluate_roll_deg(self, t_sec: float) -> float:
        """Authored roll at t_sec, degrees about the view axis."""
        return _eval_pchip(self._t, self._roll, self._d_roll, float(t_sec))

    def evaluate_screen_uv(self, t_sec: float) -> tuple[float, float]:
        """Return interpolated screen_uv (u, v) framing target at t_sec."""
        t = float(t_sec)
        u_s = _eval_pchip(self._t, self._suv_u, self._d_suv_u, t)
        v_s = _eval_pchip(self._t, self._suv_v, self._d_suv_v, t)
        return (u_s, v_s)

    def evaluate_target(
        self,
        t_sec: float,
        target_lookup: Mapping[str, np.ndarray | tuple[float, float, float]]
        | Callable[[str, float], np.ndarray | tuple[float, float, float]],
    ) -> np.ndarray:
        """Return smoothly blended 3D target point at t_sec."""
        def _resolve(name: str) -> np.ndarray:
            if callable(target_lookup):
                return np.asarray(target_lookup(name, t_sec), dtype=np.float64)
            return np.asarray(target_lookup[name], dtype=np.float64)

        t = float(t_sec)
        if t <= self._t[0]:
            return _resolve(self.waypoints[0].target)
        if t >= self._t[-1]:
            return _resolve(self.waypoints[-1].target)

        idx = int(np.searchsorted(self._t, t, side="right")) - 1
        idx = max(0, min(len(self.waypoints) - 2, idx))
        wp0 = self.waypoints[idx]
        wp1 = self.waypoints[idx + 1]
        if wp0.target == wp1.target:
            return _resolve(wp0.target)

        u = (t - wp0.t_sec) / max(wp1.t_sec - wp0.t_sec, 1e-12)
        w = _quintic_smoothstep(u)
        return (1.0 - w) * _resolve(wp0.target) + w * _resolve(wp1.target)

    def evaluate_full(
        self,
        t_sec: float,
        target_lookup: Mapping[str, np.ndarray | tuple[float, float, float]]
        | Callable[[str, float], np.ndarray | tuple[float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (cam_pos, aim_target, x_right, y_up, z_back) in world coordinates."""
        dist, elev_deg, azim_deg = self.evaluate_spherical(t_sec)
        target_pos = self.evaluate_target(t_sec, target_lookup)
        x_right, y_up, z_back = spherical_camera_basis(elev_deg, azim_deg)
        roll = math.radians(self.evaluate_roll_deg(t_sec))
        if abs(roll) > 1e-12:
            cos_r, sin_r = math.cos(roll), math.sin(roll)
            x_right, y_up = (x_right * cos_r + y_up * sin_r,
                             y_up * cos_r - x_right * sin_r)
        offset = dist * z_back

        u_s, v_s = self.evaluate_screen_uv(t_sec)
        if abs(u_s - 0.5) > 1e-9 or abs(v_s - 0.5) > 1e-9:
            # Shift aim point opposite to desired screen offset so tracked subject lands at (u_s, v_s).
            half_w = dist * math.tan(math.radians(self.evaluate_fov_x_deg(t_sec)) * 0.5)
            half_h = half_w * self.height / self.width
            shift = (0.5 - u_s) * 2.0 * half_w * x_right + (v_s - 0.5) * 2.0 * half_h * y_up
            aim_target = target_pos + shift
        else:
            aim_target = target_pos
        return aim_target + offset, aim_target, x_right, y_up, z_back

    def evaluate(
        self,
        t_sec: float,
        target_lookup: Mapping[str, np.ndarray | tuple[float, float, float]]
        | Callable[[str, float], np.ndarray | tuple[float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (camera_pos_xyz, aim_target_xyz) in Blender world coordinates."""
        cam_pos, aim_target, _xr, _yu, _zb = self.evaluate_full(t_sec, target_lookup)
        return cam_pos, aim_target

    def evaluate_sequence(
        self,
        t_vals: Any,
        target_lookup: Mapping[str, np.ndarray | tuple[float, float, float]]
        | Callable[[str, float], np.ndarray | tuple[float, float, float]],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Evaluate poses frame by frame with world-up +Z basis and polar-cap transport.

        When ``|elev_deg| <= 80 deg``, the unrolled reference basis is the
        world-up ``+Z`` spherical basis (preventing holonomy Dutch-roll on
        ordinary orbits). Near polar caps (``80 deg < |elev_deg| < 88 deg``),
        the unrolled reference smoothly blends via quintic smoothstep into
        parallel transport of the previous unrolled up vector, reaching pure
        parallel transport for ``|elev_deg| >= 88 deg`` so over-the-pole
        crossings stay continuous with no 180 deg flip.

        Authored ``roll_deg`` is applied on every frame on top of the unrolled
        reference basis, and ``screen_uv`` aim offsets use per-frame animated
        ``evaluate_fov_x_deg(t_f)`` in both the main walk and the closed-loop
        holonomy correction pass.
        """
        polar_blend_start_deg = 80.0
        polar_blend_end_deg = 88.0

        def _rot_plane(
            xr: np.ndarray, yu: np.ndarray, angle_rad: float
        ) -> tuple[np.ndarray, np.ndarray]:
            cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
            return xr * cos_a + yu * sin_a, yu * cos_a - xr * sin_a

        def _shift_aim(
            t_f: float,
            dist: float,
            target_pos: np.ndarray,
            xr: np.ndarray,
            yu: np.ndarray,
            zb: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            u_s, v_s = self.evaluate_screen_uv(t_f)
            if abs(u_s - 0.5) > 1e-9 or abs(v_s - 0.5) > 1e-9:
                half_w = dist * math.tan(math.radians(self.evaluate_fov_x_deg(t_f)) * 0.5)
                half_h = half_w * self.height / self.width
                shift = (0.5 - u_s) * 2.0 * half_w * xr + (v_s - 0.5) * 2.0 * half_h * yu
                aim = target_pos + shift
            else:
                aim = target_pos
            return aim + dist * zb, aim

        t_list = [float(t) for t in t_vals]
        t_end = float(self._t[-1]) if len(self._t) else None
        closed = False
        if t_list and t_end is not None and t_end >= t_list[-1] - 1e-9:
            d0, e0, a0 = self.evaluate_spherical(t_list[0])
            d1, e1, a1 = self.evaluate_spherical(t_end)
            uv0 = self.evaluate_screen_uv(t_list[0])
            uv1 = self.evaluate_screen_uv(t_end)
            r0 = self.evaluate_roll_deg(t_list[0])
            r1 = self.evaluate_roll_deg(t_end)
            az_diff = abs((a1 - a0 + 180.0) % 360.0 - 180.0)
            closed = (
                abs(d1 / d0 - 1.0) < 1e-6
                and abs(e1 - e0) < 1e-6
                and az_diff < 1e-6
                and abs(uv1[0] - uv0[0]) < 1e-9
                and abs(uv1[1] - uv0[1]) < 1e-9
                and abs(r1 - r0) < 1e-6
                and self.waypoints[0].target == self.waypoints[-1].target
            )
        walk = t_list + [t_end] if closed and t_end > t_list[-1] + 1e-9 else t_list
        out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        prev_fwd: np.ndarray | None = None
        prev_ref_up: np.ndarray | None = None
        for t in walk:
            t_f = float(t)
            dist, elev_deg, azim_deg = self.evaluate_spherical(t_f)
            target_pos = self.evaluate_target(t_f, target_lookup)
            x_world, y_world, z_back = spherical_camera_basis(elev_deg, azim_deg)
            fwd = -z_back

            if prev_fwd is None or prev_ref_up is None:
                x_ref, y_ref = x_world, y_world
            else:
                abs_el = abs(float(elev_deg))
                if abs_el <= polar_blend_start_deg:
                    x_ref, y_ref = x_world, y_world
                else:
                    y_pt = parallel_transport_up(prev_fwd, fwd, prev_ref_up)
                    if abs_el >= polar_blend_end_deg:
                        x_t = np.cross(y_pt, z_back)
                        n_x = float(np.linalg.norm(x_t))
                        if n_x > 1e-9:
                            x_ref = x_t / n_x
                            y_ref = np.cross(z_back, x_ref)
                        else:
                            x_ref, y_ref = x_world, y_world
                    else:
                        w_polar = _quintic_smoothstep(
                            (abs_el - polar_blend_start_deg)
                            / (polar_blend_end_deg - polar_blend_start_deg)
                        )
                        delta = math.atan2(
                            float(np.dot(np.cross(y_world, y_pt), z_back)),
                            float(np.dot(y_world, y_pt)),
                        )
                        x_ref, y_ref = _rot_plane(x_world, y_world, w_polar * delta)
                        n_x = float(np.linalg.norm(x_ref))
                        if n_x > 1e-9:
                            x_ref = x_ref / n_x
                            y_ref = np.cross(z_back, x_ref)

            prev_fwd, prev_ref_up = fwd, y_ref

            roll_rad = math.radians(self.evaluate_roll_deg(t_f))
            if abs(roll_rad) > 1e-12:
                x_right, y_up = _rot_plane(x_ref, y_ref, roll_rad)
            else:
                x_right, y_up = x_ref, y_ref

            cam_pos, aim_target = _shift_aim(t_f, dist, target_pos, x_right, y_up, z_back)
            out.append((cam_pos, aim_target, x_right, y_up, z_back))

        if closed and len(out) >= 2:
            y_start = out[0][3]
            y_end = out[-1][3]
            z_end = out[-1][4]
            holonomy = math.atan2(
                float(np.dot(np.cross(y_start, y_end), z_end)),
                float(np.dot(y_start, y_end)),
            )
            if abs(holonomy) > 1e-12:
                t0 = walk[0]
                span = max(float(t_end) - t0, 1e-12)
                corrected = []
                for t_f, (cam_pos, aim_target, x_right, y_up, z_back) in zip(walk, out):
                    angle = -holonomy * (t_f - t0) / span
                    x_c, y_c = _rot_plane(x_right, y_up, angle)
                    dist, _el, _az = self.evaluate_spherical(t_f)
                    target_pos = self.evaluate_target(t_f, target_lookup)
                    cam_pos, aim_target = _shift_aim(t_f, dist, target_pos, x_c, y_c, z_back)
                    corrected.append((cam_pos, aim_target, x_c, y_c, z_back))
                out = corrected
            out = out[: len(t_list)]
        return out


def create_camera(
    scene: Any,
    name: str = "SimCamera",
    lens_mm: float = 50.0,
    clip_start: float = 0.05,
    clip_end: float = 2500.0,
    sensor_fit: str = "HORIZONTAL",
    fov_x_deg: float | None = None,
) -> Any:
    """Create and activate a perspective camera locked to portrait horizontal FOV by default."""
    if bpy is None:
        raise RuntimeError("create_camera must run inside Blender (bpy is unavailable).")
    cam_data = bpy.data.cameras.new(name)
    cam_data.sensor_fit = str(sensor_fit).upper()
    if fov_x_deg is not None:
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.lens = float((cam_data.sensor_width * 0.5) / math.tan(math.radians(float(fov_x_deg)) * 0.5))
    else:
        cam_data.lens = float(lens_mm)
    cam_data.clip_start = float(clip_start)
    cam_data.clip_end = float(clip_end)
    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _deterministic_up(fwd: np.ndarray) -> np.ndarray:
    """Deterministic unit up vector orthogonal to fwd (no history needed)."""
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(fwd[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    up = ref - float(np.dot(ref, fwd)) * fwd
    n = float(np.linalg.norm(up))
    if n < 1e-9:
        ref = np.array([1.0, 0.0, 0.0])
        up = ref - float(np.dot(ref, fwd)) * fwd
        n = max(float(np.linalg.norm(up)), 1e-12)
    return up / n


def _previous_camera_frame(cam_obj: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (prev_forward, prev_up) from the camera's last posed matrix.

    Returns None when this process has never posed the camera (Frame 0 or the
    first frame of a render shard): a freshly created camera's matrix_world is
    the identity, which is NOT a real previous frame, so callers must use the
    deterministic fallback instead of transporting from it.
    """
    try:
        posed = int(cam_obj.get("_pf_pose_count", 0)) > 0
    except Exception:
        posed = False
    if not posed:
        return None
    mw = cam_obj.matrix_world
    prev_y = np.array([mw[0][1], mw[1][1], mw[2][1]], dtype=np.float64)
    prev_z = np.array([-mw[0][2], -mw[1][2], -mw[2][2]], dtype=np.float64)
    return prev_z, prev_y


def _transported_up(cam_obj: Any, fwd: np.ndarray) -> np.ndarray:
    """Up vector for a pole-crossing frame: transport the previous frame's up
    when one exists in this process, else the deterministic orthogonal fallback."""
    prev = _previous_camera_frame(cam_obj)
    if prev is None:
        return _deterministic_up(fwd)
    prev_fwd, prev_up = prev
    return parallel_transport_up(prev_fwd, fwd, prev_up)


def apply_camera_pose(
    cam_obj: Any,
    cam_pos: np.ndarray | tuple[float, float, float],
    target_pos: np.ndarray | tuple[float, float, float],
    up_vec: np.ndarray | tuple[float, float, float] | None = None,
    flush: bool = True,
) -> None:
    """Aim a Blender camera at target_pos from cam_pos using gimbal-safe orientation.

    Orientation is always set as a quaternion built from the camera basis via
    basis_to_quaternion_wxyz (rotation_mode = "QUATERNION"), never through an
    Euler decomposition, so pole crossings cannot flip the roll.
    """
    if bpy is None or Vector is None:
        raise RuntimeError("apply_camera_pose must run inside Blender (bpy is unavailable).")
    pos_vec = Vector((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
    tgt_vec = Vector((float(target_pos[0]), float(target_pos[1]), float(target_pos[2])))
    direction = tgt_vec - pos_vec
    if direction.length < 1e-8:
        raise ValueError("Camera position and target position coincide")
    cam_obj.location = pos_vec

    fwd = np.array([direction.x, direction.y, direction.z], dtype=np.float64)
    fwd /= float(np.linalg.norm(fwd))
    z_back = -fwd

    if up_vec is not None:
        up = np.array([float(up_vec[0]), float(up_vec[1]), float(up_vec[2])], dtype=np.float64)
        up = up - float(np.dot(up, fwd)) * fwd
        u_len = float(np.linalg.norm(up))
        if u_len < 1e-8:
            # Provided up is parallel to the view direction: transport instead.
            up = _transported_up(cam_obj, fwd)
        else:
            up = up / u_len
    elif abs(float(fwd[2])) > 0.996:
        # Near +/-Z pole: transport previous camera up-vector so azimuth never flips.
        up = _transported_up(cam_obj, fwd)
    else:
        # Standard Z-up track orientation: world +Z projected orthogonal to forward
        # (identical rotation to direction.to_track_quat("-Z", "Y")).
        up = np.array([0.0, 0.0, 1.0]) - float(fwd[2]) * fwd
        if float(np.linalg.norm(up)) < 1e-8:
            up = np.array([0.0, 1.0, 0.0]) - float(fwd[1]) * fwd
        up = up / max(float(np.linalg.norm(up)), 1e-12)

    x_right = np.cross(up, z_back)
    x_right /= max(float(np.linalg.norm(x_right)), 1e-12)
    y_up = np.cross(z_back, x_right)

    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = basis_to_quaternion_wxyz(x_right, y_up, z_back)
    # Track target distance for Depth of Field only when DOF was explicitly enabled.
    dof = getattr(getattr(cam_obj, "data", None), "dof", None)
    if dof is not None and bool(getattr(dof, "use_dof", False)):
        dof.focus_distance = float(direction.length)
    try:
        cam_obj["_pf_pose_count"] = int(cam_obj.get("_pf_pose_count", 0)) + 1
    except Exception:
        pass
    if flush:
        bpy.context.view_layer.update()
