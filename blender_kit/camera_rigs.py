"""Continuous one-shot camera spline rig with smooth target tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CameraWaypoint:
    """One spherical waypoint along the continuous camera path."""

    t_sec: float
    dist: float
    elev_deg: float
    azim_deg: float
    target: str


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Fritsch-Carlson monotone piecewise cubic Hermite slopes."""
    n = len(x)
    d = np.zeros(n, dtype=np.float64)
    if n < 2:
        return d
    h = np.diff(x)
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


class ContinuousOrbitRig:
    """C1 continuous spherical camera rig with quintic target blending."""

    def __init__(self, waypoints: list[CameraWaypoint | Mapping[str, Any]]) -> None:
        if len(waypoints) < 2:
            raise ValueError("ContinuousOrbitRig requires at least 2 waypoints")
        parsed = [
            wp
            if isinstance(wp, CameraWaypoint)
            else CameraWaypoint(
                t_sec=float(wp["t_sec"]),
                dist=float(wp["dist"]),
                elev_deg=float(wp["elev_deg"]),
                azim_deg=float(wp["azim_deg"]),
                target=str(wp["target"]),
            )
            for wp in waypoints
        ]
        for idx in range(len(parsed) - 1):
            if parsed[idx + 1].t_sec <= parsed[idx].t_sec:
                raise ValueError("Camera waypoints must have strictly ascending t_sec")

        self.waypoints = parsed
        self._t = np.array([wp.t_sec for wp in parsed], dtype=np.float64)
        self._dist = np.array([wp.dist for wp in parsed], dtype=np.float64)
        self._elev = np.array([wp.elev_deg for wp in parsed], dtype=np.float64)
        # Unwrap azimuth degrees to avoid 360-degree jumps.
        azim_rad = np.unwrap(np.radians([wp.azim_deg for wp in parsed]))
        self._azim = np.degrees(azim_rad)

        self._d_dist = _pchip_slopes(self._t, self._dist)
        self._d_elev = _pchip_slopes(self._t, self._elev)
        self._d_azim = _pchip_slopes(self._t, self._azim)

    @classmethod
    def from_spec_keyframes(cls, keyframes: list[Any]) -> ContinuousOrbitRig:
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
                    )
                )
        return cls(wps)

    def evaluate_spherical(self, t_sec: float) -> tuple[float, float, float]:
        """Return interpolated (dist, elev_deg, azim_deg) at t_sec."""
        dist = _eval_pchip(self._t, self._dist, self._d_dist, float(t_sec))
        elev = _eval_pchip(self._t, self._elev, self._d_elev, float(t_sec))
        azim = _eval_pchip(self._t, self._azim, self._d_azim, float(t_sec))
        return max(0.05, dist), elev, azim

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

    def evaluate(
        self,
        t_sec: float,
        target_lookup: Mapping[str, np.ndarray | tuple[float, float, float]]
        | Callable[[str, float], np.ndarray | tuple[float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (camera_pos_xyz, target_pos_xyz) in Blender world coordinates."""
        dist, elev_deg, azim_deg = self.evaluate_spherical(t_sec)
        target_pos = self.evaluate_target(t_sec, target_lookup)

        el = math.radians(elev_deg)
        az = math.radians(azim_deg)
        offset = np.array(
            [
                dist * math.cos(el) * math.cos(az),
                dist * math.cos(el) * math.sin(az),
                dist * math.sin(el),
            ],
            dtype=np.float64,
        )
        return target_pos + offset, target_pos


def create_camera(
    scene: Any,
    name: str = "SimCamera",
    lens_mm: float = 50.0,
    clip_start: float = 0.05,
    clip_end: float = 2500.0,
) -> Any:
    """Create and activate a perspective camera in the Blender scene."""
    if bpy is None:
        raise RuntimeError("create_camera must run inside Blender (bpy is unavailable).")
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens_mm)
    cam_data.clip_start = float(clip_start)
    cam_data.clip_end = float(clip_end)
    cam_data.sensor_fit = "AUTO"
    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def apply_camera_pose(
    cam_obj: Any,
    cam_pos: np.ndarray | tuple[float, float, float],
    target_pos: np.ndarray | tuple[float, float, float],
) -> None:
    """Aim a Blender camera at target_pos from cam_pos and update the view layer."""
    if bpy is None or Vector is None:
        raise RuntimeError("apply_camera_pose must run inside Blender (bpy is unavailable).")
    pos_vec = Vector((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
    tgt_vec = Vector((float(target_pos[0]), float(target_pos[1]), float(target_pos[2])))
    direction = tgt_vec - pos_vec
    if direction.length < 1e-8:
        raise ValueError("Camera position and target position coincide")
    cam_obj.location = pos_vec
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
