"""Local galactic frame, HYG 2,000 ly slice loader, camera anchor interpolator, and frame manifest."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from hud_overlay.draw_hud import format_star_clock
from sim_core.catalogues import HYGCatalogue, _parse_float
from sim_core.constants import (
    DEFAULT_Z_AMP_PC,
    DEFAULT_Z_PERIOD_MYR,
    DEFAULT_Z_SUN_PC,
    KMS_TO_KPC_PER_MYR,
    PC_TO_LY,
    default_data_dir,
)


@dataclass(frozen=True)
class LocalGalacticFrame:
    """Analytic local galactocentric frame for the Sun's circular and vertical orbit."""

    r0_pc: float = 8200.0
    v_circ_kms: float = 230.0
    z0_pc: float = DEFAULT_Z_SUN_PC
    z_amp_pc: float = DEFAULT_Z_AMP_PC
    z_period_myr: float = DEFAULT_Z_PERIOD_MYR

    @property
    def r0_kpc(self) -> float:
        return float(self.r0_pc) / 1000.0

    def orbital_period_myr(self) -> float:
        """Return galactic circular orbital period in Myr."""
        v_kpc_myr = float(self.v_circ_kms) * KMS_TO_KPC_PER_MYR
        return (2.0 * math.pi * self.r0_kpc) / max(v_kpc_myr, 1e-12)

    def angular_rate_rad_per_myr(self) -> float:
        """Return galactic angular velocity in radians per Myr."""
        v_kpc_myr = float(self.v_circ_kms) * KMS_TO_KPC_PER_MYR
        return v_kpc_myr / max(self.r0_kpc, 1e-12)

    def _vertical_phase_and_omega(self) -> tuple[float, float]:
        omega_z = (2.0 * math.pi) / max(float(self.z_period_myr), 1e-12)
        if self.z_amp_pc <= 0.0:
            return 0.0, omega_z
        ratio = max(-1.0, min(1.0, float(self.z0_pc) / float(self.z_amp_pc)))
        return math.asin(ratio), omega_z

    def sun_initial_state_pc(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the Sun's initial position (pc) on +x and velocity (km/s) along +y."""
        phi0, omega_z = self._vertical_phase_and_omega()
        vz0_kpc_myr = omega_z * (float(self.z_amp_pc) / 1000.0) * math.cos(phi0)
        vz0_kms = vz0_kpc_myr / KMS_TO_KPC_PER_MYR
        pos_pc = np.array([float(self.r0_pc), 0.0, float(self.z0_pc)], dtype=np.float64)
        vel_kms = np.array([0.0, float(self.v_circ_kms), float(vz0_kms)], dtype=np.float64)
        return pos_pc, vel_kms

    def sun_state_at_myr(self, t_myr: np.ndarray | float) -> dict[str, np.ndarray]:
        """Evaluate the Sun's circular galactic motion and vertical oscillation at t_myr."""
        t_arr = np.asarray(t_myr, dtype=np.float64)
        scalar = t_arr.ndim == 0
        t_vec = np.atleast_1d(t_arr)

        omega_gal = self.angular_rate_rad_per_myr()
        theta = omega_gal * t_vec
        phi0, omega_z = self._vertical_phase_and_omega()
        phi_z = phi0 + omega_z * t_vec

        r0 = float(self.r0_pc)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x_pc = r0 * cos_t
        y_pc = r0 * sin_t
        z_pc = float(self.z_amp_pc) * np.sin(phi_z)
        pos_pc = np.column_stack([x_pc, y_pc, z_pc])

        vx_kms = -float(self.v_circ_kms) * sin_t
        vy_kms = float(self.v_circ_kms) * cos_t
        vz_kpc_myr = omega_z * (float(self.z_amp_pc) / 1000.0) * np.cos(phi_z)
        vz_kms = vz_kpc_myr / KMS_TO_KPC_PER_MYR
        vel_kms = np.column_stack([vx_kms, vy_kms, vz_kms])

        if scalar:
            return {
                "pos_pc": pos_pc[0],
                "pos_kpc": pos_pc[0] / 1000.0,
                "vel_kms": vel_kms[0],
                "theta_rad": theta[0:1],
            }
        return {
            "pos_pc": pos_pc,
            "pos_kpc": pos_pc / 1000.0,
            "vel_kms": vel_kms,
            "theta_rad": theta,
        }


def load_hyg_slice(
    hyg_or_path: HYGCatalogue | Path | str | None = None,
    max_dist_ly: float = 2000.0,
    max_absmag: float = 2.0,
    max_stars: int = 2500,
) -> dict[str, np.ndarray]:
    """Load stars within max_dist_ly filtered by absolute magnitude from HYG v4.4."""
    if isinstance(hyg_or_path, HYGCatalogue):
        hyg = hyg_or_path
    elif hyg_or_path is None:
        hyg = HYGCatalogue(default_data_dir() / "hyg_v44.csv.gz")
    else:
        hyg = HYGCatalogue(hyg_or_path)

    if getattr(hyg, "has_vector_cache", False) and hyg._cache is not None:
        c = hyg._cache
        dist_pc = c["dist_pc"]
        absmag = c["absmag"]
        mag = c["mag"]
        x, y, z = c["x"], c["y"], c["z"]
        dist_ly = dist_pc * PC_TO_LY
        mask = (
            (c["proper"] != "Sol")
            & np.isfinite(dist_pc)
            & (dist_pc > 0.0)
            & np.isfinite(absmag)
            & np.isfinite(mag)
            & np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & (dist_ly <= float(max_dist_ly))
            & (absmag <= float(max_absmag))
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return {
                "hyg_id": np.zeros(0, dtype=np.int64),
                "pos_pc": np.zeros((0, 3), dtype=np.float64),
                "dist_ly": np.zeros(0, dtype=np.float64),
                "mag": np.zeros(0, dtype=np.float64),
                "absmag": np.zeros(0, dtype=np.float64),
                "ci": np.zeros(0, dtype=np.float64),
            }
        order = np.lexsort((c["hyg_id"][idxs], absmag[idxs]))
        sel = idxs[order]
        if max_stars > 0 and len(sel) > int(max_stars):
            sel = sel[: int(max_stars)]
        ci = c["ci"][sel]
        return {
            "hyg_id": c["hyg_id"][sel].astype(np.int64),
            "pos_pc": np.column_stack([x[sel], y[sel], z[sel]]).astype(np.float64),
            "dist_ly": dist_ly[sel].astype(np.float64),
            "mag": mag[sel].astype(np.float64),
            "absmag": absmag[sel].astype(np.float64),
            "ci": np.where(np.isfinite(ci), ci, 0.5).astype(np.float64),
        }

    records: list[tuple[float, int, float, float, float, float, float, float]] = []
    for row in hyg.rows:
        if (row.get("proper") or "").strip() == "Sol":
            continue
        dist_pc = _parse_float(row.get("dist"))
        absmag = _parse_float(row.get("absmag"))
        mag = _parse_float(row.get("mag"))
        x = _parse_float(row.get("x"))
        y = _parse_float(row.get("y"))
        z = _parse_float(row.get("z"))
        if not (
            math.isfinite(dist_pc)
            and dist_pc > 0.0
            and math.isfinite(absmag)
            and math.isfinite(mag)
            and math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(z)
        ):
            continue
        dist_ly = dist_pc * PC_TO_LY
        if dist_ly > float(max_dist_ly) or absmag > float(max_absmag):
            continue
        ci = _parse_float(row.get("ci"))
        ci_val = ci if math.isfinite(ci) else 0.5
        records.append((absmag, int(row["id"]), x, y, z, dist_ly, mag, ci_val))

    records.sort(key=lambda item: (item[0], item[1]))
    if max_stars > 0 and len(records) > int(max_stars):
        records = records[: int(max_stars)]

    if not records:
        return {
            "hyg_id": np.zeros(0, dtype=np.int64),
            "pos_pc": np.zeros((0, 3), dtype=np.float64),
            "dist_ly": np.zeros(0, dtype=np.float64),
            "mag": np.zeros(0, dtype=np.float64),
            "absmag": np.zeros(0, dtype=np.float64),
            "ci": np.zeros(0, dtype=np.float64),
        }

    return {
        "hyg_id": np.asarray([r[1] for r in records], dtype=np.int64),
        "pos_pc": np.asarray([[r[2], r[3], r[4]] for r in records], dtype=np.float64),
        "dist_ly": np.asarray([r[5] for r in records], dtype=np.float64),
        "mag": np.asarray([r[6] for r in records], dtype=np.float64),
        "absmag": np.asarray([r[0] for r in records], dtype=np.float64),
        "ci": np.asarray([r[7] for r in records], dtype=np.float64),
    }


_GEOMETRIC_ANCHORS = ("origin", "centre", "center", "focus")


def _resolve_anchor(
    anchors_by_name: Mapping[str, np.ndarray], name: str
) -> np.ndarray:
    """Anchor array for a camera target name.

    Exact name first, then case-insensitive (bakes register body
    anchors under both cases, classic bakes only one). Geometric
    anchors (origin/centre/center/focus) resolve to whichever
    geometric anchor the bake registered, else the origin point:
    the composable bake registers only "origin", the kepler bake
    "center" and "focus" at the origin, so a shot naming the
    ellipse focus must not fail on the composable path. Named
    bodies never fall back: a missing body anchor is a bake bug
    and raises, it does not silently aim at the origin.
    """
    if name in anchors_by_name:
        return np.asarray(anchors_by_name[name], dtype=np.float64)
    lower = str(name).lower()
    for key, arr in anchors_by_name.items():
        if str(key).lower() == lower:
            return np.asarray(arr, dtype=np.float64)
    if lower in _GEOMETRIC_ANCHORS:
        for alias in _GEOMETRIC_ANCHORS:
            if alias in anchors_by_name:
                return np.asarray(anchors_by_name[alias], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)
    raise KeyError(f"Camera target anchor '{name}' not found")


class CameraAnchorInterpolator:
    """Interpolate camera spherical waypoints and blend named 3D target anchors."""

    def __init__(
        self,
        keyframes: Sequence[Any],
        dist_interp: str = "linear",
        sensor_fit: str = "HORIZONTAL",
        fov_x_deg: float | None = None,
        lens_mm: float = 30.0,
        width: int = 1080,
        height: int = 1920,
        lens_explicit: bool = False,
    ) -> None:
        self.rig = ContinuousOrbitRig.from_spec_keyframes(
            list(keyframes),
            dist_interp=dist_interp,
            sensor_fit=sensor_fit,
            fov_x_deg=fov_x_deg,
            lens_mm=lens_mm,
            width=width,
            height=height,
            lens_explicit=lens_explicit,
        )

    @classmethod
    def from_camera_spec(
        cls,
        camera_spec: Any,
        width: int = 1080,
        height: int = 1920,
    ) -> CameraAnchorInterpolator:
        """Build from a full CameraSpec so dist_interp, sensor_fit, fov_x_deg
        and lens_mm (with the Fix 5 portrait resolution) reach the rig."""
        return cls(
            keyframes=list(camera_spec.keyframes),
            dist_interp=str(getattr(camera_spec, "dist_interp", "linear")),
            sensor_fit=str(getattr(camera_spec, "sensor_fit", "HORIZONTAL")),
            fov_x_deg=getattr(camera_spec, "fov_x_deg", None),
            lens_mm=float(getattr(camera_spec, "lens_mm", 30.0)),
            width=width,
            height=height,
            lens_explicit="lens_mm" in getattr(camera_spec, "model_fields_set", set()),
        )

    def evaluate_frame(
        self,
        frame_idx: int,
        t_sec: float,
        anchors_by_name: Mapping[str, np.ndarray],
    ) -> dict[str, Any]:
        """Evaluate camera world position, target point, up vector, and spherical state at frame_idx."""
        def _lookup(name: str, _t: float) -> np.ndarray:
            arr = _resolve_anchor(anchors_by_name, name)
            if arr.ndim == 1:
                return arr
            clamped = max(0, min(len(arr) - 1, int(frame_idx)))
            return arr[clamped]

        cam_pos, cam_target, _xr, y_up, _zb = self.rig.evaluate_full(float(t_sec), _lookup)
        dist, elev_deg, azim_deg = self.rig.evaluate_spherical(float(t_sec))
        return {
            "cam_pos": [float(v) for v in cam_pos],
            "cam_target": [float(v) for v in cam_target],
            "cam_up": [float(v) for v in y_up],
            "dist": float(dist),
            "elev_deg": float(elev_deg),
            "azim_deg": float(azim_deg),
            "fov_x_deg": (float(self.rig.evaluate_fov_x_deg(float(t_sec))) if self.rig.has_animated_fov else None),
            "roll_deg": float(self.rig.evaluate_roll_deg(float(t_sec))),
        }

    def evaluate_sequence(
        self,
        t_sec_arr: np.ndarray | Sequence[float],
        anchors_by_name: Mapping[str, np.ndarray],
    ) -> list[dict[str, Any]]:
        """Evaluate camera poses across every frame timestamp in t_sec_arr.

        Delegates directly to self.rig.evaluate_sequence so both cam_up and
        any screen_uv aim offset use the parallel-transported (x_t, y_t) axes
        across polar crossings (elev = +/-90 deg).
        """
        t_vals = np.asarray(t_sec_arr, dtype=np.float64)

        def _lookup(name: str, _t: float) -> np.ndarray:
            arr = _resolve_anchor(anchors_by_name, name)
            if arr.ndim == 1:
                return arr
            # Index by time, not by iteration state: the rig may
            # materialize the time sequence (closed-loop endpoint
            # handling) before evaluating poses, which would leave
            # a generator-side counter parked on the last frame and
            # aim every frame at the final body position.
            idx = int(np.searchsorted(t_vals, float(_t)))
            if idx > 0 and (idx >= len(t_vals)
                            or abs(t_vals[idx - 1] - _t) <= abs(t_vals[idx] - _t)):
                idx -= 1
            clamped = max(0, min(len(arr) - 1, idx))
            return arr[clamped]

        poses = self.rig.evaluate_sequence([float(tv) for tv in t_vals], _lookup)
        frames: list[dict[str, Any]] = []
        for idx, (cam_pos, cam_target, _xr, y_up, _zb) in enumerate(poses):
            dist, elev_deg, azim_deg = self.rig.evaluate_spherical(float(t_vals[idx]))
            frames.append(
                {
                    "cam_pos": [float(v) for v in cam_pos],
                    "cam_target": [float(v) for v in cam_target],
                    "cam_up": [float(v) for v in y_up],
                    "dist": float(dist),
                    "elev_deg": float(elev_deg),
                    "azim_deg": float(azim_deg),
                    "fov_x_deg": (float(self.rig.evaluate_fov_x_deg(float(t_vals[idx]))) if self.rig.has_animated_fov else None),
                    "roll_deg": float(self.rig.evaluate_roll_deg(float(t_vals[idx]))),
                }
            )
        return frames


def format_rate_label(rate_yr_per_sec: float, schedule_label: str = "") -> str:
    """Format a plain-language live Star Clock speed caption from yr/s rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 30.0:
        return f"HUMAN LIFETIME PACE  1 SEC = {int(round(rate))} YR"
    if rate < 1000.0:
        return f"STAR CLOCK  1 SEC = {int(round(rate)):,} YR"
    if rate >= 1e6:
        # Three significant figures with commas: 1 SEC = 25,000,000
        # YR stays readable at log-ramp peak rates instead of a
        # 9-digit exact count that changes every frame.
        import math as _math

        step = 10.0 ** (int(_math.floor(_math.log10(rate))) - 2)
        rounded = int(round(rate / step) * step)
        return f"STAR CLOCK  1 SEC = {rounded:,} YR"
    rounded = int(round(rate / 100.0) * 100)
    return f"STAR CLOCK  1 SEC = {rounded:,} YR"


def build_frame_manifest(
    slug: str,
    template: str,
    mode: str,
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    hook_lines: Sequence[str],
    hook_color: str,
    hud_cfg: Mapping[str, Any],
    scale_map_cfg: Mapping[str, Any],
    sun_galactic_cfg: Mapping[str, Any],
    tracked_stars: Sequence[str],
    t_sec: np.ndarray,
    t_yr: np.ndarray,
    rate_yr_per_sec: np.ndarray,
    schedule_labels: Sequence[str],
    sun_scene_xyz: np.ndarray,
    camera_poses: Sequence[Mapping[str, Any]],
    galaxy_rotation_sign: float,
    omega_gal_rad_per_myr: float,
    camera_keyframes: Sequence[Mapping[str, Any]] | None = None,
    camera_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable per-frame manifest shared with Blender templates."""
    n_frames = len(t_sec)
    frames: list[dict[str, Any]] = []
    for idx in range(n_frames):
        rate_val = float(rate_yr_per_sec[idx])
        sched_lbl = str(schedule_labels[idx]) if idx < len(schedule_labels) else ""
        pose = camera_poses[idx]
        frames.append(
            {
                "frame": idx,
                "t_sec": round(float(t_sec[idx]), 6),
                "t_yr": float(t_yr[idx]),
                "rate_yr_per_sec": rate_val,
                "clock_text": format_star_clock(
                    float(t_yr[idx]),
                    auto_scale=str(hud_cfg.get("clock_format", "standard"))
                    == "auto_scale"),
                "rate_label": format_rate_label(rate_val, sched_lbl),
                "sun_scene_xyz": [float(v) for v in sun_scene_xyz[idx]],
                "cam_pos": [float(v) for v in pose["cam_pos"]],
                "cam_target": [float(v) for v in pose["cam_target"]],
                "cam_up": [float(v) for v in pose.get("cam_up", [0.0, 0.0, 1.0])],
                "cam_dist": float(pose["dist"]),
                "cam_elev_deg": float(pose["elev_deg"]),
                "cam_azim_deg": float(pose["azim_deg"]),
                # Render polish: animated FOV/roll ride the manifest
                # so the Blender pass and anchors use the same lens.
                "cam_fov_x_deg": float(pose.get("fov_x_deg") or 0.0) or None,
                "cam_roll_deg": float(pose.get("roll_deg") or 0.0),
            }
        )

    payload = {
        "slug": str(slug),
        "template": str(template),
        "mode": str(mode),
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "duration_sec": float(duration_sec),
        "num_frames": n_frames,
        "hook": {
            "lines": [str(line) for line in hook_lines],
            "color": str(hook_color),
        },
        "hud": dict(hud_cfg),
        "scale_map": dict(scale_map_cfg),
        "sun_galactic": dict(sun_galactic_cfg),
        "tracked_stars": [str(name) for name in tracked_stars],
        "galaxy_rotation_sign": float(galaxy_rotation_sign),
        "omega_gal_rad_per_myr": float(omega_gal_rad_per_myr),
        "frames": frames,
    }
    if camera_keyframes is not None:
        payload["camera_keyframes"] = [dict(kf) for kf in camera_keyframes]
    if camera_settings is not None:
        # Fix 6: resolved camera settings (dist_interp, sensor_fit, fov_x_deg,
        # effective lens_mm) so Blender templates render with the same
        # projection the bake used.
        payload["camera"] = dict(camera_settings)
    return payload


def write_frame_manifest(manifest: Mapping[str, Any], path: Path | str) -> Path:
    """Write frame_manifest.json cleanly to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_frame_manifest(path: Path | str) -> dict[str, Any]:
    """Load a previously written frame_manifest.json file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
