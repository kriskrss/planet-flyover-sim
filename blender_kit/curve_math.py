"""Zero-dependency curve math shared by bake and Blender.

Instanced curve clouds and telescope FOV frames (Rig v3 F5.2).

Pure geometry and validation, no Blender. A curve_cloud actor
declares many rings, dashed ovals, auroral ovals, or data point
curves in a few lines of YAML. The Blender builder turns the whole
cloud into one multi-spline curve object instead of hundreds of
separate sphere or tube objects.

Curve spec shapes (each a dict in a list under the actor):

- {type: ring, radius: R, incl_deg: 0, node_deg: 0, n: 128}
- {type: dashed, radius: R, dashes: 24, duty: 0.55, ...}
- {type: oval, radius: R, offset_deg: 11, width_deg: 4, ...}
  Auroral oval: a small circle around a magnetic pole tilted
  offset_deg from the spin axis. Radius is the body radius the
  oval sits on; the oval ring radius follows from width_deg,
  the colatitude of the oval.
- {type: points_csv, path: data/...csv} with x,y,z columns, or
  {type: points, points: [[x, y, z], ...]} inline.

fov_frame places a credited telescope image at its true angular
size. validate_fov_frame enforces the credit gate: agency,
instrument, and credit text are all required before a frame can
render. fov_frame_scale gives the size ratio against the full
Moon so specs and cards state the comparison from one number.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MOON_ANGULAR_DIAMETER_DEG = 0.52
CURVE_TYPES = ("ring", "dashed", "oval", "points_csv", "points")


def _tilt(points: np.ndarray, incl_deg: float, node_deg: float) -> np.ndarray:
    """Rotate XY-plane points by R_z(node) R_x(incl)."""
    inc, node = math.radians(float(incl_deg)), math.radians(float(node_deg))
    rx = np.array(
        [[1.0, 0, 0], [0, math.cos(inc), -math.sin(inc)], [0, math.sin(inc), math.cos(inc)]]
    )
    rz = np.array(
        [[math.cos(node), -math.sin(node), 0.0], [math.sin(node), math.cos(node), 0.0], [0, 0, 1.0]]
    )
    return points @ (rz @ rx).T


def ring_points(
    radius: float,
    n: int = 128,
    incl_deg: float = 0.0,
    node_deg: float = 0.0,
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Closed ring of n points (first point repeated at the end)."""
    if float(radius) <= 0.0:
        raise ValueError(f"ring radius must be positive, got {radius}")
    if int(n) < 8:
        raise ValueError(f"ring needs n >= 8 points, got {n}")
    ang = np.linspace(0.0, 2.0 * math.pi, int(n) + 1)
    pts = np.stack(
        [float(radius) * np.cos(ang), float(radius) * np.sin(ang), np.zeros_like(ang)], axis=1
    )
    return _tilt(pts, incl_deg, node_deg) + np.asarray(center, dtype=np.float64)


def dashed_ring_segments(
    radius: float,
    dashes: int = 24,
    duty: float = 0.55,
    points_per_dash: int = 6,
    incl_deg: float = 0.0,
    node_deg: float = 0.0,
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> list[np.ndarray]:
    """One polyline per dash. duty is the lit fraction of each dash slot."""
    if int(dashes) < 1:
        raise ValueError(f"dashes must be >= 1, got {dashes}")
    if not 0.0 < float(duty) < 1.0:
        raise ValueError(f"duty must be in (0, 1), got {duty}")
    slot = 2.0 * math.pi / int(dashes)
    segments = []
    for k in range(int(dashes)):
        start = k * slot
        ang = start + np.linspace(0.0, float(duty) * slot, int(points_per_dash) + 1)
        pts = np.stack(
            [float(radius) * np.cos(ang), float(radius) * np.sin(ang), np.zeros_like(ang)],
            axis=1,
        )
        segments.append(_tilt(pts, incl_deg, node_deg) + np.asarray(center, dtype=np.float64))
    return segments


def auroral_oval_points(
    body_radius: float,
    colatitude_deg: float = 18.0,
    pole_offset_deg: float = 11.0,
    pole_azimuth_deg: float = 0.0,
    n: int = 128,
) -> np.ndarray:
    """Auroral oval on a sphere: small circle around a tilted magnetic pole.

    colatitude_deg is the oval's angular distance from the magnetic
    pole. The oval sits at body_radius from the centre, lifted
    slightly by the caller if it must clear the surface mesh.
    """
    if float(body_radius) <= 0.0:
        raise ValueError(f"body_radius must be positive, got {body_radius}")
    if not 0.0 < float(colatitude_deg) < 90.0:
        raise ValueError(f"colatitude_deg must be in (0, 90), got {colatitude_deg}")
    colat = math.radians(float(colatitude_deg))
    ring_r = float(body_radius) * math.sin(colat)
    z = float(body_radius) * math.cos(colat)
    ang = np.linspace(0.0, 2.0 * math.pi, int(n) + 1)
    pts = np.stack([ring_r * np.cos(ang), ring_r * np.sin(ang), np.full_like(ang, z)], axis=1)
    # Tilt the magnetic pole away from +z, then swing it in azimuth.
    return _tilt(pts, float(pole_offset_deg), float(pole_azimuth_deg))


def load_points_csv(path: str | Path) -> np.ndarray:
    """Load x,y,z points from a CSV with an x,y,z header row."""
    rows: list[list[float]] = []
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh)
        fields = [f.strip().lower() for f in (reader.fieldnames or [])]
        if fields[:3] != ["x", "y", "z"]:
            raise ValueError(f"{path} must start with x,y,z header, got {reader.fieldnames}")
        for line in reader:
            rows.append([float(line["x"]), float(line["y"]), float(line["z"])])
    if len(rows) < 2:
        raise ValueError(f"{path} needs at least 2 points, got {len(rows)}")
    return np.array(rows, dtype=np.float64)


def validate_curve_cloud_spec(curves: Any) -> list[dict[str, Any]]:
    """Validate a curve_cloud actor's curve list. Returns it unchanged."""
    if not isinstance(curves, list) or not curves:
        raise ValueError("curve_cloud needs a non-empty list of curves")
    for i, curve in enumerate(curves):
        if not isinstance(curve, dict):
            raise ValueError(f"curve {i} must be a mapping")
        ctype = curve.get("type")
        if ctype not in CURVE_TYPES:
            raise ValueError(f"curve {i} type must be one of {CURVE_TYPES}, got {ctype!r}")
        if ctype in ("ring", "dashed") and float(curve.get("radius", 0)) <= 0.0:
            raise ValueError(f"curve {i} ({ctype}) needs radius > 0")
        if ctype == "oval" and float(curve.get("radius", 0)) <= 0.0:
            raise ValueError(f"curve {i} (oval) needs radius (body radius) > 0")
        if ctype == "points_csv" and not curve.get("path"):
            raise ValueError(f"curve {i} (points_csv) needs a path")
        if ctype == "points":
            pts = curve.get("points") or []
            if len(pts) < 2 or any(len(p) != 3 for p in pts):
                raise ValueError(f"curve {i} (points) needs >= 2 [x, y, z] points")
    return curves


def curve_cloud_polylines(
    curves: Sequence[dict[str, Any]], repo_root: str | Path = "."
) -> list[np.ndarray]:
    """Expand a validated curve list into polylines for the builder."""
    validate_curve_cloud_spec(list(curves))
    out: list[np.ndarray] = []
    for curve in curves:
        ctype = curve["type"]
        center = curve.get("center", (0.0, 0.0, 0.0))
        if ctype == "ring":
            out.append(
                ring_points(
                    curve["radius"],
                    n=int(curve.get("n", 128)),
                    incl_deg=float(curve.get("incl_deg", 0.0)),
                    node_deg=float(curve.get("node_deg", 0.0)),
                    center=center,
                )
            )
        elif ctype == "dashed":
            out.extend(
                dashed_ring_segments(
                    curve["radius"],
                    dashes=int(curve.get("dashes", 24)),
                    duty=float(curve.get("duty", 0.55)),
                    incl_deg=float(curve.get("incl_deg", 0.0)),
                    node_deg=float(curve.get("node_deg", 0.0)),
                    center=center,
                )
            )
        elif ctype == "oval":
            pts = auroral_oval_points(
                curve["radius"],
                colatitude_deg=float(curve.get("colatitude_deg", 18.0)),
                pole_offset_deg=float(curve.get("offset_deg", 11.0)),
                pole_azimuth_deg=float(curve.get("azimuth_deg", 0.0)),
                n=int(curve.get("n", 128)),
            )
            out.append(pts + np.asarray(center, dtype=np.float64))
        elif ctype == "points_csv":
            out.append(load_points_csv(Path(repo_root) / str(curve["path"])))
        elif ctype == "points":
            out.append(np.array(curve["points"], dtype=np.float64))
    return out


def fov_frame_scale(fov_deg: float, moon_deg: float = MOON_ANGULAR_DIAMETER_DEG) -> float:
    """Angular width ratio of a telescope frame against the full Moon.

    A frame narrower than the Moon returns a value below 1: a
    0.013 degree JWST frame is about 0.025 Moon widths.
    """
    if float(fov_deg) <= 0.0 or float(moon_deg) <= 0.0:
        raise ValueError("fov_deg and moon_deg must be positive")
    return float(fov_deg) / float(moon_deg)


def fov_image_path(spec: dict[str, Any]) -> str:
    """Canonical image path; legacy image key read as alias."""
    return str(spec.get("image_path") or spec.get("image") or "").strip()


def validate_fov_frame(spec: dict[str, Any]) -> dict[str, Any]:
    """Credit gate for fov_frame actors. Raises on any missing field."""
    if not isinstance(spec, dict):
        raise ValueError("fov_frame spec must be a mapping")
    # Canonical field is image_path; legacy image is accepted as an
    # alias on read (fov_image_path), never written back.
    for field in ("agency", "instrument", "credit"):
        if not str(spec.get(field, "")).strip():
            raise ValueError(f"fov_frame requires {field} (credit gate)")
    if not fov_image_path(spec):
        raise ValueError("fov_frame requires image_path (credit gate)")
    fov_deg = spec.get("fov_deg")
    fov_arcsec = spec.get("fov_arcsec")
    if fov_deg is None and fov_arcsec is None:
        raise ValueError("fov_frame requires fov_deg or fov_arcsec (true angular size)")
    value = float(fov_deg) if fov_deg is not None else float(fov_arcsec) / 3600.0
    if value <= 0.0:
        raise ValueError("fov_frame angular size must be positive")
    return spec


def fov_frame_deg(spec: dict[str, Any]) -> float:
    """True angular width in degrees from a validated fov_frame spec."""
    validate_fov_frame(spec)
    if spec.get("fov_deg") is not None:
        return float(spec["fov_deg"])
    return float(spec["fov_arcsec"]) / 3600.0
