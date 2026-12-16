"""Zero-dependency truth-key resolution for Blender templates.

In ``blender_kit/templates/kepler_orbit.py``, ``star_scene_xyz`` and
``dense_star_scene_xyz`` hold the *orbiting* body's scene positions (S2
around Sgr A* or Comet Halley around the Sun), whereas solar-system bakes
such as ``the-closest-planet`` hold planetary positions under
``planet_scene_xyz`` / ``daily_planet_scene_xyz``.

This module lives inside ``blender_kit/`` and uses only the Python
standard library and NumPy so it imports cleanly inside headless Blender
5.3 (``--python-use-system-env``) without triggering ``sim_core/__init__.py``
or ``astropy``.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

ORBITING_BODY_KEYS = ("star_scene_xyz", "planet_scene_xyz")
DENSE_ORBITING_BODY_KEYS = ("dense_star_scene_xyz", "daily_planet_scene_xyz")


def pick_key(files: Iterable[str], *names: str) -> str:
    """Return the first of ``names`` present in ``files`` or raise KeyError."""
    have = set(files)
    for name in names:
        if name in have:
            return name
    raise KeyError(f"none of {list(names)} found in truth keys {sorted(have)}")


def _truth_files(truth: Mapping[str, Any]) -> list[str]:
    if hasattr(truth, "files"):
        return list(truth.files)  # type: ignore[attr-defined]
    return list(truth.keys())


def _synthesize_orbit_ring(pts: np.ndarray, n_samples: int = 240) -> np.ndarray:
    """Build a closed reference ring in the orbital plane when ellipse_scene_xyz is absent."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return p
    radii = np.linalg.norm(p, axis=1)
    r_mean = float(np.mean(radii))
    if r_mean < 1e-9:
        return p
    # Estimate orbital plane normal from the first two non-collinear position vectors
    p0 = p[0] / max(float(np.linalg.norm(p[0])), 1e-12)
    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for row in p[1:]:
        rn = float(np.linalg.norm(row))
        if rn < 1e-12:
            continue
        cr = np.cross(p0, row / rn)
        cn = float(np.linalg.norm(cr))
        if cn > 1e-4:
            normal = cr / cn
            break
    u_ax = p0
    v_ax = np.cross(normal, u_ax)
    v_ax /= max(float(np.linalg.norm(v_ax)), 1e-12)
    ang = np.linspace(0.0, 2.0 * np.pi, int(n_samples), endpoint=False)
    return r_mean * (np.cos(ang)[:, None] * u_ax[None, :] + np.sin(ang)[:, None] * v_ax[None, :])


def load_orbiting_body_truth(
    truth: Mapping[str, Any],
    body_index: int = 0,
) -> dict[str, Any]:
    """Resolve orbiting-body tracks and metadata for ``kepler_orbit.py``.

    Supports both native ``kepler_orbit`` bakes (``star_scene_xyz`` +
    ``dense_star_scene_xyz``) and solar-system bakes (``planet_scene_xyz`` +
    ``daily_planet_scene_xyz`` / ``daily_t_yr`` / ``planet_dist_au``).
    """
    files = set(_truth_files(truth))
    body_key = pick_key(files, *ORBITING_BODY_KEYS)
    t_yr = np.asarray(truth["t_yr"], dtype=np.float64)

    if body_key == "star_scene_xyz":
        star_scene = np.asarray(truth["star_scene_xyz"], dtype=np.float64)
        dense_key = "dense_star_scene_xyz" if "dense_star_scene_xyz" in files else "star_scene_xyz"
        dense_star_scene = np.asarray(truth[dense_key], dtype=np.float64)
        dense_t_yr = np.asarray(truth["dense_t_yr"], dtype=np.float64) if "dense_t_yr" in files else t_yr
        dist_au = (
            np.asarray(truth["dist_au_frame"], dtype=np.float64)
            if "dist_au_frame" in files
            else np.linalg.norm(star_scene, axis=-1)
        )
        ellipse_scene = (
            np.asarray(truth["ellipse_scene_xyz"], dtype=np.float64)
            if "ellipse_scene_xyz" in files
            else dense_star_scene
        )
        body_name = str(truth["kepler_names"][0]) if "kepler_names" in files else "S2"
        sun_at_focus = bool(float(truth["sun_at_focus"])) if "sun_at_focus" in files else False
        sun_radius = float(truth["sun_radius_units"]) if "sun_radius_units" in files else 0.0
        star_radius = float(truth["star_radius_units"]) if "star_radius_units" in files else 0.24
        ref_ring_scene = (
            np.asarray(truth["reference_ring_scene_xyz"], dtype=np.float64)
            if "reference_ring_scene_xyz" in files
            else None
        )
    else:
        p_all = np.asarray(truth["planet_scene_xyz"], dtype=np.float64)
        idx = int(body_index)
        star_scene = p_all[:, idx, :] if p_all.ndim == 3 else p_all

        if "daily_planet_scene_xyz" in files:
            dp_all = np.asarray(truth["daily_planet_scene_xyz"], dtype=np.float64)
            dense_star_scene = dp_all[:, idx, :] if dp_all.ndim == 3 else dp_all
        else:
            dense_star_scene = star_scene

        dense_t_yr = np.asarray(truth["daily_t_yr"], dtype=np.float64) if "daily_t_yr" in files else t_yr

        if "planet_dist_au" in files:
            d_all = np.asarray(truth["planet_dist_au"], dtype=np.float64)
            dist_au = d_all[:, idx] if d_all.ndim == 2 else d_all
        elif "dist_au_frame" in files:
            dist_au = np.asarray(truth["dist_au_frame"], dtype=np.float64)
        else:
            dist_au = np.linalg.norm(star_scene, axis=-1)

        if "ellipse_scene_xyz" in files:
            ellipse_scene = np.asarray(truth["ellipse_scene_xyz"], dtype=np.float64)
        else:
            ellipse_scene = _synthesize_orbit_ring(dense_star_scene)

        if "planet_names" in files:
            pnames = [str(n) for n in truth["planet_names"]]
            body_name = pnames[idx] if idx < len(pnames) else "Planet"
        else:
            body_name = "Planet"

        sun_at_focus = bool(float(truth["sun_at_focus"])) if "sun_at_focus" in files else ("sun_scene_xyz" in files)
        sun_radius = float(truth["sun_radius_units"]) if "sun_radius_units" in files else (0.45 if sun_at_focus else 0.0)
        star_radius = float(truth["star_radius_units"]) if "star_radius_units" in files else 0.24
        ref_ring_scene = (
            np.asarray(truth["reference_ring_scene_xyz"], dtype=np.float64)
            if "reference_ring_scene_xyz" in files
            else None
        )

    return {
        "star_scene_xyz": star_scene,
        "dense_star_scene_xyz": dense_star_scene,
        "dense_t_yr": dense_t_yr,
        "t_yr": t_yr,
        "dist_au_frame": dist_au,
        "ellipse_scene_xyz": ellipse_scene,
        "body_name": body_name,
        "sun_at_focus": sun_at_focus,
        "sun_radius_units": sun_radius,
        "star_radius_units": star_radius,
        "reference_ring_scene_xyz": ref_ring_scene,
    }
