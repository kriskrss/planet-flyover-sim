"""Universal conic states and pinned Horizons trajectory tables (Rig v3 F5.1).

One solver for every conic class, so a news-peg comet, an interstellar
visitor, and a bound probe orbit all take the same code path:

- Elliptical (0 <= e < 1): Kepler equation M = E - e sin(E), Newton
  with the high-eccentricity start used by sim_core/kepler_orbit.py.
- Parabolic (e = 1): Barker's equation, solved in closed form.
  Convention: mean anomaly M here is the Barker variable
  M = tan(nu/2) + (1/3) tan^3(nu/2), and the returned anomaly is
  D = tan(nu/2). Barker's equation has no period, so this M is not
  n*t. Callers with a perihelion distance q get D from time via
  M = sqrt(mu / (2 q^3)) * t.
- Hyperbolic (e > 1): M = e sinh(H) - H, Newton with the
  asinh(M / e) start used by sim_core/hyperbolic.py.

The solvers are re-implemented here instead of imported because
kepler_orbit.py and hyperbolic.py are film bakes: importing them
pulls catalogue and HYG starfield code into every trajectory call.
The initial guesses and tolerances match those modules.

Sign convention for conic_state: a_au is positive for elliptical
orbits and negative for hyperbolic orbits, the standard convention
in which vis-viva reads v^2 = mu (2/r - 1/a) for both classes.
Perihelion distance q = a (1 - e) then stays positive for e > 1
because both factors are negative. Parabolic states need q, not a,
so conic_state rejects e = 1 and parabolic_state() takes q_au.

Units: AU, years, mu in AU^3/yr^2. For the Sun, mu is about
39.478 (4 pi^2). Positions are rotated perifocal to the reference
frame with R_z(node) R_x(incl) R_z(peri), matching hyperbolic.py.

Pinned Horizons tables are JSON: {"meta": {...}, "rows": [{"jd_tdb":
..., "pos_km": [x, y, z], "vel_kms": [vx, vy, vz]}, ...]}. Rows
must be sorted by jd_tdb. Interpolation is cubic Hermite using the
tabulated velocities, so position and velocity stay consistent.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MU_SUN_AU_YR = 39.47841760435743  # 4 pi^2, Gaussian constant squared
AU_KM = 149_597_870.7
TWO_PI = 2.0 * math.pi


def solve_universal_kepler(
    mean_anomaly: float | np.ndarray,
    eccentricity: float,
    tol: float = 1e-13,
) -> np.ndarray:
    """Solve for eccentric, Barker, or hyperbolic anomaly from M.

    Returns E for e < 1, D = tan(nu/2) for e = 1, H for e > 1.
    Accepts a scalar or array of mean anomalies (radians, or the
    Barker variable when e = 1).
    """
    e = float(eccentricity)
    if e < 0.0:
        raise ValueError(f"eccentricity must be >= 0, got {e}")
    M = np.asarray(mean_anomaly, dtype=np.float64)
    scalar = M.ndim == 0
    M = np.atleast_1d(M)
    if e < 1.0:
        Mw = np.mod(M, TWO_PI)
        E = np.pi * np.ones_like(Mw) if e > 0.8 else Mw + e * np.sin(Mw)
        for _ in range(80):
            step = (E - e * np.sin(E) - Mw) / (1.0 - e * np.cos(E))
            E = E - step
            if float(np.max(np.abs(step))) < tol:
                break
        out = E
    elif e == 1.0:
        # Barker: D + D^3/3 = M. Closed form via the cubic formula.
        w = 1.5 * M
        disc = np.sqrt(w * w + 1.0)
        out = np.cbrt(w + disc) + np.cbrt(w - disc)
    else:
        H = np.arcsinh(M / e)
        for _ in range(80):
            step = (e * np.sinh(H) - H - M) / (e * np.cosh(H) - 1.0)
            H = H - step
            if float(np.max(np.abs(step))) < tol:
                break
        out = H
    return out[0] if scalar else out


def _rotation_matrix(node_deg: float, incl_deg: float, peri_deg: float) -> np.ndarray:
    om, inc, w = (math.radians(float(v)) for v in (node_deg, incl_deg, peri_deg))
    rz_om = np.array(
        [[math.cos(om), -math.sin(om), 0.0], [math.sin(om), math.cos(om), 0.0], [0, 0, 1.0]]
    )
    rx_i = np.array(
        [[1.0, 0, 0], [0, math.cos(inc), -math.sin(inc)], [0, math.sin(inc), math.cos(inc)]]
    )
    rz_w = np.array(
        [[math.cos(w), -math.sin(w), 0.0], [math.sin(w), math.cos(w), 0.0], [0, 0, 1.0]]
    )
    return rz_om @ rx_i @ rz_w


def conic_state(
    a_au: float,
    e: float,
    incl_deg: float,
    node_deg: float,
    peri_deg: float,
    M_rad: float | np.ndarray,
    mu: float = MU_SUN_AU_YR,
) -> tuple[np.ndarray, np.ndarray]:
    """Position (AU) and velocity (AU/yr) for an elliptical or hyperbolic conic.

    a_au > 0 with e < 1, or a_au < 0 with e > 1. M_rad scalar gives
    shape (3,) outputs; an array of k anomalies gives (k, 3).
    """
    a, ecc, mu = float(a_au), float(e), float(mu)
    if ecc == 1.0:
        raise ValueError("parabolic conic has no semi-major axis; use parabolic_state")
    if ecc < 1.0 and a <= 0.0:
        raise ValueError(f"elliptical conic needs a_au > 0, got {a}")
    if ecc > 1.0 and a >= 0.0:
        raise ValueError(f"hyperbolic conic needs a_au < 0 (signed convention), got {a}")
    if mu <= 0.0:
        raise ValueError(f"mu must be positive, got {mu}")
    M = np.atleast_1d(np.asarray(M_rad, dtype=np.float64))
    scalar = np.asarray(M_rad).ndim == 0
    anom = np.atleast_1d(solve_universal_kepler(M, ecc))
    if ecc < 1.0:
        cos_a, sin_a = np.cos(anom), np.sin(anom)
        x = a * (cos_a - ecc)
        y = a * math.sqrt(1.0 - ecc * ecc) * sin_a
        r = a * (1.0 - ecc * cos_a)
        cos_nu = (cos_a - ecc) / (1.0 - ecc * cos_a)
        sin_nu = (math.sqrt(1.0 - ecc * ecc) * sin_a) / (1.0 - ecc * cos_a)
    else:
        a_h = -a  # positive hyperbolic semi-major axis magnitude
        cosh_h, sinh_h = np.cosh(anom), np.sinh(anom)
        x = a_h * (ecc - cosh_h)
        y = a_h * math.sqrt(ecc * ecc - 1.0) * sinh_h
        r = a_h * (ecc * cosh_h - 1.0)
        cos_nu = (ecc - cosh_h) / (ecc * cosh_h - 1.0)
        sin_nu = (math.sqrt(ecc * ecc - 1.0) * sinh_h) / (ecc * cosh_h - 1.0)
    p = abs(a) * abs(1.0 - ecc * ecc)
    h = math.sqrt(mu * p)
    vx = -(mu / h) * sin_nu
    vy = (mu / h) * (ecc + cos_nu)
    pos_pf = np.stack([x, y, np.zeros_like(x)], axis=1)
    vel_pf = np.stack([vx, vy, np.zeros_like(vx)], axis=1)
    rot = _rotation_matrix(node_deg, incl_deg, peri_deg)
    pos = pos_pf @ rot.T
    vel = vel_pf @ rot.T
    if scalar:
        return pos[0], vel[0]
    return pos, vel


def parabolic_state(
    q_au: float,
    incl_deg: float,
    node_deg: float,
    peri_deg: float,
    t_yr_from_perihelion: float | np.ndarray,
    mu: float = MU_SUN_AU_YR,
) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity for a parabolic passage, q = perihelion (AU)."""
    q, mu = float(q_au), float(mu)
    if q <= 0.0:
        raise ValueError(f"q_au must be positive, got {q}")
    t = np.atleast_1d(np.asarray(t_yr_from_perihelion, dtype=np.float64))
    scalar = np.asarray(t_yr_from_perihelion).ndim == 0
    M = math.sqrt(mu / (2.0 * q**3)) * t  # Barker variable
    D = np.atleast_1d(solve_universal_kepler(M, 1.0))
    x = q * (1.0 - D * D)
    y = 2.0 * q * D
    r = q * (1.0 + D * D)
    # Velocity from angular momentum h = sqrt(2 mu q), perifocal.
    h = math.sqrt(2.0 * mu * q)
    cos_nu = x / r
    sin_nu = y / r
    vx = -(mu / h) * sin_nu
    vy = (mu / h) * (1.0 + cos_nu)
    pos_pf = np.stack([x, y, np.zeros_like(x)], axis=1)
    vel_pf = np.stack([vx, vy, np.zeros_like(vx)], axis=1)
    rot = _rotation_matrix(node_deg, incl_deg, peri_deg)
    pos, vel = pos_pf @ rot.T, vel_pf @ rot.T
    if scalar:
        return pos[0], vel[0]
    return pos, vel


def vis_viva_speed(r_au: float, a_au: float, mu: float = MU_SUN_AU_YR) -> float:
    """Vis-viva speed in AU/yr. Signed a: negative for hyperbolic."""
    return math.sqrt(float(mu) * (2.0 / float(r_au) - 1.0 / float(a_au)))


def vis_viva_residual(
    pos_au: Sequence[float] | np.ndarray,
    vel_au_yr: Sequence[float] | np.ndarray,
    a_au: float,
    mu: float = MU_SUN_AU_YR,
) -> float:
    """Relative gap between |v|^2 and vis-viva v^2. Zero is exact."""
    pos = np.asarray(pos_au, dtype=np.float64)
    vel = np.asarray(vel_au_yr, dtype=np.float64)
    r = float(np.linalg.norm(pos))
    expected = float(mu) * (2.0 / r - 1.0 / float(a_au))
    got = float(vel @ vel)
    return abs(got - expected) / abs(expected)


def specific_energy(
    pos_au: Sequence[float] | np.ndarray,
    vel_au_yr: Sequence[float] | np.ndarray,
    mu: float = MU_SUN_AU_YR,
) -> float:
    pos = np.asarray(pos_au, dtype=np.float64)
    vel = np.asarray(vel_au_yr, dtype=np.float64)
    return 0.5 * float(vel @ vel) - float(mu) / float(np.linalg.norm(pos))


# ---------------------------------------------------------------------------
# Pinned Horizons trajectory tables
# ---------------------------------------------------------------------------

def write_pinned_trajectory(
    path: str | Path,
    meta: dict[str, Any],
    rows: Sequence[dict[str, Any]],
) -> Path:
    """Write a pinned trajectory JSON table. Rows need jd_tdb, pos_km, vel_kms."""
    clean = _validate_rows(rows)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": dict(meta), "rows": clean}
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return out


def _validate_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    prev_jd = -math.inf
    for i, row in enumerate(rows):
        try:
            jd = float(row["jd_tdb"])
            pos = [float(v) for v in row["pos_km"]]
            vel = [float(v) for v in row["vel_kms"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"row {i} needs jd_tdb, pos_km[3], vel_kms[3]: {exc}") from exc
        if len(pos) != 3 or len(vel) != 3:
            raise ValueError(f"row {i} pos_km and vel_kms must have 3 components")
        if jd <= prev_jd:
            raise ValueError(f"rows must increase in jd_tdb (row {i}: {jd} after {prev_jd})")
        prev_jd = jd
        clean.append({"jd_tdb": jd, "pos_km": pos, "vel_kms": vel})
    if len(clean) < 2:
        raise ValueError("pinned trajectory needs at least 2 rows")
    return clean


def load_pinned_trajectory(path: str | Path) -> dict[str, Any]:
    """Load a pinned table into numpy arrays plus its meta dict."""
    payload = json.loads(Path(path).read_text())
    rows = _validate_rows(payload["rows"])
    return {
        "meta": payload.get("meta", {}),
        "jd_tdb": np.array([r["jd_tdb"] for r in rows], dtype=np.float64),
        "pos_km": np.array([r["pos_km"] for r in rows], dtype=np.float64),
        "vel_kms": np.array([r["vel_kms"] for r in rows], dtype=np.float64),
    }


def interpolate_state(
    table: dict[str, Any], jd_tdb: float
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Hermite state (pos_km, vel_kms) at jd_tdb from a pinned table.

    Uses tabulated velocities as Hermite tangents. Exact at nodes.
    Raises outside the table span instead of extrapolating quietly.
    """
    jd = table["jd_tdb"]
    pos = table["pos_km"]
    vel = table["vel_kms"]
    t = float(jd_tdb)
    if t < jd[0] or t > jd[-1]:
        raise ValueError(f"jd {t} outside pinned span [{jd[0]}, {jd[-1]}]")
    i = int(np.searchsorted(jd, t, side="right")) - 1
    i = min(i, len(jd) - 2)
    dt_days = float(jd[i + 1] - jd[i])
    u = (t - float(jd[i])) / dt_days
    dt_sec = dt_days * 86400.0
    u2, u3 = u * u, u * u * u
    h00 = 2 * u3 - 3 * u2 + 1
    h10 = u3 - 2 * u2 + u
    h01 = -2 * u3 + 3 * u2
    h11 = u3 - u2
    p = h00 * pos[i] + h10 * dt_sec * vel[i] + h01 * pos[i + 1] + h11 * dt_sec * vel[i + 1]
    # d/du of the basis, converted to per-second.
    dh00 = 6 * u2 - 6 * u
    dh10 = 3 * u2 - 4 * u + 1
    dh01 = -6 * u2 + 6 * u
    dh11 = 3 * u2 - 2 * u
    v = (dh00 * pos[i] + dh01 * pos[i + 1]) / dt_sec + dh10 * vel[i] + dh11 * vel[i + 1]
    return p, v
