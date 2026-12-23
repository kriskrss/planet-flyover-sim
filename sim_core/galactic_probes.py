"""Pinned spacecraft escape states lifted into the Galactic frame.

Rig v7 Phase 3. A probe film does not invent a heliocentric state:
each spacecraft carries a pinned record under
``data/horizons_pinned/<name>_escape.json`` fetched once from NASA
JPL Horizons (Sun-centred, ecliptic J2000, geometric states) with
``tools/pin_object.py --horizons-vectors --center 500@10`` and then
reduced to one epoch state plus its hyperbolic excess velocity.

The reduction is exact two-body mechanics, not a fit. From the
heliocentric state (r, v) and the solar gravitational parameter the
specific energy gives the excess speed ``v_inf`` and the
eccentricity vector gives the outgoing asymptote direction, so the
record stores both the measured state and the asymptotic velocity
the Galactic integration starts from. The Sun's gravity has done
its work by then: starting the Galactic integration at the epoch
position with ``v_inf`` instead of the epoch velocity removes the
remaining solar deceleration (about 0.3 km/s for Voyager 1) that a
Galactic potential cannot model. The position offset from the Sun
is under 0.001 pc and is kept anyway.

Frames: Horizons vectors here are ecliptic J2000. The Galactic
lift rotates ecliptic to ICRF by the J2000 obliquity, then uses
the same Astropy ICRS-to-Galactocentric transform (same
``galcen_distance``, default ``galcen_v_sun``) that
``sim_core.catalogues`` applies to tracked stars and to the Sun.
Adding ICRF components straight onto Galactocentric components
would point the probes along the wrong Galactic axes and move the
Gliese 445 pass from about 1.7 ly to about 5.7 ly; the transform
is the point. Probes and stars share one frame and one epoch
convention (present day).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.constants import AU_TO_KM

# Solar gravitational parameter, km^3/s^2 (JPL DE440 value Horizons
# itself integrates with).
MU_SUN_KM3_S2 = 1.32712440041279419e11
OBLIQUITY_J2000_DEG = 23.4392911
KPC_TO_AU = 1000.0 * 206264.80624709636


@dataclass(frozen=True)
class EscapeRecord:
    """One pinned spacecraft escape record, validated at load."""

    name: str
    horizons_id: str
    epoch_jd_tdb: float
    epoch_utc: str
    frame: str
    center: str
    pos_km: np.ndarray
    vel_kms: np.ndarray
    v_inf_kms: np.ndarray
    citation: str
    source_url: str
    solution: str

    @property
    def dist_au(self) -> float:
        return float(np.linalg.norm(self.pos_km) / AU_TO_KM)

    @property
    def speed_kms(self) -> float:
        return float(np.linalg.norm(self.vel_kms))

    @property
    def v_inf_speed_kms(self) -> float:
        return float(np.linalg.norm(self.v_inf_kms))


def hyperbolic_excess_velocity(
    pos_km: np.ndarray, vel_kms: np.ndarray,
    mu_km3_s2: float = MU_SUN_KM3_S2,
) -> np.ndarray:
    """Outgoing asymptote velocity vector of a hyperbolic state.

    Raises for a bound state: an escape record for a bound orbit is
    a data defect, not a film input.
    """
    r = np.asarray(pos_km, dtype=np.float64)
    v = np.asarray(vel_kms, dtype=np.float64)
    if r.shape != (3,) or v.shape != (3,):
        raise ValueError("escape state vectors must be length 3")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(v))):
        raise ValueError("escape state vectors must be finite")
    r_norm = float(np.linalg.norm(r))
    v2 = float(np.dot(v, v))
    energy = 0.5 * v2 - mu_km3_s2 / r_norm
    if energy <= 0.0:
        raise ValueError(
            f"state is bound (specific energy {energy:g} km^2/s^2); "
            "no hyperbolic excess velocity exists")
    v_inf = math.sqrt(2.0 * energy)
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    if h_norm <= 0.0:
        raise ValueError("escape state has zero angular momentum")
    # Eccentricity vector points at periapsis; |e| > 1 here.
    e_vec = np.cross(v, h) / mu_km3_s2 - r / r_norm
    ecc = float(np.linalg.norm(e_vec))
    if ecc <= 1.0:
        raise ValueError(f"escape state eccentricity {ecc:g} is not hyperbolic")
    p_hat = e_vec / ecc
    q_hat = np.cross(h / h_norm, p_hat)
    # Outgoing asymptote true anomaly; sign follows the current
    # true anomaly so the branch is the one the craft is leaving on.
    nu_inf = math.acos(-1.0 / ecc)
    cos_nu = float(np.dot(p_hat, r / r_norm))
    sin_nu = float(np.dot(q_hat, r / r_norm))
    if sin_nu < 0.0:
        nu_inf = -nu_inf
    direction = math.cos(nu_inf) * p_hat + math.sin(nu_inf) * q_hat
    return v_inf * direction


def ecliptic_to_icrf(vec: np.ndarray) -> np.ndarray:
    """Rotate ecliptic J2000 coordinates into ICRF (+obliquity, X axis)."""
    obl = math.radians(OBLIQUITY_J2000_DEG)
    ce, se = math.cos(obl), math.sin(obl)
    rot = np.array(
        [[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]],
        dtype=np.float64)
    return np.asarray(vec, dtype=np.float64) @ rot.T


def load_escape_record(path: Path | str) -> EscapeRecord:
    """Load and validate one pinned escape record.

    The stored v_inf must match the state it was derived from, the
    citation must be present, and the frame/centre must be the
    declared Sun-centred ecliptic J2000 the lift assumes. A record
    that fails any of these is rejected, never repaired silently.
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"escape record {p} is not a JSON object")
    for key in ("name", "horizons_id", "epoch_jd_tdb", "epoch_utc",
                "frame", "center", "pos_km", "vel_kms", "v_inf_kms",
                "citation", "source_url"):
        if key not in raw:
            raise ValueError(f"escape record {p} missing {key!r}")
    if str(raw["frame"]).strip().lower() not in (
            "ecliptic j2000", "ecliptic of j2000.0"):
        raise ValueError(
            f"escape record {p} frame {raw['frame']!r} is not "
            "ecliptic J2000; the Galactic lift rotates that frame")
    if "sun" not in str(raw["center"]).strip().lower():
        raise ValueError(
            f"escape record {p} centre {raw['center']!r} is not "
            "the Sun; escape states are heliocentric")
    if not str(raw["citation"]).strip():
        raise ValueError(f"escape record {p} has no citation")
    pos = np.asarray(raw["pos_km"], dtype=np.float64)
    vel = np.asarray(raw["vel_kms"], dtype=np.float64)
    v_inf = np.asarray(raw["v_inf_kms"], dtype=np.float64)
    derived = hyperbolic_excess_velocity(pos, vel)
    if not np.allclose(v_inf, derived, rtol=1e-6, atol=1e-9):
        raise ValueError(
            f"escape record {p} stored v_inf {v_inf.tolist()} does "
            f"not match the state-derived {derived.tolist()}")
    return EscapeRecord(
        name=str(raw["name"]),
        horizons_id=str(raw["horizons_id"]),
        epoch_jd_tdb=float(raw["epoch_jd_tdb"]),
        epoch_utc=str(raw["epoch_utc"]),
        frame=str(raw["frame"]),
        center=str(raw["center"]),
        pos_km=pos,
        vel_kms=vel,
        v_inf_kms=v_inf,
        citation=str(raw["citation"]),
        source_url=str(raw["source_url"]),
        solution=str(raw.get("solution", "")),
    )


def galactocentric_state(
    record: EscapeRecord,
    r0_kpc: float = 8.178,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift an escape record to Galactocentric (pos_kpc, vel_kpc_myr).

    The heliocentric ICRS position offset and asymptotic velocity
    go through Astropy's Galactocentric transform at the film's
    ``r0_kpc``, exactly as tracked-star states do in
    ``sim_core.catalogues``. The transform adds the Sun's
    Galactocentric velocity; the Galactic potential takes over
    from there.
    """
    import astropy.units as u
    from astropy.coordinates import (
        CartesianDifferential,
        CartesianRepresentation,
        Galactocentric,
        SkyCoord,
    )

    pos_pc = ecliptic_to_icrf(record.pos_km) / AU_TO_KM / 206264.80624709636
    vel_kms = ecliptic_to_icrf(record.v_inf_kms)
    coord = SkyCoord(
        CartesianRepresentation(
            *(pos_pc * u.pc),
            differentials=CartesianDifferential(
                *(vel_kms * u.km / u.s))),
        frame="icrs",
    )
    gc = coord.transform_to(Galactocentric(galcen_distance=float(r0_kpc) * u.kpc))
    return (gc.cartesian.xyz.to(u.kpc).value.astype(np.float64),
            gc.velocity.d_xyz.to(u.kpc / u.Myr).value.astype(np.float64))


def parabolic_minimum(
    t: np.ndarray, d: np.ndarray,
) -> tuple[float, float]:
    """Refine a sampled minimum with a parabola through neighbours."""
    t_arr = np.asarray(t, dtype=np.float64)
    d_arr = np.asarray(d, dtype=np.float64)
    i = int(np.argmin(d_arr))
    if i == 0 or i == len(d_arr) - 1:
        return float(t_arr[i]), float(d_arr[i])
    y0, y1, y2 = float(d_arr[i - 1]), float(d_arr[i]), float(d_arr[i + 1])
    t0, t1, t2 = (float(v) for v in t_arr[i - 1:i + 2])
    # Newton form of the 3-point quadratic: exact on uneven sample
    # spacing, which variable-rate clocks produce.
    d01 = (y1 - y0) / (t1 - t0)
    d12 = (y2 - y1) / (t2 - t1)
    curv = (d12 - d01) / (t2 - t0)
    if curv <= 0.0:
        return t1, y1
    t_min = min(t2, max(t0, 0.5 * (t0 + t1) - d01 / (2.0 * curv)))
    return t_min, y0 + d01 * (t_min - t0) + curv * (t_min - t0) * (t_min - t1)


def encounter_minimum(
    t_yr: np.ndarray,
    pos_a_kpc: np.ndarray,
    pos_b_kpc: np.ndarray,
) -> dict[str, float]:
    """Closest approach between two integrated trajectories.

    Distances come from the integrated Galactocentric positions in
    kpc, converted to light-years. The year is parabolically
    refined on the sample grid the caller integrated, so the caller
    owns the sampling density near the encounter.
    """
    from sim_core.constants import PC_TO_LY

    rel = np.asarray(pos_a_kpc) - np.asarray(pos_b_kpc)
    dist_ly = np.linalg.norm(rel, axis=-1) * 1000.0 * PC_TO_LY
    year, dist = parabolic_minimum(np.asarray(t_yr, dtype=np.float64), dist_ly)
    return {"min_ly": float(dist), "year": float(year)}


def record_summary(record: EscapeRecord) -> dict[str, Any]:
    """Truth-summary block for one pinned escape record."""
    return {
        "name": record.name,
        "horizons_id": record.horizons_id,
        "epoch_jd_tdb": record.epoch_jd_tdb,
        "epoch_utc": record.epoch_utc,
        "frame": record.frame,
        "center": record.center,
        "dist_au": record.dist_au,
        "speed_kms": record.speed_kms,
        "v_inf_kms": record.v_inf_speed_kms,
        "v_inf_vector_kms": [float(v) for v in record.v_inf_kms],
        "solution": record.solution,
        "citation": record.citation,
        "source_url": record.source_url,
    }
