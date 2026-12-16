"""IAU rotational elements and body orientation (Phase 2, proposal A4).

Implements the IAU Working Group on Cartographic Coordinates and
Rotational Elements (WGCCRE) 2018 elements (Archinal et al. 2019,
Celest. Mech. Dyn. Astr. 130:22): pole right ascension and declination
as linear functions of T (centuries past J2000 TT), and the prime
meridian angle W as a linear function of d (days past J2000 TT).

    alpha(T) = alpha0 + alpha_dot * T
    delta(T) = delta0 + delta_dot * T
    W(d)     = W0 + W_dot * d

The rotation from body-fixed coordinates to the ICRF is the standard
IAU construction R = Rz(alpha + 90 deg) Rx(90 deg - delta) Rz(W),
whose third column is the pole unit vector
(cos delta cos alpha, cos delta sin alpha, sin delta).

Notes on scope: Neptune's full 2018 elements carry additional periodic
terms in the node longitude; the linear form used here is the published
mean pole and is labelled as such. The Moon's elements are the mean
elements (libration terms are not modelled). Bodies not in the table
raise KeyError rather than guessing an orientation.

Pure NumPy, no package imports: Blender-side code loads this file by
path (the sheet_mesh pattern) because sim_core's package __init__ is
not importable inside Blender.
"""

from __future__ import annotations

import numpy as np

J2000_JD_TT = 2451545.0
OBLIQUITY_DEG = 23.4392911
MAX_VISUAL_REV_PER_FRAME = 0.25

# Mean sidereal orbital periods (days) for solar-day observable calculations.
ORBITAL_PERIOD_DAYS: dict[str, float] = {
    "mercury": 87.9691,
    "venus": 224.701,
    "earth": 365.25636,
    "moon": 27.321661,
    "mars": 686.980,
    "jupiter": 4332.589,
    "saturn": 10759.22,
    "uranus": 30685.4,
    "neptune": 60189.0,
    "pluto": 90560.0,
}

# name -> (alpha0 deg, alpha_dot deg/cy, delta0 deg, delta_dot deg/cy,
#          W0 deg, W_dot deg/day)
IAU_ELEMENTS: dict[str, tuple[float, float, float, float, float, float]] = {
    "sun": (286.13, 0.0, 63.87, 0.0, 84.176, 14.1844000),
    "mercury": (281.0097, -0.0328, 61.4464, -0.0049, 329.5469, 6.1385025),
    "venus": (272.76, 0.0, 67.16, 0.0, 160.20, -1.4813688),
    "earth": (0.00, -0.641, 90.00, -0.557, 190.147, 360.9856235),
    "moon": (269.9949, 0.0, 66.5392, 0.0, 38.3213, 13.17635815),
    "mars": (317.269202, -0.10927547, 54.432516, -0.05827105, 176.049863, 350.891982443331),
    "jupiter": (268.056983, -0.006499, 64.495532, 0.002413, 284.95, 870.5360000),
    "saturn": (40.59545, -0.05728, 83.53821, -0.00729, 38.90, 810.7939024),
    "uranus": (257.311, 0.0, -15.175, 0.0, 203.81, -501.1600928),
    "neptune": (299.36, 0.0, 43.46, 0.0, 249.52, 536.3128492),
    "pluto": (132.993, 0.0, -6.163, 0.0, 302.695, 56.3625225),
    "io": (268.05, 0.0, 64.50, 0.0, 200.39, 203.4889554),
    "europa": (268.08, 0.0, 64.51, 0.0, 36.02, 101.3747247),
    "ganymede": (268.20, 0.0, 64.57, 0.0, 44.06, 50.3176082),
    "callisto": (268.72, 0.0, 64.83, 0.0, 259.51, 16.5710712),
    "titan": (36.41, 0.0, 83.94, 0.0, 163.27, 22.5769755),
    "enceladus": (40.66, 0.0, 83.54, 0.0, 6.32, 262.7318996),
}


def _key(body: str) -> str:
    k = body.strip().lower().replace(" ", "_")
    if k not in IAU_ELEMENTS:
        raise KeyError(f"no IAU 2018 elements for body {body!r}")
    return k


def elements_at(body: str, jd_tt: float) -> tuple[float, float, float]:
    """(alpha_deg, delta_deg, W_deg) of the body at Julian date (TT)."""
    a0, adot, d0, ddot, w0, wdot = IAU_ELEMENTS[_key(body)]
    T = (float(jd_tt) - J2000_JD_TT) / 36525.0
    d = float(jd_tt) - J2000_JD_TT
    return a0 + adot * T, d0 + ddot * T, (w0 + wdot * d) % 360.0


def pole_vector(body: str, jd_tt: float) -> np.ndarray:
    """Unit ICRF vector of the body's north pole at the given date."""
    alpha, delta, _ = elements_at(body, jd_tt)
    a, dl = np.radians(alpha), np.radians(delta)
    return np.array(
        [np.cos(dl) * np.cos(a), np.cos(dl) * np.sin(a), np.sin(dl)],
        dtype=np.float64,
    )


def _rz(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_matrix(body: str, jd_tt: float) -> np.ndarray:
    """Body-fixed -> ICRF rotation matrix at the given date (TT)."""
    alpha, delta, w = elements_at(body, jd_tt)
    return _rz(alpha + 90.0) @ _rx(90.0 - delta) @ _rz(w)


def _matrix_to_quaternion(m: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a (w, x, y, z) unit quaternion."""
    tr = float(np.trace(m))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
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


def rotation_quaternion(body: str, jd_tt: float) -> np.ndarray:
    """(w, x, y, z) unit quaternion of rotation_matrix."""
    return _matrix_to_quaternion(rotation_matrix(body, jd_tt))


def ecliptic_north_icrf() -> np.ndarray:
    """Unit vector of the ecliptic north pole in ICRF coordinates."""
    e = np.radians(OBLIQUITY_DEG)
    return np.array([0.0, -np.sin(e), np.cos(e)], dtype=np.float64)


def spin_vector(body: str, jd_tt: float) -> np.ndarray:
    """Unit vector along the body's spin angular velocity.

    The IAU pole always points north of the invariable plane, so for
    retrograde rotators (W decreasing: Venus, Uranus, Pluto) the spin
    vector is the negative of the pole vector.
    """
    pole = pole_vector(body, jd_tt)
    return pole if IAU_ELEMENTS[_key(body)][5] > 0.0 else -pole


def axial_tilt_deg(body: str, jd_tt: float) -> float:
    """Axial tilt: angle between the spin vector and the ecliptic north
    pole. (Measured against the ecliptic; a body's tilt against its own
    orbit normal differs by that orbit's inclination.) Earth 23.44,
    Uranus 97.7, Venus about 178.6."""
    cosang = float(np.clip(np.dot(spin_vector(body, jd_tt), ecliptic_north_icrf()), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))


def subsolar_lat_deg(body: str, jd_tt: float, sun_dir_icrf: np.ndarray) -> float:
    """Latitude of the subsolar point given the unit vector to the Sun."""
    s = np.asarray(sun_dir_icrf, dtype=np.float64)
    s = s / np.linalg.norm(s)
    return float(np.degrees(np.arcsin(np.clip(np.dot(pole_vector(body, jd_tt), s), -1.0, 1.0))))


def subsolar_lon_deg(body: str, jd_tt: float, sun_dir_icrf: np.ndarray) -> float:
    """Planetocentric east longitude (-180..180 deg) of the subsolar point."""
    s = np.asarray(sun_dir_icrf, dtype=np.float64)
    s = s / np.linalg.norm(s)
    s_body = rotation_matrix(body, jd_tt).T @ s
    return float(np.degrees(np.arctan2(s_body[1], s_body[0])))


def damped_prime_meridian_angles(
    body: str,
    jd_tt_array: np.ndarray,
    max_rev_per_frame: float = MAX_VISUAL_REV_PER_FRAME,
    damped_spin_rev_per_sec: float | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Prime-meridian angles (deg) clamped to <= max_rev_per_frame per frame (Option 2B)."""
    jd = np.asarray(jd_tt_array, dtype=np.float64)
    _, _, _, _, w0, wdot = IAU_ELEMENTS[_key(body)]
    w_true = w0 + wdot * (jd - J2000_JD_TT)
    if len(jd) <= 1:
        return w_true % 360.0
    cap_deg = float(max_rev_per_frame) * 360.0
    if damped_spin_rev_per_sec is not None and float(fps) > 0.0:
        cap_deg = min(cap_deg, float(damped_spin_rev_per_sec) * 360.0 / float(fps))
    w_vis = np.empty_like(w_true)
    w_vis[0] = w_true[0]
    deltas = np.diff(w_true)
    clamped = np.clip(deltas, -cap_deg, cap_deg)
    w_vis[1:] = w_true[0] + np.cumsum(clamped)
    return w_vis % 360.0


def rotation_matrices_sequence(
    body: str,
    jd_tt_array: np.ndarray,
    spin_mode: str = "true",
    max_rev_per_frame: float = MAX_VISUAL_REV_PER_FRAME,
    damped_spin_rev_per_sec: float | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Per-frame (N, 3, 3) body-fixed -> ICRF rotation matrices with optional spin damping.

    Under ``spin_mode == "damped_visual"``, the exact IAU pole (alpha, delta) is
    preserved on every frame while the prime-meridian rate is clamped to
    ``<= max_rev_per_frame`` (0.25 rev/frame default).
    """
    jd = np.asarray(jd_tt_array, dtype=np.float64)
    key = _key(body)
    a0, adot, d0, ddot, w0, wdot = IAU_ELEMENTS[key]
    if spin_mode == "damped_visual":
        w_arr = damped_prime_meridian_angles(
            key,
            jd,
            max_rev_per_frame=max_rev_per_frame,
            damped_spin_rev_per_sec=damped_spin_rev_per_sec,
            fps=fps,
        )
    else:
        w_arr = (w0 + wdot * (jd - J2000_JD_TT)) % 360.0

    mats = np.zeros((len(jd), 3, 3), dtype=np.float64)
    for idx, jd_val in enumerate(jd):
        t_cy = (float(jd_val) - J2000_JD_TT) / 36525.0
        alpha = a0 + adot * t_cy
        delta = d0 + ddot * t_cy
        mats[idx] = _rz(alpha + 90.0) @ _rx(90.0 - delta) @ _rz(float(w_arr[idx]))
    return mats


def rotation_quaternions_sequence(
    body: str,
    jd_tt_array: np.ndarray,
    spin_mode: str = "true",
    max_rev_per_frame: float = MAX_VISUAL_REV_PER_FRAME,
    damped_spin_rev_per_sec: float | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Per-frame (N, 4) (w, x, y, z) quaternions with continuous hemisphere sign."""
    mats = rotation_matrices_sequence(
        body,
        jd_tt_array,
        spin_mode=spin_mode,
        max_rev_per_frame=max_rev_per_frame,
        damped_spin_rev_per_sec=damped_spin_rev_per_sec,
        fps=fps,
    )
    quats = np.zeros((len(mats), 4), dtype=np.float64)
    for idx in range(len(mats)):
        q = _matrix_to_quaternion(mats[idx])
        if idx > 0 and float(np.dot(q, quats[idx - 1])) < 0.0:
            q = -q
        quats[idx] = q
    return quats


def ring_opening_deg(body: str, jd_tt: float, observer_dir_icrf: np.ndarray) -> float:
    """Signed ring-plane opening angle toward an observer.

    The ring plane is perpendicular to the pole; the opening angle is
    the observer's elevation above that plane (0 = edge-on).
    """
    o = np.asarray(observer_dir_icrf, dtype=np.float64)
    o = o / np.linalg.norm(o)
    return float(np.degrees(np.arcsin(np.clip(np.dot(pole_vector(body, jd_tt), o), -1.0, 1.0))))


def sidereal_period_days(body: str) -> float:
    """Signed sidereal rotation period in days (negative = retrograde)."""
    return 360.0 / IAU_ELEMENTS[_key(body)][5]


def solar_day_days(body: str, orbital_period_days: float) -> float:
    """Signed mean solar day from the sidereal period and orbital period.

    1/P_solar = 1/P_sidereal - 1/P_orbital with signed periods; for
    Venus (P_sidereal = -243.02 d, P_orbital = 224.70 d) this returns
    about -116.75 d, whose magnitude is the familiar solar day and
    whose sign marks the retrograde cycle.
    """
    p_sid = sidereal_period_days(body)
    return 1.0 / (1.0 / p_sid - 1.0 / float(orbital_period_days))
