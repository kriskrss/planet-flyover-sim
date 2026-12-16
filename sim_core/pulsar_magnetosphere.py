"""Oblique-rotator pulsar magnetosphere (Rig v6 Phase 6, P6.6).

A neutron star spins about +z. Its magnetic axis mu is inclined by
alpha_mag and sweeps around the spin axis, carrying twin emission
cones, closed dipole loops inside the light cylinder, and open
polar-cap field lines that sweep backward past it. The light
cylinder radius R_LC = cP/(2 pi) is where co-rotation would reach
light speed; field lines crossing it cannot close.

Display units: star radius 1, light cylinder at a declared
compressed radius (the true Crab ratio R_LC/R_NS is about 160, far
too wide to read on screen). The compression and the visual spin
slowdown are both disclosed numbers, computed here (truth rule
T6.6: a pulsar faster than 5 Hz is drawn damped_visual so 30 fps
video never aliases the true spin).
"""

from __future__ import annotations

import math

import numpy as np

C_KM_S = 299792.458

#: Crab pulsar proof values: period 33.7 ms (29.7 Hz), magnetic
#: inclination about 60 deg (declared model value), radius taken
#: as 10 km for the light-cylinder ratio.
CRAB_PERIOD_S = 0.0337
CRAB_ALPHA_MAG_DEG = 60.0
CRAB_RADIUS_KM = 10.0
#: Damped visual spin for the proof film, revolutions per second.
VISUAL_REV_PER_SEC = 0.40
#: Display light-cylinder radius in star radii (compressed).
DISPLAY_R_LC = 4.0
#: Beam cone half angle, degrees (declared display value).
BEAM_HALF_ANGLE_DEG = 11.0


def light_cylinder_radius_km(period_s: float) -> float:
    """R_LC = cP/(2 pi). Crab (33.7 ms) gives about 1,608 km."""
    if period_s <= 0:
        raise ValueError("period_s must be positive")
    return C_KM_S * float(period_s) / (2.0 * math.pi)


def polar_cap_half_angle_deg(period_s: float,
                             radius_km: float = CRAB_RADIUS_KM) -> float:
    """True polar-cap half angle: sin^2(theta_pc) = R_NS / R_LC.

    The last closed field line foots at theta_pc from the magnetic
    pole. Crab: about 4.5 deg. Display footpoints are widened by
    the same compression that shrinks R_LC; the true angle is the
    number cards may quote.
    """
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    ratio = float(radius_km) / light_cylinder_radius_km(period_s)
    if ratio >= 1.0:
        raise ValueError("star radius reaches the light cylinder")
    return math.degrees(math.asin(math.sqrt(ratio)))


def magnetic_axis(t_sec: float, alpha_mag_deg: float = CRAB_ALPHA_MAG_DEG,
                  visual_rev_per_sec: float = VISUAL_REV_PER_SEC,
                  phase0_rad: float = 0.0) -> np.ndarray:
    """Unit magnetic axis mu(t), inclined alpha from spin axis +z."""
    if not 0.0 < alpha_mag_deg < 90.0:
        raise ValueError("alpha_mag_deg must be in (0, 90) for an "
                         "oblique rotator")
    alpha = math.radians(float(alpha_mag_deg))
    phase = float(phase0_rad) + 2.0 * math.pi * float(visual_rev_per_sec) * float(t_sec)
    return np.array([
        math.sin(alpha) * math.cos(phase),
        math.sin(alpha) * math.sin(phase),
        math.cos(alpha),
    ])


def _basis_around(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to axis and each other."""
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(helper, axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    return e1, e2


def dipole_line_points(
    l_shell: float,
    mu: np.ndarray,
    azimuth_rad: float = 0.0,
    star_radius: float = 1.0,
    n: int = 129,
) -> np.ndarray:
    """One closed dipole loop r = L sin^2(theta_mag), display units.

    ``l_shell`` is the equatorial crossing radius in star radii.
    Points run footpoint to footpoint in the meridian plane at
    ``azimuth_rad`` around mu; endpoints sit on the star surface.
    """
    if l_shell <= star_radius or star_radius <= 0 or n < 8:
        raise ValueError("l_shell > star_radius > 0 and n >= 8 required")
    mu = np.asarray(mu, dtype=float)
    mu = mu / np.linalg.norm(mu)
    e1, e2 = _basis_around(mu)
    meridian = math.cos(azimuth_rad) * e1 + math.sin(azimuth_rad) * e2
    theta_max = math.asin(math.sqrt(float(star_radius) / float(l_shell)))
    theta = np.linspace(theta_max, math.pi - theta_max, int(n))
    r = float(l_shell) * np.sin(theta) ** 2
    return (np.outer(r * np.cos(theta), mu)
            + np.outer(r * np.sin(theta), meridian))


def closed_loop_set(
    mu: np.ndarray,
    r_lc_display: float = DISPLAY_R_LC,
    star_radius: float = 1.0,
) -> list[tuple[float, float, np.ndarray]]:
    """The 12 closed loops: 3 L shells inside R_LC x 4 meridians.

    Shells sit at 0.35, 0.6 and 0.85 of the display light cylinder
    so the closed zone visibly ends before the boundary ring.
    """
    if r_lc_display <= star_radius:
        raise ValueError("display light cylinder must clear the star")
    out = []
    for frac in (0.35, 0.6, 0.85):
        l_shell = max(float(r_lc_display) * frac, float(star_radius) * 1.15)
        for k in range(4):
            az = k * math.pi / 2.0 + frac  # stagger meridians per shell
            out.append((float(l_shell), float(az),
                        dipole_line_points(l_shell, mu, az, star_radius)))
    return out


def open_field_line_points(
    mu: np.ndarray,
    azimuth_rad: float,
    hemisphere: float = 1.0,
    r_lc_display: float = DISPLAY_R_LC,
    star_radius: float = 1.0,
    r_max_factor: float = 1.8,
    n: int = 97,
) -> np.ndarray:
    """One open polar-cap line sweeping back past the light cylinder.

    Starts at the display polar cap (footpoint colatitude from the
    display ratio R_NS/R_LC, widened by compression), follows the
    dipole outward, then bends azimuthally backward by
    -(r - R_LC)/R_LC radians past the light cylinder: the field
    cannot co-rotate there, so the line trails into a spiral.
    """
    if hemisphere not in (1.0, -1.0):
        raise ValueError("hemisphere must be +1 or -1")
    if r_lc_display <= star_radius or r_max_factor <= 1.0 or n < 8:
        raise ValueError("need R_LC > star radius, r_max_factor > 1, n >= 8")
    mu = np.asarray(mu, dtype=float)
    mu = mu / np.linalg.norm(mu)
    pole = hemisphere * mu
    e1, e2 = _basis_around(pole)
    # Footpoint direction at display polar-cap colatitude.
    theta_pc = math.asin(math.sqrt(float(star_radius) / float(r_lc_display)))
    foot_dir = (math.cos(theta_pc) * pole
                + math.sin(theta_pc) * (math.cos(azimuth_rad) * e1
                                        + math.sin(azimuth_rad) * e2))
    r = np.exp(np.linspace(math.log(float(star_radius)),
                           math.log(float(r_lc_display) * float(r_max_factor)),
                           int(n)))
    # Direction opens away from the pole as the line leaves: blend
    # from footpoint direction toward the equatorial sweep plane.
    open_frac = np.clip((r - star_radius)
                        / (r_lc_display * r_max_factor - star_radius), 0.0, 1.0)
    radial = (math.cos(azimuth_rad) * e1 + math.sin(azimuth_rad) * e2)
    dirs = (np.outer(1.0 - 0.55 * open_frac, foot_dir)
            + np.outer(0.55 * open_frac, radial + 0.35 * pole))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    points = dirs * r[:, None]
    # Retardation sweep-back about the spin axis past R_LC.
    sweep = -np.maximum(r - float(r_lc_display), 0.0) / float(r_lc_display)
    cos_s, sin_s = np.cos(sweep), np.sin(sweep)
    x = points[:, 0] * cos_s - points[:, 1] * sin_s
    y = points[:, 0] * sin_s + points[:, 1] * cos_s
    points[:, 0], points[:, 1] = x, y
    return points


def open_line_set(
    mu: np.ndarray,
    r_lc_display: float = DISPLAY_R_LC,
    star_radius: float = 1.0,
) -> list[tuple[float, float, np.ndarray]]:
    """The 16 open lines: 8 azimuths around each magnetic pole."""
    out = []
    for hemisphere in (1.0, -1.0):
        for k in range(8):
            az = k * math.pi / 4.0
            out.append((float(hemisphere), float(az),
                        open_field_line_points(
                            mu, az, hemisphere, r_lc_display, star_radius)))
    return out


def beam_axis(mu: np.ndarray, hemisphere: float = 1.0) -> np.ndarray:
    """Unit beam axis: along +mu (north) or -mu (south)."""
    if hemisphere not in (1.0, -1.0):
        raise ValueError("hemisphere must be +1 or -1")
    mu = np.asarray(mu, dtype=float)
    return hemisphere * mu / np.linalg.norm(mu)


def beam_crossing_intensity(
    t_sec: float,
    observer_dir: np.ndarray,
    alpha_mag_deg: float = CRAB_ALPHA_MAG_DEG,
    visual_rev_per_sec: float = VISUAL_REV_PER_SEC,
    half_angle_deg: float = BEAM_HALF_ANGLE_DEG,
    phase0_rad: float = 0.0,
) -> float:
    """Lighthouse pulse strength 0..1 as beams sweep the observer.

    Gaussian in the angle between each beam axis and the observer
    direction, width set by the cone half angle. Peaks once per
    beam per visual revolution when geometry allows.
    """
    obs = np.asarray(observer_dir, dtype=float)
    obs = obs / np.linalg.norm(obs)
    mu = magnetic_axis(t_sec, alpha_mag_deg, visual_rev_per_sec, phase0_rad)
    sigma = math.radians(float(half_angle_deg))
    total = 0.0
    for hemisphere in (1.0, -1.0):
        cosang = float(np.clip(beam_axis(mu, hemisphere) @ obs, -1.0, 1.0))
        ang = math.acos(cosang)
        total += math.exp(-0.5 * (ang / sigma) ** 2)
    return min(total, 1.0)


def spin_disclosure(period_s: float = CRAB_PERIOD_S,
                    visual_rev_per_sec: float = VISUAL_REV_PER_SEC,
                    fps: float = 30.0) -> dict:
    """Damped-visual spin numbers and disclosure (truth rule T6.6).

    A true spin above 5 Hz must be drawn damped; the visual rate
    must stay under fps/6 so the sweep never strobes. Returns the
    slowdown factor and the script/card wording.
    """
    if period_s <= 0 or visual_rev_per_sec <= 0 or fps <= 0:
        raise ValueError("period, visual rate and fps must be positive")
    true_hz = 1.0 / float(period_s)
    errors = []
    if true_hz > 5.0 and visual_rev_per_sec >= true_hz:
        errors.append("spin above 5 Hz must use damped_visual")
    if visual_rev_per_sec > fps / 6.0:
        errors.append("visual spin exceeds fps/6 Nyquist guard")
    slowdown = true_hz / float(visual_rev_per_sec)
    return {
        "true_hz": true_hz,
        "visual_rev_per_sec": float(visual_rev_per_sec),
        "spin_mode": "damped_visual",
        "slowdown_x": slowdown,
        "errors": errors,
        "disclosure": (
            f"Spin slowed {slowdown:,.0f} times for the camera: "
            f"{true_hz:.1f} turns a second drawn at "
            f"{visual_rev_per_sec:g} turns a second."),
    }


# ------------------------------------------------------- multi-angle arcs
# D5 keeps one continuous shot; the multi-angle payoff comes from
# bar-synced quintic arcs between card gaps. Quintic easing has zero
# velocity and acceleration at both ends (C2), so the camera settles
# into each card read instead of whipping through it.

def quintic_ease(u: float) -> float:
    """C2 ease 10u^3 - 15u^4 + 6u^5 on [0, 1], peak slope 1.875."""
    t = min(max(float(u), 0.0), 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


#: Default proof-film arc waypoints: (u, elevation_deg, azimuth_deg).
#: Frame 0 low (beam sweeps camera), climb to near-polar over the
#: light cylinder, back to oblique, close at the start elevation
#: with azimuth advanced a full turn for a seamless loop.
DEFAULT_ARC_WAYPOINTS = (
    (0.00, 14.0, 0.0),
    (0.30, 14.0, 55.0),
    (0.44, 78.0, 115.0),
    (0.54, 78.0, 170.0),
    (0.66, 30.0, 230.0),
    (0.88, 30.0, 295.0),
    (1.00, 14.0, 360.0),
)


def arc_pose(u: float,
             waypoints=DEFAULT_ARC_WAYPOINTS) -> tuple[float, float]:
    """(elevation_deg, azimuth_deg) at film fraction u, quintic arcs."""
    t = min(max(float(u), 0.0), 1.0)
    pts = sorted(waypoints)
    if t <= pts[0][0]:
        return float(pts[0][1]), float(pts[0][2])
    for (u0, e0, a0), (u1, e1, a1) in zip(pts, pts[1:]):
        if t <= u1:
            s = quintic_ease((t - u0) / (u1 - u0)) if u1 > u0 else 1.0
            return e0 + (e1 - e0) * s, a0 + (a1 - a0) * s
    return float(pts[-1][1]), float(pts[-1][2])


def check_multi_angle_arcs(
    duration_sec: float,
    waypoints=DEFAULT_ARC_WAYPOINTS,
    max_sweep_deg: float = 65.0,
    max_peak_deg_per_sec: float = 38.0,
    min_segment_sec: float = 1.8,
) -> list[str]:
    """Errors for an arc plan. Empty is pass.

    Each segment sweeps at most max_sweep_deg (the larger of the
    elevation and azimuth moves), lasts at least min_segment_sec,
    and its quintic peak rate 1.875 * sweep / seconds stays under
    the motion-sickness cap. The loop must close: end elevation
    equals start, azimuth advances a whole number of turns.
    """
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    errors: list[str] = []
    pts = sorted(waypoints)
    for (u0, e0, a0), (u1, e1, a1) in zip(pts, pts[1:]):
        seconds = (u1 - u0) * float(duration_sec)
        sweep = max(abs(e1 - e0), abs(a1 - a0))
        if sweep > max_sweep_deg:
            errors.append(
                f"arc u {u0:.2f}->{u1:.2f} sweeps {sweep:.0f} deg, "
                f"cap {max_sweep_deg:.0f}")
        if seconds < min_segment_sec:
            errors.append(
                f"arc u {u0:.2f}->{u1:.2f} lasts {seconds:.1f} s, "
                f"floor {min_segment_sec:.1f} s")
        peak = 1.875 * sweep / seconds if seconds > 0 else math.inf
        if peak > max_peak_deg_per_sec:
            errors.append(
                f"arc u {u0:.2f}->{u1:.2f} peak rate {peak:.0f} deg/s, "
                f"cap {max_peak_deg_per_sec:.0f}")
    if abs(pts[-1][1] - pts[0][1]) > 1e-9:
        errors.append("loop does not close: end elevation differs "
                      "from start")
    turns = (pts[-1][2] - pts[0][2]) / 360.0
    if abs(turns - round(turns)) > 1e-9:
        errors.append("loop does not close: azimuth advance is not "
                      "a whole number of turns")
    return errors


def crab_proof_numbers(duration_sec: float = 45.0) -> dict:
    """Computed truth numbers for the pulsar proof film."""
    spin = spin_disclosure()
    return {
        "period_s": CRAB_PERIOD_S,
        "true_hz": spin["true_hz"],
        "alpha_mag_deg": CRAB_ALPHA_MAG_DEG,
        "light_cylinder_km": light_cylinder_radius_km(CRAB_PERIOD_S),
        "light_cylinder_over_radius": (
            light_cylinder_radius_km(CRAB_PERIOD_S) / CRAB_RADIUS_KM),
        "polar_cap_half_angle_deg": polar_cap_half_angle_deg(CRAB_PERIOD_S),
        "display_r_lc_star_radii": DISPLAY_R_LC,
        "visual_rev_per_sec": VISUAL_REV_PER_SEC,
        "slowdown_x": spin["slowdown_x"],
        "spin_mode": spin["spin_mode"],
        "arc_errors": check_multi_angle_arcs(duration_sec),
        "disclosure": spin["disclosure"],
    }
