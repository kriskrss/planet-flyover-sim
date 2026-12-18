"""Dipole magnetosphere and Shue et al. 1998 magnetopause (Rig v4 F6.1).

Shue, Song, Russell et al., JGR 103, 1998: standoff distance and
flaring parameter from solar-wind dynamic pressure and IMF Bz.
Auroral oval latitude is a declared empirical approximation.
"""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_KM = 6_371.0
GEO_RADIUS_RE = 6.6


def dynamic_pressure_npa(density_cm3: float, speed_km_s: float) -> float:
    """Solar-wind dynamic pressure, nPa. P = 1.6726e-6 * n * v^2."""
    if density_cm3 < 0 or speed_km_s < 0:
        raise ValueError("density and speed must be non-negative")
    return 1.6726e-6 * density_cm3 * speed_km_s ** 2


def shue98(p_dyn_npa: float, bz_nt: float) -> tuple[float, float]:
    """Return (r0 standoff in Earth radii, alpha flaring parameter)."""
    if p_dyn_npa <= 0:
        raise ValueError("dynamic pressure must be positive")
    r0 = (10.7 + 1.29 * math.tanh(0.184 * (bz_nt + 8.14))) \
        * p_dyn_npa ** (-1.0 / 6.6)
    alpha = (0.58 - 0.007 * bz_nt) * (1.0 + 0.024 * math.log(p_dyn_npa))
    return r0, alpha


def magnetopause_radius_re(theta_rad: float, r0: float, alpha: float) -> float:
    """Shue surface radius at angle theta from the Sun-Earth line."""
    denom = 1.0 + math.cos(theta_rad)
    if denom <= 1e-9:
        return math.inf
    return r0 * (2.0 / denom) ** alpha


def magnetopause_shell(r0: float, alpha: float, n_theta: int = 25,
                       n_phi: int = 49, theta_max_deg: float = 150.0) -> np.ndarray:
    """Shell points in Earth radii, x toward the Sun."""
    thetas = np.linspace(0.0, math.radians(theta_max_deg), n_theta)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi)
    pts = []
    for theta in thetas:
        r = magnetopause_radius_re(float(theta), r0, alpha)
        for phi in phis:
            pts.append((r * math.cos(theta),
                        r * math.sin(theta) * math.cos(phi),
                        r * math.sin(theta) * math.sin(phi)))
    return np.array(pts)

def magnetopause_shell_faces(n_theta: int = 25,
                             n_phi: int = 49) -> list[tuple[int, int, int, int]]:
    """Quad faces for magnetopause_shell points (theta-major grid).

    The shell points alone render as nothing; the Rig v5 review found
    the Blender builder shipped vertices with no faces. Phi wraps by
    the duplicated seam column, so faces stop at n_phi - 1.
    """
    faces = []
    for i in range(n_theta - 1):
        for j in range(n_phi - 1):
            a = i * n_phi + j
            b = a + 1
            c = a + n_phi
            d = c + 1
            faces.append((a, b, d, c))
    return faces


def dipole_field_line(l_shell: float, n: int = 101) -> np.ndarray:
    """Dipole field line r = L cos^2(lat), points in Earth radii.

    x toward the Sun, z north. Latitudes where r < 1 are dropped.
    """
    lat_max = math.acos(math.sqrt(1.0 / l_shell)) if l_shell >= 1.0 else 0.0
    lats = np.linspace(-lat_max, lat_max, n)
    r = l_shell * np.cos(lats) ** 2
    return np.column_stack([r * np.cos(lats), np.zeros_like(r),
                            r * np.sin(lats)])


def auroral_oval_latitude_deg(p_dyn_npa: float, bz_nt: float) -> float:
    """Equatorward auroral boundary, magnetic latitude, empirical model.

    Declared approximation: quiet oval near 66.5 deg, expands equatorward
    with pressure and southward Bz. Not a fitted oval model.
    """
    if p_dyn_npa <= 0:
        raise ValueError("dynamic pressure must be positive")
    lat = 66.5 - 2.2 * math.log10(p_dyn_npa) + 0.35 * bz_nt
    return max(45.0, min(75.0, lat))


def is_g5_compression(density_cm3: float, speed_km_s: float,
                      bz_nt: float) -> bool:
    r0, _ = shue98(dynamic_pressure_npa(density_cm3, speed_km_s), bz_nt)
    return speed_km_s >= 800.0 and r0 < GEO_RADIUS_RE


def disclosure() -> str:
    return ("Magnetopause uses the Shue et al. 1998 analytic model. "
            "Auroral oval latitude is an empirical approximation. "
            "Field lines are a centred dipole.")


# ---------------------------------------------------------------------------
# Rig v6 Phase 3 part B: hero Earth magnetosphere geometry (pure math).
#
# Frame: x toward the Sun, z north (rotation axis), units Earth radii.
# The dipole axis tilts ~11 deg from the rotation axis; auroral ovals
# sit around the magnetic poles, offset slightly anti-sunward (the real
# oval is displaced toward midnight). Solar-wind streaks flow in -x and
# are pushed outside the Shue surface, so no streak crosses the
# magnetopause it is drawn deflecting around.
# ---------------------------------------------------------------------------

#: Dipole tilt from the rotation axis, degrees (IGRF dipole term).
DIPOLE_TILT_DEG = 11.0
#: Bow-shock standoff as a multiple of the magnetopause standoff.
#: Declared visual approximation of the usual ~1.3 ratio.
BOW_SHOCK_STANDOFF_FACTOR = 1.30
#: Default L shells drawn as glowing dipole loops; 6.6 is GEO.
DIPOLE_LOOP_L_SHELLS = (2.0, 3.5, 5.0, 6.6, 8.5)


def _rotate_z(points: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T


def _rotate_y(points: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return points @ rot.T


def dipole_footpoint_latitude_deg(l_shell: float) -> float:
    """Magnetic latitude where an L shell meets the surface, degrees.

    r = L cos^2(lat) = 1 gives lat = acos(sqrt(1/L)): L 6.6 (GEO)
    foots at 67.1 deg, inside the auroral oval band.
    """
    if l_shell < 1.0:
        raise ValueError("l_shell must be >= 1")
    return math.degrees(math.acos(math.sqrt(1.0 / float(l_shell))))


def dipole_loop_points(
    l_shell: float,
    azimuth_deg: float = 0.0,
    tilt_deg: float = DIPOLE_TILT_DEG,
    n: int = 129,
) -> np.ndarray:
    """One dipole loop in a meridian plane at ``azimuth_deg``.

    Starts from dipole_field_line (x-z plane), rotates it around z to
    the requested meridian, then tilts the whole loop by the dipole
    tilt around y so every loop shares one magnetic axis. Endpoints
    sit on the unit sphere (r = 1 RE) at the footpoint latitude.
    """
    line = dipole_field_line(float(l_shell), n=int(n))
    return _rotate_y(_rotate_z(line, azimuth_deg), tilt_deg)


def dipole_loop_set(
    l_shells: tuple[float, ...] = DIPOLE_LOOP_L_SHELLS,
    azimuths_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0,
                                       180.0, 225.0, 270.0, 315.0),
    tilt_deg: float = DIPOLE_TILT_DEG,
    n: int = 129,
) -> list[tuple[float, float, np.ndarray]]:
    """(L shell, azimuth, points) for every drawn dipole loop.

    Eight meridians by default: loops read as a 3D cage from any
    camera angle instead of one invisible plane of lines (the Phase 3
    defect). Outer loops get fewer azimuths in the builder if the
    frame crowds; the geometry here stays complete.
    """
    return [(float(l_shell), float(az),
             dipole_loop_points(l_shell, az, tilt_deg, n))
            for l_shell in l_shells for az in azimuths_deg]


def auroral_oval_points(
    latitude_deg: float,
    hemisphere: str = "north",
    radius_re: float = 1.03,
    tilt_deg: float = DIPOLE_TILT_DEG,
    nightside_offset_re: float = 0.06,
    n: int = 160,
) -> np.ndarray:
    """Closed auroral oval ring around one magnetic pole.

    ``latitude_deg`` is the magnetic latitude of the oval (from
    auroral_oval_latitude_deg); the ring is the small circle at that
    latitude about the tilted magnetic pole, shifted anti-sunward by
    ``nightside_offset_re`` and re-normalised onto the shell of radius
    ``radius_re`` (default just above the surface so the curtain base
    clears the textured Earth). First and last points coincide.
    """
    if hemisphere not in ("north", "south"):
        raise ValueError("hemisphere must be 'north' or 'south'")
    if not 0.0 < abs(float(latitude_deg)) < 90.0:
        raise ValueError("latitude_deg must be in (0, 90) by magnitude")
    if radius_re <= 0:
        raise ValueError("radius_re must be positive")
    lat = math.radians(abs(float(latitude_deg)))
    sign = 1.0 if hemisphere == "north" else -1.0
    ang = np.linspace(0.0, 2.0 * math.pi, int(n) + 1)
    ring = np.column_stack([
        math.cos(lat) * np.cos(ang),
        math.cos(lat) * np.sin(ang),
        np.full_like(ang, sign * math.sin(lat)),
    ])
    # Both ovals tilt by the SAME +tilt_deg: they ring opposite
    # ends of one magnetic axis. dipole_loop_points tilts by
    # +tilt_deg, putting the north magnetic pole at
    # (+sin(tilt), 0, cos(tilt)) and the south pole at
    # (-sin(tilt), 0, -cos(tilt)). Multiplying the tilt by the
    # hemisphere sign rotated the south oval to
    # (+sin(tilt), 0, -cos(tilt)), 2*tilt (22 deg) away from the
    # south magnetic pole and the dipole footpoints.
    ring = _rotate_y(ring, float(tilt_deg))
    ring[:, 0] -= float(nightside_offset_re)
    ring /= np.linalg.norm(ring, axis=1, keepdims=True)
    return ring * float(radius_re)


def auroral_oval_band(
    latitude_deg: float,
    width_deg: float = 6.0,
    hemisphere: str = "north",
    radius_re: float = 1.03,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """(equatorward, poleward) oval rings bounding the aurora band."""
    if width_deg <= 0:
        raise ValueError("width_deg must be positive")
    equatorward = auroral_oval_points(
        abs(float(latitude_deg)), hemisphere, radius_re, **kwargs)
    poleward = auroral_oval_points(
        min(abs(float(latitude_deg)) + float(width_deg), 89.0),
        hemisphere, radius_re, **kwargs)
    return equatorward, poleward


def bow_shock_standoff_re(r0: float) -> float:
    """Bow-shock nose distance for a magnetopause standoff ``r0``."""
    if r0 <= 0:
        raise ValueError("r0 must be positive")
    return float(r0) * BOW_SHOCK_STANDOFF_FACTOR


def magnetopause_bow_edge_points(
    r0: float,
    alpha: float,
    theta_deg: float = 80.0,
    n: int = 160,
    scale: float = 1.0,
) -> np.ndarray:
    """Closed ring on the Shue surface at angle theta from the Sun line.

    Drawn as a glowing curve, this is the readable bow edge: the ring
    where the shell turns from nose to flank. ``scale`` > 1 puts the
    same ring on the bow shock (scale = BOW_SHOCK_STANDOFF_FACTOR).
    Points satisfy the Shue radius at theta exactly.
    """
    if not 0.0 < theta_deg < 180.0:
        raise ValueError("theta_deg must be in (0, 180)")
    theta = math.radians(float(theta_deg))
    r = magnetopause_radius_re(theta, float(r0), float(alpha)) * float(scale)
    phi = np.linspace(0.0, 2.0 * math.pi, int(n) + 1)
    return np.column_stack([
        np.full_like(phi, r * math.cos(theta)),
        r * math.sin(theta) * np.cos(phi),
        r * math.sin(theta) * np.sin(phi),
    ])


def solar_wind_streaks(
    r0: float,
    alpha: float,
    n_streaks: int = 90,
    seed: int = 7,
    x_upstream_re: float = 26.0,
    x_downstream_re: float = -14.0,
    max_impact_re: float = 16.0,
    points_per_streak: int = 28,
) -> np.ndarray:
    """Solar-wind streamlines deflected around the magnetopause.

    Shape (n_streaks, points_per_streak, 3), Earth radii, flowing from
    +x (Sun side) toward -x. Each streak starts at a seeded impact
    offset in the y-z plane, flares outward as it nears the nose, and
    is then clamped outside the Shue surface (radius at its theta,
    dayside and flank, theta <= 125 deg), so the
    deflection the viewer sees is the obstacle the model declares.
    Deterministic for a given seed.
    """
    if r0 <= 0 or n_streaks < 1 or points_per_streak < 2:
        raise ValueError("r0 > 0, n_streaks >= 1, points >= 2 required")
    if x_upstream_re <= r0 or x_downstream_re >= 0:
        raise ValueError("need x_upstream > r0 and x_downstream < 0")
    rng = np.random.default_rng(int(seed))
    # Impact offsets: disc sample, kept off the exact Sun-Earth line.
    impact_r = max_impact_re * np.sqrt(rng.random(n_streaks))
    impact_r = np.maximum(impact_r, 0.35 * r0)
    impact_a = rng.random(n_streaks) * 2.0 * math.pi
    y0 = impact_r * np.cos(impact_a)
    z0 = impact_r * np.sin(impact_a)
    xs = np.linspace(float(x_upstream_re), float(x_downstream_re),
                     int(points_per_streak))
    streaks = np.empty((int(n_streaks), int(points_per_streak), 3))
    # Terminator (flank) radius of the Shue surface; a streak that
    # would hit the nose must end up flowing tailward outside it.
    flank_re = magnetopause_radius_re(math.pi / 2, float(r0), float(alpha))
    # Deflection blends in as the streak approaches the nose and
    # persists downwind: wind that went around the flank does not
    # fall back into the tail.
    blend = 0.5 * (1.0 + np.tanh((1.2 * r0 - xs) / (0.8 * r0)))
    for i in range(int(n_streaks)):
        needed = max(1.0, 1.08 * flank_re / max(impact_r[i], 1e-9))
        flare = 1.0 + (min(needed, 6.0) - 1.0) * blend
        pts = np.column_stack([xs, y0[i] * flare, z0[i] * flare])
        # Safety clamp outside the Shue obstacle on the dayside and
        # flank (theta <= 125 deg). The tail beyond that is open in
        # the drawn shell, and clamping there would shove points
        # backward down the tail.
        radii = np.linalg.norm(pts, axis=1)
        theta = np.arccos(np.clip(pts[:, 0] / np.maximum(radii, 1e-12),
                                  -1.0, 1.0))
        obstacle = np.array([
            magnetopause_radius_re(float(t), float(r0), float(alpha))
            for t in theta]) * 1.03
        inside = (radii < obstacle) & (theta <= math.radians(125.0))
        if np.any(inside):
            # Push out in the y-z plane only, keeping x (and so the
            # flow order along the streak) untouched.
            yz = np.linalg.norm(pts[inside][:, 1:], axis=1)
            target = np.sqrt(np.maximum(
                obstacle[inside] ** 2 - pts[inside][:, 0] ** 2, 0.0))
            scale = np.where(yz > 1e-9, target / np.maximum(yz, 1e-9), 1.0)
            pts[inside, 1:] *= scale[:, None]
        streaks[i] = pts
    return streaks


def magnetosphere_hero_disclosure() -> str:
    return (disclosure() + " Bow shock drawn at "
            f"{BOW_SHOCK_STANDOFF_FACTOR:.2f}x the magnetopause "
            "standoff. Solar-wind streaks are streamlines deflected "
            "around the model surface, not particle tracks.")
