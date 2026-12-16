"""Null geodesics and photon subrings (Rig v6 Phase 6, P6.3).

Schwarzschild equatorial light bending in units of the Schwarzschild
radius r_s = 2GM/c^2. The orbit equation for u = 1/r (r in r_s) is

    d^2u/dphi^2 + u = (3/2) u^2

integrated with fixed-step RK4 in pure NumPy/Python. Fixed step and
no threaded BLAS reductions keep the bake identical on the VM and
the Mac. Rays are classified by half-orbit winding order n: a ray
whose total azimuth sweep reaches (n + 1/2) pi belongs to subring
order n. Successive subring widths shrink by the Lyapunov factor
e^gamma with gamma = pi for a non-spinning hole, so each order is
e^pi = 23.14 times narrower than the last. That 23x figure is a
Schwarzschild (a* = 0) result; spinning specs must label it as the
non-spinning baseline (truth rule T6.3, see sim_core.kerr).
"""

from __future__ import annotations

import math

import numpy as np

#: Photon sphere radius, r_s units (1.5 r_s = 3 GM/c^2).
PHOTON_SPHERE_RS = 1.5
#: Critical impact parameter / shadow radius, r_s units: 3 sqrt(3)/2.
B_CRIT_RS = 3.0 * math.sqrt(3.0) / 2.0
#: Lyapunov exponent per half orbit, Schwarzschild.
LYAPUNOV_GAMMA = math.pi
#: Subring demagnification per order, e^pi = 23.1407.
SUBRING_DEMAGNIFICATION = math.exp(math.pi)
#: Highest subring order the proof film declares (widths analytic).
MAX_SUBRING_ORDER = 6


def classify_order(delta_phi_rad: float) -> int:
    """Half-orbit winding order n for a total azimuth sweep.

    n = 0 is the direct image (sweep under 3pi/2), n = 1 the first
    lensed subring, and so on: order n requires a sweep of at least
    (n + 1/2) pi.
    """
    if delta_phi_rad < 0:
        raise ValueError("delta_phi_rad must be non-negative")
    return max(0, int(math.floor(delta_phi_rad / math.pi - 0.5)))


def subring_widths(w0_rs: float = 0.05,
                   n_max: int = MAX_SUBRING_ORDER) -> np.ndarray:
    """Radial widths w_n = w0 * e^(-n pi) for orders 0..n_max, r_s.

    w0 is the declared direct-image ring width; the ratio between
    neighbours is the physical content (23.14x per order).
    """
    if w0_rs <= 0 or n_max < 0:
        raise ValueError("w0_rs > 0 and n_max >= 0 required")
    n = np.arange(int(n_max) + 1, dtype=float)
    return float(w0_rs) * np.exp(-LYAPUNOV_GAMMA * n)


def subring_impact_offsets(delta_b0_rs: float = 0.5,
                           n_max: int = MAX_SUBRING_ORDER) -> np.ndarray:
    """Impact-parameter offsets b_n - b_crit shrinking as e^(-n pi).

    A ray that winds one more half orbit must aim exponentially
    closer to the critical impact parameter; this is the same
    Lyapunov demagnification seen from the ray side.
    """
    if delta_b0_rs <= 0 or n_max < 0:
        raise ValueError("delta_b0_rs > 0 and n_max >= 0 required")
    n = np.arange(int(n_max) + 1, dtype=float)
    return float(delta_b0_rs) * np.exp(-LYAPUNOV_GAMMA * n)


def integrate_null_geodesic(
    b_rs: float,
    r_start_rs: float = 30.0,
    dphi: float = 0.002,
    phi_max: float = 40.0,
) -> dict:
    """Integrate one equatorial null geodesic at impact parameter b.

    Starts at r_start_rs heading inward. The first integral
    (du/dphi)^2 = 1/b^2 - u^2 + u^3 sets the initial slope. Stops
    when the ray escapes back past r_start_rs moving outward
    (``escaped``), crosses the horizon r = 1 r_s (``captured``), or
    exhausts phi_max. Returns points (n, 2) in r_s, the azimuth
    sweep, the winding order, and the closest approach.
    """
    if b_rs <= 0 or r_start_rs <= PHOTON_SPHERE_RS:
        raise ValueError("b_rs > 0 and r_start_rs > 1.5 required")
    if dphi <= 0 or phi_max <= 0:
        raise ValueError("dphi and phi_max must be positive")
    u = 1.0 / float(r_start_rs)
    slope_sq = 1.0 / float(b_rs) ** 2 - u * u + u ** 3
    if slope_sq <= 0:
        raise ValueError("impact parameter too large to reach r_start")
    v = math.sqrt(slope_sq)  # du/dphi > 0: r shrinking as phi grows
    phi = 0.0
    points = [(float(r_start_rs), 0.0)]
    r_min = float(r_start_rs)
    status = "phi_max"

    def accel(uu: float) -> float:
        return 1.5 * uu * uu - uu

    steps = int(phi_max / dphi) + 1
    for _ in range(steps):
        # Classic RK4 on (u, v = du/dphi).
        k1u, k1v = v, accel(u)
        k2u, k2v = v + 0.5 * dphi * k1v, accel(u + 0.5 * dphi * k1u)
        k3u, k3v = v + 0.5 * dphi * k2v, accel(u + 0.5 * dphi * k2u)
        k4u, k4v = v + dphi * k3v, accel(u + dphi * k3u)
        u += dphi * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0
        v += dphi * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0
        phi += dphi
        if u <= 0:
            status = "escaped"
            break
        r = 1.0 / u
        r_min = min(r_min, r)
        points.append((r * math.cos(phi), r * math.sin(phi)))
        if r <= 1.0:
            status = "captured"
            break
        if r >= r_start_rs and v < 0:
            status = "escaped"
            break
    pts = np.asarray(points, dtype=float)
    return {
        "points": pts,
        "b_rs": float(b_rs),
        "delta_phi_rad": float(phi),
        "order": classify_order(phi),
        "status": status,
        "r_min_rs": float(r_min),
    }


def ray_for_order(order: int, r_start_rs: float = 12.0) -> dict:
    """A representative escaped ray of the given winding order 0..3.

    Bisection on the offset b - b_crit: smaller offsets wind more.
    Orders above 3 need offsets under 1e-6 r_s where fixed-step
    integration through the photon sphere stops being honest, so
    orders 4..6 are declared by their analytic widths only
    (subring_widths) and this function refuses them.
    """
    if not 0 <= int(order) <= 3:
        raise ValueError("drawn geodesic rays cover orders 0..3; "
                         "orders 4..6 are analytic-width declarations")
    target = (int(order) + 0.85) * math.pi
    lo, hi = 1e-9, 3.0  # offset bracket: lo winds most, hi least
    best = None
    for _ in range(48):
        mid = math.sqrt(lo * hi)
        ray = integrate_null_geodesic(B_CRIT_RS + mid,
                                      r_start_rs=r_start_rs)
        best = ray
        if ray["status"] != "escaped" or ray["delta_phi_rad"] > target:
            lo = mid
        else:
            hi = mid
        if abs(ray["delta_phi_rad"] - target) < 0.02:
            break
    assert best is not None
    best["target_delta_phi_rad"] = float(target)
    return best


def geodesic_ray_set(orders: tuple[int, ...] = (0, 1, 2, 3),
                     r_start_rs: float = 12.0) -> list[dict]:
    """Representative bent rays, one per winding order, for drawing."""
    return [ray_for_order(int(n), r_start_rs=r_start_rs) for n in orders]


def deflection_angle_rad(b_rs: float) -> float:
    """Light deflection at impact parameter b (r_s units), radians.

    Weak-field series 2/b + (15 pi/16)/b^2 plus the Bozza
    strong-field logarithm -ln(b/b_crit - 1) - 0.4002, blended by
    taking the strong form only where it exceeds the weak series.
    Diverges as b approaches b_crit from above; rays at or inside
    b_crit are captured and have no deflection angle.
    """
    b = float(b_rs)
    if b <= B_CRIT_RS:
        raise ValueError("b at or inside b_crit is captured, not deflected")
    weak = 2.0 / b + (15.0 * math.pi / 16.0) / (b * b)
    strong = -math.log(b / B_CRIT_RS - 1.0) - 0.4002
    return max(weak, strong)


def einstein_halo_lookup(
    b_min_rs: float | None = None,
    b_max_rs: float = 6.5,
    n: int = 64,
) -> dict:
    """Radial deflection lookup for the Einstein star-lensing halo.

    Log-spaced impact parameters from just outside the shadow to the
    halo shell radius (6.5 r_s), with deflection angle and a
    brightness proxy normalized to its peak. The proxy is the
    deflection gradient |d(alpha)/db|: near b_crit the strong-field
    deflection alpha ~ -ln(b/b_crit - 1), so |d(alpha)/db| diverges
    at the shadow edge and falls off outward, which is where the
    counter-image ray density piles up. (The reciprocal
    1/|d(alpha)/db| is the inverse Jacobian and peaks at the outer
    cutoff instead; using it inverted the halo.) This is a
    ray-density brightness proxy for the shader, not a point-source
    flux magnification.
    """
    lo = B_CRIT_RS * 1.01 if b_min_rs is None else float(b_min_rs)
    if lo <= B_CRIT_RS or b_max_rs <= lo or n < 4:
        raise ValueError("need b_crit < b_min < b_max and n >= 4")
    b = np.exp(np.linspace(math.log(lo), math.log(float(b_max_rs)), int(n)))
    deflection = np.array([deflection_angle_rad(float(x)) for x in b])
    # Brightness proxy: deflection gradient, peak at the shadow
    # edge (see docstring). Never the reciprocal.
    dtheta_db = np.gradient(deflection, b)
    magnification = np.abs(dtheta_db)
    magnification = magnification / magnification.max()
    return {"b_rs": b, "deflection_rad": deflection,
            "magnification": magnification}


def field_width_rs(u: float, start_rs: float = 24.0,
                   end_rs: float = 5.6) -> float:
    """Live field-width readout: log-interpolated frame width in r_s.

    u is film fraction 0..1. The proof film pushes from a 24 r_s
    field (whole halo) to 5.6 r_s (subrings fill the frame).
    """
    if start_rs <= 0 or end_rs <= 0:
        raise ValueError("field widths must be positive")
    t = min(max(float(u), 0.0), 1.0)
    return float(start_rs) * (float(end_rs) / float(start_rs)) ** t


def field_width_uas(width_rs: float, mass_msun: float,
                    distance_mpc: float) -> float:
    """Angular field width in microarcseconds for a real hole.

    theta = width_rs * r_s / distance, r_s = 2GM/c^2. TON 618 at
    5.3e10 Suns and about 3.3 Gpc (z = 2.219, angular-diameter
    distance roughly 1.7 Gpc) puts 1 r_s near 6 microarcseconds;
    callers pass the distance they cite.
    """
    if width_rs <= 0 or mass_msun <= 0 or distance_mpc <= 0:
        raise ValueError("width, mass and distance must be positive")
    g, c, msun = 6.67430e-11, 299792458.0, 1.98847e30
    rs_m = 2.0 * g * float(mass_msun) * msun / c ** 2
    dist_m = float(distance_mpc) * 3.0856775814913673e22
    return float(width_rs) * rs_m / dist_m * (180.0 / math.pi) * 3600.0e6


def subring_disclosure(spin_a_star: float = 0.0) -> str:
    """On-card/script wording for the 23x figure (truth rule T6.3)."""
    if float(spin_a_star) == 0.0:
        return ("Each photon subring is 23.1 times narrower than "
                "the last (e to the pi, non-spinning hole).")
    return ("Each photon subring is 23.1 times narrower than the "
            "last in the non-spinning baseline; spin changes the "
            "exact factor.")
