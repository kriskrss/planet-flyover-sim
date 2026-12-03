"""Gravity sheet physics: sheet height, normals, moons, and GR test orbits.

Pure NumPy. No bpy dependency, so every function here is testable in pytest.
The sheet is a 2D height diagram of gravitational potential, not a physical
fabric in space. Planet positions and orbital periods come from real
gravitational equations. Well depths, body sizes, and spacings are scaled
for visibility, using a declared power law in mass.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Exact SI constants (CODATA 2018 values, as used by astropy.constants).
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
C_SI = 299792458.0  # m s^-1
M_SUN_KG = 1.98840987e30  # kg
AU_KM = 149597870.7  # km
RS_KM_PER_MSUN = 2.0 * G_SI * M_SUN_KG / C_SI**2 / 1000.0  # 2.95325 km per solar mass

# Display seating: a sphere centre sits eta * R above its dimple floor along
# the background slope normal, so its bottom pole rests in the cup.
SEAT_ETA = 0.92


def seat_eta(name: str) -> float:
    """Seat height factor per body. The two giants sit lower in their
    bowls (0.72) so the bowl walls rise around their lower halves and
    they read as resting in the dent, not hovering over it (Sai's note
    on the v4 cut, Dec 2, 2026)."""
    if name in ("Jupiter", "Saturn"):
        return 0.72
    return SEAT_ETA

# Display radii (scene units) for the sheet film's hero spheres.
SPHERE_RADII: dict[str, float] = {
    "Sun": 1.05,
    "Mercury": 0.13,
    "Venus": 0.20,
    "Earth": 0.21,
    "Mars": 0.16,
    "Jupiter": 0.50,
    "Saturn": 0.44,
    "Uranus": 0.28,
    "Neptune": 0.27,
    "Moon": 0.06,
    "Io": 0.05,
    "Europa": 0.05,
    "Ganymede": 0.06,
    "Callisto": 0.06,
    "Titan": 0.06,
    "BH test 1": 0.16,
    "BH test 2": 0.16,
    "BH test 3": 0.16,
}

# JPL J2000 mean orbital elements for the moons the sheet film tracks.
# a_km is the semi-major axis, period_days the sidereal period, and
# mean_anom_deg the mean anomaly at J2000. anchor_base_units is the display
# offset of the innermost moon of that parent from the parent centre;
# the other moons scale as sqrt(a / a_ref).
J2000_SATELLITE_ELEMENTS: dict[str, dict[str, Any]] = {
    "Moon": {
        "parent": "Earth",
        "a_km": 384400.0,
        "a_ref_km": 384400.0,
        "period_days": 27.321661,
        "mean_anom_deg": 218.3,
        "mass_msun": 3.694e-8,
        "radius_km": 1737.4,
        "anchor_base_units": 0.34,
    },
    "Io": {
        "parent": "Jupiter",
        "a_km": 421700.0,
        "a_ref_km": 421700.0,
        "period_days": 1.769138,
        "mean_anom_deg": 106.0,
        "mass_msun": 4.490e-8,
        "radius_km": 1821.6,
        "anchor_base_units": 0.62,
    },
    "Europa": {
        "parent": "Jupiter",
        "a_km": 671000.0,
        "a_ref_km": 421700.0,
        "period_days": 3.551181,
        "mean_anom_deg": 23.0,
        "mass_msun": 2.410e-8,
        "radius_km": 1560.8,
        "anchor_base_units": 0.62,
    },
    "Ganymede": {
        "parent": "Jupiter",
        "a_km": 1070400.0,
        "a_ref_km": 421700.0,
        "period_days": 7.154553,
        "mean_anom_deg": 328.0,
        "mass_msun": 7.430e-8,
        "radius_km": 2634.1,
        "anchor_base_units": 0.62,
    },
    "Callisto": {
        "parent": "Jupiter",
        "a_km": 1882700.0,
        "a_ref_km": 421700.0,
        "period_days": 16.689018,
        "mean_anom_deg": 172.0,
        "mass_msun": 5.450e-8,
        "radius_km": 2410.3,
        "anchor_base_units": 0.62,
    },
    "Titan": {
        "parent": "Saturn",
        "a_km": 1221870.0,
        "a_ref_km": 1221870.0,
        "period_days": 15.945,
        "mean_anom_deg": 0.0,
        "mass_msun": 6.750e-8,
        "radius_km": 2574.7,
        "anchor_base_units": 0.62,
    },
}

# Galilean resonance: Io : Europa : Ganymede periods run 1 : 2 : 4.
GALILEAN_RESONANCE = (1.0, 2.0, 4.0)


def schwarzschild_radius_km(mass_msun: float) -> float:
    """Event horizon radius r_s = 2 G M / c^2 in kilometres."""
    return float(RS_KM_PER_MSUN * mass_msun)


def well_weight(mass_msun: float, sun_well_weight: float = 5.0, gamma: float = 0.18) -> float:
    """Display well weight from true mass, monotonic in mass."""
    return float(sun_well_weight * (float(mass_msun) ** gamma))


def well_depth(weight: float, eps: float) -> float:
    """Depth of a rounded well at its centre, W / eps."""
    return float(weight / eps)


def well_eps(name: str, weight: float) -> float:
    """Softening width for a body's well. Single source of truth, used by
    the bake, the template and the Gate B1 ordering check alike.

    V3 rule (Dec 2, 2026, on Sai's word that the v2 dimples did not read):
    every bowl is wide, and the depth ladder is spread by the gentler
    0.18 mass exponent in well_weight, so the depths land at about
    Sun 4.0, Jupiter 1.79, Earth 0.44, Moon 0.26. The v2 rule tied each
    cup's depth to 1.15 times its own sphere radius, which made every
    dimple look the same next to its planet, and the low tour camera
    hid what depth there was behind the cup rims. The Sun gets 1.25
    (a deep funnel the bigger Sun sphere still clears), moons 0.9,
    and every planet 1.15, wide enough that the bowl reads as a bowl
    from the tour's higher camera.
    """
    if name == "Sun":
        return 1.25
    if name == "Jupiter":
        return 0.8
    if name == "Saturn":
        return 0.9
    if name in ("Moon", "Io", "Europa", "Ganymede", "Callisto", "Titan"):
        return 0.9
    return 1.15


def _quintic_taper(u: np.ndarray) -> np.ndarray:
    """Smooth taper: 1 below u=0.7, 0 at u=1, smoothstep between."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    s = np.clip((u - 0.7) / 0.3, 0.0, 1.0)
    return 1.0 - (s * s * s * (s * (s * 6.0 - 15.0) + 10.0))


def _quintic_taper_deriv(u: np.ndarray) -> np.ndarray:
    """d(taper)/du for the taper above."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    s = np.clip((u - 0.7) / 0.3, 0.0, 1.0)
    ds_du = np.where((u > 0.7) & (u < 1.0), 1.0 / 0.3, 0.0)
    return -30.0 * s * s * (1.0 - s) * (1.0 - s) * ds_du


def evaluate_sheet_height_and_normals(
    xy_world: np.ndarray,
    wells: list[dict[str, Any]],
    throat: dict[str, Any] | None = None,
    z_cap: float = -17.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sheet height z and exact unit normals at world (x, y) points.

    wells: each {"x", "y", "W", "eps", "r_cut"} a Plummer rounded dimple,
    z = -W / sqrt(d^2 + eps^2) * taper(d / r_cut).
    throat: {"x", "y", "rh", "core_depth", "r_cut", "w_bh"} a black hole
    basin: a broad outer well -W_bh / sqrt(d^2 + rh^2) plus a narrow deep
    Plummer core -core_depth * eps_c / sqrt(d^2 + eps_c^2) with
    eps_c = 0.18 * rh. The core stands in for the Flamm paraboloid throat:
    the pure Flamm form grows without bound away from the horizon and
    would need blending anyway, while this form is deepest at the rim,
    falls monotonically outward, and keeps exact analytic normals. The
    sheet inside d < rh is hidden by the black absorber cylinder, and
    z is capped at z_cap.
    Returns z (N,) and normals (N, 3) with n = (-dz/dx, -dz/dy, 1) / norm.
    """
    xy = np.asarray(xy_world, dtype=np.float64)
    if xy.ndim == 1:
        xy = xy[None, :]
    n_pts = xy.shape[0]
    z = np.zeros(n_pts, dtype=np.float64)
    dzdx = np.zeros(n_pts, dtype=np.float64)
    dzdy = np.zeros(n_pts, dtype=np.float64)

    for w in wells:
        dx = xy[:, 0] - float(w["x"])
        dy = xy[:, 1] - float(w["y"])
        d = np.sqrt(dx * dx + dy * dy)
        eps = float(w["eps"])
        r_cut = float(w["r_cut"])
        weight = float(w["W"])
        denom = np.sqrt(d * d + eps * eps)
        u = d / r_cut
        tau = _quintic_taper(u)
        dtau_du = _quintic_taper_deriv(u)
        z_well = -weight / denom * tau
        # dz/dd = W d / (d^2+eps^2)^1.5 * tau - W / sqrt * dtau/dd
        dz_dd = weight * d / (denom**3) * tau - weight / denom * dtau_du / r_cut
        z = z + z_well
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = np.where(d > 0.0, dx / np.where(d > 0.0, d, 1.0), 0.0)
            uy = np.where(d > 0.0, dy / np.where(d > 0.0, d, 1.0), 0.0)
        dzdx = dzdx + dz_dd * ux
        dzdy = dzdy + dz_dd * uy

    if throat is not None:
        dx = xy[:, 0] - float(throat["x"])
        dy = xy[:, 1] - float(throat["y"])
        d = np.sqrt(dx * dx + dy * dy)
        rh = float(throat["rh"])
        core_depth = float(throat["core_depth"])
        r_cut = float(throat["r_cut"])
        w_bh = float(throat["w_bh"])
        eps_c = 0.18 * rh
        u = d / r_cut
        tau = _quintic_taper(u)
        dtau_du = _quintic_taper_deriv(u)
        denom = np.sqrt(d * d + rh * rh)
        z_outer = -w_bh / denom * tau
        dz_dd_outer = w_bh * d / (denom**3) * tau - w_bh / denom * dtau_du / r_cut
        denom_c = np.sqrt(d * d + eps_c * eps_c)
        z_core = -core_depth * eps_c / denom_c * tau
        dz_dd_core = (
            core_depth * eps_c * d / (denom_c**3) * tau
            - core_depth * eps_c / denom_c * dtau_du / r_cut
        )
        z = z + z_outer + z_core
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = np.where(d > 0.0, dx / np.where(d > 0.0, d, 1.0), 0.0)
            uy = np.where(d > 0.0, dy / np.where(d > 0.0, d, 1.0), 0.0)
        dzdx = dzdx + (dz_dd_outer + dz_dd_core) * ux
        dzdy = dzdy + (dz_dd_outer + dz_dd_core) * uy

    z = np.maximum(z, z_cap)
    normals = np.stack([-dzdx, -dzdy, np.ones(n_pts)], axis=-1)
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    return z, normals


def seat_spheres_on_sheet(
    xy_world: np.ndarray,
    radii: np.ndarray,
    wells: list[dict[str, Any]],
    throat: dict[str, Any] | None = None,
    eta: float = SEAT_ETA,
    exclude: list[set[int]] | None = None,
) -> np.ndarray:
    """Seat spheres on the sheet: centre = surface point + eta * R * normal.

    Each sphere seats on the full sheet surface at its centre, its own
    well included: the dimple is the dent the body's weight makes, and
    the sphere rests in it. (The first build seated spheres on the
    background with their own well removed, which left every body
    floating above its own cup by the cup's depth.) wells[i] belongs to
    sphere i. `exclude` optionally names extra well indices to leave out
    of a sphere's background: a planet seats without its moons' wells,
    since its own cup dominates its seating and the moons' small steep
    dimples would otherwise swing its contact point as they orbit.
    Returns centres (N, 3).
    """
    xy = np.asarray(xy_world, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = xy.shape[0]
    etas = np.full(n, float(eta)) if np.isscalar(eta) else np.asarray(eta, dtype=np.float64)
    centres = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        drop = set(exclude[i]) if exclude is not None else set()
        others = [w for j, w in enumerate(wells) if j not in drop]
        z_bg, normals = evaluate_sheet_height_and_normals(xy[i : i + 1], others, throat=throat)
        # Lift along z only, by eta * R * n_z: the centre keeps the body's
        # true xy, so every body stays centred over its own well. The old
        # full-normal offset pushed big bodies sideways off their wells
        # (the Sun sat 0.27 units off its funnel centre in v6) and the
        # verifier's seating-gap check is written against this z form.
        centre = np.array(
            [xy[i, 0], xy[i, 1], z_bg[0] + etas[i] * radii[i] * normals[0, 2]],
            dtype=np.float64,
        )
        centres[i] = centre
    return centres


def propagate_moons_kepler(
    t_days: np.ndarray,
    moon_names: list[str],
) -> dict[str, np.ndarray]:
    """Circular Kepler propagation for named moons, sheet-plane angles.

    Returns per moon: angles (rad) unwrapped, and display offsets (units)
    from the parent centre, using sqrt compression against the parent's
    innermost moon. Angles keep the true period ratios.
    """
    t = np.asarray(t_days, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for name in moon_names:
        el = J2000_SATELLITE_ELEMENTS[name]
        angle = np.deg2rad(el["mean_anom_deg"]) + 2.0 * np.pi * t / float(el["period_days"])
        offset = float(el["anchor_base_units"]) * np.sqrt(
            float(el["a_km"]) / float(el["a_ref_km"])
        )
        out[name] = {
            "angle_rad": angle,
            "offset_units": offset,
        }
    return out


def integrate_schwarzschild_orbits(
    r0_rs: list[float],
    duration_geom: float = 352.0,
    dt_geom: float = 0.02,
) -> dict[str, Any]:
    """Integrate test spheres around a non-spinning black hole in geometric units.

    Units: G = M = c = 1, so r_s = 2. The relativistic force is
    a = -r / r^3 - 3 L^2 r / r^5, with L the orbit's specific angular
    momentum from a circular Newtonian seed. Orbits starting outside the
    innermost stable circular orbit (3 r_s) precess stably; orbits starting
    inside it spiral into r <= r_s and are absorbed.
    Returns per orbit: r in units of r_s, x and y in units of r_s, the
    absorbed flag, and the maximum fractional energy drift.
    """
    n_steps = int(round(duration_geom / dt_geom)) + 1
    results: dict[str, Any] = {"orbits": [], "t_geom": np.arange(n_steps) * dt_geom}
    for r0 in r0_rs:
        r_phys = float(r0) * 2.0  # r_s = 2 in these units
        # Circular speed under the GR force: v^2 = 1 / (r - 3) for r > 6
        # (the innermost stable circular orbit). Inside it no circular
        # orbit exists, so the Newtonian seed is used and the sphere plunges.
        if r_phys > 6.0:
            v_circ = np.sqrt(1.0 / (r_phys - 3.0))
        else:
            v_circ = np.sqrt(1.0 / r_phys)
        state = np.array([r_phys, 0.0, 0.0, v_circ], dtype=np.float64)
        L = r_phys * v_circ
        # Conserved energy under the GR force: v^2/2 - 1/r - L^2/r^3.
        e0 = 0.5 * v_circ * v_circ - 1.0 / r_phys - L * L / r_phys**3
        xs = np.empty(n_steps, dtype=np.float64)
        ys = np.empty(n_steps, dtype=np.float64)
        rs = np.empty(n_steps, dtype=np.float64)
        absorbed = False
        max_e_drift = 0.0

        def accel(pos: np.ndarray) -> np.ndarray:
            r = np.linalg.norm(pos)
            r3 = r**3
            r5 = r**5
            return -pos / r3 - 3.0 * L * L * pos / r5

        for k in range(n_steps):
            x, y, vx, vy = state
            r = np.hypot(x, y)
            xs[k], ys[k], rs[k] = x / 2.0, y / 2.0, r / 2.0
            if r <= 2.0:
                absorbed = True
                xs[k + 1 :] = xs[k]
                ys[k + 1 :] = ys[k]
                rs[k + 1 :] = rs[k]
                break
            e_now = 0.5 * (vx * vx + vy * vy) - 1.0 / r - L * L / r**3
            if abs(e0) > 1e-12:
                max_e_drift = max(max_e_drift, abs((e_now - e0) / e0))
            pos = state[:2]
            vel = state[2:]
            k1v = accel(pos)
            k1x = vel
            k2v = accel(pos + 0.5 * dt_geom * k1x)
            k2x = vel + 0.5 * dt_geom * k1v
            k3v = accel(pos + 0.5 * dt_geom * k2x)
            k3x = vel + 0.5 * dt_geom * k2v
            k4v = accel(pos + dt_geom * k3x)
            k4x = vel + dt_geom * k3v
            state = np.concatenate(
                [
                    pos + (dt_geom / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x),
                    vel + (dt_geom / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v),
                ]
            )
        results["orbits"].append(
            {
                "r0_rs": float(r0),
                "r_rs": rs,
                "x_rs": xs,
                "y_rs": ys,
                "absorbed": absorbed,
                "max_energy_drift": float(max_e_drift),
            }
        )
    return results


def moon_offset_units(moon_name: str) -> float:
    """Display offset of a moon from its parent centre, in scene units."""
    el = J2000_SATELLITE_ELEMENTS[moon_name]
    return float(el["anchor_base_units"]) * np.sqrt(
        float(el["a_km"]) / float(el["a_ref_km"])
    )


# Geometric-time rate for the black hole act: the 6.5 r_s orbit has a
# period of about 295 geometric units. The v2 tour gives the black hole
# about 7 seconds of camera time, so 30 units per film second puts the
# spheres at about the same point in their orbits when the camera
# leaves as the v1 timing did (about 210 units in).
BH_GEOM_TIME_PER_SEC = 30.0



def kepler_orbit_scene_xy(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    r_min_clear: float,
    inner_scale: float,
    log_base: float,
    n_points: int = 256,
) -> np.ndarray:
    """One planet's orbit line in scene xy.

    The osculating Kepler ellipse from the frame-0 heliocentric state
    (AU, AU/yr, mu in AU^3/yr^2), mapped through the gravity_sheet_v1
    rule the sheet itself uses: azimuth stays true, radius compresses
    as r_min + inner * log1p(r_au / log_base), height drops to the
    sheet plane. The template drapes the line on the sheet surface.
    """
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    r_norm = float(np.linalg.norm(r0))
    h = np.cross(r0, v0)
    h_hat = h / float(np.linalg.norm(h))
    e_vec = np.cross(v0, h) / float(mu) - r0 / r_norm
    e = float(np.linalg.norm(e_vec))
    energy = float(np.dot(v0, v0)) / 2.0 - float(mu) / r_norm
    a = -float(mu) / (2.0 * energy)
    p_axis = r0 / r_norm if e < 1e-6 else e_vec / e
    q_axis = np.cross(h_hat, p_axis)
    p = a * (1.0 - e * e)
    nu = np.linspace(0.0, 2.0 * np.pi, int(n_points), endpoint=False)
    r_nu = p / (1.0 + e * np.cos(nu))
    pts = (r_nu * np.cos(nu))[:, None] * p_axis[None, :] \
        + (r_nu * np.sin(nu))[:, None] * q_axis[None, :]
    az = np.arctan2(pts[:, 1], pts[:, 0])
    r_au = np.linalg.norm(pts, axis=1)
    r_scene = float(r_min_clear) + float(inner_scale) * np.log1p(r_au / float(log_base))
    return np.stack([r_scene * np.cos(az), r_scene * np.sin(az)], axis=1)


def bake_gravity_sheet(spec, out_path, resolved_data, time_curve, npz_payload, summary):
    """Pass 1 bake for gravity_grid / gravity_sheet films.

    Reads the planet heliocentric AU positions the planets branch already
    baked, propagates moons and black hole test spheres, seats every body
    on the sheet, and writes the camera manifest. Mirrors bake_helical's
    signature so sim_core.bake can dispatch to it.
    """
    from pathlib import Path

    from sim_core.constants import PLANET_MASSES_MSUN
    from sim_core.milkyway import (
        CameraAnchorInterpolator,
        build_frame_manifest,
        write_frame_manifest,
    )

    out_path = Path(out_path)
    t_yr = np.asarray(time_curve["t_yr"], dtype=np.float64)
    t_sec = np.asarray(time_curve["t_sec"], dtype=np.float64)
    n_frames = len(t_yr)
    sheet = spec.sheet
    hud_mode = spec.hud.mode

    planet_names = [str(n) for n in npz_payload["planet_names"]]
    planet_scene_xyz = np.asarray(npz_payload["planet_scene_xyz"], dtype=np.float64)
    sun_idx = planet_names.index("Sun")

    # Moons: Kepler angles over film time, seated on the sheet plane.
    moon_names: list[str] = []
    moon_parents: list[str] = []
    for parent, names in (spec.subjects.moons or {}).items():
        for name in names:
            moon_names.append(name)
            moon_parents.append(parent)
    t_days = (t_yr - t_yr[0]) * 365.25
    moon_angles = propagate_moons_kepler(t_days, moon_names)
    moon_xy = np.zeros((n_frames, len(moon_names), 3), dtype=np.float64)
    for j, name in enumerate(moon_names):
        parent_idx = planet_names.index(moon_parents[j])
        parent_xy = planet_scene_xyz[:, parent_idx, :]
        angle = moon_angles[name]["angle_rad"]
        off = moon_angles[name]["offset_units"]
        moon_xy[:, j, 0] = parent_xy[:, 0] + off * np.cos(angle)
        moon_xy[:, j, 1] = parent_xy[:, 1] + off * np.sin(angle)

    # Black hole test spheres: GR integration, sampled during Act 3.
    # Optional since Dec 2, 2026: Sai cut the black hole from this film;
    # the ladder film uses wells of its own. No compact object in the
    # spec means no throat, no test spheres, no black hole anchor.
    bh_spec = spec.subjects.compact_objects[0] if spec.subjects.compact_objects else None
    bh_center = (np.asarray(bh_spec.center_xy, dtype=np.float64)
                 if bh_spec is not None else np.array([62.0, 0.0]))
    rh_units = 0.55
    # The black hole act starts at the first camera keyframe that targets
    # it; the spec's camera plan owns the timing, not a constant here.
    n_bh = len(bh_spec.test_orbits_rs) if bh_spec is not None else 0
    bh_xy = np.zeros((n_frames, n_bh, 3), dtype=np.float64)
    bh_r_rs = np.zeros((n_frames, n_bh), dtype=np.float64)
    bh_sim = None
    if bh_spec is not None:
        act3_start = min(
            float(k.t_sec) for k in spec.camera.keyframes if k.target == "black_hole"
        )
        act3_end = float(spec.duration_sec)
        geom_duration = (act3_end - act3_start) * BH_GEOM_TIME_PER_SEC
        bh_sim = integrate_schwarzschild_orbits(
            list(bh_spec.test_orbits_rs), duration_geom=geom_duration
        )
    for k, orbit in enumerate(bh_sim["orbits"] if bh_sim is not None else []):
        geom_t = np.clip((t_sec - act3_start) * BH_GEOM_TIME_PER_SEC, 0.0, geom_duration)
        xs = np.interp(geom_t, bh_sim["t_geom"], orbit["x_rs"])
        ys = np.interp(geom_t, bh_sim["t_geom"], orbit["y_rs"])
        rs = np.interp(geom_t, bh_sim["t_geom"], orbit["r_rs"])
        bh_xy[:, k, 0] = bh_center[0] + xs * rh_units
        bh_xy[:, k, 1] = bh_center[1] + ys * rh_units
        bh_r_rs[:, k] = rs

    # Wells: one Plummer dimple per Sun, planet, and moon, plus the BH throat.
    masses: dict[str, float] = {"Sun": 1.0}
    for name in planet_names[1:]:
        canonical = next(
            key for key in PLANET_MASSES_MSUN if key.lower() == name.strip().lower()
        )
        masses[name] = float(PLANET_MASSES_MSUN[canonical])
    for name in moon_names:
        masses[name] = float(J2000_SATELLITE_ELEMENTS[name]["mass_msun"])

    def body_well(name: str, x: float, y: float) -> dict[str, Any]:
        w = well_weight(masses[name], sun_well_weight=sheet.sun_well_weight,
                        gamma=sheet.mass_exponent)
        return {
            "x": x,
            "y": y,
            "W": w,
            "eps": well_eps(name, w),
            "r_cut": 30.0 if name == "Sun" else 8.0,
        }

    throat_cfg = (
        {
            "x": float(bh_center[0]),
            "y": float(bh_center[1]),
            "rh": rh_units,
            "core_depth": float(sheet.bh_throat_depth),
            "r_cut": 30.0,
            "w_bh": 2.4,
        }
        if bh_spec is not None
        else None
    )

    # Seat every body on the sheet, frame by frame.
    seated_names = (["Sun"] + planet_names[1:] + moon_names
                    + [f"BH test {k + 1}" for k in range(n_bh)])
    n_bodies = len(seated_names)
    seated_xyz = np.zeros((n_frames, n_bodies, 3), dtype=np.float64)
    radii = np.asarray([SPHERE_RADII.get(n, 0.06) for n in seated_names], dtype=np.float64)
    for f in range(n_frames):
        xy_f = np.zeros((n_bodies, 2), dtype=np.float64)
        xy_f[0] = planet_scene_xyz[f, sun_idx, :2]
        for i, name in enumerate(planet_names[1:], start=1):
            xy_f[i] = planet_scene_xyz[f, i, :2]
        for j in range(len(moon_names)):
            xy_f[1 + len(planet_names) - 1 + j] = moon_xy[f, j, :2]
        for k in range(n_bh):
            xy_f[1 + len(planet_names) - 1 + len(moon_names) + k] = bh_xy[f, k, :2]
        wells_f: list[dict[str, Any]] = []
        wells_f.append(body_well("Sun", xy_f[0, 0], xy_f[0, 1]))
        for i, name in enumerate(planet_names[1:], start=1):
            wells_f.append(body_well(name, xy_f[i, 0], xy_f[i, 1]))
        for j, mname in enumerate(moon_names):
            idx = 1 + len(planet_names) - 1 + j
            wells_f.append(body_well(mname, xy_f[idx, 0], xy_f[idx, 1]))
        # Sun, planets, moons seat on the full sheet (own well in).
        # A planet also seats without its moons' wells (see the docstring).
        n_welled = len(wells_f)
        moon_well0 = len(planet_names)
        exclude: list[set[int]] = [set() for _ in range(n_welled)]
        for j, parent in enumerate(moon_parents):
            p_idx = planet_names.index(parent)
            exclude[p_idx].add(moon_well0 + j)
        seated_xyz[f, :n_welled] = seat_spheres_on_sheet(
            xy_f[:n_welled], radii[:n_welled], wells_f, throat=throat_cfg,
            eta=[seat_eta(nm) for nm in seated_names[:n_welled]],
            exclude=exclude,
        )
        # BH test spheres have no well of their own; seat on the full sheet.
        for k in range(n_bh):
            idx = n_welled + k
            z_bg, normals = evaluate_sheet_height_and_normals(
                xy_f[idx : idx + 1], wells_f, throat=throat_cfg
            )
            centre = np.array([xy_f[idx, 0], xy_f[idx, 1], z_bg[0]])
            centre[2] += SEAT_ETA * radii[idx] * normals[0, 2]
            seated_xyz[f, idx] = centre

    moon_start = 1 + len(planet_names) - 1
    # True Kepler positions, not the seated slice: the Gate B1 Laplace
    # check fits moon angles around the parent's true centre, and the
    # seated positions carry a seat offset along the tilted sheet normal
    # that corrupts the fit more as the bowls deepen (v3 bake, Dec 2).
    moons_scene_xyz = moon_xy
    bh_tests_scene_xyz = seated_xyz[:, moon_start + len(moon_names) :, :]

    # Orbit lines (Sai, Dec 2, 2026): one Kepler ellipse per planet
    # from its frame-0 heliocentric state, in scene xy. The template
    # drapes each line on the sheet so the wide frames read at once.
    orbit_payload: dict[str, Any] = {}
    orbit_names: list[str] = []
    if "planet_helio_au" in npz_payload and "planet_helio_vel_au_yr" in npz_payload:
        from sim_core.integrators import G_AU_YR_MSUN

        helio = np.asarray(npz_payload["planet_helio_au"], dtype=np.float64)
        helio_v = np.asarray(npz_payload["planet_helio_vel_au_yr"], dtype=np.float64)
        for i, name in enumerate(planet_names):
            if i == sun_idx:
                continue
            mu = float(G_AU_YR_MSUN) * (1.0 + masses[name])
            orbit_payload[f"orbit_xy_{name}"] = kepler_orbit_scene_xy(
                helio[0, i],
                helio_v[0, i],
                mu,
                float(spec.scale_map.r_min_clear),
                float(spec.scale_map.inner_scale),
                float(spec.scale_map.log_base),
            ).astype(np.float32)
            orbit_names.append(name)
    summary["orbit_paths"] = orbit_names

    npz_payload.update(
        {
            "seated_names": np.asarray(seated_names),
            "seated_xyz": seated_xyz,
            "moons_names": np.asarray(moon_names),
            "moons_scene_xyz": moons_scene_xyz,
            "bh_tests_scene_xyz": bh_tests_scene_xyz,
            "bh_test_r_rs": bh_r_rs,
            **orbit_payload,
        }
    )

    # Camera manifest: one anchor per body, so the camera plan can tour
    # planet to planet (v2; v1 anchored only the Sun, Jupiter, and the
    # black hole).
    anchor_map: dict[str, np.ndarray] = {
        name.lower(): planet_scene_xyz[:, i, :]
        for i, name in enumerate(planet_names)
    }
    if bh_spec is not None:
        anchor_map["black_hole"] = np.tile(
            np.array([bh_center[0], bh_center[1], 0.0]), (n_frames, 1)
        )
    cam_interp = CameraAnchorInterpolator(spec.camera.keyframes)
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    manifest = build_frame_manifest(
        slug=spec.slug,
        template=spec.template,
        mode=spec.mode,
        width=spec.resolution[0],
        height=spec.resolution[1],
        fps=spec.fps,
        duration_sec=spec.duration_sec,
        hook_lines=spec.hook.lines if spec.hook is not None else [],
        hook_color=spec.hook.color if spec.hook is not None else "#A8E6CF",
        hud_cfg=spec.hud.model_dump(),
        scale_map_cfg=spec.scale_map.model_dump(),
        sun_galactic_cfg=spec.subjects.sun_galactic.model_dump(),
        tracked_stars=[],
        t_sec=t_sec,
        t_yr=t_yr,
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=planet_scene_xyz[:, sun_idx, :],
        camera_poses=camera_poses,
        galaxy_rotation_sign=1.0,
        omega_gal_rad_per_myr=0.0,
    )
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")

    well_depths = {}
    for name in ["Moon", "Earth", "Jupiter", "Sun"]:
        w = well_weight(masses[name], sun_well_weight=sheet.sun_well_weight,
                        gamma=sheet.mass_exponent)
        well_depths[name] = well_depth(w, well_eps(name, w))
    summary["moons"] = moon_names
    summary["compact_objects"] = (
        [
            {
                "name": bh_spec.name,
                "kind": bh_spec.kind,
                "mass_msun": bh_spec.mass_msun,
                "center_xy": [float(bh_center[0]), float(bh_center[1])],
                "test_orbits_rs": list(bh_spec.test_orbits_rs),
                "schwarzschild_radius_km": schwarzschild_radius_km(bh_spec.mass_msun),
                "isco_rs": 3.0,
            }
        ]
        if bh_spec is not None
        else []
    )
    summary["sheet_layout"] = {
        "sun_center_xy": [0.0, 0.0],
        "bh_center_xy": [float(bh_center[0]), float(bh_center[1])],
        "rh_units": rh_units,
        "sun_well_weight": sheet.sun_well_weight,
        "mass_exponent": sheet.mass_exponent,
        "bh_throat_depth": sheet.bh_throat_depth,
        "masses_msun": masses,
        "well_depths_frame0": well_depths,
        "sphere_radii": {n: SPHERE_RADII.get(n, 0.06) for n in seated_names},
    }
    summary["frame_manifest_path"] = str(manifest_path)
    summary["hud_mode"] = hud_mode
    return summary
