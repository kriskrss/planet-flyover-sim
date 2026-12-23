"""Camera track around a Kerr black hole, including a true free fall.

Units are gravitational radii (r_g = GM/c^2) and the matching time unit
GM/c^3, written M below. The track has up to three parts:

1. Authored camera keyframes. The observer hovers (a zero angular momentum
   observer, ZAMO), so there is no motion aberration.
2. A short ease-in where the inward speed ramps from zero to free fall.
3. Free fall from rest at infinity (E = 1, L = 0). Polar angle stays constant
   on this geodesic, and r follows dr/dtau = -sqrt(2 r (r^2 + a^2)) / Sigma.

One clock drives everything: film time maps to M through the film's
timeline, and the disc turns on that same clock.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.kerr import C_SI, G_SI, MSUN_KG, horizon_rg

SECONDS_PER_YR = 365.25 * 86400.0


def m_time_yr(mass_msun: float) -> float:
    """GM/c^3 in years."""
    return G_SI * mass_msun * MSUN_KG / C_SI ** 3 / SECONDS_PER_YR


def rg_metres(mass_msun: float) -> float:
    return G_SI * mass_msun * MSUN_KG / C_SI ** 2


def zamo(r: float, theta: float, a: float) -> dict[str, float]:
    """Lapse, frame-drag rate and cylinder radius of the local ZAMO."""
    s2 = math.sin(theta) ** 2
    sigma = r * r + a * a * (1.0 - s2)
    delta = r * r - 2.0 * r + a * a
    big_a = (r * r + a * a) ** 2 - a * a * delta * s2
    return {"sigma": sigma, "delta": delta,
            "lapse": math.sqrt(max(sigma * delta / big_a, 0.0)),
            "omega": 2.0 * a * r / big_a,
            "varpi": math.sqrt(s2 * big_a / sigma)}


def free_fall_beta(r: float, theta: float, a: float) -> float:
    """Inward speed relative to the local ZAMO for E = 1, L = 0."""
    return math.sqrt(max(1.0 - zamo(r, theta, a)["lapse"] ** 2, 0.0))


def fall_rates(r: float, theta: float, a: float, k: float) -> tuple[float, float]:
    """(dr/dtau, dphi/dtau) at a fraction k of free-fall speed."""
    z = zamo(r, theta, a)
    beta = k * math.sqrt(max(1.0 - z["lapse"] ** 2, 0.0))
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    return (-gamma * beta * math.sqrt(z["delta"] / z["sigma"]),
            z["omega"] * gamma / z["lapse"])


def free_fall_time(r0: float, r1: float, theta: float, a: float) -> float:
    """Proper time in M to free fall from r0 to r1."""
    x = np.linspace(math.sqrt(r1), math.sqrt(r0), 4001)
    r = x * x
    sigma = r * r + (a * math.cos(theta)) ** 2
    f = sigma / np.sqrt(2.0 * r * (r * r + a * a)) * 2.0 * x
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))


def horizon_tide_g(mass_msun: float, a: float, height_m: float = 1.8) -> float:
    """Head-to-foot stretch at the horizon, in Earth gravities.

    Uses 2 G M h / r^3, exact for radial free fall without spin and the right
    size at moderate spin.
    """
    r = horizon_rg(a) * rg_metres(mass_msun)
    return 2.0 * G_SI * mass_msun * MSUN_KG * height_m / r ** 3 / 9.80665


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def camera_track(
    keyframes: list[dict[str, Any]],
    t_sec: np.ndarray,
    clock_m: np.ndarray,
    a: float,
    fall: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Per-sample camera state. ``clock_m`` is elapsed M at each ``t_sec``.

    Free fall ends at ``stop_horizon_factor`` times the horizon radius: the
    coordinates used here are singular at the horizon itself.
    """
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    t = np.asarray(t_sec, dtype=np.float64)
    clock = np.asarray(clock_m, dtype=np.float64)
    kt = np.array([float(k["t_sec"]) for k in keyframes])

    def curve(values: list[float]) -> np.ndarray:
        y = np.array(values, dtype=np.float64)
        slopes = _pchip_slopes(kt, y)
        return np.array([_eval_pchip(kt, y, slopes, float(x)) for x in t])

    out = {
        "r_rg": np.exp(curve([math.log(float(k["dist"])) for k in keyframes])),
        "elev_deg": curve([float(k["elev_deg"]) for k in keyframes]),
        "azim_deg": curve([float(k["azim_deg"]) for k in keyframes]),
        "roll_deg": curve([float(k.get("roll_deg") or 0.0) for k in keyframes]),
        "fov_x_deg": curve([float(k["fov_x_deg"]) for k in keyframes]),
        "uv_x": curve([float(k["screen_uv"][0]) for k in keyframes]),
        "uv_y": curve([float(k["screen_uv"][1]) for k in keyframes]),
        "beta_in": np.zeros(len(t)),
        "drag_deg": np.zeros(len(t)),
    }
    if fall is None:
        return out
    t0, ease = float(fall["start_sec"]), float(fall["ease_sec"])
    r_stop = horizon_rg(a) * float(fall["stop_horizon_factor"])
    idx = np.where(t >= t0)[0]
    if not len(idx):
        return out

    def at_start(key: str) -> float:
        # State when the fall begins, not at the first sample after it.
        return float(np.interp(t0, t, out[key]))

    elev = at_start("elev_deg")
    azim = at_start("azim_deg")
    theta = math.radians(90.0 - elev)
    r, phi = at_start("r_rg"), 0.0
    t_prev, m_prev = t0, float(np.interp(t0, t, clock))
    for i in idx:
        span_t, span_m = float(t[i]) - t_prev, float(clock[i]) - m_prev
        # Step size shrinks with radius; the plunge is fast near the hole.
        n = max(4, int(math.ceil(span_m / (0.02 * r))))
        for j in range(n):
            if r <= r_stop:
                break
            k = _smooth((t_prev + span_t * (j + 0.5) / n - t0) / ease)
            h = span_m / n
            dr1, _ = fall_rates(r, theta, a, k)
            mid = max(r + 0.5 * h * dr1, r_stop)
            dr2, dphi = fall_rates(mid, theta, a, k)
            r = max(r + h * dr2, r_stop)
            phi += h * dphi
        t_prev, m_prev = float(t[i]), float(clock[i])
        out["r_rg"][i] = r
        out["elev_deg"][i] = elev
        out["azim_deg"][i] = azim
        out["drag_deg"][i] = math.degrees(phi)
        out["beta_in"][i] = (_smooth((t_prev - t0) / ease)
                             * free_fall_beta(r, theta, a))
    return out


def pinned_black_hole(name: str) -> dict[str, Any]:
    """Catalogue record (mass, range, citation) for a named black hole."""
    path = Path(__file__).resolve().parent.parent / "data" / "scale_ladders_pinned.json"
    for rec in json.loads(path.read_text(encoding="utf-8"))["black_holes"]:
        if rec["name"].strip().lower() == name.strip().lower():
            return rec
    raise ValueError(f"no pinned black hole named {name!r}")


def film_clock_m(spec: Any, mass_msun: float) -> tuple[np.ndarray, np.ndarray]:
    """(t_sec, elapsed M) per frame from the film's own timeline."""
    from sim_core.composable_bake import _build_v2_timeline

    tc = _build_v2_timeline(spec)
    t_yr = np.asarray(tc["t_yr"], dtype=np.float64)
    return np.asarray(tc["t_sec"], dtype=np.float64), (t_yr - t_yr[0]) / m_time_yr(mass_msun)


def resolve_fall_keyframes(spec: Any, actor: Any) -> list[dict[str, Any]]:
    """Authored keyframes up to the fall, then the integrated path twice a second."""
    keys = [k.model_dump() for k in spec.camera.keyframes]
    start = float(actor.fall.start_sec)
    if start >= float(spec.duration_sec):
        raise ValueError("kerr_black_hole fall.start_sec is past the end of the film")
    t, clock = film_clock_m(spec, float(pinned_black_hole(actor.name)["mass_msun"]))
    track = camera_track(keys, t, clock, float(actor.spin_a_star),
                         actor.fall.model_dump())
    end = float(spec.duration_sec)
    after = np.append(np.arange(start, end - 0.25, 0.5), end)
    return [k for k in keys if k["t_sec"] < start - 1e-9] + [{
        "t_sec": float(x), "target": keys[0]["target"],
        "dist": float(np.interp(x, t, track["r_rg"])),
        "elev_deg": float(np.interp(x, t, track["elev_deg"])),
        "azim_deg": float(np.interp(x, t, track["azim_deg"])),
        "roll_deg": float(np.interp(x, t, track["roll_deg"])),
        "fov_x_deg": float(np.interp(x, t, track["fov_x_deg"])),
        "screen_uv": (float(np.interp(x, t, track["uv_x"])),
                      float(np.interp(x, t, track["uv_y"]))),
    } for x in after]


def bake_track(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """(per-frame arrays, summary truth) for one kerr_black_hole actor."""
    rec = pinned_black_hole(actor.name)
    mass, a = float(rec["mass_msun"]), float(actor.spin_a_star)
    t, clock = film_clock_m(spec, mass)
    fall = actor.fall.model_dump() if actor.fall else None
    track = camera_track([k.model_dump() for k in spec.camera.keyframes],
                         t, clock, a, fall)
    r_hor = horizon_rg(a)
    day = m_time_yr(mass) * 365.25
    truth: dict[str, Any] = {
        "kerr_mass_msun": mass,
        "kerr_spin_a_star": a,
        "kerr_horizon_rg": r_hor,
        "kerr_horizon_radius_au": r_hor * rg_metres(mass) / 1.495978707e11,
        "kerr_horizon_tide_g": horizon_tide_g(mass, a),
        "kerr_m_days": day,
    }
    track["clock_m"] = clock
    if fall is not None:
        theta = math.radians(90.0 - float(track["elev_deg"][-1]))
        left = free_fall_time(float(track["r_rg"][-1]), r_hor * 1.0001, theta, a)
        stopped = np.where(track["r_rg"] <= r_hor * fall["stop_horizon_factor"] + 1e-9)[0]
        i_end = int(stopped[0]) if len(stopped) else len(t) - 1
        m0 = float(np.interp(fall["start_sec"], t, clock))
        end = float(clock[i_end]) + left
        track["days_to_horizon"] = np.maximum(end - np.maximum(clock, m0), 0.0) * day
        truth.update({
            "kerr_fall_start_rg": float(np.interp(fall["start_sec"], t, track["r_rg"])),
            "kerr_fall_days": (end - m0) * day,
            "kerr_reaches_stop": bool(len(stopped)),
            "kerr_end_rg": float(track["r_rg"][-1]),
        })
    return track, truth
