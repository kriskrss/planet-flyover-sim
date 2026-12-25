"""MLX Metal GPU 3D Kerr Geodesic Black Hole Raytracer (Rig v8 Phase 5 / M1.1).

Integrates exact 3D Kerr null geodesics in Mino-time Boyer-Lindquist
coordinates ``(u = 1/r, mu = cos(theta), phi)`` on Apple Silicon Metal GPUs
via a fused ``mlx.core.fast.metal_kernel`` RK4 solver.

Physics & truth features:
- Exact 3D Kerr metric with dimensionless spin ``a* in [-1, 1]`` (default
  ``TON618_ASSUMED_SPIN = 0.6``), matching ``sim_core.kerr`` critical impact
  parameters and Bardeen (1973) asymmetric shadow boundary.
- Multi-crossing relativistic thin accretion disk (direct ``n=0``, lensed
  upper/lower arch ``n=1``, asymmetric photon ring ``n>=2``) with exact Kerr
  Keplerian differential shear ``Omega(r) = 1/(r^(3/2) + a*)``, exact Kerr
  relativistic Doppler/gravitational redshift factor ``g = nu_obs/nu_emit``,
  blackbody color shift, and continuous 3D fBM MRI plasma turbulence
  (zero hexagonal dust polygons, zero mesh spheres or icosphere confetti).
- Real HYG v4.4 background starfield (25,790 stars, ``mag <= 7.5``) warped
  through the exact escaped geodesic directions ``(theta_esc, phi_esc)`` to
  produce Einstein rings and lensed background star arcs.
- Optional True-Scale Comparison Ring overlay: TON 618 Schwarzschild horizon
  ``r_s = 1046.318 AU`` vs Neptune orbit ``30.07 AU`` (exact ``34.796:1``,
  i.e. ``34.8:1``), with subpixel anti-aliased rendering and direct pixel
  diameter measurement to ``< 0.1%`` error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import mlx.core as mx
except ImportError as exc:  # pragma: no cover - guarded by dependency declaration
    mx = None  # type: ignore[assignment]
    _MLX_IMPORT_ERROR: Exception | None = exc
else:
    _MLX_IMPORT_ERROR = None

from sim_core.kerr import (
    C_SI,
    G_SI,
    MSUN_KG,
    TON618_ASSUMED_SPIN,
    TON618_MASS_MSUN,
    critical_impact_rg,
    horizon_rg,
    isco_rg,
    omega_coord,
    photon_orbit_rg,
)

# Canonical astronomical constants (matches verify.verify_bh_shadow).
AU_KM = 149597870.7
NEPTUNE_ORBIT_AU = 30.07
SCHWARZSCHILD_SHADOW_RG = 3.0 * math.sqrt(3.0)  # 5.1961524227...

#: TON 618 Schwarzschild radius r_s = 2GM/c^2 in km and AU (5.3e10 Msun).
TON618_RS_KM = 2.0 * G_SI * TON618_MASS_MSUN * MSUN_KG / (C_SI ** 2) / 1000.0
TON618_RS_AU = TON618_RS_KM / AU_KM
#: Exact true-scale ratio: TON 618 Schwarzschild horizon / Neptune orbit (~34.8:1).
TON618_NEPTUNE_SCALE_RATIO = TON618_RS_AU / NEPTUNE_ORBIT_AU


def require_mlx() -> Any:
    """Return ``mlx.core`` or raise a clear RuntimeError if unavailable."""
    if mx is None:
        raise RuntimeError(
            f"MLX is required for sim_core.kerr_raytracer_mlx: {_MLX_IMPORT_ERROR}"
        )
    return mx


def ton618_neptune_comparison_spec(
    mass_msun: float = TON618_MASS_MSUN,
    neptune_orbit_au: float = NEPTUNE_ORBIT_AU,
) -> dict[str, float | str]:
    """Single source of truth for the TON 618 vs Neptune orbit comparison ring.

    Compares TON 618's Schwarzschild radius ``r_s = 2GM/c^2`` (``2.0 r_g``,
    ``1046.318 AU`` at ``5.3e10 Msun``) against Neptune's orbital radius
    (``30.07 AU``), yielding the exact true-scale ratio ``34.7961:1``
    (``34.8:1``). Both radii fit strictly inside the apparent black-hole
    shadow (``> 3.8 r_g``), so both rings sit cleanly inside the black
    shadow interior.
    """
    m = float(mass_msun)
    nep_au = float(neptune_orbit_au)
    if m <= 0.0 or nep_au <= 0.0:
        raise ValueError("mass_msun and neptune_orbit_au must be positive")
    rs_km = 2.0 * G_SI * m * MSUN_KG / (C_SI ** 2) / 1000.0
    rs_au = rs_km / AU_KM
    ratio = rs_au / nep_au
    shadow_au = (SCHWARZSCHILD_SHADOW_RG / 2.0) * rs_au
    return {
        "outer_name": "TON 618 r_s",
        "inner_name": "Neptune orbit",
        "mass_msun": m,
        "ton618_rs_km": rs_km,
        "ton618_rs_au": rs_au,
        "ton618_rs_rg": 2.0,
        "neptune_orbit_au": nep_au,
        "neptune_orbit_rg": 2.0 / ratio,
        "true_ratio": ratio,
        "shadow_radius_au": shadow_au,
        "shadow_to_neptune_ratio": shadow_au / nep_au,
    }


def bardeen_shadow_extents_rg(
    a_star: float,
    inclination_deg: float = 90.0,
    n_samples: int = 8000,
) -> dict[str, float]:
    """Exact analytic Bardeen (1973) Kerr shadow extents in units of ``r_g``.

    Sign convention matches ``sim_core.kerr.critical_impact_rg``:
    - Positive ``alpha`` is the prograde (approaching, flattened) side.
    - Negative ``alpha`` is the retrograde (receding, extended) side.

    At ``a* = 0.0`` (Schwarzschild): ``+5.1962 / -5.1962 r_g``.
    At ``a* = 0.6, inc = 90 deg``: ``+3.8385 / -6.3156 r_g`` (matching
    ``sim_core.kerr.critical_impact_rg(0.6)``).
    At ``a* = 0.6, inc = 75 deg``: ``+3.8794 / -6.2746 r_g``.
    At ``a* = 1.0, inc = 90 deg``: ``+2.0000 / -7.0000 r_g``.
    """
    a = float(a_star)
    if not -1.0 <= a <= 1.0:
        raise ValueError("a_star must be in [-1, 1]")
    inc = float(inclination_deg)
    if not 0.0 < inc < 180.0:
        raise ValueError("inclination_deg must be in (0, 180)")

    if abs(a) < 1e-9:
        r_sh = SCHWARZSCHILD_SHADOW_RG
        return {
            "a_star": a,
            "inclination_deg": inc,
            "prograde_rg": r_sh,
            "retrograde_rg": -r_sh,
            "vertical_rg": r_sh,
            "centroid_shift_rg": 0.0,
            "horizontal_width_rg": 2.0 * r_sh,
            "asymmetry_rg": 0.0,
        }

    abs_a = abs(a)
    r_pro = photon_orbit_rg(abs_a, prograde=True)
    r_ret = photon_orbit_rg(abs_a, prograde=False)
    rs = np.linspace(r_pro, r_ret, int(max(n_samples, 512)), dtype=np.float64)
    denom = abs_a * (rs - 1.0)
    # Guard extremal limit r -> 1
    safe = np.abs(denom) > 1e-12
    rs = rs[safe]
    denom = denom[safe]
    xi = -(rs * rs * (rs - 3.0) + abs_a * abs_a * (rs + 1.0)) / denom
    eta = -(rs ** 3 * (rs ** 3 - 6.0 * rs * rs + 9.0 * rs - 4.0 * abs_a * abs_a)) / (
        denom * denom
    )
    th = math.radians(inc)
    st, ct = math.sin(th), math.cos(th)
    alpha = xi / st
    beta2 = eta + (abs_a * ct) ** 2 - (xi * ct / st) ** 2
    valid = beta2 >= -1e-10
    if not np.any(valid):
        # Near-polar inclination: shadow approaches a circle around r_ph_polar
        r_sh = float(np.sqrt(max(float(np.max(eta + abs_a * abs_a)), 0.0)))
        return {
            "a_star": a,
            "inclination_deg": inc,
            "prograde_rg": r_sh,
            "retrograde_rg": -r_sh,
            "vertical_rg": r_sh,
            "centroid_shift_rg": 0.0,
            "horizontal_width_rg": 2.0 * r_sh,
            "asymmetry_rg": 0.0,
        }
    a_v = alpha[valid]
    b_v = np.sqrt(np.maximum(beta2[valid], 0.0))
    pro_rg = float(np.max(a_v))
    ret_rg = float(np.min(a_v))
    vert_rg = float(np.max(b_v))
    if a < 0.0:
        pro_rg, ret_rg = -ret_rg, -pro_rg
    return {
        "a_star": a,
        "inclination_deg": inc,
        "prograde_rg": pro_rg,
        "retrograde_rg": ret_rg,
        "vertical_rg": vert_rg,
        "centroid_shift_rg": 0.5 * (pro_rg + ret_rg),
        "horizontal_width_rg": pro_rg - ret_rg,
        "asymmetry_rg": abs(ret_rg) - abs(pro_rg),
    }


@dataclass(frozen=True)
class KerrCameraConfig:
    """Camera & physical configuration for one Kerr raytracer frame."""

    width: int = 1080
    height: int = 1920
    a_star: float = TON618_ASSUMED_SPIN
    r_obs_rg: float = 42.0
    inclination_deg: float = 75.0
    azimuth_deg: float = 0.0
    fov_x_deg: float = 28.0
    roll_deg: float = 0.0
    r_disk_out_rg: float = 20.0
    sim_time: float = 0.0
    disk_exposure: float = 1.65
    star_exposure: float = 1.35
    bg_rgb_linear: tuple[float, float, float] = (0.0015, 0.0021, 0.0036)
    max_steps: int = 180
    step_size: float = 0.032
    comparison_ring: bool = False
    comparison_outer_rg: float = 2.0
    comparison_inner_rg: float = 2.0 / TON618_NEPTUNE_SCALE_RATIO
    comparison_sigma_px: float = 0.85
    comparison_intensity: float = 1.0
    sky_yaw_deg: float = 0.0
    sky_pitch_deg: float = 0.0
    dither_lsb: float = 1.5
    dither_seed: int = 0
    # "far" uses impact parameters of a distant observer (shadow measurement
    # and legacy films). "local" uses the exact frame of an observer at
    # r_obs_rg, moving inward at infall_beta relative to the local ZAMO.
    observer: str = "far"
    infall_beta: float = 0.0
    # Where the hole sits on screen, as an offset from the centre in pixels.
    shift_px: tuple[float, float] = (0.0, 0.0)
    # "sheared" winds up without limit. "plasma" renews the turbulence every
    # disk_coherence_m, as real disc turbulence does, at the same orbital speed.
    disk_style: str = "sheared"
    disk_coherence_m: float = 60.0

    def px_per_rg(self) -> float:
        """Exact focal scale at the black-hole plane in pixels per r_g."""
        fov_rad = math.radians(float(self.fov_x_deg))
        f_px = (0.5 * float(self.width)) / math.tan(0.5 * fov_rad)
        return f_px / float(self.r_obs_rg)


# ---------------------------------------------------------------------------
# Fused Metal GPU Kerr 3D Geodesic Raytracer Kernel
# ---------------------------------------------------------------------------

_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant float KERR_PI = 3.14159265358979323846f;
constant float KERR_TWO_PI = 6.28318530717958647692f;

inline float kerr_hash3(float3 p) {
    p = fract(p * 0.3183099f + float3(0.1f, 0.2f, 0.3f));
    p *= 17.0f;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

inline float kerr_vnoise3(float3 x) {
    float3 i = floor(x);
    float3 f = fract(x);
    f = f * f * (3.0f - 2.0f * f);

    float n000 = kerr_hash3(i + float3(0.0f, 0.0f, 0.0f));
    float n100 = kerr_hash3(i + float3(1.0f, 0.0f, 0.0f));
    float n010 = kerr_hash3(i + float3(0.0f, 1.0f, 0.0f));
    float n110 = kerr_hash3(i + float3(1.0f, 1.0f, 0.0f));
    float n001 = kerr_hash3(i + float3(0.0f, 0.0f, 1.0f));
    float n101 = kerr_hash3(i + float3(1.0f, 0.0f, 1.0f));
    float n011 = kerr_hash3(i + float3(0.0f, 1.0f, 1.0f));
    float n111 = kerr_hash3(i + float3(1.0f, 1.0f, 1.0f));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

inline float kerr_fbm3(float3 p) {
    float v = 0.0f;
    float amp = 0.50f;
    for (int k = 0; k < 4; ++k) {
        v += amp * kerr_vnoise3(p);
        p = p * 2.07f + float3(13.1f, 7.7f, 5.3f);
        amp *= 0.50f;
    }
    return v;
}

inline float kerr_plasma_layer(float ang, float log_r, float seed) {
    float2 c = float2(cos(ang), sin(ang));
    float3 p = float3(c * 3.2f, log_r * 6.5f + seed);
    float warp = kerr_fbm3(p * 0.8f + 4.3f);
    p.z += 1.9f * warp;
    float broad = kerr_fbm3(p);
    float ridge = 1.0f - abs(2.0f * kerr_fbm3(float3(c * 7.5f, p.z * 2.6f)) - 1.0f);
    float fine = kerr_fbm3(float3(c * 21.0f, p.z * 6.5f));
    // Fine wisps keep the gas detailed when the camera is right above it.
    float wisp = 1.0f - abs(2.0f * kerr_fbm3(float3(c * 58.0f, p.z * 19.0f)) - 1.0f);
    return 0.42f * broad + 0.32f * ridge * ridge + 0.16f * fine + 0.10f * wisp * wisp;
}

inline float kerr_plasma(float phi, float log_r, float omega, float t, float span) {
    // Two overlapping generations, each carried at the exact orbital rate and
    // replaced after one coherence time, so shear never winds up into grooves.
    float x = t / span;
    float v = 0.0f, w2 = 0.0f;
    for (int k = 0; k < 2; ++k) {
        float y = x + 0.5f * float(k);
        float cyc = floor(y);
        float age = (y - cyc - 0.5f) * span;
        float w = 1.0f - abs(2.0f * (y - cyc) - 1.0f);
        float seed = 17.31f * fmod(cyc, 64.0f) + 5.7f * float(k);
        float ang = phi - omega * age + 2.4f * log_r + seed;
        v += w * (kerr_plasma_layer(ang, log_r, seed) - 0.42f);
        w2 += w * w;
    }
    // Keep contrast constant through the crossfade.
    return smoothstep(-0.19f, 0.31f, v / sqrt(max(w2, 1e-4f)));
}

inline float3 kerr_blackbody_linear(float temp_k) {
    // Smooth physical Planckian-inspired linear RGB ramp (1400K .. 18000K).
    float t = clamp(temp_k, 1400.0f, 18000.0f) / 100.0f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 1.0f;
        g = clamp(0.39008158f * log(max(t, 1.0f)) - 0.63184144f, 0.0f, 1.0f);
        if (t <= 19.0f) {
            b = 0.0f;
        } else {
            b = clamp(0.54320679f * log(max(t - 10.0f, 1.0f)) - 1.19625409f, 0.0f, 1.0f);
        }
    } else {
        r = clamp(1.29293619f * pow(t - 60.0f, -0.13320476f), 0.0f, 1.0f);
        g = clamp(1.12989086f * pow(t - 60.0f, -0.07551485f), 0.0f, 1.0f);
        b = 1.0f;
    }
    // Convert perceptual sRGB curve to linear light for HDR accumulation.
    return float3(pow(r, 2.2f), pow(g, 2.2f), pow(b, 2.2f));
}

inline float3 kerr_sample_sky(
    const device float* sky_tex,
    int sky_w,
    int sky_h,
    float3 dir
) {
    float lon = atan2(dir.y, dir.x);
    float lat = asin(clamp(dir.z, -1.0f, 1.0f));
    float u = fract(0.5f - lon / KERR_TWO_PI);
    float v = clamp(0.5f + lat / KERR_PI, 0.0f, 1.0f);

    float fx = u * float(sky_w) - 0.5f;
    float fy = v * float(sky_h) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    int x0w = ((x0 % sky_w) + sky_w) % sky_w;
    int x1w = (x0w + 1) % sky_w;
    int y0c = clamp(y0, 0, sky_h - 1);
    int y1c = clamp(y0 + 1, 0, sky_h - 1);

    uint i00 = uint((y0c * sky_w + x0w) * 3);
    uint i10 = uint((y0c * sky_w + x1w) * 3);
    uint i01 = uint((y1c * sky_w + x0w) * 3);
    uint i11 = uint((y1c * sky_w + x1w) * 3);

    float3 c00 = float3(sky_tex[i00], sky_tex[i00 + 1], sky_tex[i00 + 2]);
    float3 c10 = float3(sky_tex[i10], sky_tex[i10 + 1], sky_tex[i10 + 2]);
    float3 c01 = float3(sky_tex[i01], sky_tex[i01 + 1], sky_tex[i01 + 2]);
    float3 c11 = float3(sky_tex[i11], sky_tex[i11 + 1], sky_tex[i11 + 2]);

    float3 cx0 = mix(c00, c10, tx);
    float3 cx1 = mix(c01, c11, tx);
    return mix(cx0, cx1, ty);
}

inline float kerr_dphi_drag_back(float u, float a, float xi) {
    // Frame-dragging part of backtraced d(phi)/d(lambda_back); smooth everywhere.
    float delta_u = max(1.0f - 2.0f * u + a * a * u * u, 1e-4f);
    return -(a * u * u * (2.0f - a * xi * u)) / delta_u;
}
"""

_METAL_SOURCE = r"""
uint idx = thread_position_in_grid.x;
int W = int(params[0]);
int H = int(params[1]);
uint total = uint(W * H);
if (idx >= total) {
    return;
}

int px = int(idx % uint(W));
int py = int(idx / uint(W));

float a = params[2];
float r_obs = params[3];
float theta_obs = params[4];
float phi_obs = params[5];
float fov_x_rad = params[6];
float roll_rad = params[7];
float r_isco = params[8];
float r_hor = params[9];
float r_disk_out = params[10];
float sim_time = params[11];
float disk_exp = params[12];
float star_exp = params[13];
float3 bg_col = float3(params[14], params[15], params[16]);
int sky_w = int(params[17]);
int sky_h = int(params[18]);
int max_steps = int(params[19]);
float base_h = params[20];
float ring_enabled = params[21];
float ring_outer_rg = params[22];
float ring_inner_rg = params[23];
float ring_sigma_px = params[24];
float ring_intensity = params[25];
float sky_yaw = params[26];
float sky_pitch = params[27];

// Pixel offset from screen center (+y is UP).
float cx = (float(px) + 0.5f) - 0.5f * float(W) - params[30];
float cy = 0.5f * float(H) - (float(py) + 0.5f) + params[31];
float cr = cos(roll_rad);
float sr = sin(roll_rad);
float sx = cx * cr - cy * sr;
float sy = cx * sr + cy * cr;

float f_px = (0.5f * float(W)) / tan(0.5f * fov_x_rad);
float px_per_rg = f_px / r_obs;

// Normalized pinhole camera ray direction; guarantees dx^2 + dy^2 < 1 at any FOV.
float inv_len = rsqrt(sx * sx + sy * sy + f_px * f_px);
float dx_cam = sx * inv_len;
float dy_cam = sy * inv_len;

// Bardeen impact parameters (alpha > 0: prograde/approaching, alpha < 0: retrograde/receding).
float alpha = r_obs * dx_cam;
float beta = r_obs * dy_cam;

float st0 = sin(theta_obs);
float ct0 = cos(theta_obs);
float cph0 = cos(phi_obs);
float sph0 = sin(phi_obs);
float a2 = a * a;

// Exact Carter constants of motion (E = 1, L_z = xi, Q = eta).
float xi = alpha * st0;
float eta = beta * beta + (alpha * alpha - a2) * ct0 * ct0;

float obs_shift = 1.0f;     // nu_camera / nu_infinity
float radial_sign = 1.0f;
if (params[28] > 0.5f) {
    // Exact local frame. Screen right is -phi, up is -theta, forward is -r;
    // the arriving photon moves against the viewing direction.
    float dz_cam = f_px * inv_len;
    float beta_in = params[29];
    float gam = rsqrt(max(1.0f - beta_in * beta_in, 1e-9f));
    float sig = r_obs * r_obs + a2 * ct0 * ct0;
    float del = r_obs * r_obs - 2.0f * r_obs + a2;
    float r2a2 = r_obs * r_obs + a2;
    float big_a = r2a2 * r2a2 - a2 * del * st0 * st0;
    float lapse = sqrt(max(sig * del / big_a, 1e-9f));
    float drag = 2.0f * a * r_obs / big_a;
    float varpi = st0 * sqrt(big_a / sig);
    float e_zamo = gam * (1.0f - beta_in * dz_cam);
    float pr_zamo = gam * (dz_cam - beta_in);
    float e_inf = max(lapse * e_zamo + drag * varpi * dx_cam, 1e-4f);
    xi = varpi * dx_cam / e_inf;
    alpha = xi / st0;
    beta = sqrt(sig) * dy_cam / e_inf;
    eta = beta * beta + (alpha * alpha - a2) * ct0 * ct0;
    radial_sign = pr_zamo >= 0.0f ? 1.0f : -1.0f;
    obs_shift = 1.0f / e_inf;
}
float A1 = eta + xi * xi - a2;
float E_ang = eta + xi * xi;          // |v|^2 - a^2 * n_z^2
float K = eta + (xi - a) * (xi - a);
float A3 = a2 * eta;

float u = 1.0f / r_obs;
float U0 = 1.0f - A1 * u * u + 2.0f * K * u * u * u - A3 * u * u * u * u;
float pu = radial_sign * sqrt(max(U0, 0.0f));

// Singularity-free unit-sphere angular state n = (sin th cos psi, sin th sin psi, cos th),
// evolving under exact Kerr ODE: n'' = -(E_ang + 2 a^2 n_z^2) n + a^2 n_z z_hat.
// Total Boyer-Lindquist azimuth is phi = atan2(n.y, n.x) + phi_drag (zero polar singularity!).
float3 n = float3(st0 * cph0, st0 * sph0, ct0);
float3 e_phi = float3(-sph0, cph0, 0.0f);
float3 e_up = float3(-ct0 * cph0, -ct0 * sph0, st0);
float3 vn = beta * e_up - alpha * e_phi;
float phi_drag = 0.0f;

float u_hor = 1.0f / r_hor;
float u_cap = u_hor * 0.985f;
// Scale Mino-time step by inverse angular frequency omega = sqrt(max(E_ang, 16))
// so every ray (even wide-FOV portrait corners where b ~ 20 r_g) satisfies
// omega * h <= 0.16 rad per RK4 step and escapes cleanly in ~25 steps.
float inv_omega = rsqrt(max(E_ang, 16.0f));
float ray_h = base_h * 4.5f * inv_omega;

float3 accum_rgb = float3(0.0f);
float trans = 1.0f;
int crossings = 0;
uint captured = 0u;
bool escaped = false;
float3 n_esc = n;
float phi_drag_esc = 0.0f;

for (int step = 0; step < max_steps; ++step) {
    float u_prev = u;
    float3 n_prev = n;
    float phi_drag_prev = phi_drag;

    // Adaptive Mino-time step: fine near photon sphere, slightly larger far away.
    float h = ray_h;
    if (u < 0.05f && abs(n.z) > 0.16f) {
        h = ray_h * 1.45f;
    } else if (u > 0.16f) {
        h = ray_h * 0.65f;
    }

    // Classic RK4 on (u, pu, n, vn, phi_drag) - 100% polynomial, zero polar singularity.
    float au1 = -A1 * u + 3.0f * K * u * u - 2.0f * A3 * u * u * u;
    float3 an1 = -(E_ang + 2.0f * a2 * n.z * n.z) * n + float3(0.0f, 0.0f, a2 * n.z);
    float k1_u = pu;
    float k1_pu = au1;
    float3 k1_n = vn;
    float3 k1_vn = an1;
    float k1_pd = kerr_dphi_drag_back(u, a, xi);

    float u2 = u + 0.5f * h * k1_u;
    float pu2 = pu + 0.5f * h * k1_pu;
    float3 n2 = n + 0.5f * h * k1_n;
    float3 vn2 = vn + 0.5f * h * k1_vn;
    float au2 = -A1 * u2 + 3.0f * K * u2 * u2 - 2.0f * A3 * u2 * u2 * u2;
    float3 an2 = -(E_ang + 2.0f * a2 * n2.z * n2.z) * n2 + float3(0.0f, 0.0f, a2 * n2.z);
    float k2_u = pu2;
    float k2_pu = au2;
    float3 k2_n = vn2;
    float3 k2_vn = an2;
    float k2_pd = kerr_dphi_drag_back(u2, a, xi);

    float u3 = u + 0.5f * h * k2_u;
    float pu3 = pu + 0.5f * h * k2_pu;
    float3 n3 = n + 0.5f * h * k2_n;
    float3 vn3 = vn + 0.5f * h * k2_vn;
    float au3 = -A1 * u3 + 3.0f * K * u3 * u3 - 2.0f * A3 * u3 * u3 * u3;
    float3 an3 = -(E_ang + 2.0f * a2 * n3.z * n3.z) * n3 + float3(0.0f, 0.0f, a2 * n3.z);
    float k3_u = pu3;
    float k3_pu = au3;
    float3 k3_n = vn3;
    float3 k3_vn = an3;
    float k3_pd = kerr_dphi_drag_back(u3, a, xi);

    float u4 = u + h * k3_u;
    float pu4 = pu + h * k3_pu;
    float3 n4 = n + h * k3_n;
    float3 vn4 = vn + h * k3_vn;
    float au4 = -A1 * u4 + 3.0f * K * u4 * u4 - 2.0f * A3 * u4 * u4 * u4;
    float3 an4 = -(E_ang + 2.0f * a2 * n4.z * n4.z) * n4 + float3(0.0f, 0.0f, a2 * n4.z);
    float k4_u = pu4;
    float k4_pu = au4;
    float3 k4_n = vn4;
    float3 k4_vn = an4;
    float k4_pd = kerr_dphi_drag_back(u4, a, xi);

    float h6 = h * (1.0f / 6.0f);
    u += h6 * (k1_u + 2.0f * k2_u + 2.0f * k3_u + k4_u);
    pu += h6 * (k1_pu + 2.0f * k2_pu + 2.0f * k3_pu + k4_pu);
    n += h6 * (k1_n + 2.0f * k2_n + 2.0f * k3_n + k4_n);
    vn += h6 * (k1_vn + 2.0f * k2_vn + 2.0f * k3_vn + k4_vn);
    phi_drag += h6 * (k1_pd + 2.0f * k2_pd + 2.0f * k3_pd + k4_pd);

    // Renormalize n softly to eliminate floating-point drift off the unit sphere.
    n = normalize(n);

    // Check equatorial accretion disk crossing (n.z crosses 0).
    if (n_prev.z * n.z <= 0.0f && (abs(n_prev.z) + abs(n.z)) > 1e-7f && u_prev > 0.0f && u > 0.0f) {
        float t_c = abs(n_prev.z) / (abs(n_prev.z) + abs(n.z) + 1e-8f);
        float u_c = mix(u_prev, u, t_c);
        float3 n_c = mix(n_prev, n, t_c);
        float phi_c = atan2(n_c.y, n_c.x) + mix(phi_drag_prev, phi_drag, t_c);
        if (u_c > (1.0f / r_disk_out) && u_c < (1.0f / (r_hor * 1.04f))) {
            float r_c = 1.0f / u_c;
            float inner_fade = smoothstep(r_isco * 0.78f, r_isco * 1.06f, r_c);
            float outer_fade = 1.0f - smoothstep(r_disk_out * 0.45f, r_disk_out, r_c);
            float radial_mask = inner_fade * outer_fade;
            if (radial_mask > 1e-4f) {
                float rn = r_c / r_isco;
                float nt_prof = pow(max(rn, 0.65f), -1.75f) * radial_mask;

                // Exact Kerr prograde Keplerian differential shear.
                float r32 = pow(r_c, 1.5f);
                float omega = 1.0f / (r32 + a);
                float phi_adv = phi_c - omega * sim_time;

                // Seamless spiral-sheared MRI turbulence in (cos, sin, ln r).
                float log_r = log(max(r_c, 1.0f));
                float spiral = phi_adv + 2.85f * log_r;
                float3 p_coarse = float3(
                    cos(spiral) * 2.4f,
                    sin(spiral) * 2.4f,
                    log_r * 4.2f
                );
                float3 p_fine = float3(
                    cos(spiral * 2.0f + 0.7f) * 4.8f,
                    sin(spiral * 2.0f + 0.7f) * 4.8f,
                    log_r * 9.5f
                );
                float fbm_c = kerr_fbm3(p_coarse);
                float fbm_f = kerr_fbm3(p_fine);
                float ringlets = 0.58f + 0.42f * sin(log_r * 17.0f + fbm_c * 5.2f);
                float turb = clamp(0.45f * fbm_c + 0.55f * fbm_f, 0.0f, 1.0f) * ringlets;
                float filament = smoothstep(0.12f, 0.88f, turb);
                if (params[32] > 0.5f) {
                    filament = kerr_plasma(phi_c, log_r, omega, sim_time, params[33]);
                }

                // Exact Kerr relativistic redshift & Doppler beaming factor g = nu_obs / nu_emit.
                float r_m15 = 1.0f / r32;
                float num = sqrt(max(1.0f - 3.0f / r_c + 2.0f * a * r_m15, 0.035f));
                float den = max(1.0f + (a - xi) * r_m15, 0.16f);
                float g = clamp(obs_shift * num / den, 0.16f, 3.0f);

                float beam = pow(g, 3.4f);
                float order_gain = (crossings == 0) ? 1.0f : ((crossings == 1) ? 1.45f : 1.95f);

                // Relativistic blackbody color temperature shift T_obs = g * T_emit.
                float t_emit = 5800.0f * pow(max(rn, 0.65f), -0.62f) * (0.72f + 0.52f * filament);
                float3 bb_rgb = kerr_blackbody_linear(t_emit * g);

                float glow = params[32] > 0.5f
                    ? 0.05f + 1.9f * filament * filament * (0.35f + 0.65f * filament)
                    : 0.28f + 1.55f * filament;
                float emit_mag = disk_exp * nt_prof * glow * beam * order_gain;
                float tau = clamp(
                    (0.32f + 1.15f * filament) * radial_mask * ((crossings == 0) ? 1.0f : 0.55f),
                    0.0f,
                    2.6f
                );

                accum_rgb += trans * bb_rgb * emit_mag;
                trans *= exp(-tau);
                crossings += 1;
            }
        }
    }

    // Event horizon capture check.
    if (u >= u_cap || !isfinite(u)) {
        captured = 1u;
        break;
    }

    // Escape to celestial sphere (r -> infinity, u <= 0 moving outward).
    if (u <= 0.0f && pu < 0.0f) {
        float t_e = u_prev / (u_prev - u + 1e-8f);
        n_esc = normalize(mix(n_prev, n, t_e));
        phi_drag_esc = mix(phi_drag_prev, phi_drag, t_e);
        escaped = true;
        break;
    }
}

// If still trapped orbiting near photon sphere after max_steps, treat as captured.
if (!escaped && captured == 0u) {
    if (u > 0.22f) {
        captured = 1u;
    } else {
        n_esc = n;
        phi_drag_esc = phi_drag;
        escaped = true;
    }
}

float3 rgb = accum_rgb;
if (escaped) {
    // Rotate escaped direction by accumulated frame-dragging angle about spin axis +Z.
    float cpd = cos(phi_drag_esc);
    float spd = sin(phi_drag_esc);
    float3 d_sky = float3(
        cpd * n_esc.x - spd * n_esc.y,
        spd * n_esc.x + cpd * n_esc.y,
        n_esc.z
    );

    // Optional celestial sphere orientation rotation.
    float cyaw = cos(sky_yaw), syaw = sin(sky_yaw);
    float3 d1 = float3(cyaw * d_sky.x - syaw * d_sky.y, syaw * d_sky.x + cyaw * d_sky.y, d_sky.z);
    float cp = cos(sky_pitch), sp = sin(sky_pitch);
    float3 d2 = float3(cp * d1.x + sp * d1.z, d1.y, -sp * d1.x + cp * d1.z);

    float3 stars = kerr_sample_sky(sky_tex, sky_w, sky_h, d2) * star_exp;
    rgb += trans * (bg_col + stars);
}

uint out_i = idx * 3u;
out_rgb[out_i] = rgb.x;
out_rgb[out_i + 1u] = rgb.y;
out_rgb[out_i + 2u] = rgb.z;
out_captured[idx] = captured;
"""


_KERNEL_CACHE: Any = None


def _get_kerr_kernel() -> Any:
    global _KERNEL_CACHE
    if _KERNEL_CACHE is None:
        m = require_mlx()
        _KERNEL_CACHE = m.fast.metal_kernel(
            name="kerr_geodesic_raytrace",
            input_names=["params", "sky_tex"],
            output_names=["out_rgb", "out_captured"],
            header=_METAL_HEADER,
            source=_METAL_SOURCE,
        )
    return _KERNEL_CACHE


def _sided_span_mlx(luma: Any, stride: int) -> Any:
    """Star-safe sided finite-difference span at pixel ``stride``.

    Takes ``min(|L(x+s) - L(x)|, |L(x) - L(x-s)|)`` along x and y, then
    ``max(sx, sy)``:
    - Smooth gradients (and smooth crests/troughs) have both sides nonzero.
    - Pure flat black shadow or flat sky has both sides strictly 0.
    - Flat sky adjacent to an isolated star has one side 0, so ``min`` is 0.
    """
    m = require_mlx()
    h, w = int(luma.shape[0]), int(luma.shape[1])
    s = int(stride)
    if w > s:
        dx = m.abs(luma[:, s:] - luma[:, :-s])
        if s == 1:
            dx_f = m.pad(dx, [(0, 0), (0, 1)], mode="edge")
            dx_b = m.pad(dx, [(0, 0), (1, 0)], mode="edge")
        else:
            dx_f = m.pad(dx, [(0, 0), (0, s)])
            dx_b = m.pad(dx, [(0, 0), (s, 0)])
        sx = m.minimum(dx_f, dx_b)
    else:
        sx = m.zeros_like(luma)
    if h > s:
        dy = m.abs(luma[s:, :] - luma[:-s, :])
        if s == 1:
            dy_f = m.pad(dy, [(0, 1), (0, 0)], mode="edge")
            dy_b = m.pad(dy, [(1, 0), (0, 0)], mode="edge")
        else:
            dy_f = m.pad(dy, [(0, s), (0, 0)])
            dy_b = m.pad(dy, [(s, 0), (0, 0)])
        sy = m.minimum(dy_f, dy_b)
    else:
        sy = m.zeros_like(luma)
    return m.maximum(sx, sy)


def _aces_filmic_srgb_mlx(
    hdr_rgb: Any,
    dither_lsb: float = 1.5,
    seed: int = 0,
    cfg: KerrCameraConfig | None = None,
    hue_keep: float = 0.0,
) -> Any:
    """Fast GPU ACES filmic tone map + linear->sRGB + adaptive gradient-only dither + true-scale comparison rings."""
    m = require_mlx()
    x = m.maximum(hdr_rgb, 0.0)
    # ACES Narkowicz fitted curve
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    def curve(v):
        return m.clip((v * (a * v + b)) / (v * (c * v + d) + e), 0.0, 1.0)

    mapped = curve(x)
    if hue_keep > 0.0:
        # Per-channel mapping bleaches hot plasma to white; mixing in a
        # peak-only mapping keeps its colour.
        peak = m.maximum(x.max(axis=-1, keepdims=True), 1e-6)
        mapped = (1.0 - hue_keep) * mapped + hue_keep * (x / peak) * curve(peak)
    # Exact sRGB transfer function
    srgb = m.where(
        mapped <= 0.0031308,
        mapped * 12.92,
        1.055 * m.power(m.maximum(mapped, 1e-7), 1.0 / 2.4) - 0.055,
    )
    vals_255 = srgb * 255.0
    amp = min(max(float(dither_lsb), 0.0), 1.5)
    if amp > 0.0:
        # Star-safe multi-stride adaptive gradient-only luma dither
        # (Carbon 6A #2: strictly <= 1.5 LSB, 0 grain on flat black shadow/sky).
        # Bounded arcsine distribution sin(pi*(u - 0.5))*amp has exact zero mean
        # and stays strictly inside [-amp, +amp] LSB while retaining enough
        # variance to survive H.264 10-bit CRF 19 Frame-0 intra quantization.
        luma = (
            0.2126 * vals_255[..., 0]
            + 0.7152 * vals_255[..., 1]
            + 0.0722 * vals_255[..., 2]
        )
        span1 = _sided_span_mlx(luma, 1)
        span4 = _sided_span_mlx(luma, 4)
        span8 = _sided_span_mlx(luma, 8)
        span = m.maximum(m.maximum(span1 * 4.0, span4), span8)
        grad_mask = m.clip((span - 0.001) / 0.004, 0.0, 1.0)
        low_mask = m.clip(luma - 2.2, 0.0, 1.0)
        high_mask = m.clip((120.0 - luma) / 35.0, 0.0, 1.0)
        mask = grad_mask * low_mask * high_mask
        key = m.random.key(int(seed))
        u1 = m.random.uniform(shape=luma.shape, key=key, dtype=m.float32)
        dither = m.sin((u1 - 0.5) * math.pi) * amp
        noise = (dither * mask)[..., None]
        vals_255 = vals_255 + noise

    if cfg is not None and cfg.comparison_ring:
        # Composite true-scale concentric comparison rings in display sRGB space
        # AFTER ACES + dither so both radial profiles remain exact symmetric
        # Gaussians with R_outer_px / R_inner_px == outer_rg / inner_rg (34.796:1).
        h, w = int(cfg.height), int(cfg.width)
        px_per_rg = float(cfg.px_per_rg())
        r_out_px = float(cfg.comparison_outer_rg) * px_per_rg
        r_in_px = float(cfg.comparison_inner_rg) * px_per_rg
        sig_out = max(float(cfg.comparison_sigma_px), 0.55)
        sig_in = max(min(float(cfg.comparison_sigma_px), 0.18 * r_in_px), 0.45)

        xs = m.arange(w, dtype=m.float32) + 0.5 - 0.5 * float(w)
        ys = 0.5 * float(h) - (m.arange(h, dtype=m.float32) + 0.5)
        rr = m.sqrt(xs[None, :] * xs[None, :] + ys[:, None] * ys[:, None])

        w_out = m.exp(-0.5 * m.square((rr - r_out_px) / sig_out)) * float(cfg.comparison_intensity)
        w_in = m.exp(-0.5 * m.square((rr - r_in_px) / sig_in)) * float(cfg.comparison_intensity)
        w_out = m.clip(w_out, 0.0, 1.0)[..., None]
        w_in = m.clip(w_in, 0.0, 1.0)[..., None]

        # Outer ring (TON 618 r_s): precision warm gold; Inner ring (Neptune orbit): Neptune cyan.
        col_out = m.array([252.0, 214.0, 122.0], dtype=m.float32)
        col_in = m.array([76.0, 201.0, 240.0], dtype=m.float32)
        vals_255 = vals_255 * (1.0 - w_out) + col_out * w_out
        vals_255 = vals_255 * (1.0 - w_in) + col_in * w_in

    return m.clip(m.round(vals_255), 0.0, 255.0).astype(m.uint8)


def iris_exposure(metered: np.ndarray, fps: float, target: float = 0.62,
                  settle_sec: float = 0.7) -> np.ndarray:
    """Smooth per-frame exposure, like a camera iris following the light."""
    want = np.log(target / np.maximum(np.asarray(metered, dtype=np.float64), 0.05))
    want = np.clip(want, math.log(0.03), math.log(1.6))
    sigma = max(settle_sec * fps, 1e-6)
    half = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    padded = np.pad(want, half, mode="edge")
    return np.exp(np.convolve(padded, k / k.sum(), mode="valid"))


def _halton(index: int, base: int) -> float:
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def _resize_linear(img: Any, h: int, w: int) -> Any:
    m = require_mlx()
    for axis, size in ((0, h), (1, w)):
        n = int(img.shape[axis])
        x = m.clip((m.arange(size, dtype=m.float32) + 0.5) * (n / size) - 0.5,
                   0.0, n - 1.0)
        lo = m.floor(x).astype(m.int32)
        t = (x - lo).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        img = (m.take(img, lo, axis=axis) * (1.0 - t)
               + m.take(img, m.minimum(lo + 1, n - 1), axis=axis) * t)
    return img


def _bloom_mlx(hdr: Any, strength: float) -> Any:
    """Lens glow from bright areas: three octaves of Gaussian blur."""
    m = require_mlx()
    h, w = int(hdr.shape[0]), int(hdr.shape[1])
    luma = (hdr * m.array([0.2126, 0.7152, 0.0722])).sum(axis=-1, keepdims=True)
    bright = hdr * m.clip((luma - 0.55) / 0.9, 0.0, 1.0)
    x = m.arange(-6, 7, dtype=m.float32)
    k = m.exp(-0.5 * (x / 2.4) ** 2)
    k = k / k.sum()
    kv = m.broadcast_to(k.reshape(1, 13, 1, 1), (3, 13, 1, 1))
    kh = m.broadcast_to(k.reshape(1, 1, 13, 1), (3, 1, 13, 1))
    out = m.zeros_like(hdr)
    for scale, weight in ((4, 0.5), (12, 0.3), (40, 0.2)):
        # Average pooling (edge padded) keeps small highlights stable.
        ph, pw = -h % scale, -w % scale
        small = m.pad(bright, [(0, ph), (0, pw), (0, 0)], mode="edge")
        small = small.reshape((h + ph) // scale, scale, (w + pw) // scale,
                              scale, 3).mean(axis=(1, 3))[None]
        small = m.conv2d(small, kv, padding=(6, 0), groups=3)
        small = m.conv2d(small, kh, padding=(0, 6), groups=3)[0]
        out = out + weight * _resize_linear(small, h, w)
    return strength * out


def load_hyg_starfield_equirect(
    width: int = 4096,
    height: int = 2048,
    mag_limit: float = 7.5,
    hyg_csv_gz: Path | str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build deterministic linear float32 HYG v4.4 equirectangular sky array.

    Reuses ``blender_kit.starfield_sky.build_hyg_starfield_array`` so every star
    position, magnitude, and B-V color matches the canonical 8K HYG sky.
    """
    from blender_kit.starfield_sky import build_hyg_starfield_array

    img, meta = build_hyg_starfield_array(
        hyg_csv_gz=hyg_csv_gz,
        width=int(width),
        height=int(height),
        mag_limit=float(mag_limit),
    )
    return np.ascontiguousarray(img, dtype=np.float32), meta


class KerrRaytracerMLX:
    """Apple Silicon Metal GPU 3D Kerr Geodesic Black Hole Raytracer."""

    def __init__(
        self,
        sky_equirect: np.ndarray | None = None,
        *,
        sky_width: int = 4096,
        sky_height: int = 2048,
        mag_limit: float = 7.5,
        hyg_csv_gz: Path | str | None = None,
    ) -> None:
        m = require_mlx()
        if sky_equirect is None:
            sky_np, meta = load_hyg_starfield_equirect(
                width=sky_width,
                height=sky_height,
                mag_limit=mag_limit,
                hyg_csv_gz=hyg_csv_gz,
            )
            self.sky_meta: dict[str, Any] = meta
        else:
            sky_np = np.ascontiguousarray(sky_equirect, dtype=np.float32)
            if sky_np.ndim != 3 or sky_np.shape[2] != 3:
                raise ValueError(f"sky_equirect must be (H, W, 3), got {sky_np.shape}")
            self.sky_meta = {
                "width": int(sky_np.shape[1]),
                "height": int(sky_np.shape[0]),
                "source": "custom_array",
            }
        self.sky_h, self.sky_w = int(sky_np.shape[0]), int(sky_np.shape[1])
        self._sky_mx = m.array(sky_np.reshape(-1), dtype=m.float32)
        m.eval(self._sky_mx)
        self._kernel = _get_kerr_kernel()

    def _pack_params(self, cfg: KerrCameraConfig) -> Any:
        m = require_mlx()
        a = float(cfg.a_star)
        if not -1.0 <= a <= 1.0:
            raise ValueError(f"a_star must be in [-1, 1], got {a}")
        r_hor = horizon_rg(a)
        r_isco = isco_rg(a, prograde=True)
        inc_clamped = min(max(float(cfg.inclination_deg), 1.0), 179.0)
        arr = np.array(
            [
                float(cfg.width),
                float(cfg.height),
                a,
                float(cfg.r_obs_rg),
                math.radians(inc_clamped),
                math.radians(float(cfg.azimuth_deg)),
                math.radians(float(cfg.fov_x_deg)),
                math.radians(float(cfg.roll_deg)),
                float(r_isco),
                float(r_hor),
                float(cfg.r_disk_out_rg),
                float(cfg.sim_time),
                float(cfg.disk_exposure),
                float(cfg.star_exposure),
                float(cfg.bg_rgb_linear[0]),
                float(cfg.bg_rgb_linear[1]),
                float(cfg.bg_rgb_linear[2]),
                float(self.sky_w),
                float(self.sky_h),
                float(cfg.max_steps),
                float(cfg.step_size),
                1.0 if cfg.comparison_ring else 0.0,
                float(cfg.comparison_outer_rg),
                float(cfg.comparison_inner_rg),
                float(cfg.comparison_sigma_px),
                float(cfg.comparison_intensity),
                math.radians(float(cfg.sky_yaw_deg)),
                math.radians(float(cfg.sky_pitch_deg)),
                1.0 if cfg.observer == "local" else 0.0,
                float(cfg.infall_beta),
                float(cfg.shift_px[0]),
                float(cfg.shift_px[1]),
                1.0 if cfg.disk_style == "plasma" else 0.0,
                float(cfg.disk_coherence_m),
            ],
            dtype=np.float32,
        )
        return m.array(arr, dtype=m.float32)

    def render_frame_raw(
        self,
        cfg: KerrCameraConfig,
    ) -> tuple[Any, Any]:
        """Run Metal Kerr geodesic kernel and return ``(hdr_rgb_mx, captured_mx)``."""
        m = require_mlx()
        w, h = int(cfg.width), int(cfg.height)
        n_px = w * h
        params = self._pack_params(cfg)
        out_rgb, out_cap = self._kernel(
            inputs=[params, self._sky_mx],
            grid=(n_px, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_px * 3,), (n_px,)],
            output_dtypes=[m.float32, m.uint8],
        )
        return out_rgb.reshape(h, w, 3), out_cap.reshape(h, w)

    def render_frame(
        self,
        cfg: KerrCameraConfig,
        *,
        return_captured: bool = False,
        return_hdr: bool = False,
    ) -> np.ndarray | dict[str, Any]:
        """Render one tone-mapped uint8 RGB frame on MLX Metal GPU.

        Returns ``uint8 (H, W, 3)`` array by default, or a dict with ``rgb``,
        ``captured``, ``hdr`` (optional), and ``elapsed_sec`` when diagnostic
        buffers are requested.
        """
        m = require_mlx()
        t0 = time.perf_counter()
        hdr_mx, cap_mx = self.render_frame_raw(cfg)
        rgb_mx = _aces_filmic_srgb_mlx(
            hdr_mx,
            dither_lsb=float(cfg.dither_lsb),
            seed=int(cfg.dither_seed),
            cfg=cfg,
        )
        to_eval = [rgb_mx]
        if return_captured:
            to_eval.append(cap_mx)
        if return_hdr:
            to_eval.append(hdr_mx)
        m.eval(*to_eval)
        rgb = np.array(rgb_mx, copy=False)
        elapsed = time.perf_counter() - t0
        if not return_captured and not return_hdr:
            return rgb
        out: dict[str, Any] = {"rgb": rgb, "elapsed_sec": elapsed}
        if return_captured:
            out["captured"] = np.array(cap_mx, copy=False)
        if return_hdr:
            out["hdr"] = np.array(hdr_mx, copy=False)
        return out

    def meter(self, cfg: KerrCameraConfig) -> float:
        """Brightness of the brightest 6 percent of the frame (small render)."""
        k = 8
        hdr, _ = self.render_frame_raw(replace(
            cfg, width=cfg.width // k, height=cfg.height // k,
            shift_px=(cfg.shift_px[0] / k, cfg.shift_px[1] / k)))
        lum = np.array(hdr) @ np.array([0.2126, 0.7152, 0.0722])
        return float(np.percentile(lum, 94.0))

    def render_film_frame(
        self,
        samples: list[KerrCameraConfig],
        *,
        bloom: float = 0.16,
        exposure: float = 1.0,
    ) -> np.ndarray:
        """Average jittered samples across the shutter, add bloom, tone map.

        Each sample is one full frame at its own instant and sub-pixel offset,
        so one loop gives both anti-aliasing and true motion blur.
        """
        m = require_mlx()
        total = None
        for i, cfg in enumerate(samples):
            jx, jy = _halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5
            hdr, _ = self.render_frame_raw(replace(
                cfg, shift_px=(cfg.shift_px[0] + jx, cfg.shift_px[1] + jy)))
            # Limit single-sample sparkle before averaging.
            hdr = m.minimum(hdr * float(exposure), 16.0)
            total = hdr if total is None else total + hdr
            m.eval(total)
        hdr = total / float(len(samples))
        if bloom > 0.0:
            hdr = hdr + _bloom_mlx(hdr, float(bloom))
        cfg = samples[len(samples) // 2]
        rgb = _aces_filmic_srgb_mlx(
            hdr, dither_lsb=float(cfg.dither_lsb), seed=int(cfg.dither_seed),
            hue_keep=0.55)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def measure_shadow_extents(
        self,
        cfg: KerrCameraConfig,
    ) -> dict[str, float]:
        """Measure actual raytraced Kerr shadow extents ``(prograde, retrograde, vertical)`` in ``r_g``."""
        res = self.render_frame(cfg, return_captured=True)
        assert isinstance(res, dict)
        cap = res["captured"].astype(bool)
        h, w = cap.shape
        fov_rad = math.radians(float(cfg.fov_x_deg))
        f_px = (0.5 * float(w)) / math.tan(0.5 * fov_rad)
        roll = math.radians(float(cfg.roll_deg))
        cr, sr = math.cos(roll), math.sin(roll)

        ys, xs = np.nonzero(cap)
        if xs.size == 0:
            raise RuntimeError("No captured shadow pixels found in frame")
        cx = (xs.astype(np.float64) + 0.5) - 0.5 * float(w)
        cy = 0.5 * float(h) - (ys.astype(np.float64) + 0.5)
        sx = cx * cr - cy * sr
        sy = cx * sr + cy * cr
        inv_len = 1.0 / np.sqrt(sx * sx + sy * sy + f_px * f_px)
        alpha = float(cfg.r_obs_rg) * sx * inv_len
        beta = float(cfg.r_obs_rg) * sy * inv_len

        # Equatorial band (|beta| <= 0.15 r_g) for clean horizontal prograde/retrograde measurement.
        eq = np.abs(beta) <= 0.15
        if np.any(eq):
            pro_rg = float(np.max(alpha[eq]))
            ret_rg = float(np.min(alpha[eq]))
        else:
            pro_rg = float(np.max(alpha))
            ret_rg = float(np.min(alpha))
        vert_rg = float(np.max(np.abs(beta)))
        analytic = bardeen_shadow_extents_rg(cfg.a_star, cfg.inclination_deg)
        return {
            "a_star": float(cfg.a_star),
            "inclination_deg": float(cfg.inclination_deg),
            "prograde_rg": pro_rg,
            "retrograde_rg": ret_rg,
            "vertical_rg": vert_rg,
            "centroid_shift_rg": 0.5 * (pro_rg + ret_rg),
            "horizontal_width_rg": pro_rg - ret_rg,
            "asymmetry_rg": abs(ret_rg) - abs(pro_rg),
            "analytic_prograde_rg": analytic["prograde_rg"],
            "analytic_retrograde_rg": analytic["retrograde_rg"],
            "prograde_err_rg": abs(pro_rg - analytic["prograde_rg"]),
            "retrograde_err_rg": abs(ret_rg - analytic["retrograde_rg"]),
            "captured_pixels": int(xs.size),
            "elapsed_sec": float(res["elapsed_sec"]),
        }


def measure_comparison_ring_pixels(
    img_rgb: np.ndarray,
    expected_outer_px: float,
    expected_inner_px: float,
    *,
    center_xy: tuple[float, float] | None = None,
    band_half_width_px: float = 4.5,
) -> dict[str, float]:
    """Measure rendered pixel diameters of two concentric rings directly from an RGB image.

    Uses the unbiased 2D polar harmonic radial centroid:
        R_exact = sum(I_i) / sum(I_i / r_i)
    Because ``dA = r dr dtheta``, weighting by ``1/r`` cancels the polar area
    Jacobian exactly for any symmetric radial ring profile ``I(r - R)``, giving
    subpixel accuracy ``< 0.03%`` even on quantized 8-bit RGB images.

    Reads the outer ring (TON 618 ``r_s``, warm gold -> red channel) and inner
    ring (Neptune orbit, cyan -> blue channel) in disjoint radial bands around
    their nominal radii.
    """
    arr = np.asarray(img_rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {arr.shape}")
    h, w = arr.shape[:2]
    cx, cy = ((0.5 * w, 0.5 * h) if center_xy is None else (float(center_xy[0]), float(center_xy[1])))

    # Measure directly in display sRGB where the precision rings have exact
    # symmetric Gaussian profiles (R_outer_px / R_inner_px == outer_rg / inner_rg).
    scale = 255.0 if arr.max() > 1.0 else 1.0
    s = np.clip(arr[..., :3] / scale, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx.astype(np.float64) + 0.5) - cx
    dy = (yy.astype(np.float64) + 0.5) - cy
    rr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    def _measure_band(signal: np.ndarray, bg_ref: np.ndarray, r_nom: float, hw: float) -> float:
        r_lo = max(0.5, r_nom - hw)
        r_hi = r_nom + hw
        band = (rr >= r_lo) & (rr <= r_hi)
        if not np.any(band):
            raise RuntimeError(f"No pixels inside ring search band [{r_lo:.2f}, {r_hi:.2f}]")

        # Filter out azimuthal sectors contaminated by bright foreground accretion disk
        # by checking background brightness just inside/outside the ring band.
        if r_nom >= 16.0:
            n_bins = 36
            bin_edges = np.linspace(-math.pi, math.pi, n_bins + 1)
            clean_mask = np.zeros_like(band)
            outer_guard = ((rr >= max(0.5, r_lo - 3.0)) & (rr < r_lo)) | (
                (rr > r_hi) & (rr <= r_hi + 3.0)
            )
            for k in range(n_bins):
                sec = (ang >= bin_edges[k]) & (ang < bin_edges[k + 1])
                g_vals = bg_ref[sec & outer_guard]
                if g_vals.size > 0 and float(np.mean(g_vals)) < 0.04:
                    clean_mask |= sec & band
            if int(np.sum(clean_mask)) >= max(30, int(0.25 * np.sum(band))):
                band = clean_mask

        vals = signal[band]
        vals = np.maximum(vals - float(np.percentile(vals, 5.0)), 0.0)
        denom = float(np.sum(vals / rr[band]))
        if denom <= 1e-12:
            raise RuntimeError(f"Zero ring signal detected near radius {r_nom:.2f} px")
        return float(np.sum(vals) / denom)

    # Ensure search bands do not overlap between inner and outer rings.
    gap = 0.45 * abs(float(expected_outer_px) - float(expected_inner_px))
    hw_out = min(float(band_half_width_px), max(2.5, gap))
    hw_in = min(float(band_half_width_px), max(2.0, min(gap, float(expected_inner_px) - 0.5)))

    # Outer ring is warm gold (high R, lower B); inner ring is cyan (high B, lower R).
    bg_luma = 0.2126 * s[..., 0] + 0.7152 * s[..., 1] + 0.0722 * s[..., 2]
    sig_outer = np.maximum(s[..., 0] - 0.15 * s[..., 2], 0.0)
    sig_inner = np.maximum(s[..., 2] - 0.15 * s[..., 0], 0.0)

    r_out_px = _measure_band(sig_outer, bg_luma, float(expected_outer_px), hw_out)
    r_in_px = _measure_band(sig_inner, bg_luma, float(expected_inner_px), hw_in)

    d_out_px = 2.0 * r_out_px
    d_in_px = 2.0 * r_in_px
    measured_ratio = d_out_px / d_in_px
    expected_ratio = float(expected_outer_px) / float(expected_inner_px)
    rel_err = abs(measured_ratio - expected_ratio) / expected_ratio
    return {
        "outer_diameter_px": d_out_px,
        "inner_diameter_px": d_in_px,
        "expected_outer_diameter_px": 2.0 * float(expected_outer_px),
        "expected_inner_diameter_px": 2.0 * float(expected_inner_px),
        "measured_ratio": measured_ratio,
        "expected_ratio": expected_ratio,
        "rel_error": rel_err,
        "rel_error_pct": rel_err * 100.0,
    }


def render_ton618_sequence(
    out_dir: Path | str,
    *,
    num_frames: int = 90,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
    a_star: float = TON618_ASSUMED_SPIN,
    comparison_ring: bool = True,
    sky_width: int = 4096,
    sky_height: int = 2048,
    save_pngs: bool = True,
    raytracer: KerrRaytracerMLX | None = None,
) -> dict[str, Any]:
    """Render an orbital Kerr TON 618 sequence with real differential shear & camera motion.

    Every frame moves the camera continuously in radius, inclination, and azimuth
    while advecting the turbulent MRI accretion disk at the exact Kerr Keplerian
    angular rate ``Omega(r, a*)`` — true 3D relativistic motion, never a static
    pan/zoom still.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rt = raytracer if raytracer is not None else KerrRaytracerMLX(
        sky_width=sky_width,
        sky_height=sky_height,
    )

    comp = ton618_neptune_comparison_spec()
    frames_dir = out / "frames_kerr"
    if save_pngs:
        frames_dir.mkdir(parents=True, exist_ok=True)

    # Warmup GPU Metal kernel compilation (1 frame) before per-frame timing.
    warm_cfg = KerrCameraConfig(
        width=width,
        height=height,
        a_star=a_star,
        r_obs_rg=34.0,
        inclination_deg=76.0,
        fov_x_deg=26.0,
        comparison_ring=comparison_ring,
        comparison_outer_rg=float(comp["ton618_rs_rg"]),
        comparison_inner_rg=float(comp["neptune_orbit_rg"]),
    )
    _ = rt.render_frame(warm_cfg)

    frame_times: list[float] = []
    frames_rgb: list[np.ndarray] = []
    # Physical ISCO revolution phase across sequence (1/3 turn over short clip -> clear shear).
    omega_isco = omega_coord(isco_rg(a_star, prograde=True), a_star)
    total_sim_time = (0.35 * 2.0 * math.pi) / omega_isco

    for i in range(int(num_frames)):
        u = i / max(int(num_frames) - 1, 1)
        # Smooth orbital fly-around + zoom reveal.
        r_obs = 24.0 * ((44.0 / 24.0) ** u)
        inc_deg = 78.0 - 12.0 * u
        azim_deg = -25.0 + 55.0 * u
        sky_yaw = 18.0 * u
        sim_t = total_sim_time * u

        cfg = KerrCameraConfig(
            width=width,
            height=height,
            a_star=a_star,
            r_obs_rg=r_obs,
            inclination_deg=inc_deg,
            azimuth_deg=azim_deg,
            fov_x_deg=24.0,
            roll_deg=3.0 * math.sin(math.pi * u),
            sim_time=sim_t,
            comparison_ring=comparison_ring,
            comparison_outer_rg=float(comp["ton618_rs_rg"]),
            comparison_inner_rg=float(comp["neptune_orbit_rg"]),
            comparison_sigma_px=0.85,
            sky_yaw_deg=sky_yaw,
            dither_lsb=1.5,
            dither_seed=i + 1,
        )
        t0 = time.perf_counter()
        rgb = rt.render_frame(cfg)
        dt = time.perf_counter() - t0
        assert isinstance(rgb, np.ndarray)
        frame_times.append(dt)
        if save_pngs:
            Image.fromarray(rgb, mode="RGB").save(frames_dir / f"frame_{i:04d}.png")
        else:
            frames_rgb.append(rgb)

    mean_s = float(np.mean(frame_times))
    p95_s = float(np.percentile(frame_times, 95))
    max_s = float(np.max(frame_times))
    min_s = float(np.min(frame_times))
    return {
        "num_frames": int(num_frames),
        "fps": int(fps),
        "width": int(width),
        "height": int(height),
        "a_star": float(a_star),
        "mean_sec_per_frame": mean_s,
        "min_sec_per_frame": min_s,
        "p95_sec_per_frame": p95_s,
        "max_sec_per_frame": max_s,
        "extrapolated_1530_frames_sec": mean_s * 1530.0,
        "extrapolated_1530_frames_min": (mean_s * 1530.0) / 60.0,
        "frames_dir": str(frames_dir) if save_pngs else None,
        "frames_rgb": frames_rgb if not save_pngs else None,
    }


def render_spec_frames(
    spec_path: Path | str,
    truth_path: Path | str,
    out_dir: Path | str,
    *,
    manifest_path: Path | None = None,
    force: bool = False,
    sky_width: int = 4096,
    sky_height: int = 2048,
    raytracer: KerrRaytracerMLX | None = None,
) -> dict[str, Any]:
    """Render ``frames_3d/`` and ``screen_anchors.json`` for a ``look.kerr_raytracer: mlx`` spec."""
    from sim_core.spec_schema import load_spec

    spec = load_spec(spec_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path if manifest_path is not None else (out / "frame_manifest.json")
    if not m_path.exists():
        m_path = Path(truth_path).parent / "frame_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    n_frames = len(frames)
    width = int(manifest.get("width", spec.resolution[0]))
    height = int(manifest.get("height", spec.resolution[1]))
    fps = int(manifest.get("fps", spec.fps))

    voyage = next((x for x in spec.actors if x.kind == "sun_voyage"), None)
    if voyage is not None:
        from sim_core.sun_voyage_render import render_voyage_film

        return render_voyage_film(spec, voyage, frames, out, width=width,
                                  height=height, fps=fps, force=force)

    santa = next((x for x in spec.actors if x.kind == "santa_sled"), None)
    if santa is not None:
        from sim_core.santa_sled_render import render_santa_film

        return render_santa_film(spec, santa, frames, out, width=width,
                                 height=height, fps=fps, force=force)

    wells = next((x for x in spec.actors if x.kind == "well_grid"), None)
    if wells is not None:
        from sim_core.well_grid_render import render_well_film

        return render_well_film(spec, wells, frames, out, raytracer or KerrRaytracerMLX(),
                                width=width, height=height, fps=fps, force=force)

    kit = next((x for x in spec.actors if x.kind == "kit_scene"), None)
    if kit is not None:
        from sim_core.kit_scene_render import render_kit_film

        return render_kit_film(spec, kit, frames, out, raytracer or KerrRaytracerMLX(),
                               width=width, height=height, fps=fps, force=force)

    merger = next((x for x in spec.actors if x.kind == "galaxy_merger"), None)
    if merger is not None:
        from sim_core.galaxy_merger_render import render_merger_film

        return render_merger_film(spec, merger, frames, out, width=width,
                                  height=height, fps=fps, force=force)

    orbits = next((x for x in spec.actors if x.kind == "star_orbits"), None)
    if orbits is not None:
        from sim_core.star_orbits_render import render_orbits_film

        return render_orbits_film(spec, orbits, frames, out, raytracer or KerrRaytracerMLX(),
                                  width=width, height=height, fps=fps, force=force)

    web = next((x for x in spec.actors if x.kind == "cosmic_web"), None)
    if web is not None:
        from sim_core.cosmic_web_render import render_web_film

        return render_web_film(spec, web, frames, out, width=width, height=height, fps=fps, force=force)

    future = next((x for x in spec.actors if x.kind == "far_future"), None)
    if future is not None:
        from sim_core.far_future_render import render_future_film

        return render_future_film(spec, future, frames, out, width=width, height=height, fps=fps, force=force)

    trojans = next((x for x in spec.actors if x.kind == "trojan_swarms"), None)
    if trojans is not None:
        from sim_core.trojans_render import render_trojan_film

        return render_trojan_film(spec, trojans, frames, out, width=width, height=height,
                                  fps=fps, force=force)

    river = next((x for x in spec.actors if x.kind == "star_river"), None)
    if river is not None:
        from sim_core.star_river_render import render_star_river_film

        return render_star_river_film(spec, river, frames, out, width=width, height=height,
                                      fps=fps, force=force)

    stripped = next((x for x in spec.actors if x.kind == "gas_stripping"), None)
    if stripped is not None:
        from sim_core.norma_render import render_norma_film

        return render_norma_film(spec, stripped, frames, out, width=width, height=height,
                                 fps=fps, force=force)

    laps = next((x for x in spec.actors if x.kind == "earth_laps"), None)
    if laps is not None:
        from sim_core.earth_laps_render import render_laps_film

        return render_laps_film(spec, laps, frames, out, width=width, height=height,
                                fps=fps, force=force)

    flight = next((x for x in spec.actors if x.kind == "ground_flight"), None)
    if flight is not None:
        from sim_core.ground_film import render_ground_film

        return render_ground_film(spec, flight, frames, out, width=width, height=height,
                                  fps=fps, force=force)

    flight = next((x for x in spec.actors if x.kind == "ring_flight"), None)
    if flight is not None:
        from sim_core.ground_film import render_ground_film
        from sim_core.ring_film import RingFilmRenderer

        return render_ground_film(spec, flight, frames, out, width=width, height=height,
                                  fps=fps, force=force, renderer=RingFilmRenderer)

    flight = next((x for x in spec.actors if x.kind == "jupiter_fall"), None)
    if flight is not None:
        from sim_core.ground_film import render_ground_film
        from sim_core.jupiter_film import JupiterFilmRenderer

        return render_ground_film(spec, flight, frames, out, width=width, height=height,
                                  fps=fps, force=force, renderer=JupiterFilmRenderer)

    flight = next((x for x in spec.actors if x.kind == "storm_flight"), None)
    if flight is not None:
        from sim_core.ground_film import render_ground_film
        from sim_core.storm_film import StormFilmRenderer

        return render_ground_film(spec, flight, frames, out, width=width, height=height,
                                  fps=fps, force=force, renderer=StormFilmRenderer)

    flight = next((x for x in spec.actors if x.kind == "lava_flight"), None)
    if flight is not None:
        from sim_core.ground_film import render_ground_film
        from sim_core.lava_film import LavaFilmRenderer

        return render_ground_film(spec, flight, frames, out, width=width, height=height,
                                  fps=fps, force=force, renderer=LavaFilmRenderer)

    rain = next((x for x in spec.actors if x.kind == "saturn_rain"), None)
    if rain is not None:
        from sim_core.saturn_rain_render import render_rain_film

        return render_rain_film(spec, rain, frames, out, width=width, height=height,
                                fps=fps, force=force)

    pair = next((x for x in spec.actors if x.kind == "neutron_stars"), None)
    if pair is not None:
        from sim_core.neutron_stars_render import render_neutron_film

        return render_neutron_film(spec, pair, frames, out, width=width, height=height,
                                   fps=fps, force=force)

    bites = next((x for x in spec.actors if x.kind == "repeat_bites"), None)
    if bites is not None:
        from sim_core.repeat_bites_render import render_bites_film

        return render_bites_film(spec, bites, frames, out, raytracer or KerrRaytracerMLX(),
                                 width=width, height=height, fps=fps, force=force)

    torn = next((x for x in spec.actors if x.kind == "torn_star"), None)
    if torn is not None:
        from sim_core.torn_star_render import render_torn_film

        return render_torn_film(spec, torn, frames, out, raytracer or KerrRaytracerMLX(),
                                width=width, height=height, fps=fps, force=force)

    birth = next((x for x in spec.actors if x.kind == "planet_birth"), None)
    if birth is not None:
        from sim_core.planet_birth_render import render_birth_film

        return render_birth_film(spec, birth, frames, out, width=width, height=height,
                                 fps=fps, force=force)

    ladder = next((x for x in spec.actors if x.kind == "zoom_ladder"), None)
    if ladder is not None:
        from sim_core.zoom_ladder_render import render_ladder_film

        return render_ladder_film(
            spec, ladder, np.load(truth_path), frames, out,
            raytracer or KerrRaytracerMLX(sky_width=8192, sky_height=4096),
            width=width, height=height, fps=fps, force=force)

    actor = next((x for x in spec.actors if x.kind == "kerr_black_hole"), None)
    if actor is not None:
        return _render_film(
            spec, actor, np.load(truth_path), frames, out,
            raytracer or KerrRaytracerMLX(sky_width=8192, sky_height=4096),
            width=width, height=height, fps=fps, force=force)

    a_star = float(
        spec.look.phase6_spin_a_star
        if spec.look.phase6_spin_a_star is not None
        else TON618_ASSUMED_SPIN
    )
    comp = ton618_neptune_comparison_spec()
    comp_enabled = spec.look.comparison_ring == "ton618_neptune_true_scale"
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)

    rt = raytracer if raytracer is not None else KerrRaytracerMLX(
        sky_width=sky_width,
        sky_height=sky_height,
    )
    omega_isco = omega_coord(isco_rg(a_star, prograde=True), a_star)
    total_sim_time = (2.0 * math.pi) / omega_isco
    hero_name = str(getattr(spec.packaging, "hero_object", None) or "TON 618")

    anchors_frames: list[dict[str, Any]] = []
    t_wall0 = time.perf_counter()
    for i in range(n_frames):
        u = i / max(n_frames - 1, 1)
        r_obs = 28.0 * ((44.0 / 28.0) ** u)
        inc_deg = 78.0 - 10.0 * u
        azim_deg = -25.0 + 70.0 * u
        cfg = KerrCameraConfig(
            width=width,
            height=height,
            a_star=a_star,
            r_obs_rg=r_obs,
            inclination_deg=inc_deg,
            azimuth_deg=azim_deg,
            fov_x_deg=24.0,
            sim_time=total_sim_time * u,
            comparison_ring=comp_enabled,
            comparison_outer_rg=float(comp["ton618_rs_rg"]),
            comparison_inner_rg=float(comp["neptune_orbit_rg"]),
            sky_yaw_deg=15.0 * u,
            dither_lsb=min(float(spec.look.dither_amplitude_lsb), 1.5),
            dither_seed=i + 1,
        )
        png_path = frames_dir / f"frame_{i:04d}.png"
        if force or not png_path.exists():
            rgb = rt.render_frame(cfg)
            assert isinstance(rgb, np.ndarray)
            Image.fromarray(rgb, mode="RGB").save(png_path)
        px_per_rg = cfg.px_per_rg()
        shadow_r_px = SCHWARZSCHILD_SHADOW_RG * px_per_rg
        frame_anchor: dict[str, Any] = {
            "frame": i,
            "t_sec": float(frames[i].get("t_sec", i / fps)),
            "t_yr": float(frames[i].get("t_yr", 0.0)),
            "rate_label": str(frames[i].get("rate_label", "")),
            "anchors": {
                hero_name: {
                    "u": 0.5 * width,
                    "v": 0.5 * height,
                    "z_cam": float(r_obs),
                    "r_px": round(float(shadow_r_px), 3),
                    "in_frame": True,
                }
            },
        }
        if comp_enabled:
            frame_anchor["comparison_ring_px"] = [
                float(comp["ton618_rs_rg"]) * px_per_rg,
                float(comp["neptune_orbit_rg"]) * px_per_rg]
        anchors_frames.append(frame_anchor)

    wall = time.perf_counter() - t_wall0
    (out / "screen_anchors.json").write_text(
        json.dumps(
            {
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": n_frames,
                "frames": anchors_frames,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "renderer": "mlx_kerr",
        "jobs": 1,
        "frames": n_frames,
        "wall_sec": round(wall, 4),
        "sec_per_frame": round(wall / max(1, n_frames), 4),
    }


def _render_film(
    spec: Any, actor: Any, truth: Any, frames: list[dict[str, Any]], out: Path,
    rt: KerrRaytracerMLX, *, width: int, height: int, fps: int, force: bool,
) -> dict[str, Any]:
    """Render a kerr_black_hole film along its baked camera track."""
    t0 = time.perf_counter()
    n = len(frames)
    track = {k: np.asarray(truth[f"kerr_{k}"], dtype=np.float64) for k in (
        "r_rg", "elev_deg", "azim_deg", "drag_deg", "roll_deg", "fov_x_deg",
        "uv_x", "uv_y", "beta_in", "clock_m")}
    index = np.arange(n, dtype=np.float64)

    def config(x: float, seed: int) -> KerrCameraConfig:
        v = {k: float(np.interp(x, index, arr)) for k, arr in track.items()}
        return KerrCameraConfig(
            width=width, height=height, a_star=float(actor.spin_a_star),
            r_obs_rg=v["r_rg"], inclination_deg=90.0 - v["elev_deg"],
            azimuth_deg=v["azim_deg"] + v["drag_deg"], fov_x_deg=v["fov_x_deg"],
            roll_deg=v["roll_deg"], infall_beta=v["beta_in"], observer="local",
            shift_px=((v["uv_x"] - 0.5) * width, (v["uv_y"] - 0.5) * height),
            # The offset only picks which turbulence the film opens on.
            sim_time=300.0 + v["clock_m"], disk_style="plasma",
            disk_coherence_m=float(actor.disk_coherence_m),
            r_disk_out_rg=float(actor.disk_outer_rg),
            disk_exposure=float(actor.disk_exposure),
            star_exposure=float(actor.star_exposure),
            dither_lsb=min(float(spec.look.dither_amplitude_lsb), 1.5),
            dither_seed=seed)

    metered = np.array([rt.meter(config(float(i), 0)) for i in range(n)])
    # Each shot after a planned cut has its own exposure and motion blur.
    starts = [0] + [int(math.ceil(float(k.t_sec) * fps - 1e-6))
                    for k in spec.camera.keyframes if k.cut] + [n]
    exposure = np.concatenate([
        iris_exposure(metered[i:j], fps) for i, j in zip(starts, starts[1:])])
    last = np.concatenate([
        np.full(j - i, j - 1.0) for i, j in zip(starts, starts[1:])])
    fade = float(actor.fall.fade_out_sec) if actor.fall else 0.0
    left = (n - 1 - index) / fps
    # Ends dim, not black, so the loop back to the opening has no dead frame.
    dim = 0.2 + 0.8 * np.clip(left / fade, 0.0, 1.0) ** 2 if fade > 0 else np.ones(n)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    count = int(actor.samples)
    r_hor = horizon_rg(float(actor.spin_a_star))
    anchors = []
    for i in range(n):
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            shots = [config(min(i + float(actor.shutter) * (j + 0.5) / count, last[i]),
                            i + 1) for j in range(count)]
            Image.fromarray(rt.render_film_frame(
                shots, bloom=float(actor.bloom),
                exposure=float(exposure[i] * dim[i]))).save(path, compress_level=1)
        cfg = config(float(i), 0)
        anchors.append({
            "frame": i, "t_sec": float(frames[i].get("t_sec", i / fps)),
            "t_yr": float(frames[i].get("t_yr", 0.0)),
            "rate_label": str(frames[i].get("rate_label", "")),
            "anchors": {actor.name: {
                "u": 0.5 * width + cfg.shift_px[0], "v": 0.5 * height + cfg.shift_px[1],
                "z_cam": cfg.r_obs_rg, "r_px": round(r_hor * cfg.px_per_rg(), 3),
                "in_frame": True}}})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": n,
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    (out / "kerr_exposure.json").write_text(json.dumps(
        {"exposure": [round(float(e), 5) for e in exposure]}) + "\n",
        encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "mlx_kerr_film", "jobs": 1, "frames": n,
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, n), 4)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MLX Metal GPU 3D Kerr Geodesic Black Hole Raytracer."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output PNG or directory")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--spin", type=float, default=TON618_ASSUMED_SPIN)
    parser.add_argument("--r-obs", type=float, default=32.0)
    parser.add_argument("--inclination-deg", type=float, default=75.0)
    parser.add_argument("--fov-x-deg", type=float, default=24.0)
    parser.add_argument("--comparison-ring", action="store_true")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--sky-width", type=int, default=4096)
    parser.add_argument("--sky-height", type=int, default=2048)
    args = parser.parse_args(argv)

    rt = KerrRaytracerMLX(sky_width=args.sky_width, sky_height=args.sky_height)
    if args.frames > 1:
        stats = render_ton618_sequence(
            args.out,
            num_frames=args.frames,
            fps=args.fps,
            width=args.width,
            height=args.height,
            a_star=args.spin,
            comparison_ring=args.comparison_ring,
            raytracer=rt,
        )
        stats.pop("frames_rgb", None)
        print(json.dumps(stats, indent=2))
        return 0

    comp = ton618_neptune_comparison_spec()
    cfg = KerrCameraConfig(
        width=args.width,
        height=args.height,
        a_star=args.spin,
        r_obs_rg=args.r_obs,
        inclination_deg=args.inclination_deg,
        fov_x_deg=args.fov_x_deg,
        comparison_ring=args.comparison_ring,
        comparison_outer_rg=float(comp["ton618_rs_rg"]),
        comparison_inner_rg=float(comp["neptune_orbit_rg"]),
    )
    # Warmup
    _ = rt.render_frame(cfg)
    shadow = rt.measure_shadow_extents(cfg)
    res = rt.render_frame(cfg, return_captured=True)
    assert isinstance(res, dict)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res["rgb"], mode="RGB").save(args.out)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    payload: dict[str, Any] = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": sha,
        "elapsed_sec": res["elapsed_sec"],
        "shadow": shadow,
    }
    if args.comparison_ring:
        px_per_rg = cfg.px_per_rg()
        payload["comparison_ring"] = measure_comparison_ring_pixels(
            res["rgb"],
            expected_outer_px=cfg.comparison_outer_rg * px_per_rg,
            expected_inner_px=cfg.comparison_inner_rg * px_per_rg,
        )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
