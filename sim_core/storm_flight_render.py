"""A gas planet from space, down to its cloud tops at dusk. Two worlds so far, see ``LOOKS``.

``glass``: HD 189733 b. Known: its size, how wide its star looks, its deep blue colour (Hubble) and winds
of about 7,000 km an hour. Invented: every cloud and every streak of flying glass.
``two_suns``: Kepler-16 b. Known: its size and its two stars. Invented: clouds and colours; both suns are drawn larger. Clouds come from the same fluid
simulation as Jupiter's (``swirls.py``). Places are in km from a spot at the cloud tops: x east, y north, z up.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.ground_flight_render import GroundFlightRenderer
from sim_core.jupiter_flight_render import NOISE, _HEAD as _CLOUD_HEAD, _volume
from sim_core.kerr_raytracer_mlx import require_mlx
from sim_core.swirls import swirl_map

RADIUS_KM = 1.13 * 71_492.0                       # NASA Exoplanet Catalog
STAR_ANGLE = 0.78 * 0.00465047 / 0.0313           # half the width of the star in the sky, radians
WIND_KM_S = 7000.0 / 3600.0
SECOND_WIDE = 0.2262 / 0.6489                     # Kepler-16's stars, Doyle et al. 2011

# What changes from world to world: cloud colours from low to high, light, star, air.
# SPOT: which part of the cloud map we fly to. THIN: how much lower and darker the clouds are.
LOOKS: dict[str, dict[str, Any]] = {
    "glass": {"seed": 3, "SPOT": (0.21, 0.21, 0.37), "THIN": (0.0, 0.0, 0.0), "radius": RADIUS_KM, "star": STAR_ANGLE, "HUE0": (0.006, 0.022, 0.085), "HUE1": (0.018, 0.095, 0.34), "HUE2": (0.085, 0.31, 0.68), "HUE3": (0.74, 0.88, 0.98),
              "SUNLIGHT": (5.0, 3.9, 2.8), "DISC0": (2.0, 0.50, 0.07), "DISC1": (3.6, 1.75, 0.52), "HALO": (1.0, 0.62, 0.34), "AIR": (0.1235, 0.361, 0.9025),
              "DUSK": (1.0, 0.50, 0.20), "MIST": (0.055, 0.165, 0.429), "SHADE": (0.07, 0.15, 0.34), "NIGHT": (0.020, 0.035, 0.07)},
    "two_suns": {"seed": 7, "SPOT": (0.518, 0.23, 0.55), "THIN": (7.0, 0.13, 0.08), "radius": 0.7538 * 71_492.0, "star": 0.100, "HUE0": (0.030, 0.016, 0.070), "HUE1": (0.17, 0.070, 0.23), "HUE2": (0.74, 0.28, 0.27), "HUE3": (1.0, 0.82, 0.70),
                 "SUNLIGHT": (4.9, 3.6, 2.4), "DISC0": (2.4, 0.95, 0.20), "DISC1": (4.4, 2.5, 0.95), "HALO": (1.0, 0.70, 0.36), "AIR": (0.40, 0.25, 0.62),
                 "DUSK": (1.0, 0.45, 0.16), "MIST": (0.26, 0.13, 0.27), "SHADE": (0.17, 0.09, 0.30), "NIGHT": (0.04, 0.020, 0.07)},
}


def _defines(look: dict[str, Any]) -> str:
    return "".join(f"#define {k} float3({', '.join(f'{x}f' for x in map(float, v))})\n" for k, v in look.items() if k.isupper())


_HEAD = _CLOUD_HEAD + r"""
static inline float3 sf_hue(float v) {
    float3 c = mix(HUE0, HUE1, smoothstep(0.10f, 0.42f, v));
    c = mix(c, HUE2, smoothstep(0.38f, 0.64f, v));
    return mix(c, HUE3, smoothstep(0.62f, 0.90f, v));
}
// Three sizes of cloud, all drawn out by the wind, which blows along x.
static inline float3 sf_maps(const device float* sw, int sn, float2 g, float time, thread float2& a, thread float2& c, thread float2& e) {
    g.x -= 1.944f * time;
    a = jf_map(sw, sn, float2(g.x * 0.45f, g.y) / 26000.0f + SPOT.xy);
    c = jf_map(sw, sn, float2(g.x * 0.42f, g.y + 260.0f * (a.x - 0.5f)) / 1300.0f + SPOT.z);
    e = jf_map(sw, sn, float2(g.x * 0.50f, g.y + 34.0f * (c.x - 0.5f)) / 150.0f + 0.11f);
    return float3(a.x, c.x, e.x);
}
static inline float sf_cloud(float3 q, float z, float px, float time, const device float* sw, int sn, const device float* vol, int vn, bool full, thread float3& hue) {
    if (z > 40.0f) return 0.0f;
    float2 a, c, e; sf_maps(sw, sn, q.xy, time, a, c, e);
    float3 r = float3((q.x - 1.944f * time) * 0.55f, q.y, z);
    float big = jf_noise(vol, vn, r / 61.0f), mid = jf_noise(vol, vn, r / 17.0f + 0.31f), small = 0.5f;
    if (full && px < 0.4f) small = 0.65f * jf_noise(vol, vn, r / 5.1f + 0.17f) + 0.35f * jf_noise(vol, vn, r / 1.5f + 0.53f);
    float rough = 0.52f * big + 0.30f * mid + 0.18f * small;
    float tall = -26.0f + 36.0f * smoothstep(0.30f, 0.80f, c.y) + 9.0f * smoothstep(0.35f, 0.95f, e.y) * smoothstep(0.35f, 0.75f, c.y);
    tall += 20.0f * (a.y - 0.5f) - THIN.x;
    float up = (tall - z) / 13.0f + 3.5f * (rough - 0.50f);
    float d = clamp(up * 1.7f, 0.0f, 1.0f);
    float v = 0.62f * c.y + 0.24f * e.y + 0.35f * (a.y - 0.5f) + 0.016f * (z + 10.0f) + 0.22f * (mid - 0.5f);
    hue = sf_hue(clamp(v + 0.06f - THIN.y, 0.0f, 1.0f));
    return d * smoothstep(-46.0f, -30.0f, z);
}
static inline float sf_hash(float3 p) { p = fract(p * float3(0.1031f, 0.1030f, 0.0973f)); p += dot(p, p.yxz + 33.33f); return fract((p.x + p.y) * p.z); }
"""

_BODY = r"""
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4], R = p[20], time = p[21];
float3 C = float3(p[5], p[6], p[7]), X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]), Z = float3(p[14], p[15], p[16]), S = float3(p[17], p[18], p[19]);
float seed = p[22]; const int SN = int(p[23]), VN = int(p[24]); const float WIDE = p[25], RAIN = p[26], BLOWN = p[27];
float3 raw = ((px.x - p[2]) / f) * X + ((p[3] - px.y) / f) * Y - Z;
float len = length(raw); float3 D = raw / len;
float foot = 1.0f / (f * len), cs = dot(D, S);
float3 SUN = SUNLIGHT * p[33];
// The second sun: where, how wide, how bright.
float3 S2 = float3(p[28], p[29], p[30]); const float WIDE2 = p[31], LIT2 = p[32]; float3 SUN2 = float3(5.2f, 0.95f, 0.30f) * LIT2;
float cs2 = dot(D, S2);
if (WIDE2 > 0.0f) SUN *= mix(float3(1.0f, 0.42f, 0.30f), float3(1.0f), p[33]);     // The setting sun turns red.
float alt = jf_alt(C, R), sd = acos(clamp(cs, -1.0f, 1.0f));

float3 back = float3(0.0f);
{
    float3 g = D * 190.0f, c = floor(g);
    for (int k = 0; k < 8; ++k) {
        float3 e = c + float3(k & 1, (k >> 1) & 1, k >> 2);
        float h = fract(sin(dot(e, float3(127.1f, 311.7f, 74.7f))) * 43758.5453f);
        if (h > 0.989f) { float d = length(cross(D, normalize(e + 0.2f))) * f, m = fract(h * 7919.0f); back += (0.04f + 1.2f * pow(m, 9.0f)) * exp(-1.6f * d * d); }
    }
    back *= smoothstep(1.3f, 4.0f, sd / WIDE);
    float mu = sqrt(max(1.0f - sd * sd / (WIDE * WIDE), 0.0f));
    back += mix(DISC0, DISC1, mu) * smoothstep(WIDE * 1.01f, WIDE * 0.99f, sd);
    back += HALO * (0.55f * exp(-max(sd - WIDE, 0.0f) / 0.04f) + 0.022f * exp(-max(sd - WIDE, 0.0f) / 0.16f));
    if (WIDE2 > 0.0f) {          // It passes behind the first. Both show their boiling surface.
        float boil = jf_noise(vol, VN, D * 9.0f + 0.004f * time) * 0.6f + jf_noise(vol, VN, D * 23.0f - 0.006f * time) * 0.4f;
        back *= mix(1.0f, 0.62f + 0.72f * boil, smoothstep(WIDE, WIDE * 0.96f, sd));
        back *= mix(float3(0.95f, 0.50f, 0.34f), float3(1.0f), p[33]);
        float s2 = acos(clamp(cs2, -1.0f, 1.0f)), m2 = sqrt(max(1.0f - s2 * s2 / (WIDE2 * WIDE2), 0.0f)), clear2 = smoothstep(WIDE * 0.99f, WIDE * 1.01f, sd);
        back += clear2 * (mix(float3(2.6f, 0.16f, 0.03f), float3(4.6f, 0.62f, 0.13f), m2) * (0.55f + 0.85f * boil) * smoothstep(WIDE2 * 1.02f, WIDE2 * 0.98f, s2)
                + LIT2 * float3(1.0f, 0.20f, 0.07f) * (0.60f * exp(-max(s2 - WIDE2, 0.0f) / 0.022f) + 0.05f * exp(-max(s2 - WIDE2, 0.0f) / 0.12f)));
    }
}
float3 q0 = C + float3(0.0f, 0.0f, R);
float b = dot(q0, D), cc = alt * (2.0f * R + alt), h = b * b - cc, hit = 1e9f;
float3 skin = back;
if (alt > 0.0f && h > 0.0f && -b - sqrt(h) > 0.0f) {
    hit = cc / (-b + sqrt(h));
    float3 q = C + D * hit, N = normalize(q + float3(0.0f, 0.0f, R));
    float wide = foot * hit, mu = dot(N, S), mv = clamp(-dot(N, D), 0.02f, 1.0f), slope = wide / sqrt(mv);
    float2 g = N.xy / max(N.z, 0.15f) * R; g = g / max(length(g), 1e-3f) * R * atan2(length(N.xy), N.z);
    float2 a, c, e; sf_maps(sw, SN, g, time, a, c, e);
    float wa = clamp(1.5f - slope / 60.0f, 0.0f, 1.0f), wc = clamp(1.5f - slope / 3.0f, 0.0f, 1.0f), we = clamp(1.5f - slope / 0.35f, 0.0f, 1.0f);
    float band = 0.5f + 0.5f * sin(g.y / 9500.0f + 1.3f * (a.x - 0.5f));
    float v = 0.40f + 0.24f * (band - 0.5f) + 0.75f * wa * (a.x - 0.5f) + 0.95f * wa * (a.y - 0.5f) + 0.40f * wc * (c.y - 0.5f) + 0.25f * wc * (c.x - 0.5f) + 0.22f * we * (e.y - 0.5f);
    // Coming down, what we see is the height of the clouds.
    float nearer = 1.0f - smoothstep(700.0f, 14000.0f, alt);
    v = mix(v, 0.17f + 0.62f * c.y + 0.24f * (0.5f + we * (e.y - 0.5f)) + 0.55f * (a.y - 0.5f), nearer * wc);
    float3 col = sf_hue(clamp(v - THIN.z, 0.0f, 1.0f));
    float2 A, B1, G1, dummy; float da = 24.0f, dc = 1.6f; float3 M = N;
    { float2 a2, c2, e2, a3, c3, e3; sf_maps(sw, SN, g + float2(da, 0), time, a2, c2, e2); sf_maps(sw, SN, g + float2(0, da), time, a3, c3, e3);
      float2 ga = float2(a2.y - a.y, a3.y - a.y) / da * 150.0f * wa;
      sf_maps(sw, SN, g + float2(dc, 0), time, a2, c2, e2); sf_maps(sw, SN, g + float2(0, dc), time, a3, c3, e3);
      M = normalize(N - float3(ga + float2(c2.y - c.y, c3.y - c.y) / dc * 16.0f * wc, 0.0f)); }
    float sun = clamp(0.06f + dot(M, S), 0.0f, 1.0f) * smoothstep(-0.05f, 0.14f, mu);
    skin = col * SUN * mix(0.95f, 0.50f, nearer) * sun + col * NIGHT * smoothstep(-0.25f, 0.3f, mu);
    if (LIT2 > 0.0f) skin += col * SUN2 * mix(0.95f, 0.50f, nearer) * clamp(0.03f + dot(M, S2), 0.0f, 1.0f) * smoothstep(-0.05f, 0.14f, dot(N, S2));
}
// Blue air at the edge of the planet; orange where the light has come a long way.
{
    float nearest = hit < 1e8f ? hit : max(-b, 0.0f); float3 m = C + D * nearest; float low = max(jf_alt(m, R), 0.0f);
    float path = hit < 1e8f ? min(hit, 60.0f / max(abs(dot(normalize(m + float3(0,0,R)), D)), 0.022f)) : 2700.0f * exp(-low / max(60.0f, 0.9f * foot * nearest));
    if (hit > 1e8f && b > 0.0f) path = 60.0f / (max(D.z, 0.0f) + 0.02222f) * exp(-max(alt, 0.0f) / 60.0f) * mix(1.0f, 0.12f, smoothstep(0.0f, 0.22f, D.z));
    float mu = dot(normalize(m + float3(0.0f, 0.0f, R)), S), veil = 1.0f - exp(-path * 0.00034f);
    float3 glow = AIR + DUSK * (0.10f + 2.2f * pow(max(cs, 0.0f), 22.0f)) + LIT2 * float3(1.0f, 0.16f, 0.06f) * 1.3f * pow(max(cs2, 0.0f), 40.0f);
    skin = skin * (1.0f - veil) + glow * veil * smoothstep(-0.12f, 0.30f, mu);
}
float3 col = skin; float thick = 1.0f - smoothstep(500.0f, 3200.0f, alt);
if (thick > 0.0f) {
    const float TOP = 40.0f, REACH = 820.0f; float t = 0.0f, end = REACH;
    if (alt > TOP) { float hh = b * b - (alt - TOP) * (2.0f * R + alt + TOP);
        if (hh <= 0.0f || b > 0.0f) end = -1.0f; else { t = (alt - TOP) * (2.0f * R + alt + TOP) / (-b + sqrt(hh)); end = t + REACH; } }
    float start = t;
    if (end > 0.0f) {
        float3 sum = float3(0.0f); float through = 1.0f;
        float jit = fract(52.9829189f * fract(0.06711056f * px.x + 0.00583715f * px.y) + seed * 0.61803f);
        float g1 = 0.76f, ph = 0.60f * (1.0f - g1*g1) / pow(1.0f + g1*g1 - 2.0f*g1*cs, 1.5f) * 0.25f + 0.37f;
        t += jit * max(0.4f, 0.022f * t);
        for (int s = 0; s < 200 && t < end && through > 0.012f; ++s) {
            float along = t - start, wide = foot * t, dt = max(max(0.36f, 0.025f * along), 1.2f * wide);
            float3 q = C + D * t; float z = jf_alt(q, R);
            if (z > TOP && D.z >= 0.0f) break;
            float3 hue = float3(1.0f); float d = sf_cloud(q, z, max(wide, 0.35f * dt), time, sw, SN, vol, VN, true, hue);
            d *= (1.0f - smoothstep(0.62f * REACH, REACH, along)) * (0.03f + 0.97f * smoothstep(2.0f, 14.0f, t));
            float deep = max(-z - 4.0f, 0.0f);
            float air = 0.00040f * exp(-clamp(z, -60.0f, 60.0f) / 22.0f) + 0.05f * smoothstep(-26.0f, -46.0f, z);
            float day = exp(-deep / 9.0f);
            float3 src = air * (MIST + float3(1.0f, 0.52f, 0.22f) * 1.5f * pow(max(cs, 0.0f), 9.0f)) * day; float ext = air;
            if (d > 0.002f) {
                float tau = 0.0f, st = 1.1f; float3 l = q, no;
                for (int k = 0; k < 6; ++k) { l += S * st; float lz = jf_alt(l, R); if (lz > TOP) break; tau += sf_cloud(l, lz, st, time, sw, SN, vol, VN, false, no) * st; st *= 1.9f; }
                float dens = 0.40f * d, sunlit = 0.92f * exp(-0.36f * tau) + 0.24f * exp(-0.08f * tau) + 0.03f * exp(-0.02f * tau);
                float3 e = hue * (0.95f * SUN * sunlit * ph * (1.0f - 0.5f * exp(-3.5f * d)) + SHADE * (0.06f + 0.80f * smoothstep(-20.0f, 26.0f, z)));
                if (LIT2 > 0.0f) {
                    tau = 0.0f; st = 1.1f; l = q;
                    for (int k = 0; k < 5; ++k) { l += S2 * st; float lz = jf_alt(l, R); if (lz > TOP) break; tau += sf_cloud(l, lz, st, time, sw, SN, vol, VN, false, no) * st; st *= 2.1f; }
                    e += hue * SUN2 * (0.92f * exp(-0.36f * tau) + 0.24f * exp(-0.08f * tau)) * 0.42f;
                }
                src += e * dens; ext += dens;
            }
            float keep = exp(-ext * dt); sum += through * src * (1.0f - keep) / max(ext, 1e-7f); through *= keep;
            t += d > 0.002f ? dt : 1.35f * dt;
        }
        col = mix(skin, sum + skin * through, thick);
    }
}
// Flying glass: long, thin streaks, all blown one way. It keeps pace with us, near and far.
if (RAIN > 0.0f) {
    float3 w = normalize(float3(1.0f, 0.10f, -0.09f)), u = normalize(cross(w, float3(0, 0, 1))), v = cross(u, w);
    float3 d = float3(dot(D, w), dot(D, u), dot(D, v)); float3 lit = float3(0.0f);
    float ph = 0.55f + 1.3f * pow(max(cs, 0.0f), 5.0f) + 2.5f * pow(max(cs, 0.0f), 60.0f);
    for (int k = 0; k < 4; ++k) {
        float size = k == 0 ? 1.0f : k == 1 ? 2.3f : k == 2 ? 5.6f : 13.0f;            // metres between streaks, near to far
        const float LONG = 5.0f;
        float3 o = float3(-BLOWN * (1.0f + 0.08f * k) / (LONG * size), 0.37f * k, 0.71f * k), r = float3(d.x / LONG, d.yz) / size;
        float3 cell = floor(o), next, inv = 1.0f / max(abs(r), 1e-6f); float3 stepn = sign(r);
        next = (mix(o - cell, 1.0f - (o - cell), step(0.0f, r))) * inv;
        for (int s = 0; s < 22; ++s) {
            float h1 = sf_hash(cell + 17.0f * k), h2 = sf_hash(cell.yzx + 5.0f + 17.0f * k), h3 = sf_hash(cell.zxy + 9.0f + 17.0f * k);
            if (h3 < 0.20f) {
                // Nearest points of the ray and of a streak lying along the wind.
                float2 at = (cell.yz + 0.12f + 0.76f * float2(h1, h2) - o.yz) * size; float dd = max(dot(d.yz, d.yz), 1e-5f), t = dot(at, d.yz) / dd;
                if (t > 0.35f) {
                    float off = length(at - d.yz * t), x = (d.x * t / (LONG * size) + o.x - cell.x), half_ = 0.18f + 0.26f * h3 / 0.20f;
                    float thin = (0.0022f + 0.0045f * h1 * h1 * h1) * size, pix = t * foot, wide = max(thin, 0.75f * pix);
                    float body = smoothstep(half_, half_ * 0.35f, abs(x - 0.5f)) * exp(-off * off / (wide * wide)) * (thin / wide);
                    lit += body * (0.55f + 0.9f * h2) * smoothstep(0.35f, 1.2f, t) * mix(float3(0.55f, 0.80f, 1.20f), float3(1.35f, 0.95f, 0.60f), smoothstep(0.5f, 0.98f, cs));
                }
            }
            if (next.x < next.y && next.x < next.z) { cell.x += stepn.x; next.x += inv.x; } else if (next.y < next.z) { cell.y += stepn.y; next.y += inv.y; } else { cell.z += stepn.z; next.z += inv.z; }
        }
    }
    col += lit * RAIN * ph;
}
out[i*3] = col.x; out[i*3+1] = col.y; out[i*3+2] = col.z;
"""


def _toward(sun: Any) -> np.ndarray:
    a, e = math.radians(sun[0]), math.radians(sun[1])
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def glass_at(keys: Any, t: float) -> float:
    """How much glass flies at a second, from (second, amount) pairs joined by smooth steps."""
    k = np.asarray(keys, float)
    i = int(np.clip(np.searchsorted(k[:, 0], t, "right") - 1, 0, len(k) - 1))
    if i == len(k) - 1 or t <= k[0, 0]:
        return float(k[i, 1])
    q = (t - k[i, 0]) / (k[i + 1, 0] - k[i, 0])
    return float(k[i, 1] + (k[i + 1, 1] - k[i, 1]) * q * q * (3 - 2 * q))


def suns_at(path: Any, second: Any, t: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Where the two suns stand, and how brightly the second one lights the clouds."""
    keys = np.array(path, float)                          # second, compass, degrees up
    at = [glass_at(keys[:, [0, k]], t) for k in (1, 2)]
    if not second:
        return _toward(at), _toward(at), 0.0
    k = np.array(second, float)                           # second, degrees right, degrees up, light
    off = [glass_at(k[:, [0, j]], t) for j in (1, 2, 3)]
    return _toward(at), _toward((at[0] + off[0] / math.cos(math.radians(at[1])), at[1] + off[1])), off[2]


class StormFlightRenderer(GroundFlightRenderer):
    """Same picture finishing as the ground flights. `rain`: (second, how much glass flies), joined by smooth lines."""

    def __init__(self, sun: Any, width: int, height: int, *, samples: int = 6, exposure: float = 0.8, bloom: float = 0.07,
                 colour: float = 1.08, contrast: float = 1.14, rain: list[list[float]] | None = None, glass_m_s: float = 26.0, map_size: int = 2048,
                 look: str = "glass", second: list[list[float]] | None = None) -> None:
        m = self.m = require_mlx()
        self.w, self.h, self.samples, self.exposure, self.bloom = width, height, samples, exposure, bloom
        self.colour, self.contrast, self.world = colour, contrast, {"radius": LOOKS[look]["radius"]}
        self.rain, self.glass = rain or [[0.0, 0.0]], glass_m_s
        self.star, self.sun_keys, self.second = LOOKS[look]["star"], np.array(sun, float).reshape(-1, 3) if np.ndim(sun) == 2 else np.array([[0.0, *sun]]), second
        self.sn, self.swirl = map_size, m.array(np.ascontiguousarray(swirl_map(map_size, seed=LOOKS[look]["seed"])).reshape(-1))
        self.vol = m.array(_volume(NOISE).reshape(-1))
        self.kernel = m.fast.metal_kernel(name=f"sf_draw_{look}", input_names=["p", "sw", "vol"], output_names=["out"], header=_CLOUD_HEAD + _defines(LOOKS[look]) + _HEAD[len(_CLOUD_HEAD):], source=_BODY)

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m, (one, two, lit) = self.m, suns_at(self.sun_keys, self.second, t)
        up = math.degrees(math.asin(one[2])) / math.degrees(self.star)
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1), *one,
             self.world["radius"], t, seed % 1009, self.sn, NOISE, self.star, glass_at(self.rain, t), self.glass * t,
             *two, SECOND_WIDE * self.star if self.second else 0.0, lit, float(np.clip((up + 0.8) / 2.5 if self.second else 0.5 + 0.5 * up, 0.0, 1.0))]
        return self.kernel(inputs=[m.array(np.array(p, np.float32)), self.swirl, self.vol], grid=(self.w * self.h, 1, 1), threadgroup=(64, 1, 1),
                           output_shapes=[(self.w * self.h * 3,)], output_dtypes=[m.float32])[0].reshape(self.h, self.w, 3)
