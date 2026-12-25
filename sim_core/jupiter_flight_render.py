"""A fall from space into Jupiter's clouds, and out below them.

Real: Jupiter's size, the photo map seen from far away, the order of the three cloud layers and
how warm it is at each depth. Simulated: the swirls between the photo's pixels (a fluid
simulation, ``swirls.py``), every cloud, and the lightning. The light far down is artistic.

Places are in km from a spot at the level where the air presses as hard as at sea level on
Earth: x east, y north, z up.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from sim_core.ground_flight_render import ROOT, GroundFlightRenderer
from sim_core.kerr_raytracer_mlx import _METAL_HEADER, require_mlx
from sim_core.swirls import swirl_map

RADIUS_KM = 69_911.0
NOISE = 96

_HEAD = _METAL_HEADER + r"""
static inline float jf_alt(float3 q, float R) { float a = dot(q, q) + 2.0f * q.z * R; return a / (sqrt(a + R * R) + R); }
static inline float2 jf_map(const device float* m, int n, float2 at) {
    float2 g = (at - floor(at)) * float(n); int2 i = int2(g); float2 k = g - float2(i);
    int x0 = i.x % n, y0 = i.y % n, x1 = (x0 + 1) % n, y1 = (y0 + 1) % n;
    #define JM(y, x) float2(m[((y)*n+(x))*2], m[((y)*n+(x))*2+1])
    return mix(mix(JM(y0, x0), JM(y0, x1), k.x), mix(JM(y1, x0), JM(y1, x1), k.x), k.y);
}
static inline float jf_noise(const device float* v, int n, float3 at) {
    float3 g = (at - floor(at)) * float(n); int3 i = int3(g); float3 k = g - float3(i);
    int3 a = i % n, b = (a + 1) % n;
    #define JN(z, y, x) v[((z)*n+(y))*n+(x)]
    return mix(mix(mix(JN(a.z, a.y, a.x), JN(a.z, a.y, b.x), k.x), mix(JN(a.z, b.y, a.x), JN(a.z, b.y, b.x), k.x), k.y),
               mix(mix(JN(b.z, a.y, a.x), JN(b.z, a.y, b.x), k.x), mix(JN(b.z, b.y, a.x), JN(b.z, b.y, b.x), k.x), k.y), k.z);
}
static inline float3 jf_hue(float v) {
    float3 c = mix(float3(0.25f, 0.105f, 0.050f), float3(0.56f, 0.29f, 0.145f), smoothstep(0.08f, 0.40f, v));
    c = mix(c, float3(0.80f, 0.61f, 0.42f), smoothstep(0.36f, 0.62f, v));
    return mix(c, float3(0.95f, 0.90f, 0.82f), smoothstep(0.60f, 0.88f, v));
}
// How thick the cloud is at a spot, and its colour. z is the height above the one-bar level.
static inline float jf_cloud(float3 q, float z, float px, float time, const device float* sw, int sn, const device float* vol, int vn, bool full, thread float3& hue) {
    if (z > 46.0f || z < -84.0f) return 0.0f;
    float2 m = jf_map(sw, sn, q.xy / 1500.0f + 0.37f), f = jf_map(sw, sn, q.yx / 170.0f + 0.11f);
    float3 drift = float3(time * 0.12f, 0.0f, 0.0f);
    float big = jf_noise(vol, vn, (float3(q.xy, z * 1.25f) + drift) / 74.0f);
    float mid = jf_noise(vol, vn, (float3(q.xy, z) + 1.6f * drift) / 21.0f + 0.31f);
    float small = 0.5f;
    if (full && px < 0.5f) small = 0.65f * jf_noise(vol, vn, (float3(q.xy, z) + 2.0f * drift) / 6.3f + 0.17f) + 0.35f * jf_noise(vol, vn, (float3(q.xy, z) + 3.0f * drift) / 1.9f + 0.53f);
    float rough = 0.55f * big + 0.29f * mid + 0.16f * small;                    // 0 to 1
    float d = 0.0f;
    if (z > -24.0f) {        // ammonia ice: cream towers and valleys
        float v = 0.80f * m.y + 0.20f * f.y + 0.30f * (mid - 0.5f);
        float tall = -21.0f + 34.0f * smoothstep(0.28f, 0.74f, m.y) + 17.0f * smoothstep(0.40f, 0.95f, f.y) * smoothstep(0.40f, 0.70f, m.y);
        float up = (tall - z) / 15.0f + 2.6f * (rough - 0.52f);
        float under = smoothstep(-23.0f, -13.0f, z + 6.0f * (mid - 0.5f));
        float open = smoothstep(0.22f, 0.40f, v + 0.35f * (big - 0.5f));       // gaps to fall through
        d = clamp(up * 1.7f, 0.0f, 1.0f) * under * open;
        hue = mix(jf_hue(clamp(0.10f + 0.95f * v + 0.20f * (z - tall + 14.0f) / 20.0f, 0.0f, 1.0f)), float3(0.93f, 0.88f, 0.80f), 0.35f * smoothstep(5.0f, 26.0f, z));
    } else if (z > -46.0f) { // ammonium hydrosulfide: thin rusty sheets
        float sheet = exp(-pow((z + 35.0f + 7.0f * (f.y - 0.5f)) / 4.2f, 2.0f));
        d = 0.85f * sheet * smoothstep(0.47f, 0.66f, rough + 0.32f * (f.y - 0.5f));
        hue = float3(0.52f, 0.235f, 0.10f);
    }
    if (z < -30.0f) {        // water clouds: heavy blue-grey thunderheads
        float2 w = jf_map(sw, sn, q.xy / 420.0f + 0.71f);
        float tall = -70.0f + 34.0f * smoothstep(0.45f, 0.92f, w.y);
        float up = (tall - z) / 11.0f + 3.0f * (rough - 0.50f);
        float e = clamp(up * 1.8f, 0.0f, 1.0f) * smoothstep(-83.0f, -74.0f, z + 9.0f * (mid - 0.5f)) * smoothstep(0.24f, 0.44f, w.y + 0.3f * (big - 0.5f));
        if (e > d) { d = e; hue = float3(0.56f, 0.60f, 0.68f); }
    }
    return d;
}
"""

_BODY = r"""
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4], R = p[20], time = p[21];
float3 C = float3(p[5], p[6], p[7]), X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]), Z = float3(p[14], p[15], p[16]), S = float3(p[17], p[18], p[19]);
float3x3 T = float3x3(float3(p[22], p[25], p[28]), float3(p[23], p[26], p[29]), float3(p[24], p[27], p[30]));
float seed = p[31]; int flashes = int(p[32]);
const int SN = int(p[33]), VN = int(p[34]);
float3 raw = ((px.x - p[2]) / f) * X + ((p[3] - px.y) / f) * Y - Z;
float len = length(raw); float3 D = raw / len;
float foot = 1.0f / (f * len), cs = dot(D, S);
float3 SUN = float3(4.6f, 4.1f, 3.4f);
float alt = jf_alt(C, R);

// Stars, washed out by daylight once we are low.
float3 back = float3(0.0f);
{
    float3 g = D * 190.0f, c = floor(g);
    for (int k = 0; k < 8; ++k) {
        float3 e = c + float3(k & 1, (k >> 1) & 1, k >> 2);
        float h = fract(sin(dot(e, float3(127.1f, 311.7f, 74.7f))) * 43758.5453f);
        if (h > 0.988f) {
            float d = length(cross(D, normalize(e + 0.2f))) * f, m = fract(h * 7919.0f);
            back += (0.04f + 1.3f * pow(m, 9.0f)) * exp(-1.6f * d * d);
        }
    }
    back *= smoothstep(20.0f, 300.0f, alt);
    float sd = acos(clamp(cs, -1.0f, 1.0f));
    if (alt > -20.0f) back += float3(1.0f, 0.94f, 0.84f) * (40.0f * smoothstep(0.0052f, 0.0032f, sd) + 0.7f * exp(-sd / 0.018f));
}

// The cloud tops as a surface: everything too far away for real, thick clouds.
float3 q0 = C + float3(0.0f, 0.0f, R);
float b = dot(q0, D), cc = alt * (2.0f * R + alt), h = b * b - cc;
float hit = 1e9f;
float3 skin = back;
if (alt > 0.0f && h > 0.0f && -b - sqrt(h) > 0.0f) {
    hit = cc / (-b + sqrt(h));                                   // exact close to the horizon
    float3 q = C + D * hit, N = normalize(q + float3(0.0f, 0.0f, R));
    float wide = foot * hit, mu = dot(N, S), mv = clamp(-dot(N, D), 0.02f, 1.0f);
    float slope = wide / sqrt(mv);
    // Flat map coordinates that follow the round planet.
    float2 g = N.xy / max(N.z, 0.15f) * R; g = g / max(length(g), 1e-3f) * R * atan2(length(N.xy), N.z);
    float2 a = jf_map(sw, SN, g / 16000.0f), c = jf_map(sw, SN, g / 1500.0f + 0.37f), e = jf_map(sw, SN, g.yx / 170.0f + 0.11f);
    float wa = clamp(1.5f - slope / 40.0f, 0.0f, 1.0f), wc = clamp(1.5f - slope / 4.0f, 0.0f, 1.0f), we = clamp(1.5f - slope / 0.5f, 0.0f, 1.0f);
    // The photo, folded along the simulated streams so that its colours become swirls.
    float3 G = normalize(T * normalize(N + float3(a.x - 0.5f, 1.5f * (a.y - 0.5f), 0.0f) * 0.012f));
    float lat = asin(clamp(G.z, -1.0f, 1.0f)), lon = atan2(G.y, G.x) / 6.2831853f + 0.5f;
    float ty = clamp((0.5f - lat / 3.14159265f) * float(TH) - 0.5f, 0.0f, float(TH) - 1.001f), tx = fract(lon) * float(TW) - 0.5f;
    int y0 = int(ty), x0 = (int(floor(tx)) + TW) % TW, x1 = (x0 + 1) % TW; float ky = ty - float(y0), kx = tx - floor(tx);
    #define JG(y, x) float3(globe[((y)*TW+(x))*3], globe[((y)*TW+(x))*3+1], globe[((y)*TW+(x))*3+2])
    float3 photo = mix(mix(JG(y0, x0), JG(y0, x1), kx), mix(JG(y0+1, x0), JG(y0+1, x1), kx), ky);
    float v = 0.5f + 0.5f * wa * (a.x - 0.5f) + 0.65f * wc * (c.x - 0.5f) + 0.70f * wc * (c.y - 0.5f) + 0.35f * we * (e.x - 0.5f);
    float close = 1.0f - smoothstep(300.0f, 9000.0f, wide * f);
    float3 col = photo * 1.35f * (0.35f + 1.3f * v);
    col = mix(col, jf_hue(clamp(v + 0.06f, 0.0f, 1.0f)) * (0.55f + 0.45f * dot(photo, float3(0.6f)) / 0.45f), 0.25f + 0.60f * close);
    // Coming down, high cloud tops turn white and the gaps rusty, like the thick clouds that take over.
    float nearer = 1.0f - smoothstep(900.0f, 11000.0f, alt), tops = smoothstep(0.34f, 0.70f, c.y + 0.25f * (e.y - 0.5f) * we);
    col = mix(col, mix(float3(0.40f, 0.165f, 0.070f) * (0.6f + 0.8f * v), float3(0.93f, 0.88f, 0.80f), tops), 0.85f * nearer * wc);
    // Relief from the height of the clouds.
    float da = 14.0f, dc = 1.6f;
    float2 ga = float2(jf_map(sw, SN, (g + float2(da, 0)) / 16000.0f).y - a.y, jf_map(sw, SN, (g + float2(0, da)) / 16000.0f).y - a.y) / da * 90.0f * wa;
    float2 gc = float2(jf_map(sw, SN, (g + float2(dc, 0)) / 1500.0f + 0.37f).y - c.y, jf_map(sw, SN, (g + float2(0, dc)) / 1500.0f + 0.37f).y - c.y) / dc * 11.0f * wc;
    float3 M = normalize(N - float3(ga + gc, 0.0f));
    float sun = clamp(0.10f + dot(M, S), 0.0f, 1.0f) * smoothstep(-0.05f, 0.12f, mu);
    skin = col * SUN * 0.44f * sun * (0.65f + 0.35f * a.y) + col * float3(0.020f, 0.028f, 0.045f) * smoothstep(-0.2f, 0.3f, mu);
}
// Thin bright air at the edge of the planet and above the clouds.
{
    float nearest = hit < 1e8f ? hit : max(-b, 0.0f);
    float3 m = C + D * nearest; float low = max(jf_alt(m, R), 0.0f);
    float path = hit < 1e8f ? min(hit, 27.0f / max(abs(dot(normalize(m + float3(0,0,R)), D)), 0.018f)) : 2500.0f * exp(-low / max(26.0f, 0.8f * foot * nearest));
    float mu = dot(normalize(m + float3(0.0f, 0.0f, R)), S);
    float veil = 1.0f - exp(-path * 0.00026f);
    float3 glow = float3(0.30f, 0.42f, 0.62f) * 0.75f + float3(1.0f, 0.62f, 0.32f) * (0.22f + 1.9f * pow(max(cs, 0.0f), 14.0f));
    skin = skin * (1.0f - veil) + glow * veil * smoothstep(-0.12f, 0.25f, mu);
}

float3 col = skin;
float thick = 1.0f - smoothstep(500.0f, 2600.0f, alt);
if (thick > 0.0f) {
    // Real, thick clouds: walk along the ray and gather light.
    const float TOP = 46.0f, REACH = 760.0f;
    float t = 0.0f, end = REACH;
    float3 qq = C;
    if (alt > TOP) {
        float hh = b * b - (alt - TOP) * (2.0f * R + alt + TOP);
        if (hh <= 0.0f || b > 0.0f) end = -1.0f; else { t = (alt - TOP) * (2.0f * R + alt + TOP) / (-b + sqrt(hh)); end = t + REACH; }
    }
    float start = t;
    if (end > 0.0f) {
        float3 sum = float3(0.0f); float through = 1.0f, idle = 0.0f;
        float jit = fract(52.9829189f * fract(0.06711056f * px.x + 0.00583715f * px.y) + seed * 0.61803f);
        float g1 = 0.72f, ph = 0.62f * (1.0f - g1*g1) / pow(1.0f + g1*g1 - 2.0f*g1*cs, 1.5f) * 0.25f + 0.38f * 0.55f + 0.16f;
        float dt = 0.4f;
        t += jit * max(0.4f, 0.022f * t);
        for (int s = 0; s < 210 && t < end && through > 0.012f; ++s) {
            float along = t - start;
            float wide = foot * t;
            dt = max(max(0.38f, 0.026f * along), 1.2f * wide);
            float3 q = C + D * t; float z = jf_alt(q, R);
            if (z > TOP && D.z >= 0.0f) break;
            float3 hue = float3(1.0f);
            float d = jf_cloud(q, z, max(wide, 0.35f * dt), time, sw, SN, vol, VN, true, hue);
            d *= 1.0f - smoothstep(0.62f * REACH, REACH, along) * step(0.0f, alt);
            d *= 0.04f + 0.96f * smoothstep(2.0f, 15.0f, t);                   // a little clear air around us, so shapes go by
            // Clear air: pale high up, rust in the middle, dark and heavy below.
            float deep = max(-z, 0.0f);
            float day = exp(-pow(deep / 50.0f, 2.0f));                        // how much daylight gets this far down
            float air = 0.00034f * exp(-clamp(z, -70.0f, 60.0f) / 26.0f) + 0.0034f * smoothstep(-70.0f, -150.0f, z);
            float3 tint = mix(float3(0.42f, 0.50f, 0.64f), float3(0.86f, 0.43f, 0.18f), smoothstep(0.0f, 45.0f, deep));
            float3 lit = tint * day * (0.40f + 1.7f * pow(max(cs, 0.0f), 7.0f) * exp(-deep / 26.0f));
            // A faint ember glow from the heat below, so the deep is never plain black.
            lit += float3(0.62f, 0.135f, 0.028f) * 0.10f * smoothstep(-78.0f, -150.0f, z);
            // Hot, heavy murk that boils up from below.
            float heat = 0.0f;
            if (z < -92.0f) {
                float m1 = jf_noise(vol, VN, (float3(q.xy, z * 1.6f) + float3(0.0f, 0.0f, -2.2f * time)) / 88.0f), m2 = jf_noise(vol, VN, (float3(q.xy, z) + float3(0.0f, 0.0f, -4.0f * time)) / 27.0f + 0.4f);
                float boil = smoothstep(0.42f, 0.85f, 0.62f * m1 + 0.38f * m2 + 0.30f * smoothstep(-120.0f, -190.0f, z)) * smoothstep(-92.0f, -128.0f, z);
                air += 0.055f * boil; lit = mix(lit, float3(0.30f, 0.055f, 0.020f) * 0.10f, boil); heat = boil;
            }
            // Where the heat shows through: patches, not everywhere.
            float hot = 0.0f;
            if (z < -46.0f) {
                float h1 = jf_noise(vol, VN, float3(q.xy, 0.5f * z) / 118.0f + 0.23f), h2 = jf_noise(vol, VN, (float3(q.xy, z) + float3(0.0f, 0.0f, -3.0f * time)) / 37.0f + 0.61f);
                hot = smoothstep(0.56f, 0.80f, 0.66f * h1 + 0.34f * h2 + 0.10f * smoothstep(-130.0f, -200.0f, z));
            }
            float3 src = (lit + heat * hot * float3(1.0f, 0.27f, 0.05f) * (0.5f + 2.2f * smoothstep(-120.0f, -190.0f, z))) * air; float ext = air;
            if (d > 0.002f) {
                float tau = 0.0f, st = 1.1f;
                float3 l = q; float3 no;
                for (int k = 0; k < 6; ++k) {
                    l += S * st; float lz = jf_alt(l, R);
                    if (lz > TOP) break;
                    tau += jf_cloud(l, lz, st, time, sw, SN, vol, VN, false, no) * st; st *= 1.85f;
                }
                float dens = 0.42f * d, ember = 0.0f;
                if (z < -46.0f) {        // Heat from below lights the undersides; the tops stay dark.
                    float below = 0.0f, sd2 = 1.6f; float3 u = q;
                    for (int k = 0; k < 5; ++k) { u.z -= sd2; below += jf_cloud(u, jf_alt(u, R), sd2, time, sw, SN, vol, VN, false, no) * sd2; sd2 *= 1.8f; }
                    ember = exp(-0.30f * below) + 0.10f * exp(-0.05f * below);
                }
                float sunlit = 0.92f * exp(-0.38f * tau) + 0.26f * exp(-0.085f * tau) + 0.05f * exp(-0.02f * tau);
                float sky = 0.35f + 0.65f * smoothstep(-26.0f, 30.0f, z);
                float3 warm = mix(float3(1.0f), float3(1.0f, 0.62f, 0.34f), smoothstep(0.0f, 40.0f, deep));
                float powder = 1.0f - 0.55f * exp(-3.5f * d);
                float3 e = hue * (0.80f * SUN * warm * sunlit * ph * exp(-deep / 34.0f) * powder
                                  + float3(0.13f, 0.17f, 0.25f) * sky * day + float3(0.30f, 0.13f, 0.05f) * smoothstep(5.0f, 40.0f, deep) * day
                                  + float3(0.95f, 0.24f, 0.045f) * smoothstep(-46.0f, -92.0f, z) * ember * (0.07f + 1.5f * hot));
                src += e * dens; ext += dens;
            }
            for (int k = 0; k < flashes; ++k) {
                float3 away = q - float3(bolt[k*4], bolt[k*4+1], bolt[k*4+2]); float r2 = dot(away, away);
                src += (d * 0.42f + 0.25f * air) * hue * float3(0.62f, 0.76f, 1.0f) * bolt[k*4+3] * (exp(-r2 / 90.0f) * 5.0f + 1.0f / (1.0f + r2 / 160.0f)) * exp(-sqrt(r2) / 60.0f);
            }
            float keep = exp(-ext * dt);
            sum += through * src * (1.0f - keep) / max(ext, 1e-7f);
            through *= keep;
            // Bigger steps through clear air.
            t += d > 0.002f ? dt : 1.35f * dt;
        }
        float3 behind = alt > 0.0f || D.z > 0.0f ? skin : float3(0.0f);
        if (alt < 0.0f) behind = D.z > 0.0f ? float3(0.5f, 0.36f, 0.24f) * exp(alt / 22.0f) : float3(0.62f, 0.135f, 0.028f) * 0.12f;
        col = mix(skin, sum + behind * through, thick);
    }
}
out[i*3] = col.x; out[i*3+1] = col.y; out[i*3+2] = col.z;
"""


def _volume(n: int, seed: int = 5) -> np.ndarray:
    """Puffy noise in a cube that repeats: round lumps on round lumps."""
    rng = np.random.default_rng(seed)
    g = (np.arange(n) + 0.5) / n
    total = np.zeros((n, n, n), np.float32)
    for cells, much in ((4, 0.55), (8, 0.30), (16, 0.15)):
        pts = rng.random((cells, cells, cells, 3))
        c = np.floor(g * cells).astype(int)
        best = np.full((n, n, n), 9.0, np.float32)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = pts[np.ix_((c + dz) % cells, (c + dy) % cells, (c + dx) % cells)]
                    z = (c + dz)[:, None, None] + q[..., 0] - (g * cells)[:, None, None]
                    y = (c + dy)[None, :, None] + q[..., 1] - (g * cells)[None, :, None]
                    x = (c + dx)[None, None, :] + q[..., 2] - (g * cells)[None, None, :]
                    best = np.minimum(best, x * x + y * y + z * z)
        total += much * (1.0 - np.sqrt(best))
    lo, hi = np.quantile(total, [0.01, 0.99])
    return np.clip((total - lo) / (hi - lo), 0, 1).astype(np.float32)


class JupiterFlightRenderer(GroundFlightRenderer):
    """Same picture finishing as the ground flights; everything drawn is different."""

    def __init__(self, site: tuple[float, float], sun: tuple[float, float], width: int, height: int, *, samples: int = 6, exposure: float = 0.7,
                 bloom: float = 0.06, colour: float = 1.12, contrast: float = 1.18, bolts: list[list[float]] | None = None, map_size: int = 2048) -> None:
        m = self.m = require_mlx()
        self.w, self.h, self.samples, self.exposure, self.bloom = width, height, samples, exposure, bloom
        self.colour, self.contrast, self.world = colour, contrast, {"radius": RADIUS_KM}
        # Each flash: second, x, y, z, strength.
        self.bolts = np.array(bolts or np.zeros((0, 5)), float).reshape(-1, 5)
        a, e = math.radians(sun[0]), math.radians(sun[1])
        self.sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        globe = np.asarray(Image.open(ROOT / "data" / "textures" / "2k_jupiter.jpg").convert("RGB"), np.float32) / 255.0
        th, tw = globe.shape[:2]
        self.globe = m.array(np.ascontiguousarray(globe ** 2.2).reshape(-1))
        swirl = swirl_map(map_size, seed=3)
        self.sn, self.swirl = map_size, m.array(np.ascontiguousarray(swirl).reshape(-1))
        self.vol = m.array(_volume(NOISE).reshape(-1))
        lat, lon = math.radians(site[0]), math.radians(site[1])
        up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
        east = np.array([-math.sin(lon), math.cos(lon), 0.0])
        self.turn = np.stack([east, np.cross(up, east), up], axis=1)
        self.kernel = m.fast.metal_kernel(name="jf_draw", input_names=["p", "globe", "sw", "vol", "bolt"], output_names=["out"], header=_HEAD,
                                          source=f"const int TW = {tw}, TH = {th};\n" + _BODY)

    def lightning(self, t: float) -> np.ndarray:
        """Flashes going on now: x, y, z and strength. Each flickers a few times and dies in half a second."""
        out = []
        for at, x, y, z, much in self.bolts:
            s = t - at
            if 0.0 <= s < 0.7:
                out.append([x, y, z, much * math.exp(-s / 0.16) * (0.65 + 0.35 * math.cos(2 * math.pi * 9.0 * s))])
        return np.array(out or [[0, 0, 0, 0.0]], np.float32)

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m, now = self.m, self.lightning(t)
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1), *self.sun,
             RADIUS_KM, t, *self.turn.reshape(-1), seed % 1009, len(now), self.sn, NOISE]
        out = self.kernel(inputs=[m.array(np.array(p, np.float32)), self.globe, self.swirl, self.vol, m.array(now.reshape(-1))], grid=(self.w * self.h, 1, 1),
                          threadgroup=(64, 1, 1), output_shapes=[(self.w * self.h * 3,)], output_dtypes=[m.float32])[0]
        return out.reshape(self.h, self.w, 3)
