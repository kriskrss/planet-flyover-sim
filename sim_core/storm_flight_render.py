"""A blue gas planet from space, down to its cloud tops at dusk, and into a storm of flying glass.

Made for HD 189733 b. Known: its size, how wide its star looks, its deep blue colour (Hubble) and winds
of about 7,000 km an hour. Invented: every cloud and every streak. Clouds come from the same fluid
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

_HEAD = _CLOUD_HEAD + r"""
static inline float3 sf_hue(float v) {
    float3 c = mix(float3(0.006f, 0.022f, 0.085f), float3(0.018f, 0.095f, 0.34f), smoothstep(0.10f, 0.42f, v));
    c = mix(c, float3(0.085f, 0.31f, 0.68f), smoothstep(0.38f, 0.64f, v));
    return mix(c, float3(0.74f, 0.88f, 0.98f), smoothstep(0.62f, 0.90f, v));
}
// Three sizes of cloud, all drawn out by the wind, which blows along x.
static inline float3 sf_maps(const device float* sw, int sn, float2 g, float time, thread float2& a, thread float2& c, thread float2& e) {
    g.x -= 1.944f * time;
    a = jf_map(sw, sn, float2(g.x * 0.45f, g.y) / 26000.0f + 0.21f);
    c = jf_map(sw, sn, float2(g.x * 0.42f, g.y + 260.0f * (a.x - 0.5f)) / 1300.0f + 0.37f);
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
    tall += 20.0f * (a.y - 0.5f);
    float up = (tall - z) / 13.0f + 3.5f * (rough - 0.50f);
    float d = clamp(up * 1.7f, 0.0f, 1.0f);
    float v = 0.62f * c.y + 0.24f * e.y + 0.35f * (a.y - 0.5f) + 0.016f * (z + 10.0f) + 0.22f * (mid - 0.5f);
    hue = sf_hue(clamp(v + 0.06f, 0.0f, 1.0f));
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
float3 SUN = float3(5.0f, 3.9f, 2.8f);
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
    back += mix(float3(2.0f, 0.50f, 0.07f), float3(3.6f, 1.75f, 0.52f), mu) * smoothstep(WIDE * 1.01f, WIDE * 0.99f, sd);
    back += float3(1.0f, 0.62f, 0.34f) * (0.55f * exp(-max(sd - WIDE, 0.0f) / 0.04f) + 0.022f * exp(-max(sd - WIDE, 0.0f) / 0.16f));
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
    float3 col = sf_hue(clamp(v, 0.0f, 1.0f));
    float2 A, B1, G1, dummy; float da = 24.0f, dc = 1.6f; float3 M = N;
    { float2 a2, c2, e2, a3, c3, e3; sf_maps(sw, SN, g + float2(da, 0), time, a2, c2, e2); sf_maps(sw, SN, g + float2(0, da), time, a3, c3, e3);
      float2 ga = float2(a2.y - a.y, a3.y - a.y) / da * 150.0f * wa;
      sf_maps(sw, SN, g + float2(dc, 0), time, a2, c2, e2); sf_maps(sw, SN, g + float2(0, dc), time, a3, c3, e3);
      M = normalize(N - float3(ga + float2(c2.y - c.y, c3.y - c.y) / dc * 16.0f * wc, 0.0f)); }
    float sun = clamp(0.06f + dot(M, S), 0.0f, 1.0f) * smoothstep(-0.05f, 0.14f, mu);
    skin = col * SUN * mix(0.95f, 0.50f, nearer) * sun + col * float3(0.020f, 0.035f, 0.07f) * smoothstep(-0.25f, 0.3f, mu);
}
// Blue air at the edge of the planet; orange where the light has come a long way.
{
    float nearest = hit < 1e8f ? hit : max(-b, 0.0f); float3 m = C + D * nearest; float low = max(jf_alt(m, R), 0.0f);
    float path = hit < 1e8f ? min(hit, 60.0f / max(abs(dot(normalize(m + float3(0,0,R)), D)), 0.022f)) : 2700.0f * exp(-low / max(60.0f, 0.9f * foot * nearest));
    if (hit > 1e8f && b > 0.0f) path = 60.0f / (max(D.z, 0.0f) + 0.02222f) * exp(-max(alt, 0.0f) / 60.0f) * mix(1.0f, 0.12f, smoothstep(0.0f, 0.22f, D.z));
    float mu = dot(normalize(m + float3(0.0f, 0.0f, R)), S), veil = 1.0f - exp(-path * 0.00034f);
    float3 glow = float3(0.13f, 0.38f, 0.95f) * 0.95f + float3(1.0f, 0.50f, 0.20f) * (0.10f + 2.2f * pow(max(cs, 0.0f), 22.0f));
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
            float3 src = air * (float3(0.10f, 0.30f, 0.78f) * 0.55f + float3(1.0f, 0.52f, 0.22f) * 1.5f * pow(max(cs, 0.0f), 9.0f)) * day; float ext = air;
            if (d > 0.002f) {
                float tau = 0.0f, st = 1.1f; float3 l = q, no;
                for (int k = 0; k < 6; ++k) { l += S * st; float lz = jf_alt(l, R); if (lz > TOP) break; tau += sf_cloud(l, lz, st, time, sw, SN, vol, VN, false, no) * st; st *= 1.9f; }
                float dens = 0.40f * d, sunlit = 0.92f * exp(-0.36f * tau) + 0.24f * exp(-0.08f * tau) + 0.03f * exp(-0.02f * tau);
                float3 e = hue * (0.95f * SUN * sunlit * ph * (1.0f - 0.5f * exp(-3.5f * d)) + float3(0.07f, 0.15f, 0.34f) * (0.06f + 0.80f * smoothstep(-20.0f, 26.0f, z)));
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


def glass_at(keys: Any, t: float) -> float:
    """How much glass flies at a second, from (second, amount) pairs joined by smooth steps."""
    k = np.asarray(keys, float)
    i = int(np.clip(np.searchsorted(k[:, 0], t, "right") - 1, 0, len(k) - 1))
    if i == len(k) - 1 or t <= k[0, 0]:
        return float(k[i, 1])
    q = (t - k[i, 0]) / (k[i + 1, 0] - k[i, 0])
    return float(k[i, 1] + (k[i + 1, 1] - k[i, 1]) * q * q * (3 - 2 * q))


class StormFlightRenderer(GroundFlightRenderer):
    """Same picture finishing as the ground flights. `rain`: (second, how much glass flies), joined by smooth lines."""

    def __init__(self, sun: tuple[float, float], width: int, height: int, *, samples: int = 6, exposure: float = 0.8, bloom: float = 0.07,
                 colour: float = 1.08, contrast: float = 1.14, rain: list[list[float]] | None = None, glass_m_s: float = 26.0, map_size: int = 2048) -> None:
        m = self.m = require_mlx()
        self.w, self.h, self.samples, self.exposure, self.bloom = width, height, samples, exposure, bloom
        self.colour, self.contrast, self.world = colour, contrast, {"radius": RADIUS_KM}
        self.rain, self.glass = rain or [[0.0, 0.0]], glass_m_s
        a, e = math.radians(sun[0]), math.radians(sun[1])
        self.sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        self.sn, self.swirl = map_size, m.array(np.ascontiguousarray(swirl_map(map_size, seed=3)).reshape(-1))
        self.vol = m.array(_volume(NOISE).reshape(-1))
        self.kernel = m.fast.metal_kernel(name="sf_draw", input_names=["p", "sw", "vol"], output_names=["out"], header=_HEAD, source=_BODY)

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m = self.m
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1), *self.sun,
             RADIUS_KM, t, seed % 1009, self.sn, NOISE, STAR_ANGLE, glass_at(self.rain, t), self.glass * t]
        return self.kernel(inputs=[m.array(np.array(p, np.float32)), self.swirl, self.vol], grid=(self.w * self.h, 1, 1), threadgroup=(64, 1, 1),
                           output_shapes=[(self.w * self.h * 3,)], output_dtypes=[m.float32])[0].reshape(self.h, self.w, 3)
