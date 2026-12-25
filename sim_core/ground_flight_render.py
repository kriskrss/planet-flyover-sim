"""Flies a camera from space down to the ground of a carved world, in one shot.

Every pixel walks a ray through a round planet: thin or dusty air, mist in the valleys,
and carved ground with real shadows. No picture of the ground is stored anywhere.
Lengths are kilometres. The landing site is the origin; x is east, y north, z up.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import carve
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER, _aces_filmic_srgb_mlx, _bloom_mlx, _halton, require_mlx)

ROOT = Path(__file__).resolve().parent.parent
_HEAD = _METAL_HEADER + r"""
static inline float gf_hash(float3 p) {
    p = fract(p * float3(0.1031f, 0.1030f, 0.0973f)); p += dot(p, p.yxz + 33.33f);
    return fract((p.x + p.y) * p.z);
}
static inline float gf_noise(float3 p) {
    float3 i = floor(p), f = p - i; f = f*f*f*(f*(f*6.0f-15.0f)+10.0f);
    float a = mix(mix(mix(gf_hash(i), gf_hash(i+float3(1,0,0)), f.x), mix(gf_hash(i+float3(0,1,0)), gf_hash(i+float3(1,1,0)), f.x), f.y),
                  mix(mix(gf_hash(i+float3(0,0,1)), gf_hash(i+float3(1,0,1)), f.x), mix(gf_hash(i+float3(0,1,1)), gf_hash(i+float3(1,1,1)), f.x), f.y), f.z);
    return a * 2.0f - 1.0f;
}
// The noise and which way it rises.
static inline float4 gf_dnoise(float3 p) {
    float3 i = floor(p), f = p - i;
    float3 u = f*f*f*(f*(f*6.0f-15.0f)+10.0f), du = 30.0f*f*f*(f*(f-2.0f)+1.0f);
    float a = gf_hash(i), b = gf_hash(i+float3(1,0,0)), c = gf_hash(i+float3(0,1,0)), d = gf_hash(i+float3(1,1,0));
    float e = gf_hash(i+float3(0,0,1)), g = gf_hash(i+float3(1,0,1)), h = gf_hash(i+float3(0,1,1)), k = gf_hash(i+float3(1,1,1));
    float k0=a, k1=b-a, k2=c-a, k3=e-a, k4=a-b-c+d, k5=a-c-e+h, k6=a-b-e+g, k7=-a+b+c-d+e-g-h+k;
    float v = k0+k1*u.x+k2*u.y+k3*u.z+k4*u.x*u.y+k5*u.y*u.z+k6*u.z*u.x+k7*u.x*u.y*u.z;
    float3 q = du * float3(k1+k4*u.y+k6*u.z+k7*u.y*u.z, k2+k5*u.z+k4*u.x+k7*u.z*u.x, k3+k6*u.x+k5*u.y+k7*u.x*u.y);
    return float4(v * 2.0f - 1.0f, 2.0f * q);
}
// Map values: ground height, sky seen, shadow height. Bicubic close up, so cells never show.
static inline float3 gf_cell(const device float* g, int n, int x, int y) {
    int i = (clamp(y, 0, n-1) * n + clamp(x, 0, n-1)) * 3;
    return float3(g[i], g[i+1], g[i+2]);
}
static inline float3 gf_lin(const device float* g, int n, float side, float2 p) {
    float2 q = (p / side + 0.5f) * float(n) - 0.5f; float2 i = floor(q), k = q - i; int x = int(i.x), y = int(i.y);
    return mix(mix(gf_cell(g,n,x,y), gf_cell(g,n,x+1,y), k.x), mix(gf_cell(g,n,x,y+1), gf_cell(g,n,x+1,y+1), k.x), k.y);
}
static inline float3 gf_cub(const device float* g, int n, float side, float2 p) {
    float2 q = (p / side + 0.5f) * float(n) - 0.5f; float2 i = floor(q), f = q - i;
    float2 w0 = (1.0f-f)*(1.0f-f)*(1.0f-f)/6.0f, w1 = (4.0f - 6.0f*f*f + 3.0f*f*f*f)/6.0f;
    float2 w3 = f*f*f/6.0f, w2 = 1.0f - w0 - w1 - w3;
    float2 g0 = w0+w1, g1 = w2+w3;
    float2 a = i - 1.0f + w1/g0, b = i + 1.0f + w3/g1;
    float s = side / float(n);
    #define AT(X,Y) gf_lin(g, n, side, (float2(X,Y) + 0.5f) * s - 0.5f * side)
    return g0.y*(g0.x*AT(a.x,a.y) + g1.x*AT(b.x,a.y)) + g1.y*(g0.x*AT(a.x,b.y) + g1.x*AT(b.x,b.y));
    #undef AT
}
static inline float gf_fade(float2 p, float side) {
    float2 a = abs(p) / (0.5f * side); return 1.0f - smoothstep(0.80f, 0.985f, max(a.x, a.y));
}
static inline float gf_round(float2 p, float side) { return 1.0f - smoothstep(0.45f, 0.98f, length(p) / (0.5f * side)); }
static inline float gf_tone(const device float* g, int n, float side, float2 p) {
    float2 q = (p / side + 0.5f) * float(n) - 0.5f; float2 i = floor(q), k = q - i; int x = int(i.x), y = int(i.y);
    #define AT(X,Y) g[clamp(Y,0,n-1)*n + clamp(X,0,n-1)]
    return mix(mix(AT(x,y), AT(x+1,y), k.x), mix(AT(x,y+1), AT(x+1,y+1), k.x), k.y);
    #undef AT
}
// Three maps, one inside the other. l: cells, side, centre x, centre y of each.
#define NEST(NAME, PICK) static inline float3 NAME(const device float* a, const device float* b, const device float* c, const device float* l, float3 v, float2 p) { \
    float2 pa = p - float2(l[2], l[3]), pb = p - float2(l[6], l[7]), pc = p - float2(l[10], l[11]); \
    float fa = gf_round(pa, l[1]), fb = gf_fade(pb, l[5]), fc = gf_fade(pc, l[9]); \
    if (fc < 1.0f) { if (fb < 1.0f) { if (fa > 0.0f) v = mix(v, PICK(a, int(l[0]), l[1], pa), fa); } if (fb > 0.0f) v = mix(v, PICK(b, int(l[4]), l[5], pb), fb); } \
    if (fc > 0.0f) v = mix(v, PICK(c, int(l[8]), l[9], pc), fc); return v; }
NEST(gf_land, gf_lin)
NEST(gf_fine, gf_cub)
"""

# Shared by the kernels that need the ground.
_GROUND = r"""
#define P(k) p[k]
const float3 PLAIN = float3(P(70), 1.0f, -50.0f);
const float R = P(20), CELL = P(21), LOWEST = P(22), H_AIR = P(23), AIR = P(24), FOG = P(25), H_FOG = P(26), ROUGH = P(27);
const float FLOOR = P(69);
const float3 S = float3(P(17), P(18), P(19));
// Height above the round planet, exact even close to the site.
#define UP(q) ((dot(q, q) + 2.0f * R * (q).z) / (sqrt(dot((q).xy, (q).xy) + ((q).z + R) * ((q).z + R)) + R))
"""

_BODY = _GROUND + r"""
uint i = thread_position_in_grid.x; int W = int(P(0));
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float3 O = float3(P(5), P(6), P(7)), X = float3(P(8), P(9), P(10)), Y = float3(P(11), P(12), P(13)), Z = float3(P(14), P(15), P(16));
float3 D = normalize(((px.x - P(2)) / P(4)) * X + ((P(3) - px.y) / P(4)) * Y - Z);
float foot = 1.0f / P(4);
float dice = fract(sin(dot(px + P(28) * 7.31f, float2(12.9898f, 78.233f))) * 43758.5453f);
float3 C = float3(0, 0, -R);
float3 oc = O - C;
float b = dot(oc, D);
float upO = UP(O);
// Where the ray can meet ground: inside the shell of the highest land.
float topland = P(29);
#define SHELL(H, t0, t1) { float c_ = (upO - (H)) * (2.0f * R + upO + (H)); float h_ = b*b - c_; \
    if (h_ < 0.0f) { t0 = 1e9f; t1 = -1e9f; } else { float s_ = sqrt(h_), v_ = b > 0.0f ? -b - s_ : -b + s_; \
    float w_ = c_ / v_; t0 = min(v_, w_); t1 = max(v_, w_); } }
float g0, g1, s0, s1;
SHELL(topland, g0, g1); SHELL(LOWEST, s0, s1);
float hit = -1.0f, t = max(g0, 0.0005f), last = t;
float end = (s0 > 0.0f && s0 < 1e8f) ? s0 : g1;
if (g1 > 0.0f && g0 < 1e8f) {
    for (int k = 0; k < 420 && t < end; ++k) {
        float3 q = O + t * D;
        float ground = gf_land(ga, gb, gc, l, PLAIN, q.xy).x;
        float gap = UP(q) - ground;
        if (gap < 0.0f) {
            float a = last, z = t;
            for (int j = 0; j < 7; ++j) {
                float mid = 0.5f * (a + z); q = O + mid * D;
                if (UP(q) < gf_land(ga, gb, gc, l, PLAIN, q.xy).x) z = mid; else a = mid;
            }
            hit = 0.5f * (a + z); break;
        }
        last = t;
        t += max(gap * 0.42f, max(0.0008f, t * foot * 0.7f));
    }
}
float3 col = float3(0.0f), through = float3(1.0f);
float3 sun_rgb = float3(P(30), P(31), P(32));
float far = hit > 0.0f ? hit : 1e9f;
if (hit > 0.0f) {
    float3 q = O + hit * D;
    float in = gf_round(q.xy - float2(l[2], l[3]), l[1]), near = gf_fade(q.xy - float2(l[6], l[7]), l[5]);
    float cell = mix(mix(l[1] / l[0], l[5] / l[4], near), l[9] / l[8], gf_fade(q.xy - float2(l[10], l[11]), l[9]));
    float e = max(hit * foot, cell * 0.5f);
    #define F(o) gf_fine(ga, gb, gc, l, PLAIN, q.xy + o)
    float3 m0 = F(float2(0.0f));
    float hx = F(float2(e, 0)).x - F(float2(-e, 0)).x, hy = F(float2(0, e)).x - F(float2(0, -e)).x;
    float3 up = normalize(q - C);
    float3 n0 = normalize(up - in * (float3(hx, hy, 0.0f) / (2.0f * e)));
    float alt = UP(q);
    float slope = 1.0f - dot(n0, up);
    float steep = smoothstep(0.10f, 0.34f, slope);
    // Rough rock: finer and finer grain, down to about one pixel. On cliffs it lies in layers.
    float3 bump = float3(0.0f); float shade = 0.0f, amp = 1.0f;
    float3 r = float3(q.xy, alt) * float3(1.0f, 1.0f, mix(1.0f, 2.6f, steep));
    float fr = 11.0f;
    for (int k = 0; k < 11; ++k) {
        float vis = 1.0f - smoothstep(0.18f, 0.5f, fr * hit * foot);
        if (vis <= 0.0f) break;
        // Each finer grain is turned, so no weave shows.
        float ca = cos(float(k) * 1.1f + 0.4f), sa = sin(float(k) * 1.1f + 0.4f);
        float3 rr = float3(ca * r.x - sa * r.y, sa * r.x + ca * r.y, r.z);
        float4 v = gf_dnoise(rr * fr + float(k) * 17.3f);
        v.yz = float2(ca * v.y + sa * v.z, -sa * v.y + ca * v.z);
        float ridge = 1.0f - 2.0f * abs(v.x);
        bump += vis * amp * mix(v.yzw, -2.0f * sign(v.x) * v.yzw, 0.55f * steep);
        shade += vis * amp * mix(v.x, ridge, 0.5f * steep) * 0.35f;
        amp *= 0.80f; fr *= 2.07f;
    }
    float3 nn = normalize(n0 - (0.17f + 0.20f * steep) * ROUGH * (bump - dot(bump, n0) * n0));
    // Colour: layers on the walls, dust on the flats, the planet's own map from high up.
    float wob = 0.10f * gf_noise(float3(q.xy * 0.35f, 3.0f)) + 0.02f * gf_noise(float3(q.xy * 3.0f, 5.0f));
    float z = (alt + wob);
    float band = 0.55f * gf_noise(float3(2.0f, 7.0f, z * 9.0f)) + 0.35f * gf_noise(float3(4.0f, 1.0f, z * 31.0f))
               + 0.25f * gf_noise(float3(9.0f, 3.0f, z * 97.0f)) * (1.0f - smoothstep(0.002f, 0.006f, hit * foot)) * smoothstep(0.3f, 0.5f, slope);
    float3 rock = mix(float3(P(33), P(34), P(35)), float3(P(36), P(37), P(38)), smoothstep(-0.45f, 0.45f, band));
    rock = mix(rock, float3(P(39), P(40), P(41)), smoothstep(0.42f, 0.8f, band) * 0.8f);
    float3 plainrock = 0.5f * (float3(P(33), P(34), P(35)) + float3(P(36), P(37), P(38))) * 1.12f;
    float high = smoothstep(P(71), P(72), alt + 1.6f * gf_noise(float3(q.xy * 0.22f, 8.0f)));
    rock = mix(plainrock, rock, P(75) * (0.45f + 0.55f * high) * smoothstep(0.13f, 0.34f, slope));
    float3 dust = float3(P(42), P(43), P(44)) * (1.0f + 0.22f * gf_noise(float3(q.xy * 0.9f, 1.0f)) + 0.16f * gf_noise(float3(q.xy * 7.0f, 2.0f)));
    float lie = 1.0f - smoothstep(0.05f, 0.24f, slope + 0.05f * shade);
    float3 skin = mix(rock, dust, lie * 0.9f) * clamp(1.0f + 0.32f * shade, 0.5f, 1.5f);
    float3 dir = float3(P(45)*up.x + P(46)*up.y + P(47)*up.z, P(48)*up.x + P(49)*up.y + P(50)*up.z, P(51)*up.x + P(52)*up.y + P(53)*up.z);
    float2 uv = float2(fract(atan2(dir.y, dir.x) / 6.2831853f + 0.5f), 0.5f - asin(clamp(dir.z, -1.0f, 1.0f)) / 3.14159265f);
    float2 tq = uv * float2(TW, TH) - 0.5f; int2 ti = int2(floor(tq)); float2 tk = tq - float2(ti); tk = tk*tk*(3.0f-2.0f*tk);
    #define TX(a,c) float3(globe[(clamp(ti.y+c,0,TH-1)*TW + (ti.x+a+TW)%TW)*3], globe[(clamp(ti.y+c,0,TH-1)*TW + (ti.x+a+TW)%TW)*3+1], globe[(clamp(ti.y+c,0,TH-1)*TW + (ti.x+a+TW)%TW)*3+2])
    float3 whole = mix(mix(TX(0,0), TX(1,0), tk.x), mix(TX(0,1), TX(1,1), tk.x), tk.y);
    float4 w1 = gf_dnoise(up * 260.0f), w2 = gf_dnoise(up * 900.0f), w3 = gf_dnoise(up * 2900.0f);
    whole *= 1.0f + 0.10f * w1.x + 0.08f * w2.x + 0.06f * w3.x;
    float round_in = gf_round(q.xy - float2(l[2], l[3]), l[1]);
    float grey = mix(1.0f, gf_tone(tone, int(l[0]), l[1], q.xy - float2(l[2], l[3])), round_in);
    float3 base_dust = float3(P(42), P(43), P(44));
    whole = mix(whole, base_dust * dot(whole, float3(0.3f, 0.6f, 0.1f)) / P(73), P(76));
    whole *= pow(grey, 0.8f);
    skin = mix(whole, skin * mix(1.0f, pow(grey, 0.4f), smoothstep(8.0f, 60.0f, hit)), near * smoothstep(260.0f, 25.0f, hit));
    nn = normalize(mix(normalize(up - 0.035f * (w1.yzw + 0.7f * w2.yzw + 0.5f * w3.yzw)), nn, in));
    // Scattered stones: round tops, and long shadows on the dust.
    float stone = 0.0f, hid = 0.0f; float3 snorm = nn; float sr = 1.0f;
    float2 sd = normalize(S.xy); float reach = clamp(length(S.xy) / max(S.z, 0.05f), 0.5f, 2.4f);
    for (int k = 0; k < 4 && in > 0.5f; ++k) {
        float size = (k == 0 ? 0.075f : k == 1 ? 0.026f : k == 2 ? 0.009f : 0.0032f);
        float vis = 1.0f - smoothstep(0.05f, 0.14f, hit * foot / size);
        if (vis <= 0.0f) continue;
        float2 u = q.xy / size, c0 = floor(u);
        for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            float2 id = c0 + float2(x, y); float h1 = gf_hash(float3(id, float(k) + 0.5f)), h2 = gf_hash(float3(id.yx, float(k) + 7.5f)), h3 = gf_hash(float3(id, float(k) + 19.5f));
            float dense = 0.10f + 0.35f * smoothstep(0.1f, 0.7f, gf_noise(float3(q.xy * 1.7f, 4.0f + k))) + 0.12f * steep;
            if (h3 > dense) continue;
            float rad = 0.10f + 0.16f * h1 * h2 * 2.0f;
            float2 d = u - (id + 0.25f + 0.5f * float2(h1, h2));
            float ang = atan2(d.y, d.x), rr = rad * (1.0f + 0.16f * sin(ang * 3.0f + h1 * 20.0f) + 0.10f * sin(ang * 5.0f + h2 * 20.0f));
            float len = length(d);
            float on = (1.0f - smoothstep(rr * 0.86f, rr, len)) * vis;
            if (on > stone) { stone = on; float2 e2 = d / rr; snorm = normalize(float3(e2 * 1.1f, sqrt(max(1.0f - 0.8f * dot(e2, e2), 0.05f))) + 0.25f * (nn - n0)); sr = 0.55f + 0.6f * h2; }
            float along = -dot(d, sd), across = abs(dot(d, float2(-sd.y, sd.x)));
            float long_ = rr * reach * 0.8f;
            if (along > 0.0f) hid = max(hid, vis * (1.0f - smoothstep(rr * 0.75f, rr, across + 0.35f * rr * along / long_)) * (1.0f - smoothstep(long_ * 0.8f, long_, along)));
        }
    }
    hid *= (1.0f - stone); nn = normalize(mix(nn, snorm, stone)); skin = mix(skin, plainrock * sr, stone * 0.75f);
    float mu = max(dot(nn, S), 0.0f), base = dot(n0, S);
    float climb = max(S.z / max(length(S.xy), 1e-4f), 0.02f);   // open ground stands this far above its own shadow line
    float lit = smoothstep(-1.2f, 0.85f, (alt - m0.z) / (cell * climb)) * smoothstep(-0.06f, 0.10f, base) * (1.0f - 0.6f * hid);
    float day = smoothstep(-0.10f, 0.08f, dot(up, S));
    float open = mix(1.0f, m0.y, in) * clamp(0.75f + 0.5f * shade, 0.3f, 1.0f);
    float tauS = AIR * exp(-max(alt, -7.0f) / H_AIR) / max(dot(up, S) + 0.06f, 0.06f);
    float3 beam = sun_rgb * exp(-tauS * float3(P(54), P(55), P(56)));
    float3 sky = float3(P(57), P(58), P(59));
    float mv_ = clamp(-dot(nn, D), 0.0f, 1.0f);
    float rough = mix(mu, sqrt(mu), 0.35f);          // dusty ground looks flatter than chalk
    col = skin * (beam * rough * lit + day * sky * open * (0.55f + 0.45f * dot(nn, up))
          + day * beam * skin * 0.22f * open * (0.5f + 0.5f * clamp(-dot(nn, S) + 0.3f, 0.0f, 1.0f)));
}
// Air and mist, walked front to back. Mist lies low and catches shafts of light.
float a0, a1; float roof = 9.0f * H_AIR;
SHELL(roof, a0, a1);
a0 = max(a0, 0.0f); a1 = min(a1, far);
float3 glow = float3(0.0f);
float cosS = dot(D, S);
if (a1 > a0 && a0 < 1e8f) {
    #define HG(G) ((1.0f - (G)*(G)) / pow(max(1.0f + (G)*(G) - 2.0f*(G)*cosS, 1e-4f), 1.5f))
    float3 wide = float3(P(60), P(61), P(62)), ahead = float3(P(63), P(64), P(65));
    float3 phase = wide * (0.6f + 0.4f * HG(0.45f)) + ahead * (0.085f * HG(0.84f) + 0.010f * HG(0.965f));
    float3 fogp = float3(0.55f + 0.5f * HG(0.55f));
    const int STEPS = 40;
    float near = max(a0, 0.02f), ratio = max(a1, near * 1.001f) / near, prev = a0;
    bool lng = a0 > 1.0f;
    for (int k = 0; k < STEPS; ++k) {
        float u = (float(k) + 1.0f) / float(STEPS);
        float nxt = lng ? mix(a0, a1, u) : near * pow(ratio, u);
        float ds = nxt - prev, at = prev + dice * ds; prev = nxt;
        float3 q = O + at * D; float alt = UP(q); float3 up = normalize(q - C);
        float in = gf_fade(q.xy - float2(l[6], l[7]), l[5]);
        float3 mm = gf_land(ga, gb, gc, l, PLAIN, q.xy);
        float seen = smoothstep(-0.03f, 0.10f, alt - mm.z);
        float su = dot(up, S);
        float rho = AIR / H_AIR * exp(-max(alt, -7.0f) / H_AIR);
        float mist = 0.0f;
        if (FOG > 0.0f && in > 0.0f && alt < FLOOR + H_FOG * 7.0f) {
            float3 w = float3(q.xy + float2(P(66), P(67)), alt * 2.0f);
            float puff = 0.6f * gf_noise(w * 0.9f) + 0.3f * gf_noise(w * 2.7f) + 0.2f * gf_noise(w * 8.1f);
            mist = in * FOG * exp(-max(alt - FLOOR, 0.0f) / H_FOG) * smoothstep(-0.35f, 0.55f, puff);
        }
        float tauS = AIR * exp(-max(alt, -7.0f) / H_AIR) / max(su + 0.06f, 0.06f);
        float3 beam = sun_rgb * exp(-tauS * float3(P(54), P(55), P(56))) * smoothstep(-0.12f, 0.03f, su);
        float3 ext = rho * float3(P(54), P(55), P(56)) + mist;
        float3 src = beam * (rho * phase * mix(0.35f, 1.0f, seen) + mist * 0.20f * fogp * seen)
                   + smoothstep(-0.12f, 0.05f, su) * float3(P(57), P(58), P(59)) * mist * 0.45f;
        float3 pass = exp(-ext * ds);
        glow += through * src * (1.0f - pass) / max(ext, 1e-6f);
        through *= pass;
    }
}
col = col * through + glow;
if (hit < 0.0f) {
    float ang = acos(clamp(cosS, -1.0f, 1.0f)), size = P(68);
    for (int k = 0; k < 2; ++k) {
        float grid = k == 0 ? 90.0f : 190.0f; float3 c0 = floor(D * grid);
        for (int z = -1; z <= 1; ++z) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            float3 id = c0 + float3(x, y, z); float h1 = gf_hash(id + 3.7f * k);
            if (h1 > 0.022f) continue;
            float3 s = normalize(id + 0.5f + 0.4f * float3(gf_hash(id + 11.0f) - 0.5f, gf_hash(id + 23.0f) - 0.5f, gf_hash(id + 37.0f) - 0.5f));
            float off = length(s - D) / foot, size = clamp(P(0) / 900.0f, 0.6f, 1.4f);
            float shine = 0.03f + 1.1f * pow(gf_hash(id + 51.0f), 9.0f);
            float warm = gf_hash(id + 77.0f);
            col += through * through * exp(-60.0f * glow.x) * shine * P(74) * exp(-off * off / (size * size)) * mix(float3(0.75f, 0.87f, 1.15f), float3(1.15f, 0.92f, 0.72f), warm);
        }
    }
    col += through * sun_rgb * (22.0f * (1.0f - smoothstep(size * 0.92f, size * 1.08f, ang)) + 0.5f * exp(-ang / (size * 1.6f)) + 0.03f * exp(-ang / 0.06f));
}
out[i*4u] = col.x; out[i*4u+1u] = col.y; out[i*4u+2u] = col.z; out[i*4u+3u] = hit < 0.0f ? through.y : 0.0f;
"""

_SHADE = r"""
// For one of the maps: height below which each spot is in shadow, and how much sky it sees.
uint i = thread_position_in_grid.x; int me = int(c[4]); int n = int(l[me*4]); int x = int(i) % n, y = int(i) / n;
float cell = l[me*4+1] / l[me*4]; float2 at = (float2(x, y) + 0.5f) * cell - 0.5f * l[me*4+1] + float2(l[me*4+2], l[me*4+3]);
const device float* h = me == 0 ? ga : (me == 1 ? gb : gc);
float here = h[i*3], top = -1e3f, far = cell;
#define HOLDS(k, q) (max(abs((q).x - l[(k)*4+2]), abs((q).y - l[(k)*4+3])) < 0.49f * l[(k)*4+1])
for (int k = 0; k < 1400; ++k) {
    float2 q = at + float2(c[0], c[1]) * far;
    int m = HOLDS(2, q) && me == 2 ? 2 : (HOLDS(1, q) && me >= 1 ? 1 : 0);
    if (!HOLDS(m, q)) break;
    float v = gf_lin(m == 0 ? ga : (m == 1 ? gb : gc), int(l[m*4]), l[m*4+1], q - float2(l[m*4+2], l[m*4+3])).x;
    top = max(top, v - far * c[2] - far * far / (2.0f * c[5]));
    if (far * c[2] > c[3]) break;
    far += max(cell, far * 0.006f);
}
float open = 0.0f;
for (int d = 0; d < 12; ++d) {
    float a = 0.5236f * float(d) + 0.2f, best = 0.0f;
    for (float g = 1.5f; g < 420.0f; g *= 1.45f) {
        int u = clamp(x + int(round(cos(a) * g)), 0, n-1), v = clamp(y + int(round(sin(a) * g)), 0, n-1);
        best = max(best, (h[(v*n+u)*3] - here) / (g * cell));
    }
    open += 1.0f - best / sqrt(1.0f + best * best);
}
out[i*3] = here; out[i*3+1] = open / 12.0f; out[i*3+2] = top;
"""

WORLDS: dict[str, dict[str, Any]] = {
    "mars_coprates": {
        "radius": 3396.19, "globe": "2k_mars.jpg", "site": "mars_coprates",
        "taller": 1.7,
        "mid": {"side_km": 150.0, "centre": [0.0, 0.0], "craters": 0.6}, "near": {"side_km": 52.0, "centre": [22.0, 36.0], "dunes": 1.0, "layers": 1.25},
        "air": 0.085, "air_h": 11.0, "fog": 0.018, "fog_h": 0.45, "rough": 1.0, "sun": (4.3, 3.5, 2.8), "sun_size": 0.0062,
        "rock": [(0.17, 0.066, 0.040), (0.42, 0.17, 0.090), (0.62, 0.37, 0.24)], "dust": (0.44, 0.158, 0.072),
        # Fine dust stops blue most, but throws it straight ahead: the reason for blue sunsets on Mars.
        "dims": (0.75, 1.0, 1.35), "sky": (0.20, 0.135, 0.115), "wide": (0.25, 0.135, 0.088), "ahead": (0.36, 0.62, 1.05)},
    "moon_tycho": {
        "radius": 1737.4, "globe": "2k_moon.jpg", "site": "moon_tycho", "taller": 1.25,
        "mid": {"side_km": 124.0, "centre": [0.0, 0.0], "craters": 1.6, "layers": 0.0, "deep": 0.022, "from_slope": 0.30, "widest_m": 1500.0},
        "near": {"side_km": 44.0, "centre": [-4.0, 2.0], "craters": 2.6, "layers": 0.0, "deep": 0.026, "from_slope": 0.30, "widest_m": 1500.0},
        "air": 0.0, "air_h": 1.0, "fog": 0.0, "fog_h": 0.3, "rough": 0.9, "sun": (4.6, 4.5, 4.3), "sun_size": 0.0093, "stars": 0.8, "bands": 0.12, "tint": 0.96,
        "rock": [(0.17, 0.165, 0.16), (0.23, 0.225, 0.215), (0.30, 0.29, 0.28)], "dust": (0.205, 0.198, 0.188),
        "dims": (1.0, 1.0, 1.0), "sky": (0.012, 0.013, 0.016), "wide": (0.0, 0.0, 0.0), "ahead": (0.0, 0.0, 0.0)},
    "pluto_norgay": {
        "radius": 1188.3, "globe": "2k_pluto.jpg", "site": "pluto_norgay", "taller": 1.8,
        "mid": {"side_km": 180.0, "centre": [0.0, 0.0], "craters": 0.0, "layers": 0.0, "deep": 0.035, "from_slope": 0.22, "widest_m": 4200.0},
        "near": {"side_km": 64.0, "centre": [22.0, 40.0], "craters": 0.0, "layers": 0.0, "deep": 0.04, "from_slope": 0.22, "widest_m": 4200.0},
        # Haze reaches about 200 km up and glows blue against the Sun.
        "air": 0.05, "air_h": 45.0, "fog": 0.0, "fog_h": 0.4, "rough": 0.7, "sun": (3.6, 3.55, 3.4), "sun_size": 0.0016, "stars": 1.0, "bands": 0.0, "tint": 0.5,
        "rock": [(0.30, 0.29, 0.30), (0.42, 0.41, 0.42), (0.60, 0.60, 0.62)], "dust": (0.62, 0.52, 0.42),
        "dims": (0.8, 1.0, 1.3), "sky": (0.03, 0.045, 0.075), "wide": (0.035, 0.07, 0.15), "ahead": (0.10, 0.22, 0.50)},
}


class GroundFlightRenderer:
    def __init__(self, world: dict[str, Any], sun: tuple[float, float], width: int, height: int, *,
                 samples: int = 8, exposure: float = 1.0, bloom: float = 0.05, colour: float = 1.04, contrast: float = 1.34, cache: Path | None = None) -> None:
        m = self.m = require_mlx()
        self.world, self.w, self.h = world, width, height
        self.samples, self.exposure, self.bloom = samples, exposure, bloom
        self.colour, self.contrast = colour, contrast
        cache = cache or ROOT / "out" / "lands"
        file = carve.GROUND / f"{world['site']}.npz"
        if not file.exists():
            raise FileNotFoundError(f"missing real ground: run  python -m tools.fetch_ground {world['site']}")
        with np.load(file) as z:
            lat, lon = (math.radians(float(z[k])) for k in ("lat", "lon"))
            taller = float(world.get("taller", 1.0))
            self.lands = [z["outer_height"].astype(np.float32) * taller / 1000.0]
            rim = self.lands[0]
            self.rim = float(np.median(np.concatenate([rim[:40].ravel(), rim[-40:].ravel(), rim[:, :40].ravel(), rim[:, -40:].ravel()])))
            self.tone = m.array(self._tone(z, self.lands[0].shape[0]).reshape(-1))
            table = [[self.lands[0].shape[0], float(z["outer_km"]), 0.0, 0.0]]
        for part in ("mid", "near"):
            ground = carve.land("real_place", cache, site=world["site"], taller=taller, **world[part]) / 1000.0
            self.lands.append(ground)
            table.append([ground.shape[0], world[part]["side_km"], *world[part]["centre"]])
        self.table = np.array(table)
        self.top, self.low = max(float(a.max()) for a in self.lands) + 0.02, min(min(float(a.min()) for a in self.lands), 0.0) - 0.1
        self.floor = float(np.quantile(self.lands[2], 0.03))
        self.rise = float(np.quantile(self.lands[2], 0.95)) - self.floor
        globe = np.asarray(Image.open(ROOT / "data" / "textures" / world["globe"]).convert("RGB"), np.float32) / 255.0
        self.globe_grey = float((globe[globe.shape[0] // 4: -globe.shape[0] // 4] ** 2.2 @ np.array([0.3, 0.6, 0.1], np.float32)).mean())
        self.globe = m.array(np.ascontiguousarray(globe ** 2.2).reshape(-1))
        th, tw = globe.shape[:2]
        names = ["ga", "gb", "gc", "l"]
        self.shade = m.fast.metal_kernel(name="gf_shade", input_names=[*names, "c"], output_names=["out"], header=_HEAD, source=_SHADE)
        self.kernel = m.fast.metal_kernel(name="gf_draw", input_names=["p", *names, "globe", "tone"], output_names=["out"], header=_HEAD,
                                          source=f"const int TW = {tw}, TH = {th};\n" + _BODY)
        self.spots = m.array(self.table.astype(np.float32).reshape(-1))
        self.maps = [m.array(np.ascontiguousarray(np.dstack([a, np.ones_like(a), np.full_like(a, -50.0)]), np.float32).reshape(-1)) for a in self.lands]
        self.set_sun(*sun)
        up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
        east = np.array([-math.sin(lon), math.cos(lon), 0.0])
        self.turn = np.stack([east, np.cross(up, east), up], axis=1)

    @staticmethod
    def _tone(z, n: int) -> np.ndarray:
        """Light and dark from the photo map, without its large patches, so its seams don't show."""
        import cv2

        if "outer_colour" not in z:
            return np.ones((n, n), np.float32)
        a = (z["outer_colour"].astype(np.float32).mean(axis=2) / 255.0) ** 2.0 + 0.01
        a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
        a = np.clip(a / cv2.GaussianBlur(a, (0, 0), n / 45), 0.35, 1.9)
        return (a / a.mean()).astype(np.float32)

    def set_sun(self, azimuth: float, height: float) -> None:
        """Compass direction and height of the Sun, in degrees. Works out every shadow."""
        m = self.m
        a, e = math.radians(azimuth), math.radians(height)
        self.sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        done = []
        for k, ground in enumerate(self.lands):
            n = ground.shape[0]
            c = m.array(np.array([math.sin(a), math.cos(a), math.tan(max(e, 0.004)), self.top - self.low, k, self.world["radius"]], np.float32))
            done.append(self.shade(inputs=[*self.maps, self.spots, c], grid=(n * n, 1, 1), threadgroup=(256, 1, 1),
                                   output_shapes=[(n * n * 3,)], output_dtypes=[m.float32])[0])
            m.eval(done[-1])
        self.maps = done

    def height(self, x: float, y: float) -> float:
        """Ground height in km at a spot, from the finest map that covers it."""
        for ground, (n, side, cx, cy) in zip(self.lands[::-1], self.table[::-1]):
            u, v = ((x - cx) / side + 0.5) * n - 0.5, ((y - cy) / side + 0.5) * n - 0.5
            if 0 <= u < n - 1 and 0 <= v < n - 1:
                i, j = int(v), int(u)
                a, b = v - i, u - j
                return float((ground[i, j] * (1 - b) + ground[i, j + 1] * b) * (1 - a) + (ground[i + 1, j] * (1 - b) + ground[i + 1, j + 1] * b) * a)
        return 0.0

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m, w = self.m, self.world
        rock = [c for r in w["rock"] for c in r]
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1),
             *self.sun, w["radius"], 0.0, self.low, w["air_h"], w["air"], w["fog"], w["fog_h"], w["rough"], seed % 97, self.top,
             *w["sun"], *rock, *w["dust"], *self.turn.reshape(-1), *w["dims"], *w["sky"], *w["wide"], *w["ahead"],
             0.012 * t, 0.006 * t, w["sun_size"], self.floor, self.rim, self.floor + 0.35 * self.rise, self.floor + 0.8 * self.rise, self.globe_grey, w.get("stars", 1.0), w.get("bands", 1.0), w.get("tint", 0.62)]
        out = self.kernel(inputs=[m.array(np.array(p, np.float32)), *self.maps, self.spots, self.globe, self.tone], grid=(self.w * self.h, 1, 1),
                          threadgroup=(64, 1, 1), output_shapes=[(self.w * self.h * 4,)], output_dtypes=[m.float32])[0]
        out = out.reshape(self.h, self.w, 4)
        return out[..., :3]

    def frame(self, cam_at, t: float, shutter: float, seed: int = 1, dither: float = 1.0) -> np.ndarray:
        """cam_at(t) gives pos, axes (right, up, back) and f, in kilometres."""
        m = self.m
        total = m.zeros((self.h, self.w, 3))
        for i in range(self.samples):
            at = t + ((i + 0.5) / self.samples - 0.5) * shutter
            total = total + m.minimum(self.light(cam_at(at), at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5), seed * 31 + i), 14.0)
            m.eval(total)
        hdr = total / float(self.samples)
        hdr = hdr + _bloom_mlx(hdr, self.bloom)
        # A little more contrast and colour, as a film grade would give.
        grey = m.sum(hdr * m.array([0.2126, 0.7152, 0.0722]), axis=-1, keepdims=True)
        hdr = m.maximum(grey + (hdr - grey) * self.colour, 0.0)
        hdr = hdr * m.power(m.maximum(grey, 1e-5) / 0.35, self.contrast - 1.0)
        rgb = _aces_filmic_srgb_mlx(hdr * self.exposure, dither_lsb=dither, seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)


def look(pos, target, fov_deg: float, width: int, roll_deg: float = 0.0, up=(0.0, 0.0, 1.0)) -> dict[str, Any]:
    pos, back = np.asarray(pos, float), np.asarray(pos, float) - np.asarray(target, float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    u, r = np.cross(back, right), math.radians(roll_deg)
    right, u = math.cos(r) * right + math.sin(r) * u, math.cos(r) * u - math.sin(r) * right
    return {"pos": pos, "axes": np.stack([right, u, back]), "f": 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)}


class Flight:
    """One smooth path through points that may be thousands of kilometres or a few hundred metres apart.

    Each key: time, place (x, y, z), compass heading, pitch, width of view, bank. Degrees and kilometres.
    """

    def __init__(self, keys: list[list[float]], anchor=(0.0, 0.0, 0.0), near_km: float = 3.0) -> None:
        k = np.asarray(keys, float)
        if k.ndim != 2 or k.shape[1] != 8 or len(k) < 3 or np.any(np.diff(k[:, 0]) <= 0):
            raise ValueError("a flight needs three or more keys of 8 numbers, in order of time")
        self.t, self.anchor, self.near = k[:, 0], np.asarray(anchor, float), near_km
        v = k[:, 1:].copy()
        v[:, :3] = np.arcsinh((v[:, :3] - self.anchor) / near_km)
        v[:, 3] = np.degrees(np.unwrap(np.radians(v[:, 3])))
        self.v = v
        # Natural cubic spline: speed and turning never jump.
        n, h = len(k), np.diff(self.t)
        a, b = np.eye(n), np.zeros_like(v)
        for i in range(1, n - 1):
            a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            b[i] = 6 * ((v[i + 1] - v[i]) / h[i] - (v[i] - v[i - 1]) / h[i - 1])
        self.bend = np.linalg.solve(a, b)

    def values(self, t: float) -> np.ndarray:
        t = float(np.clip(t, self.t[0], self.t[-1]))
        i = int(np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2))
        h = self.t[i + 1] - self.t[i]
        b = (t - self.t[i]) / h
        a = 1 - b
        out = a * self.v[i] + b * self.v[i + 1] + ((a ** 3 - a) * self.bend[i] + (b ** 3 - b) * self.bend[i + 1]) * h * h / 6
        out[:3] = self.anchor + self.near * np.sinh(out[:3])
        return out

    def camera(self, t: float, width: int) -> dict[str, Any]:
        x, y, z, heading, pitch, fov, bank = self.values(t)
        a, e = math.radians(heading), math.radians(pitch)
        aim = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        return look((x, y, z), np.array([x, y, z]) + aim, fov, width, bank)
