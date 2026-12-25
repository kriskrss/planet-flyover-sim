"""Flies a camera over a lava world on its dark side, toward a star that fills the sky.

The ground is invented: black rock, cut by a web of lava rivers under a cracked, drifting crust.
One formula makes the ground from space down to a few metres, so nothing changes on the way in.
Lengths are kilometres. The landing site is the origin; x is east, y north, z up.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core import carve
from sim_core.ground_flight_render import ROOT, _HEAD as _GROUND_HEAD
from sim_core.kerr_raytracer_mlx import _aces_filmic_srgb_mlx, _bloom_mlx, _halton, require_mlx

RADIUS_KM = 1.875 * 6371.0        # Bourrier et al. 2018
STAR_ANGLE = 0.943 * 0.00465047 / 0.01544      # half the width of the star in the sky, radians
LANDS = [(2048, 1000.0, 0.0, 0.0), (4096, 150.0, 0.0, 0.0), (4096, 40.0, 0.0, 0.0)]     # cells, side, centre

_HEAD = _GROUND_HEAD + r"""
static inline float lf_fbm(float3 q, float wave, int most, float px, float seed) {
    float v = 0.0f, a = 0.55f;
    for (int k = 0; k < most; ++k) {
        float see = 1.0f - smoothstep(0.35f, 0.9f, px / wave);
        if (see <= 0.0f) break;
        v += see * a * gf_noise(q / wave + seed + 13.7f * float(k)); a *= 0.5f; wave *= 0.47f;
    }
    return v;
}
// Height in km, how much of this spot is lava, and how far into the lava it is.
static inline float3 lf_ground(float3 q, float px) {
    float3 w = float3(gf_noise(q / 190.0f + 3.1f), gf_noise(q / 190.0f + 41.7f), gf_noise(q / 190.0f + 77.3f));
    float3 p = q + 60.0f * w;
    float3 w2 = float3(gf_noise(q / 21.0f + 5.1f), gf_noise(q / 21.0f + 31.7f), gf_noise(q / 21.0f + 57.3f));
    float3 p2 = q + 8.0f * w2;
    float a = abs(lf_fbm(p, 260.0f, 6, px, 2.0f)), b = abs(lf_fbm(p2, 37.0f, 6, px, 19.0f)), c = abs(lf_fbm(q + 1.1f * w2, 5.6f, 5, px, 53.0f));
    float lake = smoothstep(-0.25f, 0.6f, gf_noise(q / 75.0f + 9.0f)), wet = smoothstep(-0.15f, 0.35f, gf_noise(q / 48.0f + 29.0f));
    float wa = 0.014f + 0.040f * lake, wb = 0.012f + 0.040f * lake * wet, wc = 0.030f * wet;
    // A channel narrower than a pixel keeps its share of light.
    float ea = 0.35f * wa + 1.4f * px / 260.0f, eb = 0.30f * wb + 1.4f * px / 37.0f, ec = 0.30f * wc + 1.4f * px / 5.6f + 1e-4f;
    float la = (1.0f - smoothstep(wa - ea, wa + ea, a)) , lb = (1.0f - smoothstep(wb - eb, wb + eb, b)) * step(0.013f, wb), lc = (1.0f - smoothstep(wc - ec, wc + ec, c)) * smoothstep(0.004f, 0.012f, wc);
    // Webs too fine to see from here fade out instead of smearing.
    la *= 1.0f - smoothstep(0.03f, 0.16f, px / 260.0f); lb *= 1.0f - smoothstep(0.03f, 0.16f, px / 37.0f); lc *= 1.0f - smoothstep(0.03f, 0.16f, px / 5.6f);
    // The greatest rivers of all, seen from space.
    float d = abs(lf_fbm(q + 260.0f * float3(gf_noise(q / 900.0f + 8.1f), gf_noise(q / 900.0f + 21.7f), gf_noise(q / 900.0f + 37.3f)), 2600.0f, 9, px, 131.0f));
    float wd = 0.0022f + 0.013f * smoothstep(-0.1f, 0.6f, gf_noise(q / 1500.0f + 4.0f)), ed = 0.35f * wd + 1.4f * px / 2600.0f;
    float ld = (1.0f - smoothstep(wd - ed, wd + ed, d)) * min(1.0f, wd / ed);
    float lava = max(max(la, ld), max(lb, lc));
    float A = smoothstep(wa, wa + 0.10f, a) * smoothstep(wd, wd + 0.03f, d), B = smoothstep(wb, wb + 0.16f, b), Cc = smoothstep(wc, wc + 0.12f, c);
    float ridge = 1.0f - 2.0f * abs(lf_fbm(p2, 46.0f, 5, px, 91.0f));
    float high = smoothstep(-0.75f, 0.30f, gf_noise(q / 120.0f + 63.0f));
    float hills = 0.5f + 0.5f * lf_fbm(q, 9.0f, 6, px, 7.0f);
    float h = A * (0.25f + 0.35f * hills + 2.7f * high * pow(max(ridge, 0.0f), 1.7f) * B);
    h += A * B * 0.45f * hills * hills + 0.10f * Cc * A * B - 0.10f * (1.0f - B) * A - 0.05f * (1.0f - Cc) * A * B;
    h += 0.05f * lf_fbm(q, 1.7f, 7, px, 71.0f) * (1.0f - lava);
    float into = max(max(la * (1.0f - a / wa), ld * (1.0f - d / wd)), max(lb * (1.0f - b / wb), lc * (1.0f - c / max(wc, 1e-4f))));
    return float3(h, lava, clamp(into, 0.0f, 1.0f));
}
// Four numbers a cell: height, height of shadow, and light from the lava with the side it comes from.
static inline float4 lf_cell(const device float* g, int n, int x, int y) {
    int i = (clamp(y, 0, n-1) * n + clamp(x, 0, n-1)) * 4; return float4(g[i], g[i+1], g[i+2], g[i+3]);
}
static inline float4 lf_lin(const device float* g, int n, float side, float2 p) {
    float2 q = (p / side + 0.5f) * float(n) - 0.5f; float2 i = floor(q), k = q - i; int x = int(i.x), y = int(i.y);
    return mix(mix(lf_cell(g,n,x,y), lf_cell(g,n,x+1,y), k.x), mix(lf_cell(g,n,x,y+1), lf_cell(g,n,x+1,y+1), k.x), k.y);
}
static inline float4 lf_cub(const device float* g, int n, float side, float2 p) {
    float2 q = (p / side + 0.5f) * float(n) - 0.5f; float2 i = floor(q), f = q - i;
    float2 w0 = (1.0f-f)*(1.0f-f)*(1.0f-f)/6.0f, w1 = (4.0f - 6.0f*f*f + 3.0f*f*f*f)/6.0f, w3 = f*f*f/6.0f, w2 = 1.0f - w0 - w1 - w3;
    float2 g0 = w0+w1, g1 = w2+w3, a = i - 1.0f + w1/g0, b = i + 1.0f + w3/g1; float s = side / float(n);
    #define AT(X,Y) lf_lin(g, n, side, (float2(X,Y) + 0.5f) * s - 0.5f * side)
    return g0.y*(g0.x*AT(a.x,a.y) + g1.x*AT(b.x,a.y)) + g1.y*(g0.x*AT(a.x,b.y) + g1.x*AT(b.x,b.y));
    #undef AT
}
#define LNEST(NAME, PICK) static inline float4 NAME(const device float* a, const device float* b, const device float* c, const device float* l, float2 p) { \
    float4 v = float4(0.45f, -50.0f, 0.0f, 0.0f); float2 pa = p - float2(l[2], l[3]), pb = p - float2(l[6], l[7]), pc = p - float2(l[10], l[11]); \
    float fa = gf_round(pa, l[1]), fb = gf_fade(pb, l[5]), fc = gf_fade(pc, l[9]); \
    if (fc < 1.0f) { if (fb < 1.0f) { if (fa > 0.0f) v = mix(v, PICK(a, int(l[0]), l[1], pa), fa); } if (fb > 0.0f) v = mix(v, PICK(b, int(l[4]), l[5], pb), fb); } \
    if (fc > 0.0f) v = mix(v, PICK(c, int(l[8]), l[9], pc), fc); return v; }
LNEST(lf_land, lf_lin)
LNEST(lf_fine, lf_cub)
// Distance to the nearest crack between plates of crust, and a number for the plate.
static inline float2 lf_plates(float2 p, float seed) {
    float2 i = floor(p), f = p - i, best = float2(0.0f); float d1 = 9.0f, id = 0.0f;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        float2 o = float2(x, y); float2 r = o + 0.12f + 0.76f * float2(gf_hash(float3(i + o, seed)), gf_hash(float3(i + o, seed + 7.3f))) - f;
        float d = dot(r, r); if (d < d1) { d1 = d; best = r; id = gf_hash(float3(i + o, seed + 3.9f)); }
    }
    float edge = 9.0f;
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x) {
        float2 o = float2(x, y); float2 r = o + 0.12f + 0.76f * float2(gf_hash(float3(i + o, seed)), gf_hash(float3(i + o, seed + 7.3f))) - f;
        float2 d = r - best; if (dot(d, d) > 1e-5f) edge = min(edge, dot(0.5f * (best + r), normalize(d)));
    }
    return float2(edge, id);
}
static inline float3 lf_heat(float t) {      // colour of glowing rock, from dull red to yellow
    return float3(1.0f, 0.30f * t * t + 0.035f + 0.16f * t, 0.10f * t * t * t + 0.004f) * (t * t * 3.2f + 0.10f * t);
}
"""

_MAKE = r"""
uint i = thread_position_in_grid.x; int n = int(c[0]); float cell = c[1] / c[0];
float2 at = (float2(int(i) % n, int(i) / n) + 0.5f) * cell - 0.5f * c[1] + c[2];
float R = c[4]; at.y += c[3] - c[2]; float z = -dot(at, at) / (R + sqrt(R * R - dot(at, at)));
float3 g = lf_ground(float3(at, z), cell * 0.8f);
out[i*2] = g.x; out[i*2+1] = g.y;
"""

_SHADE = r"""
// Height below which each spot is in shadow of the light from c[0..2].
uint i = thread_position_in_grid.x; int me = int(c[3]); int n = int(l[me*4]);
float cell = l[me*4+1] / l[me*4]; float2 at = (float2(int(i) % n, int(i) / n) + 0.5f) * cell - 0.5f * l[me*4+1] + float2(l[me*4+2], l[me*4+3]);
float top = -50.0f, far = 1.5f * cell;
for (int k = 0; k < 900; ++k) {
    float drop = far * c[2] + far * far / (2.0f * c[5]);
    if (drop > c[4]) break;
    top = max(top, lf_land(ga, gb, gc, l, at + float2(c[0], c[1]) * far).x - drop);
    far += max(0.8f * cell, far * 0.012f);
}
out[i] = top;
"""

_BODY = r"""
#define P(k) p[k]
uint i = thread_position_in_grid.x; int W = int(P(0));
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float3 O = float3(P(5), P(6), P(7)), X = float3(P(8), P(9), P(10)), Y = float3(P(11), P(12), P(13)), Z = float3(P(14), P(15), P(16));
float3 S = float3(P(17), P(18), P(19)), KEY = float3(P(20), P(21), P(22));
const float R = P(23), TOP = P(24), WIDE = P(25), TIME = P(26);
float3 D = normalize(((px.x - P(2)) / P(4)) * X + ((P(3) - px.y) / P(4)) * Y - Z);
float foot = 1.0f / P(4), cosS = dot(D, S);
float dice = fract(sin(dot(px + P(27) * 7.31f, float2(12.9898f, 78.233f))) * 43758.5453f);
#define UP(q) ((dot(q, q) + 2.0f * R * (q).z) / (sqrt(dot((q).xy, (q).xy) + ((q).z + R) * ((q).z + R)) + R))
#define NORMAL(q) normalize((q) + float3(0.0f, 0.0f, R))
float b = O.x * D.x + O.y * D.y + (O.z + R) * D.z, upO = UP(O);
#define SHELL(H, t0, t1) { float c_ = (upO - (H)) * (2.0f * R + upO + (H)); float h_ = b*b - c_; \
    if (h_ < 0.0f) { t0 = 1e9f; t1 = -1e9f; } else { float s_ = sqrt(h_), v_ = b > 0.0f ? -b - s_ : -b + s_; \
    float w_ = c_ / v_; t0 = min(v_, w_); t1 = max(v_, w_); } }
float g0, g1, s0, s1; SHELL(TOP, g0, g1); SHELL(-0.4f, s0, s1);
float hit = -1.0f, t = max(g0, 0.0005f), last = t;
float end = (s0 > 0.0f && s0 < 1e8f) ? s0 : g1;
if (g1 > 0.0f && g0 < 1e8f) {
    for (int k = 0; k < 420 && t < end; ++k) {
        float3 q = O + t * D; float gap = UP(q) - lf_land(ga, gb, gc, l, q.xy).x;
        if (NORMAL(q).z < 0.9f) gap = UP(q) - 0.45f;
        if (gap < 0.0f) {
            float a = last, z = t;
            for (int j = 0; j < 7; ++j) { float mid = 0.5f * (a + z); q = O + mid * D; if (UP(q) < (NORMAL(q).z < 0.9f ? 0.45f : lf_land(ga, gb, gc, l, q.xy).x)) z = mid; else a = mid; }
            hit = 0.5f * (a + z); break;
        }
        last = t; t += max(gap * 0.45f, max(0.0008f, t * foot * 0.7f));
    }
    if (hit < 0.0f && s0 > 0.0f && s0 < 1e8f) hit = s0;
}
float3 col = float3(0.0f);
if (hit > 0.0f) {
    float3 q = O + hit * D, up = NORMAL(q); float alt = UP(q), size = hit * foot;
    float round_in = up.z < 0.9f ? 0.0f : gf_round(q.xy, l[1]);
    float near = gf_fade(q.xy, l[5]), nearest = gf_fade(q.xy, l[9]);
    float cell = mix(mix(l[1] / l[0], l[5] / l[4], near), l[9] / l[8], nearest), e = max(size, 0.6f * cell);
    float3 flat3 = float3(q.xy, -dot(q.xy, q.xy) / (R + sqrt(max(R * R - dot(q.xy, q.xy), 0.0f))));
    float3 where = mix(q - up * alt, flat3, round_in);
    float lean = size / max(-dot(D, up), 0.12f);
    float3 land = lf_ground(where, max(0.8f * size, 0.35f * lean)); float lava = land.y, into = land.z;
    float4 m0 = lf_fine(ga, gb, gc, l, q.xy);
    float2 dx = lf_fine(ga, gb, gc, l, q.xy + float2(e, 0)).xz - lf_fine(ga, gb, gc, l, q.xy - float2(e, 0)).xz;
    float2 dy = lf_fine(ga, gb, gc, l, q.xy + float2(0, e)).xz - lf_fine(ga, gb, gc, l, q.xy - float2(0, e)).xz;
    float3 n0 = normalize(up - round_in * float3(dx.x, dy.x, 0.0f) / (2.0f * e));
    float slope = 1.0f - dot(n0, up), steep = smoothstep(0.08f, 0.32f, slope);
    // Rough rock, down to about one pixel.
    float3 bump = float3(0.0f); float shade = 0.0f, amp = 1.0f, fr = 0.02f;
    float3 r = where + float3(0, 0, alt * 2.0f);
    for (int k = 0; k < 19; ++k) {
        float vis = 1.0f - smoothstep(0.18f, 0.5f, fr * size); if (vis <= 0.0f) break;
        // Coarse grain gives way to the finest set that can be seen, so rock looks rough from any height.
        amp = pow(0.80f, max(log2(0.02f / (fr * size)), 0.0f) * 0.55f);
        float ca = cos(float(k) * 1.1f + 0.4f), sa = sin(float(k) * 1.1f + 0.4f);
        float cb = cos(float(k) * 1.7f + 0.9f), sb = sin(float(k) * 1.7f + 0.9f);
        float3 r1 = float3(ca * r.x - sa * r.y, sa * r.x + ca * r.y, r.z), r2 = float3(r1.x, cb * r1.y - sb * r1.z, sb * r1.y + cb * r1.z);
        float4 v = gf_dnoise(r2 * fr + float(k) * 17.3f);
        v.zw = float2(cb * v.z + sb * v.w, -sb * v.z + cb * v.w); v.yz = float2(ca * v.y + sa * v.z, -sa * v.y + ca * v.z);
        bump += vis * amp * mix(v.yzw, -2.0f * sign(v.x) * v.yzw, 0.35f); shade += vis * amp * mix(v.x, 1.0f - 2.0f * abs(v.x), 0.6f) * 0.35f;
        fr *= 2.07f;
    }
    float3 nn = normalize(n0 - 0.30f * (1.0f - lava) * (bump - dot(bump, n0) * n0));
    float3 rock = mix(float3(0.034f, 0.032f, 0.033f), float3(0.085f, 0.072f, 0.066f), clamp(0.5f + 0.5f * shade, 0.0f, 1.0f));
    // Light: a grazing edge of the star, the lava below, and a breath of light from the sky.
    float high = dot(up, S);
    float day = smoothstep(-WIDE, WIDE, high);
    float lit = mix(1.0f, smoothstep(-0.35f, 0.25f, alt - m0.y), round_in);
    float3 beam = float3(5.2f, 3.5f, 2.2f) * day;
    float glow = mix(0.35f * lava, m0.z, round_in);
    float3 from = normalize(float3(dx.y, dy.y, 0.0f) / (2.0f * e) * 1.4f + 0.10f * up);
    float open = clamp(0.8f + 0.5f * shade, 0.25f, 1.1f);
    float3 stone = rock * (beam * max(dot(nn, KEY), 0.0f) * lit + float3(0.10f, 0.115f, 0.16f) * (0.35f + 1.2f * day) * open * (0.6f + 0.4f * dot(nn, up))
                 + float3(1.0f, 0.25f, 0.045f) * 15.0f * glow * glow * open * (0.16f + 0.84f * pow(max(0.5f + 0.5f * dot(nn, from), 0.0f), 2.0f)));
    // Starlight, much brighter than life, from high on the left: without it the mountains would be plain black.
    float3 side = normalize(float3(-0.75f, 0.35f, 0.42f)); float relief = max(dot(nn, side), 0.0f);
    stone += rock * float3(0.62f, 0.74f, 1.0f) * (0.95f * relief * relief + 0.08f * relief + 0.035f * open);
    // Glowing cracks in rock beside the lava.
    float hot = 0.0f, warm = 0.0f, crustshade = 1.0f;
    if (round_in > 0.0f && size < 0.05f) {
        float2 u = where.xy + 0.10f * float2(gf_noise(where * 3.0f), gf_noise(where * 3.0f + 9.0f));
        float s = 0.55f, vis = 1.0f - smoothstep(0.02f, 0.10f, lean / s);
        if (vis > 0.0f && glow > 0.02f) { float2 c = lf_plates(u / s, 4.0f); warm = vis * smoothstep(0.03f + 0.5f * lean / s, 0.0f, c.x) * smoothstep(0.05f, 0.30f, glow) * smoothstep(0.1f, 0.5f, gf_noise(where * 1.3f + 5.0f) + 0.4f); }
    }
    // The lava: dark plates of crust that drift, and bright lines where they part.
    float melt = 0.0f;
    if (lava > 0.003f) {
        float calm = 0.16f + 0.42f * smoothstep(0.1f, 0.9f, into), vein = smoothstep(-0.35f, 0.45f, gf_noise(where * 1.9f + 13.0f) + 0.5f * gf_noise(where * 6.1f + 3.0f) + 0.5f * into); float sum = 0.0f, seen = 0.0f;
        float2 drift = TIME * 0.0035f * float2(1.0f, 0.55f), u = where.xy + drift;
        u += 0.09f * float2(gf_noise(float3(u * 2.3f, 1.0f)), gf_noise(float3(u * 2.3f, 9.0f))) + 0.014f * float2(gf_noise(float3(u * 17.0f, 1.0f)), gf_noise(float3(u * 17.0f, 9.0f)));
        float s = 0.62f, w = 1.0f;
        for (int k = 0; k < 4; ++k) {
            float vis = (1.0f - smoothstep(0.03f, 0.17f, lean / s)) * round_in;
            if (vis > 0.0f) {
                float2 c = lf_plates(u / s + float(k) * 5.3f, 20.0f + float(k));
                float wide = (0.012f + 0.060f * into) * (0.4f + 1.2f * vein) + 0.35f * lean / s;
                float line = smoothstep(wide, 0.15f * wide, c.x) + 0.34f * exp(-c.x / (2.6f * wide));
                sum = max(sum, vis * w * line * (0.30f + 0.75f * vein)); crustshade *= 1.0f - 0.35f * vis * w * (c.y - 0.5f);
                seen = max(seen, vis);
            }
            s *= 0.31f; w *= 0.60f;
        }
        melt = mix(calm + 0.55f * lf_fbm(where + 2.6f * float3(gf_noise(where / 4.0f + 1.0f), gf_noise(where / 4.0f + 8.0f), 0.0f), 7.0f, 7, lean, 2.0f) * into, 0.03f + 0.13f * into * vein + sum, seen);
        // Open, bubbling melt in the middle of the widest rivers.
        melt = max(melt, seen * smoothstep(0.62f, 0.95f, into + 0.35f * lf_fbm(float3(u, 3.0f), 0.8f, 5, lean, 3.0f)) * (0.85f + 0.4f * lf_fbm(float3(u, 6.0f), 0.12f, 4, lean, 8.0f)));
        melt = clamp(melt, 0.0f, 1.25f);
    }
    float3 fire = lf_heat(melt) * 1.05f + (0.03f * beam * lit + float3(0.004f, 0.0045f, 0.006f)) * crustshade * (1.0f + shade);
    col = mix(stone + lf_heat(warm * 0.8f) * 1.3f, fire, lava);
}
// Thin air: a rim of light around the planet, and glowing haze close to the lava.
float a0, a1; const float H = 26.0f; SHELL(7.0f * H, a0, a1); a0 = max(a0, 0.0f); a1 = hit > 0.0f ? min(a1, hit) : a1;
float3 through = float3(1.0f), glow = float3(0.0f);
if (a1 > a0 && a0 < 1e8f) {
    const int STEPS = 36; float n0 = max(a0, 0.02f), ratio = max(a1, n0 * 1.001f) / n0, prev = a0; bool lng = a0 > 1.0f;
    float ahead = 0.10f + 0.9f * pow(max(cosS, 0.0f), 6.0f);
    for (int k = 0; k < STEPS; ++k) {
        float u = (float(k) + 1.0f) / float(STEPS), nxt = lng ? mix(a0, a1, u) : n0 * pow(ratio, u), ds = nxt - prev, at = prev + dice * ds; prev = nxt;
        float3 q = O + at * D, up = NORMAL(q); float alt = max(UP(q), 0.0f);
        float dip = sqrt(2.0f * alt / R);
        float day = smoothstep(-WIDE, WIDE, dot(up, S) + dip);
        float rho = 0.0011f * exp(-alt / H), smoke = 0.0f, fire = 0.0f;
        if (alt < 5.0f && up.z > 0.9f) { float4 m = lf_land(ga, gb, gc, l, q.xy); fire = m.z;
            float puff = 0.55f + 0.6f * gf_noise(float3(q.xy + float2(0.02f, 0.01f) * TIME, alt * 1.6f) * 1.3f) + 0.35f * gf_noise(float3(q.xy, alt * 1.4f) * 4.7f);
            smoke = 0.034f * exp(-max(alt - m.x, 0.0f) / 0.42f) * max(puff, 0.0f) * (0.15f + 1.6f * fire); }
        float ext = rho + smoke;
        float3 src = rho * float3(3.4f, 1.25f, 0.42f) * day * ahead * 1.3f + smoke * (float3(1.0f, 0.22f, 0.035f) * 3.2f * fire + float3(1.0f, 0.6f, 0.35f) * 0.5f * day * ahead);
        float pass = exp(-ext * ds); glow += through * src * (1.0f - pass) / max(ext, 1e-7f); through *= pass;
    }
}
if (hit < 0.0f) {
    float ang = acos(clamp(cosS, -1.0f, 1.0f)), rim = ang / WIDE;
    for (int k = 0; k < 2; ++k) {
        float grid = k == 0 ? 90.0f : 190.0f; float3 c0 = floor(D * grid);
        for (int z = -1; z <= 1; ++z) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            float3 id = c0 + float3(x, y, z); float h1 = gf_hash(id + 3.7f * k); if (h1 > 0.009f) continue;
            float3 s = normalize(id + 0.5f + 0.4f * float3(gf_hash(id + 11.0f) - 0.5f, gf_hash(id + 23.0f) - 0.5f, gf_hash(id + 37.0f) - 0.5f));
            float off = length(s - D) / foot, size = clamp(P(0) / 900.0f, 0.6f, 1.4f);
            col += exp(-30.0f * glow.x) * smoothstep(1.2f, 3.0f, rim) * (0.02f + 0.7f * pow(gf_hash(id + 51.0f), 10.0f)) * exp(-off * off / (size * size)) * mix(float3(0.75f, 0.87f, 1.15f), float3(1.15f, 0.92f, 0.72f), gf_hash(id + 77.0f));
        }
    }
    // The star, dimmed so its boiling face can be seen.
    float3 axis = normalize(cross(S, float3(0.0f, 0.0f, 1.0f))), other = cross(S, axis);
    float2 f = float2(dot(D, axis), dot(D, other)) / sin(WIDE); float rr = length(f), soft = foot * 1.5f / WIDE;
    if (rim < 1.02f) {
        float mu = sqrt(max(1.0f - rr * rr, 0.0f)); float3 face = float3(f, mu) ;
        float3 w = face * 11.0f + 1.5f * float3(gf_noise(face * 5.0f + 1.0f), gf_noise(face * 5.0f + 4.0f), gf_noise(face * 5.0f + 8.0f)) + float3(0, 0, 0.02f * TIME);
        float cells = 0.0f, am = 0.5f; for (int k = 0; k < 6; ++k) { cells += am * (1.0f - 2.0f * abs(gf_noise(w + 3.0f * k))); w = w * 2.1f + 0.4f * cells; am *= 0.50f; }
        float spot = smoothstep(0.10f, 0.75f, gf_noise(face * 6.3f + 47.0f) + 0.35f * cells);
        float limb = 0.66f + 0.34f * pow(mu, 0.8f);
        float3 sun = mix(float3(1.9f, 0.30f, 0.015f), float3(2.9f, 1.25f, 0.24f), clamp(mu * (0.45f + 0.95f * cells) + 0.15f, 0.0f, 1.2f)) * limb * (0.70f + 0.62f * cells) * (1.0f - 0.30f * spot);
        col += sun * 0.85f * (1.0f - smoothstep(1.0f - soft, 1.0f + soft, rim));
    }
    // Loops and streamers of hot gas past the edge.
    float turn = atan2(f.y, f.x), out_ = max(rim - 1.0f, 0.0f);
    float3 ring = float3(cos(turn), sin(turn), 0.0f);
    float ray = 0.70f + 0.35f * gf_noise(ring * 4.0f + 2.0f) + 0.30f * gf_noise(ring * 13.0f + 2.0f);
    // Arches of fire standing on the edge.
    float arch = 0.0f;
    for (int k = 0; k < 7; ++k) {
        float h1 = gf_hash(float3(k, 3.0f, 1.0f)), h2 = gf_hash(float3(k, 5.0f, 2.0f)), at_ = 6.2831853f * (float(k) + 0.7f * h1) / 7.0f, big = 0.05f + 0.09f * h2 * h2;
        float2 v = rr > 0.0f ? float2(rr * cos(turn - at_) - 1.0f, rr * sin(turn - at_)) : float2(9.0f);
        if (cos(turn - at_) < 0.0f) continue;
        v += 0.018f * float2(gf_noise(float3(v * 26.0f, float(k) + 0.05f * TIME)), gf_noise(float3(v * 26.0f, float(k) + 9.0f)));
        float d = abs(length(v * float2(1.0f, 1.5f)) - big); arch += exp(-d * d / (0.00006f + 0.0016f * big)) * (0.4f + 0.6f * h1);
    }
    col += step(1.0f, rim) * float3(2.6f, 0.62f, 0.10f) * arch;
    col += step(1.0f, rim) * (float3(2.2f, 0.75f, 0.16f) * exp(-out_ * 26.0f) * (0.6f + 0.5f * ray) + float3(0.85f, 0.42f, 0.17f) * 0.34f * exp(-out_ * 3.4f) * max(ray, 0.15f));
}
col = col * through + glow;
out[i*3] = col.x; out[i*3+1] = col.y; out[i*3+2] = col.z;
"""


class LavaFlightRenderer:
    """`sun`: compass direction and height of the star's centre at the site, in degrees."""

    world = {"radius": RADIUS_KM}

    def __init__(self, sun: tuple[float, float], width: int, height: int, *, samples: int = 8, exposure: float = 1.0, bloom: float = 0.07,
                 cache: Path | None = None) -> None:
        import cv2

        m = self.m = require_mlx()
        self.w, self.h, self.samples, self.exposure, self.bloom = width, height, samples, exposure, bloom
        cache = cache or ROOT / "out" / "lands"
        key = hashlib.sha256((_HEAD + _MAKE + repr(LANDS)).encode() + Path(carve.__file__).read_bytes()).hexdigest()[:16]
        file = cache / f"lava-{key}.npz"
        if not file.exists():
            cache.mkdir(parents=True, exist_ok=True)
            made = {}
            for k, (n, side, cx, cy) in enumerate(LANDS):
                kernel = m.fast.metal_kernel(name="lf_make", input_names=["c"], output_names=["out"], header=_HEAD, source=_MAKE)
                got = np.array(kernel(inputs=[m.array(np.array([n, side, cx, cy, RADIUS_KM], np.float32))], grid=(n * n, 1, 1), threadgroup=(256, 1, 1),
                                      output_shapes=[(n * n * 2,)], output_dtypes=[m.float32])[0]).reshape(n, n, 2)
                h, lava, cell = got[..., 0], got[..., 1], side / n
                if k:
                    cut = carve.gullies(h * 1000, cell * 1000, (cx * 1000, cy * 1000), smooth=3 * cell * 1000, widest=1500.0, deep=0.05, from_slope=0.14, seed=3) / 1000
                    h = h + (cut - h) * np.clip(1 - 3 * cv2.GaussianBlur(lava, (0, 0), 2), 0, 1)
                light = sum(s * cv2.GaussianBlur(lava, (0, 0), max(r / cell, 0.6)) for s, r in ((0.40, 0.10), (0.35, 0.38), (0.25, 1.5)))
                made[f"h{k}"], made[f"g{k}"] = h.astype(np.float32), light.astype(np.float32)
            part = file.with_suffix(".part.npz")
            np.savez(part, **made)
            part.replace(file)
        with np.load(file) as z:
            self.lands, self.lights = [z[f"h{k}"] for k in range(3)], [z[f"g{k}"] for k in range(3)]
        self.top = max(float(a.max()) for a in self.lands) + 0.02
        self.table = np.array(LANDS, np.float32)
        self.spots = m.array(self.table.reshape(-1))
        names = ["ga", "gb", "gc", "l"]
        self.shade = m.fast.metal_kernel(name="lf_shade", input_names=[*names, "c"], output_names=["out"], header=_HEAD, source=_SHADE)
        self.kernel = m.fast.metal_kernel(name="lf_draw", input_names=["p", *names], output_names=["out"], header=_HEAD, source=_BODY)
        a, e = (math.radians(v) for v in sun)
        self.sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        # The part of the star above the horizon is what lights the ground.
        k = max(0.5 * (e + STAR_ANGLE), 0.035)
        self.key = np.array([math.sin(a) * math.cos(k), math.cos(a) * math.cos(k), math.sin(k)])
        flat = [m.array(np.ascontiguousarray(np.dstack([h, np.full_like(h, -50), g, g]), np.float32).reshape(-1)) for h, g in zip(self.lands, self.lights)]
        self.maps = []
        for j, (h, g) in enumerate(zip(self.lands, self.lights)):
            c = m.array(np.array([math.sin(a), math.cos(a), math.tan(k), j, self.top + 0.4, RADIUS_KM], np.float32))
            top = self.shade(inputs=[*flat, self.spots, c], grid=(h.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(h.size,)], output_dtypes=[m.float32])[0]
            self.maps.append(m.array(np.ascontiguousarray(np.dstack([h, np.array(top).reshape(h.shape), g, g]), np.float32).reshape(-1)))
            m.eval(self.maps[-1])

    def height(self, x: float, y: float) -> float:
        """Ground height in km at a spot, from the finest map that covers it."""
        for ground, (n, side, cx, cy) in zip(self.lands[::-1], self.table[::-1]):
            u, v = ((x - cx) / side + 0.5) * n - 0.5, ((y - cy) / side + 0.5) * n - 0.5
            if 0 <= u < n - 1 and 0 <= v < n - 1:
                i, j = int(v), int(u)
                a, b = v - i, u - j
                return float((ground[i, j] * (1 - b) + ground[i, j + 1] * b) * (1 - a) + (ground[i + 1, j] * (1 - b) + ground[i + 1, j + 1] * b) * a)
        return self.top

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m = self.m
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1),
             *self.sun, *self.key, RADIUS_KM, self.top, STAR_ANGLE, t, seed % 97]
        return self.kernel(inputs=[m.array(np.array(p, np.float32)), *self.maps, self.spots], grid=(self.w * self.h, 1, 1), threadgroup=(64, 1, 1),
                           output_shapes=[(self.w * self.h * 3,)], output_dtypes=[m.float32])[0].reshape(self.h, self.w, 3)

    def frame(self, cam_at, t: float, shutter: float, seed: int = 1, dither: float = 1.0) -> np.ndarray:
        """cam_at(t) gives pos, axes (right, up, back) and f, in kilometres."""
        m, total = self.m, self.m.zeros((self.h, self.w, 3))
        for i in range(self.samples):
            at = t + ((i + 0.5) / self.samples - 0.5) * shutter
            total = total + m.minimum(self.light(cam_at(at), at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5), seed * 31 + i), 12.0)
            m.eval(total)
        hdr = total / float(self.samples)
        rgb = _aces_filmic_srgb_mlx((hdr + _bloom_mlx(hdr, self.bloom)) * self.exposure, dither_lsb=dither, seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)
