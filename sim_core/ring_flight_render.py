"""A flight from far above Saturn down between the ice boulders of its rings.

Real: Saturn's shape, where each ring lies, both shadows, and a ring only tens of metres
thick made of ice from pebbles to house-sized lumps. Simulated: every single boulder, the
finest ringlets, the clumps, and the glowing ice dust.

Places are in km from a spot inside the ring: x points away from Saturn, z is north.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from sim_core.ground_flight_render import ROOT, Flight, GroundFlightRenderer
from sim_core.kerr_raytracer_mlx import require_mlx
from sim_core.saturn_rain import POLAR, RADIUS_KM
from sim_core.saturn_rain_render import _HEAD as _RING_HEAD

HALF_THICK_KM = 0.011
PATH_POINTS = 96

_HEAD = _RING_HEAD + r"""
static inline float rf_h(int3 c, float k) {
    uint3 q = uint3(c + 100000) * uint3(1597334673u, 3812015801u, 2798796415u);
    uint n = (q.x ^ q.y ^ q.z ^ (uint(k * 16.0f) * 2246822519u)) * 1597334673u;
    n ^= n >> 15; n *= 2246822519u; n ^= n >> 13;
    return float(n >> 8) / 16777216.0f;
}
static inline float rf_n3(float3 p) {
    float3 i = floor(p), f = p - i; int3 c = int3(i);
    f = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float v[8];
    for (int k = 0; k < 8; ++k) v[k] = rf_h(c + int3(k & 1, (k >> 1) & 1, k >> 2), 1.0f);
    return mix(mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y), mix(mix(v[4], v[5], f.x), mix(v[6], v[7], f.x), f.y), f.z) - 0.5f;
}
static inline float rf_n2(float2 p, float k) { return rf_n3(float3(p, k)); }
struct Rock { float t; float3 n; float3 at; float r; float id; };
// How far a point (in rock radii) is above the lumpy, dented surface.
static inline float rf_shape(float3 q, float id, float fine) {
    float3 s = float3(1.0f, 0.78f + 0.2f * fract(id * 7.1f), 0.70f + 0.28f * fract(id * 13.7f));
    float3 o = float3(id * 37.0f, id * 91.0f, id * 17.0f);
    float d = length(q / s) - 0.80f;
    d += 0.42f * rf_n3(q * 1.7f + o) + 0.20f * rf_n3(q * 3.9f + o);
    float e = rf_n3(q * 8.0f + o);
    d += fine * (0.085f * e + 0.10f * abs(rf_n3(q * 6.1f - o)));
    if (fine > 0.5f) d += 0.036f * rf_n3(q * 19.0f + o) + 0.016f * rf_n3(q * 44.0f + o);
    return d * 0.62f;
}
static inline float3 rf_turn(float3 v, float3 ax, float a) {
    float c = cos(a), s = sin(a);
    return v * c + cross(ax, v) * s + ax * dot(ax, v) * (1.0f - c);
}
// Is there a lump in this cell? Gives its middle and radius, all in metres.
static inline bool rf_lump(int3 c, float cell, float big, float fill, float half_thick, float time, thread float3& mid, thread float& r, thread float& id) {
    float zc = (float(c.z) + 0.5f) * cell;
    id = rf_h(c, cell);
    if (id > fill * exp(-pow(abs(zc) / half_thick, 2.0f))) return false;
    id = rf_h(c, cell + 3.0f);
    float u = rf_h(c, cell + 5.0f);
    r = big * mix(0.30f, 1.0f, u * u);
    float room = max(0.5f * cell - r, 0.0f);
    mid = (float3(c) + 0.5f) * cell + room * (2.0f * float3(rf_h(c, cell + 7.0f), rf_h(c, cell + 9.0f), rf_h(c, cell + 11.0f)) - 1.0f)
        * (0.86f + 0.14f * sin(time * 0.5f + id * 60.0f));
    return true;
}
static inline float rf_path(float3 p, const device float* path, int count) {
    float best = 1e9f;
    for (int i = 0; i + 1 < count; ++i) {
        float3 a = float3(path[i*3], path[i*3+1], path[i*3+2]), b = float3(path[i*3+3], path[i*3+4], path[i*3+5]) - a;
        float k = clamp(dot(p - a, b) / max(dot(b, b), 1e-6f), 0.0f, 1.0f);
        best = min(best, length(p - a - k * b));
    }
    return best;
}
// First lump the ray meets in one layer, in metres. soft: only round shapes, for shadows.
static inline bool rf_layer(float3 O, float3 D, float from, float upto, float cell, float big, float fill, float ht, int steps, float px, float time,
                            bool soft, const device float* path, int count, thread Rock& got) {
    float top = 2.2f * ht + cell;
    // Only the part of the ray inside the ring.
    if (abs(D.z) > 1e-6f) {
        float a = (-top - O.z) / D.z, b = (top - O.z) / D.z;
        from = max(from, min(a, b)); upto = min(upto, max(a, b));
    } else if (abs(O.z) > top) return false;
    float reach = float(steps) * cell * 0.62f;
    upto = min(upto, reach);
    if (from >= upto) return false;
    float3 p = (O + D * (from + 1e-3f)) / cell;
    int3 c = int3(floor(p)), st = int3(sign(D));
    float3 inv = 1.0f / max(abs(D), 1e-7f);
    float3 nx = (select(p - floor(p), floor(p) + 1.0f - p, D > 0.0f)) * inv * cell;
    float3 dl = inv * cell;
    float t = from;
    for (int s = 0; s < steps && t < upto; ++s) {
        float3 mid; float r, id;
        if (rf_lump(c, cell, big, fill, ht, time, mid, r, id)) {
            float3 oc = O - mid; float b = dot(oc, D);
            r *= 1.0f - smoothstep(0.72f, 1.0f, -b / reach);
            float h = b * b - dot(oc, oc) + r * r;
            if (h > 0.0f && -b + sqrt(h) > 0.0f && (count == 0 || rf_path(mid, path, count) > r + 1.3f)) {
                float t0 = max(-b - sqrt(h), 0.0f), t1 = min(-b + sqrt(h), upto);
                if (soft) { if (h > 0.22f * r * r && t0 > 0.0f) return true; }
                else {
                    float3 ax = normalize(float3(rf_h(c, 21.0f), rf_h(c, 23.0f), rf_h(c, 25.0f)) - 0.5f + 1e-3f);
                    float turn = id * 6.283f + time * (0.10f + 0.25f * fract(id * 5.3f));
                    float3 qo = rf_turn(oc, ax, turn) / r, qd = rf_turn(D, ax, turn);
                    float u = t0 / r, end = t1 / r;
                    float fine = px * t0 < 0.10f * r ? 1.0f : 0.0f;
                    for (int k = 0; k < 40 && u < end; ++k) {
                        float d = rf_shape(qo + qd * u, id, fine);
                        if (d < 0.0012f + 0.3f * px * u) {
                            float3 q = qo + qd * u; float e = max(0.004f, 0.8f * px * u);
                            float3 g = float3(rf_shape(q + float3(e,0,0), id, fine) - rf_shape(q - float3(e,0,0), id, fine),
                                              rf_shape(q + float3(0,e,0), id, fine) - rf_shape(q - float3(0,e,0), id, fine),
                                              rf_shape(q + float3(0,0,e), id, fine) - rf_shape(q - float3(0,0,e), id, fine));
                            got.t = u * r; got.n = rf_turn(normalize(g + 1e-9f), ax, -turn); got.at = q; got.r = r; got.id = id;
                            return true;
                        }
                        u += max(d, 0.004f);
                    }
                }
            }
        }
        if (nx.x < nx.y && nx.x < nx.z) { t = from + nx.x; nx.x += dl.x; c.x += st.x; }
        else if (nx.y < nx.z) { t = from + nx.y; nx.y += dl.y; c.y += st.y; }
        else { t = from + nx.z; nx.z += dl.z; c.z += st.z; }
    }
    return false;
}
"""

_BODY = r"""
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4], time = p[20], R0 = p[21], half_thick = p[22], dust = p[23], fill = p[24], RS = p[25], B = p[26];
int count = int(p[27]);
float3 C = float3(p[5], p[6], p[7]), X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]), Z = float3(p[14], p[15], p[16]);
float3 S = float3(p[17], p[18], p[19]);
float3 raw = ((px.x - p[2]) / f) * X + ((p[3] - px.y) / f) * Y - Z;
float len = length(raw);
float3 D = raw / len;
float foot = 1.0f / (f * len);
float cs = clamp(dot(D, S), 0.0f, 1.0f);
float3 col = float3(0.0f);

// Stars.
{
    float3 g = D * 210.0f; int3 c = int3(floor(g));
    for (int k = 0; k < 8; ++k) {
        int3 e = c + int3(k & 1, (k >> 1) & 1, k >> 2) - 0;
        float h = rf_h(e, 2.0f);
        if (h > 0.985f) {
            float3 s = normalize(float3(e) + 0.2f);
            float d = length(cross(D, s)) * f, m = rf_h(e, 4.0f);
            col += (0.05f + 1.6f * pow(m, 9.0f)) * exp(-1.6f * d * d) * mix(float3(1.0f, 0.86f, 0.7f), float3(0.75f, 0.86f, 1.0f), rf_h(e, 6.0f));
        }
    }
}
// The Sun: tiny out here, but far brighter than anything else.
float sd = acos(clamp(dot(D, S), -1.0f, 1.0f));
col += (float3(1.0f, 0.95f, 0.86f) * (60.0f * smoothstep(0.0034f, 0.0022f, sd) + 0.8f * exp(-sd / 0.014f)) + float3(1.0f, 0.70f, 0.40f) * 0.12f * exp(-sd / 0.11f));

// Saturn.
float3 O = (C + float3(R0, 0.0f, 0.0f)) / RS, sq = float3(1.0f, 1.0f, 1.0f / B);
float3 o = O * sq, d = D * sq;
float a = dot(d, d), b = dot(o, d), c0 = dot(o, o) - 1.0f, h = b * b - a * c0, tp = 1e9f;
if (h > 0.0f && -b - sqrt(h) > 0.0f) {
    tp = (-b - sqrt(h)) / a;
    float3 P = O + tp * D, N = normalize(P * sq * sq);
    float mu = dot(N, S), mv = clamp(-dot(N, D), 0.0f, 1.0f);
    float lat = asin(clamp(P.z / B, -1.0f, 1.0f)), lon = atan2(P.y, P.x) / 6.2831853f + 0.5f + time * 0.0006f;
    // Fine cloud streaks, finer than the photo can show.
    float2 w = float2(lon * 60.0f, lat * 34.0f);
    float curl = rf_n2(w * float2(1.0f, 2.2f), 3.0f) + 0.5f * rf_n2(w * float2(2.6f, 5.0f), 5.0f);
    lat += 0.0045f * curl * cos(lat);
    float streak = rf_n2(float2(lon * 34.0f + 2.0f * curl, lat * 260.0f), 9.0f) + 0.6f * rf_n2(float2(lon * 90.0f + 3.0f * curl, lat * 700.0f), 11.0f)
        + 0.8f * rf_n2(float2(1.5f, lat * 120.0f), 13.0f);
    float ty = clamp((0.5f - lat / 3.14159265f) * 1023.0f, 0.0f, 1022.0f), tx = fract(lon) * 2048.0f;
    int y0 = int(ty), x0 = int(tx) & 2047, x1 = (x0 + 1) & 2047;
    float ky = ty - float(y0), kx = fract(tx);
    #define RFT(y, x) float3(map[3*((y)*2048+(x))], map[3*((y)*2048+(x))+1], map[3*((y)*2048+(x))+2])
    float3 skin = mix(mix(RFT(y0, x0), RFT(y0, x1), kx), mix(RFT(y0+1, x0), RFT(y0+1, x1), kx), ky);
    skin *= 1.0f + 0.34f * streak * smoothstep(0.0f, 0.25f, mv);
    float shade = 1.0f;
    if (P.z * S.z < 0.0f) {
        float3 Q = P - (P.z / S.z) * S;
        shade = 1.0f - 0.92f * sr_ring(length(Q.xy), 0.0012f, 1.0f, ring).w;
    }
    float day = smoothstep(-0.06f, 0.30f, mu) * max(mu, 0.0f);
    col = skin * float3(1.06f, 0.94f, 0.78f) * 2.3f * day * shade;
    // Light from the rings keeps the night side alive, brightest near them.
    col += skin * float3(0.62f, 0.66f, 0.85f) * 0.10f * (0.25f + 0.75f * mv) * exp(-1.3f * abs(P.z));
    col += float3(1.0f, 0.74f, 0.44f) * 0.9f * smoothstep(-0.22f, 0.20f, mu) * pow(1.0f - mv, 4.0f) * (1.0f + 2.0f * cs);
} else {
    float ta = -b / a, miss = sqrt(max(dot(o, o) - b * b / a, 0.0f)) - 1.0f;
    if (ta > 0.0f) {
        float3 N = normalize((O + ta * D) * sq * sq);
        col += float3(1.0f, 0.72f, 0.42f) * 0.75f * smoothstep(-0.25f, 0.25f, dot(N, S)) * (1.0f + 3.0f * cs * cs) * exp(-miss / max(0.004f, 1.2f * foot * ta));
    }
}

// The rings as a sheet: everything too far away to see lump by lump.
bool north = C.z > 0.0f;
float tr = -C.z / (abs(D.z) > 1e-7f ? D.z : 1e-7f);              // km
// Close by, the lumps take over. From higher up the sheet stays, as the ice too small to see.
float near_part = max(smoothstep(0.45f, 1.3f, tr), 0.9f * smoothstep(0.02f, 0.30f, abs(C.z)));
if (tr > 0.0f && tr / RS < tp) {
    float2 q = C.xy + tr * D.xy;
    float r = length(q + float2(R0, 0.0f));
    float dr = (2.0f * R0 * q.x + dot(q, q)) / (r + R0);           // km from our spot's circle, exact when small
    float wide = tr * foot, slant = 1.0f / max(abs(D.z), 0.003f);
    float2 er = (q + float2(R0, 0.0f)) / r;
    float across = wide * sqrt(1.0f + pow(dot(D.xy, er) * slant, 2.0f));
    float4 g = sr_ring(r / RS, across / RS, 1.0f, ring);
    float fine = 0.0f, amp = 0.34f;
    for (float s = 9.0f; s > 0.05f; s *= 0.40f) {
        fine += amp * rf_n2(float2(dr / s, 0.37f), s) * 2.0f * clamp(1.5f - 3.0f * across / s, 0.0f, 1.0f);
        amp *= 0.90f;
    }
    // Clumps: ice gathers in long slanted streaks tens to hundreds of metres long.
    float2 cl = float2(dot(q, float2(0.93f, 0.36f)), dot(q, float2(-0.36f, 0.93f)));
    float stretch = wide * min(slant, 40.0f), clump = 0.0f;
    amp = 0.42f;
    for (float s = 0.42f; s > 0.004f; s *= 0.45f) {
        float vis = clamp(1.4f - 1.7f * stretch / s, 0.0f, 1.0f);
        if (vis > 0.0f) clump += amp * vis * 2.0f * rf_n2(cl / float2(s, s * 3.6f), 40.0f + s);
        amp *= 0.86f;
    }
    float cover = clamp(g.w * (1.0f + 0.85f * fine + 0.9f * clump), 0.0f, 0.985f);
    float slab = 1.0f - pow(1.0f - cover, clamp(0.45f / max(abs(D.z), 0.04f), 1.0f, 4.0f));
    float3 Q = O + (tr / RS) * D; float along = dot(Q, S);
    float dark = along < 0.0f ? smoothstep(0.985f, 1.012f, length((Q - along * S) * sq)) : 1.0f;
    bool lit = (C.z > 0.0f) == (S.z > 0.0f);
    float ahead = pow(cs, 5.0f);
    float bright = lit ? 1.10f + 1.3f * ahead : 2.6f * exp(-2.0f * cover) * (1.0f + 2.2f * ahead) + 0.07f;
    float grey = dot(g.xyz, float3(0.30f, 0.55f, 0.15f));
    float3 ice = mix(g.xyz, float3(grey), 0.55f) * float3(1.35f, 1.08f, 0.80f) * 1.35f * bright * dark * (1.0f + 0.5f * fine + 0.7f * clump);
    ice += float3(1.0f, 0.75f, 0.45f) * 0.012f * dark;
    slab *= near_part;
    col = max(ice, 0.0f) * slab + col * (1.0f - slab);
}

// The lumps themselves, three sizes, in metres.
float3 Cm = C * 1000.0f; float ht = half_thick * 1000.0f, hit_t = 1e9f;
if (abs(Cm.z) < 2600.0f) {
    Rock best; bool any = false; Rock k;
    float lim = tp < 1e8f ? min(tp * RS * 1000.0f, 1e8f) : 1e8f;
    if (rf_layer(Cm, D, 0.0f, lim, 34.0f, 9.0f, fill * 0.62f, ht, 90, foot, time, false, path, count, k)) { best = k; any = true; lim = k.t; }
    if (rf_layer(Cm, D, 0.0f, lim, 9.0f, 2.3f, fill * 0.55f, ht, 100, foot, time, false, path, count, k)) { best = k; any = true; lim = k.t; }
    if (rf_layer(Cm, D, 0.0f, lim, 2.4f, 0.50f, fill * 0.42f, ht, 90, foot, time, false, path, count, k)) { best = k; any = true; lim = k.t; }
    if (any) {
        hit_t = best.t;
        float3 P = Cm + D * best.t, N = best.n; Rock no;
        float sun = max(dot(N, S), 0.0f), open = 1.0f;
        if (sun > 0.0f) {
            float3 from = P + N * 0.05f * best.r;
            if (rf_layer(from, S, 0.02f, 400.0f, 34.0f, 9.0f, fill * 0.62f, ht, 14, foot, time, true, path, count, no)) open = 0.0f;
            else if (rf_layer(from, S, 0.02f, 120.0f, 9.0f, 2.3f, fill * 0.55f, ht, 14, foot, time, true, path, count, no)) open = 0.12f;
        }
        float dent = clamp(0.5f + 1.4f * (length(best.at) - 0.62f), 0.25f, 1.0f);
        float spots = rf_n3(best.at * 5.0f + best.id * 50.0f), frost = smoothstep(-0.1f, 0.35f, rf_n3(best.at * 2.3f - best.id * 30.0f) + 0.25f * spots);
        float3 skin = mix(float3(0.60f, 0.50f, 0.40f), float3(0.93f, 0.94f, 0.96f), 0.40f + 0.70f * frost) * (0.92f + 0.25f * spots);
        float edge = pow(1.0f - clamp(-dot(N, D), 0.0f, 1.0f), 3.0f);
        float3 L = skin * float3(4.6f, 4.0f, 3.25f) * sun * open;
        L += skin * float3(0.40f, 0.25f, 0.13f) * (0.5f - 0.5f * N.x) * dent;                      // Saturn's own light
        L += skin * float3(0.10f, 0.125f, 0.175f) * (0.6f + 0.4f * N.z * sign(S.z)) * dent;           // light from the ice all around
        L += float3(1.0f, 0.86f, 0.68f) * edge * dent * (0.03f + 1.5f * pow(cs, 6.0f)) * (0.15f + 0.85f * open); // ice glows when lit from behind
        float3 half_way = normalize(S - D);
        float gl = pow(max(dot(N, half_way), 0.0f), 60.0f) * open * sun;
        L += float3(1.0f, 0.97f, 0.92f) * 1.6f * gl * smoothstep(0.0f, 0.4f, spots + 0.2f);
        // The farthest lumps melt into the sheet.
        col = L;
    }
}
// Ice dust hanging in the ring, bright when we look towards the Sun.
if (dust > 0.0f) {
    float hd = 1.7f * ht, end = min(hit_t, 9000.0f), z0 = Cm.z, dz = D.z, sum = 0.0f;
    #define RFI(z) (((z) > 0.0f ? 1.0f : -1.0f) * (1.0f - exp(-abs(z) / hd)))
    if (abs(dz) > 1e-4f) sum = hd * abs(RFI(z0 + dz * end) - RFI(z0)) / abs(dz); else sum = exp(-abs(z0) / hd) * end;
    float tau = dust * sum * 0.00042f;
    float veil = 1.0f - exp(-tau);
    float3 glow = float3(1.0f, 0.70f, 0.42f) * (0.10f + 0.6f * pow(cs, 3.0f) + 2.0f * pow(cs, 20.0f));
    col = col * (1.0f - 0.8f * veil) + glow * veil;
}
out[i*4] = col.x; out[i*4+1] = col.y; out[i*4+2] = col.z; out[i*4+3] = 1.0f;
"""


class RingFlightRenderer(GroundFlightRenderer):
    """Same picture finishing as the ground flights; everything drawn is different."""

    def __init__(self, path: Flight, sun: tuple[float, float], width: int, height: int, *, ring_km: float = 124_000.0, samples: int = 8,
                 exposure: float = 0.6, bloom: float = 0.06, colour: float = 1.08, contrast: float = 1.22, fill: float = 1.0) -> None:
        m = self.m = require_mlx()
        self.w, self.h, self.samples, self.exposure, self.bloom = width, height, samples, exposure, bloom
        self.colour, self.contrast, self.ring_km, self.fill, self.path = colour, contrast, float(ring_km), float(fill), path
        self.world = {"radius": RADIUS_KM}
        a, e = math.radians(sun[0]), math.radians(sun[1])
        self.sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        root = ROOT / "data" / "textures"
        img = np.asarray(Image.open(root / "2k_saturn.jpg").convert("RGB"), np.float32) / 255.0
        self.map = m.array((img ** 2.2).astype(np.float32).reshape(-1))
        ring = np.asarray(Image.open(root / "2k_saturn_ring_alpha.png").convert("RGBA"), np.float32) / 255.0
        self.ring = m.array((ring[ring.shape[0] // 2] ** np.array([2.2, 2.2, 2.2, 1.0])).astype(np.float32).reshape(-1))
        # The way through is kept free of ice, all film long.
        inside = [q for q in (path.values(t)[:3] for t in np.linspace(path.t[0], path.t[-1], 6000)) if abs(q[2]) < 5 * HALF_THICK_KM]
        pts = np.array(inside) * 1000.0 if len(inside) > 1 else np.full((2, 3), 1e7)
        gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        at = np.linspace(0.0, gone[-1], PATH_POINTS)
        self.way = np.stack([np.interp(at, gone, pts[:, k]) for k in range(3)], axis=1)
        self.free = m.array(self.way.astype(np.float32).reshape(-1))
        self.kernel = m.fast.metal_kernel(name="rf_draw", input_names=["p", "map", "ring", "path"], output_names=["out"], header=_HEAD, source=_BODY)

    def light(self, cam: dict[str, Any], t: float, jitter, seed: int):
        m = self.m
        up = abs(float(cam["pos"][2]))
        dust = float(np.clip((3.0 - up) / 2.5, 0.0, 1.0))
        p = [self.w, self.h, 0.5 * self.w + jitter[0], 0.5 * self.h + jitter[1], cam["f"], *cam["pos"], *np.asarray(cam["axes"]).reshape(-1), *self.sun,
             t, self.ring_km, HALF_THICK_KM, dust, self.fill, RADIUS_KM, POLAR, PATH_POINTS]
        out = self.kernel(inputs=[m.array(np.array(p, np.float32)), self.map, self.ring, self.free], grid=(self.w * self.h, 1, 1),
                          threadgroup=(64, 1, 1), output_shapes=[(self.w * self.h * 4,)], output_dtypes=[m.float32])[0]
        return out.reshape(self.h, self.w, 4)[..., :3]
