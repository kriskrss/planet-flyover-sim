"""Metal programs for santa_sled: reindeer, sled, snowman and snow.

Each figure is a solid shape found by stepping a ray to its surface. Every
program writes red, green, blue, cover and depth for each pixel of a window.
"""
from __future__ import annotations

SHAPES = r"""
inline float sm_min(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0f) / k;
    return min(a, b) - h * h * k * 0.25f;
}
inline float cap(float3 p, float3 a, float3 b, float ra, float rb) {
    float3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0f, 1.0f);
    return length(pa - ba * h) - mix(ra, rb, h);
}
inline float ell(float3 p, float3 r) {
    float k0 = length(p / r), k1 = length(p / (r * r));
    return k0 * (k0 - 1.0f) / max(k1, 1e-5f);
}
inline float rbox(float3 p, float3 b, float r) {
    float3 q = abs(p) - b + r;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;
}
inline float tor(float3 p, float R, float r) {  // ring around z
    return length(float2(length(p.xy) - R, p.z)) - r;
}
inline float2 pick(float2 a, float d, float m) { return d < a.x ? float2(d, m) : a; }
inline float3 rotz(float3 p, float a) {
    float c = cos(a), s = sin(a);
    return float3(c * p.x + s * p.y, -s * p.x + c * p.y, p.z);
}
inline float3 roty(float3 p, float a) {  // lifts +x toward +z
    float c = cos(a), s = sin(a);
    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

// materials: 1 fur, 2 horn, 3 red, 4 fluff, 5 gold, 6 skin, 7 coal, 8 lit nose
inline float leg(float3 p, float3 hip, float swing, float bend) {
    float3 k = hip + 0.52f * float3(sin(swing), 0.0f, -cos(swing));
    float3 f = k + 0.56f * float3(sin(swing - bend), 0.0f, -cos(swing - bend));
    return min(cap(p, hip, k, 0.125f, 0.070f), cap(p, k, f, 0.062f, 0.048f));
}
inline float2 deer(float3 p, float ph, float lead) {
    p.z -= 0.09f * (1.0f + sin(ph + 0.8f));
    p = roty(p - float3(0.0f, 0.0f, 1.2f), 0.10f * sin(ph)) + float3(0.0f, 0.0f, 1.2f);
    float3 q = float3(p.x, abs(p.y), p.z);
    float d = cap(p, float3(-0.55f, 0.0f, 1.22f), float3(0.42f, 0.0f, 1.20f), 0.29f, 0.33f);
    d = sm_min(d, cap(p, float3(0.50f, 0.0f, 1.32f), float3(0.92f, 0.0f, 1.93f), 0.25f, 0.13f), 0.22f);
    d = sm_min(d, cap(p, float3(0.90f, 0.0f, 2.02f), float3(1.30f, 0.0f, 1.86f), 0.165f, 0.095f), 0.10f);
    d = sm_min(d, cap(q, float3(0.80f, 0.10f, 2.10f), float3(0.68f, 0.31f, 2.17f), 0.055f, 0.025f), 0.05f);
    d = sm_min(d, cap(p, float3(-0.80f, 0.0f, 1.36f), float3(-0.98f, 0.0f, 1.52f), 0.08f, 0.05f), 0.08f);
    float side = p.y > 0.0f ? 0.35f : -0.35f;
    float a = 0.85f * sin(ph + side), b = 0.85f * sin(ph + 2.5f + side);
    d = sm_min(d, leg(q, float3(0.44f, 0.17f, 1.06f), a + 0.15f, 0.55f + 0.75f * cos(ph + side)), 0.10f);
    d = sm_min(d, leg(q, float3(-0.58f, 0.17f, 1.08f), b - 0.10f, 0.45f + 0.65f * cos(ph + 2.5f + side)), 0.12f);
    float2 r = float2(d, 1.0f);
    // antlers: one main sweep with three tines
    float h = cap(q, float3(0.86f, 0.07f, 2.13f), float3(0.62f, 0.26f, 2.46f), 0.042f, 0.036f);
    h = min(h, cap(q, float3(0.62f, 0.26f, 2.46f), float3(0.74f, 0.44f, 2.86f), 0.036f, 0.022f));
    h = min(h, cap(q, float3(0.78f, 0.13f, 2.24f), float3(1.04f, 0.20f, 2.44f), 0.032f, 0.018f));
    h = min(h, cap(q, float3(0.62f, 0.26f, 2.46f), float3(0.90f, 0.33f, 2.62f), 0.030f, 0.017f));
    h = min(h, cap(q, float3(0.66f, 0.34f, 2.63f), float3(0.48f, 0.44f, 2.82f), 0.028f, 0.016f));
    r = pick(r, h, 2.0f);
    // harness: a red band with gold edges, and a collar
    float body = cap(p, float3(-0.55f, 0.0f, 1.22f), float3(0.42f, 0.0f, 1.20f), 0.29f, 0.33f);
    float band = max(abs(body) - 0.035f, abs(p.x + 0.05f) - 0.13f);
    r = pick(r, band, 3.0f);
    r = pick(r, max(abs(body) - 0.05f, abs(abs(p.x + 0.05f) - 0.14f) - 0.022f), 5.0f);
    float3 c = roty(p - float3(0.62f, 0.0f, 1.50f), 0.95f);
    r = pick(r, tor(float3(c.z, c.y, c.x), 0.235f, 0.045f), 3.0f);
    r = pick(r, length(p - float3(0.80f, 0.0f, 1.31f)) - 0.075f, 5.0f);
    r = pick(r, length(q - float3(1.06f, 0.115f, 2.02f)) - 0.030f, 7.0f);
    r = pick(r, length(p - float3(1.40f, 0.0f, 1.84f)) - (0.055f + 0.045f * lead),
             lead > 0.5f ? 8.0f : 7.0f);
    return r;
}
inline float2 sled(float3 p, float ph, float lead) {
    float3 q = float3(p.x, abs(p.y), p.z);
    // side profile: a tub that sweeps up at the back and curls at the front
    float x = p.x;
    float top = 1.02f + 0.62f * smoothstep(-0.7f, -1.55f, x) + 0.34f * smoothstep(0.85f, 1.65f, x);
    float bot = 0.46f + 0.12f * x * x * step(0.0f, x) + 0.10f * x * x * step(x, 0.0f);
    float wide = 0.70f + 0.10f * smoothstep(0.5f, 1.3f, p.z) - 0.16f * smoothstep(0.7f, 1.7f, x);
    float prof = max(max(p.z - top, bot - p.z), max(x - 1.62f, -1.62f - x));
    float outer = max(prof, q.y - wide);
    float inner = max(max(q.y - wide + 0.07f, bot + 0.10f - p.z), max(x - 1.50f, -1.50f - x));
    float hull = max(outer, -inner) * 0.72f;
    float2 r = float2(hull - 0.02f, 3.0f);
    float rim = length(float2(p.z - top, q.y - wide + 0.035f)) - 0.060f;
    r = pick(r, max(rim, max(x - 1.64f, -1.64f - x)) * 0.62f, 5.0f);
    // front curl
    float2 cc = float2(x - 1.66f, p.z - 1.50f);
    float ring = length(float2(length(cc) - 0.19f, max(q.y - 0.50f, 0.0f))) - 0.055f;
    r = pick(r, ring, 5.0f);
    // runners, turned up in front, on short posts
    float run = cap(q, float3(-1.75f, 0.62f, 0.10f), float3(1.55f, 0.62f, 0.10f), 0.060f, 0.060f);
    float2 rc = float2(x - 1.55f, p.z - 0.62f);
    float arc = length(float2(length(rc) - 0.52f, q.y - 0.62f)) - 0.058f;
    arc = max(arc, max(-rc.x, -(rc.x * 0.8f + 0.6f * (0.40f - rc.y))));
    run = min(run, arc);
    run = min(run, cap(q, float3(-1.05f, 0.62f, 0.10f), float3(-0.95f, 0.58f, 0.62f), 0.045f, 0.045f));
    run = min(run, cap(q, float3(0.0f, 0.62f, 0.10f), float3(0.0f, 0.58f, 0.52f), 0.045f, 0.045f));
    run = min(run, cap(q, float3(0.95f, 0.62f, 0.10f), float3(0.85f, 0.55f, 0.66f), 0.045f, 0.045f));
    r = pick(r, run, 5.0f);
    // Santa: coat, belt, arms, beard, face and a bent hat
    float sway = 0.04f * sin(ph * 0.5f);
    float3 s = p - float3(0.52f, sway, 0.0f);
    float3 sq = float3(s.x, abs(s.y), s.z);
    float coat = ell(s - float3(0.0f, 0.0f, 1.28f), float3(0.40f, 0.43f, 0.52f));
    coat = sm_min(coat, cap(sq, float3(0.02f, 0.34f, 1.56f), float3(0.44f, 0.36f, 1.40f), 0.13f, 0.105f), 0.08f);
    r = pick(r, coat, 3.0f);
    r = pick(r, max(abs(coat) - 0.03f, abs(s.z - 1.18f) - 0.05f), 7.0f);
    r = pick(r, cap(sq, float3(0.42f, 0.36f, 1.41f), float3(0.47f, 0.36f, 1.40f), 0.13f, 0.13f), 4.0f);
    r = pick(r, length(sq - float3(0.60f, 0.35f, 1.40f)) - 0.10f, 7.0f);
    float3 hc = float3(0.08f, 0.0f, 2.00f);
    r = pick(r, length(s - hc) - 0.235f, 6.0f);
    float beard = ell(s - float3(0.20f, 0.0f, 1.83f), float3(0.19f, 0.22f, 0.27f));
    beard = sm_min(beard, length(sq - float3(0.29f, 0.09f, 1.97f)) - 0.075f, 0.05f);
    r = pick(r, beard + 0.012f * sin(38.0f * s.z) * sin(31.0f * s.y), 4.0f);
    r = pick(r, length(s - float3(0.33f, 0.0f, 2.03f)) - 0.045f, 6.0f);
    r = pick(r, length(sq - float3(0.285f, 0.085f, 2.085f)) - 0.026f, 7.0f);
    float hat = cap(s, float3(0.05f, 0.0f, 2.16f), float3(-0.10f, 0.0f, 2.48f), 0.225f, 0.11f);
    hat = sm_min(hat, cap(s, float3(-0.10f, 0.0f, 2.48f), float3(-0.42f, 0.0f, 2.42f), 0.11f, 0.045f), 0.07f);
    r = pick(r, hat, 3.0f);
    r = pick(r, tor(roty(s - float3(0.05f, 0.0f, 2.17f), 0.12f), 0.215f, 0.065f), 4.0f);
    r = pick(r, length(s - float3(-0.47f, 0.0f, 2.37f)) - 0.095f, 4.0f);
    return r;
}
"""

FIGURE_SOURCE = r"""
// params: W, H, x0, y0, cx, cy, f, scale, kind, phase, lead, bound, midx, midz,
//         eye xyz, ray right xyz, ray up xyz, ray back xyz, lamp xyz, centre xyz,
//         lamp gain, sky gain, cover
uint i = thread_position_in_grid.x;
int W = int(params[0]);
float px = params[2] + float(int(i) % W) + 0.5f, py = params[3] + float(int(i) / W) + 0.5f;
#define V(k) float3(params[k], params[k + 1], params[k + 2])
float3 eye = V(14), R = V(17), U = V(20), B = V(23), lamp = V(26), mid = V(29);
float3 dir = R * ((px - params[4]) / params[6]) - U * ((py - params[5]) / params[6]) - B;
float len = length(dir);
float3 rd = dir / len;
float3 c0 = float3(params[12], 0.0f, params[13]);
float bb = dot(eye - c0, rd), cc = dot(eye - c0, eye - c0) - params[11] * params[11];
float disc = bb * bb - cc;
float4 o = float4(0.0f);
float depth = 1e9f;
if (disc > 0.0f) {
    float t = max(-bb - sqrt(disc), 0.02f), end = -bb + sqrt(disc);
    float ph = params[9], lead = params[10];
    bool is_deer = params[8] < 0.5f;
    float2 h = float2(1.0f, 0.0f);
    float eps = max(0.0012f, 0.35f * t * len / params[6]);
    int k = 0;
    for (; k < 110 && t < end; ++k) {
        float3 p = eye + t * rd;
        h = is_deer ? deer(p, ph, lead) : sled(p, ph, lead);
        if (h.x < eps) break;
        t += h.x * 0.88f;
    }
    if (h.x < eps * 2.0f && t < end) {
        float3 p = eye + t * rd;
        float e = max(0.003f, eps);
        float2 u = float2(1.0f, -1.0f);
        #define F(q) (is_deer ? deer(q, ph, lead).x : sled(q, ph, lead).x)
        float3 n = normalize(u.xyy * F(p + u.xyy * e) + u.yyx * F(p + u.yyx * e)
                             + u.yxy * F(p + u.yxy * e) + u.xxx * F(p + u.xxx * e));
        float occ = clamp(F(p + n * 0.16f) / 0.16f, 0.0f, 1.0f);
        occ = 0.35f + 0.65f * occ;
        int m = int(h.y + 0.5f);
        float3 col = float3(0.30f, 0.135f, 0.055f);
        float shine = 0.10f, glow = 0.0f;
        if (m == 1) {
            float fur = kerr_fbm3(p * float3(9.0f, 22.0f, 22.0f));
            col *= 0.70f + 0.65f * fur;
            col = mix(col, float3(0.62f, 0.46f, 0.33f),
                      smoothstep(1.12f, 0.88f, p.z) * step(-0.6f, p.x) * step(0.80f, p.z) * 0.8f);
            col = mix(col, float3(0.70f, 0.55f, 0.42f), smoothstep(-0.78f, -0.90f, p.x));
        } else if (m == 2) { col = float3(0.62f, 0.44f, 0.26f); shine = 0.25f; }
        else if (m == 3) { col = float3(0.62f, 0.018f, 0.022f); shine = 0.45f; }
        else if (m == 4) { col = float3(0.92f, 0.94f, 1.0f) * (0.75f + 0.45f * kerr_fbm3(p * 16.0f)); shine = 0.05f; }
        else if (m == 5) { col = float3(1.0f, 0.60f, 0.17f); shine = 1.6f; }
        else if (m == 6) { col = float3(0.86f, 0.47f, 0.33f); }
        else if (m == 7) { col = float3(0.018f); shine = 0.7f; }
        else if (m == 8) { col = float3(1.0f, 0.03f, 0.02f); glow = 3.4f; }
        float3 v = -rd;
        float3 L = lamp - p;
        float r2 = dot(L, L);
        L /= sqrt(r2);
        float fall = params[32] * 9.0f / (3.0f + r2);
        float3 gold = float3(1.0f, 0.60f, 0.24f) * fall;
        float3 M = normalize(mid);
        float3 ice = float3(0.60f, 0.78f, 1.0f) * params[33];
        // Cool light from the snowman, and a softer fill from the snow below.
        float key = max(dot(n, L), 0.0f) * 0.9f + 0.10f;
        float moon = 0.85f * pow(max(0.5f + 0.5f * dot(n, M), 0.0f), 2.0f);
        float fill = 0.20f + 0.20f * max(-n.z, 0.0f) + 0.42f * max(dot(n, normalize(v + float3(0.0f, 0.0f, 0.7f))), 0.0f);
        float3 c = col * (gold * key + ice * (moon + fill)) * occ;
        float3 h1 = normalize(L + v), h2 = normalize(M + v);
        c += shine * mix(float3(1.0f), col, m == 5 ? 0.9f : 0.0f) * (
            gold * pow(max(dot(n, h1), 0.0f), 42.0f) + 0.9f * ice * pow(max(dot(n, h2), 0.0f), 30.0f));
        float rim = pow(1.0f - max(dot(n, v), 0.0f), 3.0f);
        c += rim * (0.40f * ice + 0.10f * gold) * occ;
        c += col * glow;
        o = float4(c, params[34]);
        depth = t / len * params[7];
    }
}
out[i * 5u] = o.r; out[i * 5u + 1u] = o.g; out[i * 5u + 2u] = o.b;
out[i * 5u + 3u] = o.a; out[i * 5u + 4u] = depth;
"""

SNOWMAN_SHAPES = SHAPES + r"""
// Units of 100 scene units. +x is the way the snowman faces.
// Each lobe is an egg, 5.1 tall and about 1.5 in radius, narrow at the centre.
inline float lobes(float3 p, float low, float H) {
    float z = p.z >= 0.0f ? p.z : -p.z / max(low, 0.02f);
    float w = 0.74f + 0.46f * clamp(z / H, 0.0f, 1.0f);
    return ell(float3(p.xy / w, z - 0.5f * H), float3(1.50f, 1.50f, 0.5f * H)) * 0.72f;
}
// Two tiers, one for each lobe: the body below the galaxy, the head above.
inline float balls(float3 p) {
    return sm_min(length(p - float3(0.0f, 0.0f, -2.30f)) - 2.65f,
                  length(p - float3(0.0f, 0.0f, 1.75f)) - 1.95f, 0.16f);
}
inline float2 snowman(float3 at, float melt, float low, float dress, float H, float K) {
    float3 p = at / K;  // K: his size against the real bubbles
    float d = balls(p) * K;
    if (melt > 0.0f) d = mix(d, max(lobes(at, low, H), -0.30f), melt);  // even depth, so no peak forms
    float2 r = float2(d / K, 1.0f);
    if (dress < 0.02f) return float2(d, 1.0f);
    float g = (1.0f - dress) * 0.9f;  // clothes shrink away
    float3 q = float3(p.x, abs(p.y), p.z);
    r = pick(r, length(q - float3(1.68f, 0.62f, 2.42f)) - 0.22f + g, 7.0f);
    r = pick(r, cap(p, float3(1.80f, 0.0f, 1.88f), float3(3.45f, 0.08f, 1.72f), 0.29f, 0.045f) + g, 9.0f);
    for (int k = 0; k < 3; ++k) {
        float y = 0.17f + 0.35f * float(k);
        float z = 1.02f + 0.42f * y * y;
        r = pick(r, length(q - float3(sqrt(3.72f - y * y - (z - 1.75f) * (z - 1.75f)), y, z)) - 0.125f + g, 7.0f);
        float bz = -1.25f - 0.90f * float(k);
        r = pick(r, length(p - float3(sqrt(6.95f - (bz + 2.30f) * (bz + 2.30f)), 0.0f, bz)) - 0.19f + g, 7.0f);
    }
    // scarf at the waist of the 8, with one hanging end
    float3 s = p - float3(0.0f, 0.0f, 0.26f);
    float sc = (length(float2(length(s.xy) - 1.20f, s.z * 0.85f)) - 0.34f) * 0.9f;
    float3 e = roty(p - float3(1.90f, 0.72f, -0.50f), 0.52f);
    sc = min(sc, rbox(e, float3(0.10f, 0.30f, 0.90f), 0.08f));
    r = pick(r, sc + g, 3.0f);
    // top hat with a red band; its top is the tip of the upper bubble
    float3 h = roty(p - float3(-0.06f, 0.0f, 3.36f), -0.07f);
    float hr = length(h.xy);
    float brim = max(hr - 1.62f, abs(h.z) - 0.07f) - 0.03f;
    float crown = max(hr - 1.04f - 0.05f * h.z, abs(h.z - 0.80f) - 0.82f) - 0.04f;
    r = pick(r, min(brim, crown) + g, 7.0f);
    r = pick(r, max(hr - 1.13f, abs(h.z - 0.24f) - 0.15f) + g, 3.0f);
    // twig arms, raised above the disc
    float tw = cap(q, float3(0.10f, 1.75f, -0.70f), float3(0.35f, 3.70f, 0.85f), 0.11f, 0.065f);
    tw = min(tw, cap(q, float3(0.31f, 3.35f, 0.57f), float3(0.42f, 3.55f, 1.40f), 0.060f, 0.035f));
    tw = min(tw, cap(q, float3(0.31f, 3.35f, 0.57f), float3(0.25f, 4.05f, 0.62f), 0.060f, 0.035f));
    r = pick(r, tw + g, 2.0f);
    r.x *= K;
    return r;
}
"""

SNOWMAN_SOURCE = r"""
// params: W, H, cx, cy, f, melt, low, dress, bubble height, time, solid, glow,
//         eye xyz, right xyz, up xyz, back xyz, lamp xyz, sunk, drop, size
uint i = thread_position_in_grid.x;
int W = int(params[0]);
float px = float(int(i) % W) + 0.5f, py = float(int(i) / W) + 0.5f;
#define V(k) float3(params[k], params[k + 1], params[k + 2])
float3 eye = V(12), R = V(15), U = V(18), B = V(21), lamp = V(24);
float melt = params[5], low = params[6], dress = params[7], H = params[8], K = params[29];
float3 dir = R * ((px - params[2]) / params[4]) - U * ((py - params[3]) / params[4]) - B;
float len = length(dir);
float3 rd = dir / len;
float bb = dot(eye, rd), cc = dot(eye, eye) - 6.2f * 6.2f;
float disc = bb * bb - cc;
float4 o = float4(0.0f);
float depth = 1e9f;
if (disc > 0.0f) {
    float start = max(-bb - sqrt(disc), 0.02f), end = -bb + sqrt(disc);
    if (params[10] > 0.004f) {
        float t = start;
        float2 h = float2(1.0f, 0.0f);
        float eps = max(0.002f, 0.4f * t * len / params[4]);
        for (int k = 0; k < 120 && t < end; ++k) {
            h = snowman(eye + t * rd, melt, low, dress, H, K);
            if (h.x < eps) break;
            t += h.x * 0.85f;
        }
        if (h.x < eps * 2.0f && t < end) {
            float3 p = eye + t * rd;
            float e = max(0.006f, eps);
            float2 u = float2(1.0f, -1.0f);
            #define G(q) snowman(q, melt, low, dress, H, K).x
            float3 n = normalize(u.xyy * G(p + u.xyy * e) + u.yyx * G(p + u.yyx * e)
                                 + u.yxy * G(p + u.yxy * e) + u.xxx * G(p + u.xxx * e));
            float occ = 0.30f + 0.70f * clamp(G(p + n * 0.35f) / 0.35f, 0.0f, 1.0f);
            int m = int(h.y + 0.5f);
            float3 v = -rd, L = normalize(lamp);
            float key = max(dot(n, L), 0.0f);
            float rim = pow(1.0f - max(dot(n, v), 0.0f), 2.6f);
            float3 c;
            if (m == 1) {
                float lump = kerr_fbm3(p * 3.1f), grain = kerr_fbm3(p * 17.0f);
                float shade = clamp(key * 0.92f + 0.06f + 0.75f * (lump - 0.47f) + 0.25f * (grain - 0.47f), 0.0f, 1.3f);
                c = mix(float3(0.022f, 0.058f, 0.20f), float3(0.40f, 0.52f, 0.72f), shade * shade * 0.75f + 0.25f * shade) * occ;
                // Warm light of the galaxy's core on the lowest ball.
                c += float3(0.60f, 0.27f, 0.08f) * exp(-abs(p.z) / 0.85f) * (0.4f + 0.6f * max(0.4f - n.z * sign(p.z), 0.0f));
                c += float3(0.22f, 0.42f, 0.95f) * rim * 1.1f;
                // Star specks set in the snow.
                float3 g = p * 11.0f;
                float3 cell = floor(g);
                float pickd = kerr_hash3(cell + 3.7f);
                float3 off = fract(g) - 0.5f - 0.5f * (float3(kerr_hash3(cell + 9.1f), kerr_hash3(cell + 17.3f), kerr_hash3(cell + 29.9f)) - 0.5f);
                float tw = 0.6f + 0.4f * sin(params[9] * (1.0f + 3.0f * kerr_hash3(cell + 51.0f)) + 40.0f * pickd);
                c += float3(0.85f, 0.93f, 1.0f) * step(0.80f, pickd) * tw * 2.2f * exp(-dot(off, off) * 46.0f);
            } else {
                float3 col = float3(0.012f, 0.014f, 0.020f);
                float shine = 0.35f;
                if (m == 3) {
                    float ang = atan2(p.y, p.x);
                    float hz = p.z / K;
                    float st = hz < -0.12f ? step(0.5f, fract(hz * 1.9f)) : step(0.5f, fract(ang * 2.6f + hz * 1.4f));
                    col = mix(float3(0.62f, 0.015f, 0.02f), float3(0.75f, 0.70f, 0.62f), st * step(hz, 3.0f));
                    shine = 0.08f;
                } else if (m == 9) { col = float3(1.0f, 0.24f, 0.02f); shine = 0.15f; }
                else if (m == 2) { col = float3(0.16f, 0.075f, 0.03f); shine = 0.05f; }
                c = col * (1.15f * key + 0.34f) * occ + rim * float3(0.16f, 0.26f, 0.50f) * 0.55f;
                c += shine * float3(0.8f, 0.9f, 1.0f) * pow(max(dot(n, normalize(L + v)), 0.0f), 26.0f);
            }
            // Close to the snow, he stands in it up to the waist.
            o = float4(c, params[10] * (1.0f - params[27] * smoothstep(0.05f, -0.55f, p.z - params[28])));
            depth = t / len * 100.0f;
        }
    }
    if (params[11] > 0.004f) {
        // The real thing: two hollow-looking lobes, brightest at their edges.
        float3 sum = float3(0.0f);
        int N = 96;
        float jit = kerr_hash3(float3(px, py, params[9] * 7.0f));
        float dt = (end - start) / float(N);
        for (int k = 0; k < N; ++k) {
            float t = start + (float(k) + jit) * dt;
            float3 p = eye + t * rd;
            float d = snowman(p, melt, low, 0.0f, H, K).x;
            float edge = exp(-abs(d) / 0.055f);
            float inside = smoothstep(0.03f, -0.10f, d);
            if (edge < 0.004f && inside <= 0.0f) continue;
            float3 q = p * 1.9f + float3(0.0f, 0.0f, -0.10f * params[9] * sign(p.z));
            float fog = kerr_fbm3(q + 1.3f * kerr_fbm3(q * 0.9f + 5.0f));
            float wisp = smoothstep(0.36f, 0.68f, fog);
            float tall = clamp(abs(p.z) / H, 0.0f, 1.0f);
            float3 tint = mix(float3(1.0f, 0.36f, 0.62f), float3(0.52f, 0.26f, 1.0f), tall);
            sum += dt * tint * ((0.95f * edge * (0.18f + 1.3f * wisp) + 0.17f * inside * pow(wisp, 3.0f)) * (0.62f + 0.75f * tall));
        }
        o.rgb = o.rgb * o.a + sum * params[11];
        out[i * 5u + 4u] = depth;
    } else {
        o.rgb *= o.a;
    }
}
out[i * 5u] = o.r; out[i * 5u + 1u] = o.g; out[i * 5u + 2u] = o.b;
out[i * 5u + 3u] = o.a; out[i * 5u + 4u] = depth;
"""

SNOW_SOURCE = r"""
// The snow close to the sled: drifts, two runner grooves and a ploughed bank.
// params: W, H, cx, cy, f, path, scale, reach, R0, plane z, slope, lamp gain,
//         eye xyz, right xyz, up xyz, back xyz, lamp xyz, strength
uint i = thread_position_in_grid.x;
int W = int(params[0]);
float px = float(int(i) % W) + 0.5f, py = float(int(i) / W) + 0.5f;
#define V(k) float3(params[k], params[k + 1], params[k + 2])
float3 eye = V(12), R = V(15), U = V(18), B = V(21), lamp = V(24);
float3 dir = R * ((px - params[2]) / params[4]) - U * ((py - params[3]) / params[4]) - B;
float s = params[5], S = params[6], reach = params[7], R0 = params[8];
float4 o = float4(0.0f);
float depth = 1e9f;
float t = (params[9] - eye.z) / dir.z;
#define HEIGHT(a, l) snow_height(a, l, s, S)
if (dir.z < 0.0f && t > 0.0f) {
    float a = 0.0f, l = 0.0f, h = 0.0f;
    for (int k = 0; k < 5; ++k) {
        float3 p = eye + t * dir;
        float rad = length(p.xy);
        // Distance ahead of the sled, and to its left.
        float ang = atan2(p.y * cos(s / R0) + p.x * sin(s / R0), -(p.x * cos(s / R0) - p.y * sin(s / R0)));
        a = ang * R0; l = rad - R0;
        h = HEIGHT(a, l) + params[9] + params[10] * a;
        t = mix(t, (h - eye.z) / dir.z, 0.8f);
    }
    float3 p = eye + t * dir;
    // The side toward us falls into the dark sooner, so the sled has its own pool of light.
    float far = length(float2(a - 2.0f * S, l > 0.0f ? l * params[28] : l)) / reach;
    float fade = params[27] * exp(-far * far * 1.1f);
    if (fade > 0.003f && t > 0.0f) {
        float e = max(0.02f * S, 0.8f * t / params[4]);
        float ha = (HEIGHT(a + e, l) - HEIGHT(a - e, l)) / (2.0f * e);
        float hl = (HEIGHT(a, l + e) - HEIGHT(a, l - e)) / (2.0f * e);
        // Local axes: ahead, left, up.
        float th = s / R0 + a / R0;
        float3 A = float3(sin(th), cos(th), 0.0f), Lf = float3(-cos(th), sin(th), 0.0f);
        float3 n = normalize(-ha * A - hl * Lf + float3(0.0f, 0.0f, 1.0f));
        float3 v = -normalize(dir);
        float3 L = lamp - p;
        float r2 = dot(L, L) / (S * S);
        L = normalize(L);
        float3 M = normalize(float3(-p.xy, 260.0f));
        float gold = params[11] * 7.0f / (2.2f + r2) * (0.10f + 0.90f * max(dot(n, L), 0.0f));
        float moon = pow(max(dot(n, M), 0.0f), 1.6f);
        float grain = kerr_fbm3(float3((a + s) * 5.0f, l * 5.0f, 1.7f));
        float3 c = float3(0.10f, 0.19f, 0.42f) * (0.10f + 0.80f * moon) * (0.65f + 0.7f * grain);
        c += float3(1.0f, 0.50f, 0.17f) * gold * (0.7f + 0.6f * grain);
        o = float4(c, fade);
        depth = t;
    }
}
out[i * 5u] = o.r; out[i * 5u + 1u] = o.g; out[i * 5u + 2u] = o.b;
out[i * 5u + 3u] = o.a; out[i * 5u + 4u] = depth;
"""

SNOW_SHAPES = r"""
// a: distance ahead of the sled, l: distance to its left, scene units.
inline float snow_height(float a, float l, float s, float S) {
    float x = a / S, y = abs(l) / S;
    float w = (a + s) * 0.16f;
    float h = 1.15f * (kerr_vnoise3(float3(w, l * 0.16f, 3.0f)) - 0.5f)
            + 0.34f * (kerr_vnoise3(float3(w * 3.1f, l * 0.50f, 8.0f)) - 0.5f)
            + 0.07f * (kerr_vnoise3(float3(w * 13.0f, l * 2.1f, 5.0f)) - 0.5f);
    // The team runs on a flat lane; behind the runners the snow is cut open.
    float lane = exp(-pow(y / 2.3f, 4.0f));
    h *= 1.0f - 0.92f * lane;
    float cut = smoothstep(1.5f, 0.7f, x);
    float rough = kerr_fbm3(float3((a + s) * 2.6f, l * 2.6f, 2.0f)) - 0.47f;
    float dig = -0.17f * exp(-pow((y - 0.62f) / 0.24f, 2.0f));
    float bank = 0.17f * exp(-pow((y - 1.15f) / 0.34f, 2.0f)) + 0.08f * exp(-pow(y / 0.30f, 2.0f));
    h += S * cut * (dig + bank * (1.0f + 0.6f * rough));
    return h;
}
"""
