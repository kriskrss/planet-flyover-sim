"""Parts for films about spacecraft: a drawn Voyager and glowing shells.

The spacecraft is a small solid model written as distances (no outside model or
picture): the 3.7 m dish, ten-sided body, golden record, 13 m magnetometer boom,
power units, camera arm and two long antennas. One unit is the dish's radius.
Its dish always points at the Sun, close to Earth's direction once far away.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.kerr_raytracer_mlx import _METAL_HEADER

REACH = 7.4  # the longest boom, in dish radii
CRAFT_HEADER = _METAL_HEADER + r"""
inline float v_cap(float3 p, float3 a, float3 b, float r) {
    float3 q = p - a, d = b - a;
    return length(q - d * clamp(dot(q, d) / dot(d, d), 0.0f, 1.0f)) - r;
}
inline float v_box(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}
inline float2 v_min(float2 a, float2 b) { return a.x < b.x ? a : b; }
// Three rails and cross bars, like the real lattice booms.
inline float v_lattice(float3 p, float3 a, float3 b, float w, float r) {
    float3 d = normalize(b - a);
    float3 e = normalize(cross(d, float3(0.31f, 0.2f, 0.93f))), f = cross(d, e);
    float len = length(b - a), s = clamp(dot(p - a, d), 0.0f, len);
    float3 q = p - a - d * s;
    float2 c = float2(dot(q, e), dot(q, f));
    float o = 1e5f;
    for (int k = 0; k < 3; k++) {
        float g = 2.0943951f * k;
        o = min(o, length(float3(c - w * float2(cos(g), sin(g)), dot(p - a, d) - s)) - r);
    }
    float cell = 3.2f * w, h = fract(s / cell) * cell - 0.5f * cell;
    float ring = max(abs(length(c) - 0.72f * w) - 0.8f * r, abs(h) - 0.8f * r);
    return min(o, max(ring, abs(dot(p - a, d) - 0.5f * len) - 0.5f * len));
}
// Distance and material: 1 white dish, 2 dark body, 3 gold, 4 grey metal, 5 power unit.
inline float2 v_map(float3 p) {
    float2 o = float2(1e5f, 0.0f);
    float rho = length(p.xy);
    // Dish: a shallow bowl that opens toward +z.
    float bowl = 0.36f * min(rho, 1.0f) * min(rho, 1.0f);
    float dish = max(abs(p.z - bowl) * 0.80f - 0.016f, rho - 1.0f);
    o = v_min(o, float2(dish, 1.0f));
    o = v_min(o, float2(length(float2(rho - 1.0f, p.z - 0.36f)) - 0.022f, 1.0f));
    // Small mirror held over the dish by three struts.
    o = v_min(o, float2(max(length(p - float3(0, 0, 0.86f)) - 0.17f, 0.80f - p.z), 1.0f));
    for (int k = 0; k < 3; k++) {
        float g = 2.0943951f * k + 0.5f;
        o = v_min(o, float2(v_cap(p, float3(0.66f * cos(g), 0.66f * sin(g), 0.16f),
                                  float3(0.10f * cos(g), 0.10f * sin(g), 0.86f), 0.014f), 4.0f));
    }
    o = v_min(o, float2(max(rho - 0.13f * (1.0f - 0.8f * p.z), abs(p.z - 0.18f) - 0.18f), 4.0f));
    // Ten-sided body behind the dish.
    float a = atan2(p.y, p.x), sec = 0.62831853f;
    float side = rho * cos(fmod(a + 6.2831853f, sec) - 0.5f * sec);
    float bus = max(side - 0.47f, abs(p.z + 0.42f) - 0.13f);
    o = v_min(o, float2(bus, 2.0f));
    o = v_min(o, float2(max(rho - 0.30f, abs(p.z + 0.16f) - 0.16f), 4.0f));
    // Golden record on one side of the body.
    float g0 = -0.5f * sec;
    float3 n = float3(cos(g0), sin(g0), 0.0f), q = p - n * 0.485f - float3(0, 0, -0.42f);
    float al = dot(q, n);
    o = v_min(o, float2(max(length(q - n * al) - 0.115f, abs(al) - 0.02f), 3.0f));
    // The 13 m magnetometer boom.
    float3 m0 = float3(-0.42f, -0.20f, -0.42f), m1 = float3(-6.2f, -3.35f, -0.62f);
    o = v_min(o, float2(v_lattice(p, m0, m1, 0.062f, 0.013f), 4.0f));
    o = v_min(o, float2(v_box(p - m1, float3(0.09f)), 1.0f));
    o = v_min(o, float2(v_box(p - mix(m0, m1, 0.54f), float3(0.08f)), 1.0f));
    // Power units in a row on their own boom.
    float3 r0 = float3(-0.35f, 0.32f, -0.45f), r1 = float3(-1.25f, 1.25f, -0.72f);
    o = v_min(o, float2(v_cap(p, r0, r1, 0.030f), 4.0f));
    float3 rd = normalize(float3(-0.72f, 0.66f, -0.20f));
    for (int k = 0; k < 3; k++) {
        float3 c = r1 + rd * (0.18f + 0.33f * k), u = p - c;
        float s = dot(u, rd);
        float3 w = u - rd * s;
        float3 e = normalize(cross(rd, float3(0, 0, 1))), f = cross(rd, e);
        float ang = atan2(dot(w, f), dot(w, e));
        float fin = 0.115f + 0.045f * smoothstep(0.5f, 0.9f, cos(6.0f * ang));
        o = v_min(o, float2(max(length(w) - fin, abs(s) - 0.142f) * 0.7f, 5.0f));
    }
    // Science arm with the camera platform.
    float3 s0 = float3(0.38f, 0.22f, -0.42f), s1 = float3(1.62f, 0.95f, -0.62f);
    o = v_min(o, float2(v_lattice(p, s0, s1, 0.070f, 0.014f), 4.0f));
    o = v_min(o, float2(v_box(p - s1 - float3(0.12f, 0.06f, 0.0f), float3(0.15f, 0.12f, 0.17f)), 2.0f));
    o = v_min(o, float2(v_cap(p, s1 + float3(0.05f, 0.2f, 0.0f), s1 + float3(0.50f, 0.38f, 0.10f), 0.070f), 1.0f));
    o = v_min(o, float2(v_cap(p, s1 + float3(0.12f, 0.02f, -0.18f), s1 + float3(0.44f, 0.14f, -0.12f), 0.055f), 4.0f));
    o = v_min(o, float2(v_box(p - mix(s0, s1, 0.55f) - float3(0, 0, 0.14f), float3(0.10f, 0.08f, 0.08f)), 3.0f));
    // Two 10 m whip antennas in a V.
    float3 w0 = float3(-0.10f, -0.45f, -0.48f);
    o = v_min(o, float2(v_cap(p, w0, float3(2.75f, -4.3f, -1.15f), 0.012f), 4.0f));
    o = v_min(o, float2(v_cap(p, w0, float3(-2.3f, -3.6f, -2.9f), 0.012f), 4.0f));
    return o;
}
"""
# p: W,H,x0,y0,cx,cy,r_px, right3,up3,back3, ex3,ey3,ez3, sun3, key3, eye distance
CRAFT_SOURCE = r"""
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 q = float2(p[2] + float(int(i) % W) + 0.5f - p[4],
                  p[5] - (p[3] + float(int(i) / W) + 0.5f)) / p[6];
float3 R = float3(p[7], p[8], p[9]), U = float3(p[10], p[11], p[12]), B = float3(p[13], p[14], p[15]);
float3x3 M = transpose(float3x3(float3(p[16], p[17], p[18]), float3(p[19], p[20], p[21]),
                                float3(p[22], p[23], p[24])));
float3 L = M * float3(p[25], p[26], p[27]), K = M * float3(p[28], p[29], p[30]);
float eye = p[31];
float3 ro = M * (B * eye), rd = M * normalize(q.x * R + q.y * U - eye * B);
float t = eye - 8.6f, px = 1.0f / p[6], near = 1e5f;
float2 h = float2(1.0f, 0.0f);
bool hit = false;
for (int k = 0; k < 150 && t < eye + 8.6f; k++) {
    h = v_map(ro + rd * t);
    if (h.x < 0.0012f) { hit = true; break; }
    near = min(near, h.x);
    t += max(h.x * 0.88f, 0.0012f);
}
float3 c = float3(0.0f);
if (hit) {
    float3 x = ro + rd * t;
    float2 e = float2(0.0022f, 0.0f);
    float3 n = normalize(float3(v_map(x + e.xyy).x - v_map(x - e.xyy).x,
                                v_map(x + e.yxy).x - v_map(x - e.yxy).x,
                                v_map(x + e.yyx).x - v_map(x - e.yyx).x));
    if (dot(n, rd) > 0.0f) n = -n;
    float shade = 1.0f, s = 0.05f;
    for (int k = 0; k < 28; k++) {
        float d = v_map(x + K * s + n * 0.01f).x;
        shade = min(shade, 12.0f * d / s);
        s += clamp(d, 0.03f, 0.35f);
        if (shade < 0.02f || s > 4.0f) break;
    }
    shade = clamp(shade, 0.0f, 1.0f);
    float3 col = float3(0.80f, 0.82f, 0.84f);
    float gloss = 24.0f, shine = 0.25f;
    if (h.y == 1.0f) {
        // Faint panel seams on the dish.
        float rho = length(x.xy), a = atan2(x.y, x.x) * 12.0f / 6.2831853f;
        float seam = smoothstep(0.0f, 0.05f, abs(fract(a) - 0.5f) * rho)
                   * smoothstep(0.0f, 0.012f, abs(rho - 0.55f));
        col *= mix(0.82f, 1.0f, seam);
    } else if (h.y == 2.0f) {
        col = mix(float3(0.10f, 0.10f, 0.115f), float3(0.34f, 0.25f, 0.11f),
                  smoothstep(0.45f, 0.75f, kerr_vnoise3(x * 9.0f))); shine = 0.6f;
    } else if (h.y == 3.0f) { col = float3(1.0f, 0.62f, 0.16f); shine = 1.3f; gloss = 14.0f; }
    else if (h.y == 4.0f) { col = float3(0.52f, 0.55f, 0.60f); shine = 0.5f; }
    else if (h.y == 5.0f) { col = float3(0.30f, 0.30f, 0.32f); shine = 0.5f; }
    float open = clamp(v_map(x + n * 0.16f).x / 0.16f, 0.25f, 1.0f);
    float3 half_ = normalize(K - rd);
    c = col * (1.30f * max(dot(n, K), 0.0f) * shade * float3(1.0f, 0.95f, 0.88f)
               + 0.42f * max(dot(n, L), 0.0f) * float3(1.0f, 0.80f, 0.55f)
               + (0.10f + 0.10f * max(dot(n, -K), 0.0f)) * open * float3(0.62f, 0.78f, 1.0f));
    c += shine * pow(max(dot(n, half_), 0.0f), gloss) * shade * float3(1.0f, 0.95f, 0.85f);
    c += 0.20f * pow(1.0f - max(dot(n, -rd), 0.0f), 3.0f) * float3(0.45f, 0.70f, 1.0f) * open;
}
// Thin parts smaller than a pixel dim instead of breaking up.
float cover = hit ? 1.0f : clamp(0.42f - near / px, 0.0f, 0.42f);
if (!hit) c = cover * float3(0.42f, 0.46f, 0.52f);
out[i * 4] = c.x; out[i * 4 + 1] = c.y; out[i * 4 + 2] = c.z; out[i * 4 + 3] = cover;
"""
# p: W,H,cx,cy,f, axes9, camera-to-centre3, radius, rgb3, level, t, pierce3, pierce strength, age
SHELL_SOURCE = r"""
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float3 X = float3(p[5], p[6], p[7]), Y = float3(p[8], p[9], p[10]), Z = float3(p[11], p[12], p[13]);
float3 d = normalize((float(int(i) % W) + 0.5f - p[2]) * X
                     + (p[3] - float(int(i) / W) - 0.5f) * Y - p[4] * Z);
// Everything in shell radii, so the numbers stay small at any scale.
float3 o = -float3(p[14], p[15], p[16]) / p[17], c = float3(p[18], p[19], p[20]);
float3 hitn = float3(p[23], p[24], p[25]);
float b = dot(o, d);
float miss2 = max(dot(o, o) - b * b, 0.0f), D = 1.0f - miss2;
float3 light = float3(0.0f);
if (D > 0.0f) {
    float s = sqrt(D);
    for (int k = 0; k < 2; k++) {
        float t = k == 0 ? -b - s : -b + s;
        if (t <= 0.0f) continue;
        float3 n = o + d * t;
        float graze = 1.0f - s;                     // 1 at the outline, 0 in the middle
        float3 w = n * 3.2f + float3(0.0f, 0.0f, 0.10f * p[22]);
        float wisp = kerr_fbm3(w + 1.6f * kerr_fbm3(w * 1.7f + 5.0f));
        float veil = smoothstep(0.38f, 0.72f, wisp);
        float edge = 0.95f * pow(graze, 3.2f) + 0.10f * pow(graze, 1.2f);
        light += c * p[21] * (edge * (0.25f + 1.1f * veil) + 0.022f * veil * veil);
        if (p[26] > 0.0f) {
            float far = acos(clamp(dot(n, hitn), -1.0f, 1.0f));
            float ring = exp(-pow((far - 0.20f * p[27]) / (0.014f + 0.018f * p[27]), 2.0f));
            float glow = exp(-far * far / 0.0045f);
            light += p[26] * (c * 0.9f + 0.25f) * (0.55f * ring * exp(-0.9f * p[27])
                     + 0.50f * glow * exp(-1.3f * p[27]));
        }
    }
}
out[i * 3] = light.x; out[i * 3 + 1] = light.y; out[i * 3 + 2] = light.z;
"""


def make_kernels(m: Any) -> tuple[Any, Any]:
    return (m.fast.metal_kernel(name="kit_craft", input_names=["p"], output_names=["out"],
                                header=CRAFT_HEADER, source=CRAFT_SOURCE),
            m.fast.metal_kernel(name="kit_shell", input_names=["p"], output_names=["out"],
                                header=_METAL_HEADER, source=SHELL_SOURCE))


def craft_axes(sunward: np.ndarray, turn: float) -> np.ndarray:
    """Rows: the spacecraft's own x, y and dish direction, in scene directions."""
    z = sunward / max(float(np.linalg.norm(sunward)), 1e-12)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(z, x)
    c, s = math.cos(turn), math.sin(turn)
    return np.stack([c * x + s * y, c * y - s * x, z])


def draw_craft(r: Any, b: dict[str, Any], cam: dict[str, Any], sun: np.ndarray, turn: float
               ) -> tuple[Any, Any] | None:
    """(light, coverage) of the spacecraft, drawn in its own window."""
    m, size = r.m, b["r_px"]
    half = REACH * size + 6.0
    x0, x1 = max(0, int(b["x"] - half)), min(r.w, int(b["x"] + half) + 1)
    y0, y1 = max(0, int(b["y"] - half)), min(r.h, int(b["y"] + half) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4 or size < 0.8:
        return None
    w, h = x1 - x0, y1 - y0
    sunward = sun - b["p"]
    ax = cam["axes"]
    key = 0.55 * ax[2] - 0.62 * ax[0] + 0.56 * ax[1]
    sunward = sunward / max(float(np.linalg.norm(sunward)), 1e-12)
    out = r.craft_kernel(
        inputs=[m.array(np.array([
            w, h, x0, y0, b["x"], b["y"], size, *ax.reshape(-1),
            *craft_axes(sunward, turn).reshape(-1), *sunward,
            *(key / np.linalg.norm(key)), 26.0], dtype=np.float32))],
        grid=(w * h, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(w * h * 4,)],
        output_dtypes=[m.float32])[0].reshape(h, w, 4)
    out = m.pad(out, [(y0, r.h - y1), (x0, r.w - x1), (0, 0)])
    return out[..., :3], out[..., 3:]


def shown(part: Any, t: float) -> float:
    """0 to 1: how far a part has faded in, and out again."""
    a = 1.0 if part.show_sec <= 0 else min(max((t - part.show_sec) / 1.5, 0.0), 1.0)
    if part.hide_sec is not None:
        a *= min(max((part.hide_sec - t) / 1.5, 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


def make_grains(s: Any, seed: int) -> dict[str, np.ndarray]:
    """Icy specks spread through a thick shell, evenly in log distance."""
    rng = np.random.default_rng(80 + seed)
    d = rng.normal(size=(s.count, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lo, hi = np.log(s.radius)
    r = np.exp(lo + (hi - lo) * rng.random(s.count) ** 0.30)
    tint = np.asarray(s.colour) * (1.0 + rng.uniform(-0.25, 0.2, (s.count, 1)))
    return {"p": d * r[:, None], "rgb": tint * (0.25 + rng.pareto(2.2, s.count).clip(
        0.0, 10.0) * (0.15 + 0.85 * (r / s.radius[1]) ** 0.5))[:, None], "turn": 0.02 * (s.radius[0] / r) ** 0.3}
