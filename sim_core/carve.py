"""Carves a landscape: rain, running water, falling rock, and hard and soft layers.

Starts from a raised plain with cracks in it and lets erosion do the rest, so cliffs,
gullies, fans of rubble and flat benches come out of the physics and are not painted.
The ground is invented. Its shapes follow how real ground wears down.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.kerr_raytracer_mlx import require_mlx

_HEAD = r"""
#include <metal_stdlib>
using namespace metal;
static inline int at(int x, int y, int n) { return clamp(y, 0, n-1) * n + clamp(x, 0, n-1); }
// Resistance of the layer at this height: 0 soft, 1 hard.
static inline float hard(float h, float warp, float thick) {
    float a = (h + warp) / thick;
    float b = 0.5f + 0.5f * sin(6.2831853f * a) ;
    float c = 0.5f + 0.5f * sin(6.2831853f * (a * 0.37f + 0.3f));
    float d = 0.5f + 0.5f * sin(6.2831853f * (a * 2.63f + 0.7f));
    return smoothstep(0.42f, 0.62f, 0.5f * b + 0.32f * c + 0.18f * d);
}
"""
# Everything is in cells: heights are divided by the cell size.
_FLOW = r"""
uint i = thread_position_in_grid.x; int n = N; int x = int(i) % n, y = int(i) / n;
float H = h[i] + w[i];
int nb[4] = {at(x-1,y,n), at(x+1,y,n), at(x,y-1,n), at(x,y+1,n)};
float s = 0.0f, o[4];
for (int k = 0; k < 4; ++k) {
    o[k] = max(0.0f, 0.985f * f[i*4+k] + 0.10f * (H - h[nb[k]] - w[nb[k]]));
    if (nb[k] == int(i)) o[k] = 0.02f * w[i];
    s += o[k];
}
float cap = min(1.0f, w[i] / max(s, 1e-9f));
for (int k = 0; k < 4; ++k) out[i*4+k] = o[k] * cap;
"""
_WEAR = r"""
uint i = thread_position_in_grid.x; int n = N; int x = int(i) % n, y = int(i) / n;
int L = at(x-1,y,n), R = at(x+1,y,n), U = at(x,y-1,n), D = at(x,y+1,n);
float in = (x > 0 ? f[L*4+1] : 0.0f) + (x < n-1 ? f[R*4] : 0.0f) + (y > 0 ? f[U*4+3] : 0.0f) + (y < n-1 ? f[D*4+2] : 0.0f);
float ou = f[i*4] + f[i*4+1] + f[i*4+2] + f[i*4+3];
float w1 = max(w[i] + in - ou, 0.0f);
float wm = 0.5f * (w[i] + w1);
float vx = 0.5f * ((x > 0 ? f[L*4+1] : 0.0f) - f[i*4] + f[i*4+1] - (x < n-1 ? f[R*4] : 0.0f)) / max(wm, 0.02f);
float vy = 0.5f * ((y > 0 ? f[U*4+3] : 0.0f) - f[i*4+2] + f[i*4+3] - (y < n-1 ? f[D*4+2] : 0.0f)) / max(wm, 0.02f);
float2 v = float2(vx, vy); float sp = length(v);
if (sp > 1.0f) { v /= sp; sp = 1.0f; }
float2 g = 0.5f * float2(h[R] - h[L], h[D] - h[U]);
float slope = length(g) / sqrt(1.0f + dot(g, g));
float carry = c[0] * max(slope, 0.004f) * sp * clamp(wm * 8.0f, 0.0f, 1.0f);
float tough = 1.0f - 0.93f * hard(h[i], warp[i], c[3]);
// Mud arrives with the water, from where the water was.
float2 q = float2(x, y) - v; int2 q0 = int2(floor(q)); float2 k = q - float2(q0);
float mud = mix(mix(s[at(q0.x,q0.y,n)], s[at(q0.x+1,q0.y,n)], k.x),
                mix(s[at(q0.x,q0.y+1,n)], s[at(q0.x+1,q0.y+1,n)], k.x), k.y);
// Water can't dig a hole deeper than the way out of it.
float low = min(min(h[L], h[R]), min(h[U], h[D]));
float dh = carry > mud ? min(c[1] * tough * (carry - mud), clamp(0.5f * (h[i] - low), 0.0f, 0.25f)) : -min(c[2] * (mud - carry), 0.25f);
hh[i] = h[i] - dh; ss[i] = mud + dh;
ww[i] = w1 * (1.0f - c[4]) + c[5] * rain[i];
"""
_FALL = r"""
uint i = thread_position_in_grid.x; int n = N; int x = int(i) % n, y = int(i) / n;
float me = h[i], got = 0.0f;
for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) {
    if (a == 0 && b == 0) continue;
    int j = at(x+b, y+a, n); if (j == int(i)) continue;
    float far = (a != 0 && b != 0) ? 1.41421f : 1.0f;
    float d = h[j] - me;                      // over what this layer can hold, rock slides
    float top = d > 0.0f ? h[j] : me, wp = d > 0.0f ? warp[j] : warp[i];
    float hold = far * mix(c[6], c[7], hard(top, wp, c[3]));
    got += sign(d) * max(abs(d) - hold, 0.0f) * 0.09f / far;
}
out[i] = me + got;
"""


def noise(n: int, cells: float, seed: int, octaves: int = 6, gain: float = 0.5) -> np.ndarray:
    """Smooth random hills, about -1 to 1, with `cells` bumps across."""
    import cv2

    rng, out, amp = np.random.default_rng(seed), np.zeros((n, n), np.float32), 1.0
    for k in range(octaves):
        m = int(round(cells * 2 ** k)) + 3
        if m > n:
            break
        g = rng.normal(size=(m + 2, m + 2)).astype(np.float32)
        big = cv2.resize(g, None, fx=n / (m - 1) if m > 1 else 1, fy=n / (m - 1), interpolation=cv2.INTER_CUBIC)
        out += amp * big[:n, :n]
        amp *= gain
    return out / max(float(np.abs(out).max()), 1e-9)


def cracks(n: int, count: int, seed: int, wander: float = 0.08) -> np.ndarray:
    """Distance, as a share of the map, to the nearest of a few crossing cracks."""
    import cv2

    rng = np.random.default_rng(seed)
    lines = np.full((n, n), 255, np.uint8)
    a0 = rng.uniform(0, np.pi)
    for k in range(count):
        a = a0 + (k % 3) * np.pi / 3 + rng.normal(0, 0.14)
        mid = rng.uniform(0.22, 0.78, 2) if k else np.array([0.5, 0.5])
        t = np.linspace(-0.9, 0.9, 160)
        bend = sum(rng.normal(0, wander / (j + 1)) * np.sin(2.4 * (j + 1) * t + rng.uniform(0, 6.3)) for j in range(6))
        p = mid + t[:, None] * [np.cos(a), np.sin(a)] + bend[:, None] * [-np.sin(a), np.cos(a)]
        cv2.polylines(lines, [np.round(p * n * 16).astype(np.int32)], False, 0, 1, cv2.LINE_8, 4)
    return cv2.distanceTransform(lines, cv2.DIST_L2, 5) / n


class Carver:
    def __init__(self, n: int, thick: float, **k: float) -> None:
        self.m = m = require_mlx()
        self.n = n
        c = [k.get("carry", 0.9), k.get("wear", 0.30), k.get("drop", 0.12), thick,
             k.get("dry", 0.012), k.get("rain", 0.004), k.get("soft_hold", 0.62), k.get("hard_hold", 2.6)]
        self.c = m.array(np.array(c, np.float32))
        make = lambda name, ins, outs, body: m.fast.metal_kernel(
            name=f"carve_{name}", input_names=ins, output_names=outs, header=_HEAD, source=f"const int N = {n};\n" + body)
        self.flow = make("flow", ["h", "w", "f"], ["out"], _FLOW)
        self.wear = make("wear", ["h", "w", "f", "s", "warp", "rain", "c"], ["hh", "ss", "ww"], _WEAR)
        self.fall = make("fall", ["h", "warp", "c"], ["out"], _FALL)

    def run(self, h: np.ndarray, warp: np.ndarray, rain: np.ndarray, steps: int, falls: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(ground, water flow) after this many steps. Heights in cells."""
        m, n = self.m, self.n
        size = dict(grid=(n * n, 1, 1), threadgroup=(256, 1, 1))
        one = lambda k: dict(output_shapes=[(n * n,)] * k, output_dtypes=[m.float32] * k)
        h, warp, rain = (m.array(np.ascontiguousarray(a, np.float32).reshape(-1)) for a in (h, warp, rain))
        w, s, f, wet = m.zeros(n * n), m.zeros(n * n), m.zeros(4 * n * n), m.zeros(n * n)
        for k in range(steps):
            f = self.flow(inputs=[h, w, f], output_shapes=[(4 * n * n,)], output_dtypes=[m.float32], **size)[0]
            h, s, w = self.wear(inputs=[h, w, f, s, warp, rain, self.c], **one(3), **size)
            for _ in range(falls):
                h = self.fall(inputs=[h, warp, self.c], **one(1), **size)[0]
            wet = 0.99 * wet + 0.01 * f.reshape(-1, 4).sum(1)
            if k % 8 == 7:
                m.eval(h, s, w, f, wet)
        m.eval(h, wet)
        return np.array(h).reshape(n, n), np.array(wet).reshape(n, n)


def _grow(a: np.ndarray, n: int) -> np.ndarray:
    import cv2

    return cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)


def canyon_maze(*, seed: int = 5, size_km: float = 48.0, top: int = 4096, cracks_n: int = 6, wide_km: float = 3.4,
                floor_km: float = 0.9, deep_m: float = 4400.0, layer_m: float = 560.0, spurs_km: float = 1.3) -> np.ndarray:
    """Ground in metres, `top` cells across: a high plain cut by steep, layered canyons."""
    n = 1024
    d = _grow(cracks(2048, cracks_n, seed), n) * size_km
    fold = np.abs(noise(n, 22, seed + 8, 5, 0.5))
    d = d + 1.5 * noise(n, 7, seed + 3, 5, 0.55) + spurs_km * (1.6 * fold / fold.std() * 0.35 - 0.5)
    x = np.clip((d - floor_km) / (wide_km - floor_km), 0, 1)
    h = deep_m * x * x * (3 - 2 * x) + 260 * noise(n, 4, seed + 1, 7, 0.55)
    warp = noise(2048, 3, seed + 9, 4) * 300
    rain = np.clip(1 + 1.3 * noise(2048, 60, seed + 4, 4), 0.1, None)
    for n, steps, falls, wet in ((512, 700, 1, 1.4), (1024, 900, 1, 1.2), (2048, 600, 2, 1.0), (4096, 350, 3, 0.8)):
        if n > top:
            break
        cell = size_km * 1000 / n
        h = _grow(h, n) + 0.3 * cell * noise(n, n / 9, seed + n, 3)
        h = cell * Carver(n, layer_m / cell, rain=0.004 * wet, wear=0.42, soft_hold=0.6, hard_hold=2.4).run(
            h / cell, _grow(warp, n) / cell, _grow(rain, n), steps, falls)[0]
    return h


_GULLIES = r"""
// Gullies that run downhill and branch: each finer set follows the slope left by the last.
uint i = thread_position_in_grid.x; int n = int(c[0]); float cell = c[1];
float2 at = (float2(int(i) % n, int(i) / n) + 0.5f - 0.5f * float(n)) * cell + float2(c[2], c[3]);
float2 g = float2(gx[i], gy[i]); float add = 0.0f, wave = c[4], hold = 1.0f, first = 1.0f;
float start = length(g);
float on = smoothstep(c[7], c[7] + 0.28f, start);
if (on > 0.0f) for (int k = 0; k < int(c[5]); ++k) {
    if (wave < 2.6f * cell) break;
    float2 dir = g / max(length(g), 1e-5f), side = float2(-dir.y, dir.x);
    float2 q = at / (wave * 1.35f); float2 base = floor(q); float cs = 0.0f, sn = 0.0f, sum = 0.0f;
    for (int y = -1; y <= 2; ++y) for (int x = -1; x <= 2; ++x) {
        float2 id = base + float2(x, y);
        float3 r = fract(sin(float3(dot(id, float2(127.1f, 311.7f)), dot(id, float2(269.5f, 183.3f)), dot(id, float2(419.2f, 71.9f))) + float(k) * 31.7f + c[8]) * 43758.5453f);
        float2 d = q - (id + r.xy * 0.8f - 0.4f);
        float w = max(exp(-2.0f * dot(d, d)) - 0.011f, 0.0f);
        float a = 6.2831853f * (dot(d, side) * 1.35f + 0.35f * r.z);
        cs += w * cos(a); sn += w * sin(a); sum += w;
    }
    float len = sqrt(cs * cs + sn * sn) / max(sum, 1e-5f);
    float m = 1.0f / max(sqrt(cs * cs + sn * sn), 1e-5f); cs *= m; sn *= m;
    float size = c[6] * wave * on * hold * smoothstep(0.0f, 0.5f, len) * clamp(length(g) * 1.5f, 0.25f, 1.25f);
    // Sharp ridges, wide valleys.
    add += size * (cs + 0.28f * (2.0f * cs * cs - 1.0f) - 0.2f);
    g += -size * (sn + 1.12f * sn * cs) * side * 6.2831853f / wave * 0.8f;
    hold = mix(hold, hold * (0.62f + 0.38f * cs), 0.45f);   // valley floors fill in and stay smoother
    wave *= 0.53f;
}
out[i] = h[i] + add;
"""


def gullies(h: np.ndarray, cell: float, centre: tuple[float, float], *, smooth: float, widest: float, deep: float = 0.075,
            sets: int = 9, from_slope: float = 0.16, seed: int = 0) -> np.ndarray:
    """Branching gullies on every steep slope. Heights, cell and widths in metres."""
    import cv2

    m = require_mlx()
    soft = cv2.GaussianBlur(h, (0, 0), max(smooth / cell, 0.5))
    gy, gx = np.gradient(soft, cell)
    c = np.array([h.shape[0], cell, *centre, widest, sets, deep, from_slope, seed], np.float32)
    kernel = m.fast.metal_kernel(name="carve_gullies", input_names=["h", "gx", "gy", "c"], output_names=["out"], source=_GULLIES)
    out = kernel(inputs=[m.array(np.ascontiguousarray(a, np.float32).reshape(-1)) for a in (h, gx, gy)] + [m.array(c)],
                 grid=(h.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(h.size,)], output_dtypes=[m.float32])[0]
    return np.array(out).reshape(h.shape)


def _layers(h: np.ndarray, cell: float, seed: int, much: float) -> np.ndarray:
    """A few hard bands of rock near the top of the cliffs, breaking the slope into steps."""
    import cv2

    low, high = np.quantile(h, 0.02), np.quantile(h, 0.98)
    rise = high - low
    z = np.linspace(low - 0.3 * rise, high + 0.3 * rise, 4096)
    band = np.interp(np.linspace(0, 46, z.size), np.arange(47), np.random.default_rng(seed).random(47))
    slope = 0.35 + 1.9 * np.clip(band - 0.3, 0, None) ** 1.5
    steps = np.cumsum(slope)
    steps = z[0] + (steps - steps[0]) / (steps[-1] - steps[0]) * (z[-1] - z[0])
    move = np.interp(h, z, steps - z) + 0.0
    top = np.clip((h - low) / rise * 1.7 - 0.75, 0, 1)
    broken = np.clip(0.55 + 1.1 * _grow(noise(1024, 40, seed + 2, 4), h.shape[0]), 0, 1)
    steep = np.hypot(*np.gradient(cv2.GaussianBlur(h, (0, 0), 700 / cell), cell))
    steep = np.clip((steep - 0.22) / 0.35, 0, 1)
    return h + much * move * top * broken * steep * steep * (3 - 2 * steep)


def real_place(*, site: str, side_km: float, centre: list[float], top: int = 4096, seed: int = 3, taller: float = 1.0,
               craters: float = 1.0, widest_m: float = 2600.0, smooth: float = 0.8, deep: float = 0.05, from_slope: float = 0.16, layers: float = 0.6,
               dunes: float = 0.0) -> np.ndarray:
    """A measured place, with the gullies, ledges and small craters its map is too coarse to show."""
    import cv2

    with np.load(GROUND / f"{site}.npz") as z:
        full, h = float(z["inner_km"]), z["inner_height"].astype(np.float32)
    m = h.shape[0]
    want = (np.arange(top) + 0.5) / top - 0.5
    gx, gy = (((want * side_km + c) / full + 0.5) * m - 0.5 for c in centre)
    if gx.min() < 0 or gy.min() < 0 or gx.max() > m - 1 or gy.max() > m - 1:
        raise ValueError(f"{site}: the detailed square reaches outside the fetched map")
    map_cell, cell = full * 1000 / m, side_km * 1000 / top
    # Smooth the map's own grid away before stretching it, so its cells never show as weave.
    soft = cv2.GaussianBlur(h, (0, 0), 0.9) * taller
    h = cv2.remap(soft, *(a.astype(np.float32) for a in np.meshgrid(gx, gy)), cv2.INTER_CUBIC)
    h = cv2.GaussianBlur(h, (0, 0), 0.5 * map_cell / cell)
    h = gullies(h, cell, (centre[0] * 1000, centre[1] * 1000), smooth=smooth * map_cell, widest=widest_m, deep=deep * taller,
                from_slope=from_slope, seed=seed)
    if layers:
        h = _layers(h, cell, seed + 5, layers)
    if craters:
        steep = np.hypot(*np.gradient(cv2.GaussianBlur(h, (0, 0), 200 / cell), cell))
        h = h + _craters(top, cell, seed + 40, craters, 2.2 * map_cell) * np.clip((0.30 - steep) / 0.15, 0, 1)
    return h + dunes * _dunes(h, cell, seed + 60) if dunes else h


def _dunes(h: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Low hills and fields of dunes on flat ground, in metres. Dunes lean away from the wind."""
    import cv2

    n = h.shape[0]
    steep = np.hypot(*np.gradient(cv2.GaussianBlur(h, (0, 0), 260 / cell), cell))
    flat = np.clip((0.22 - steep) / 0.14, 0, 1)
    v = (np.arange(n) + 0.5) * cell
    x, y = np.meshgrid(v.astype(np.float32), v.astype(np.float32))
    side = n * cell
    bend = _grow(noise(1024, side / 2600, seed, 3), n)
    out = 34 * _grow(noise(2048, side / 1500, seed + 1, 5, 0.5), n)
    for wide, tall, turn, k in ((330, 17, 0.5, 2), (120, 5.5, 0.62, 3)):
        phase = (x * np.cos(turn) + y * np.sin(turn)) / wide + bend * 2600 / wide * 0.35 + 0.35 * _grow(noise(2048, side / wide / 3, seed + 4 + k, 2), n)
        saw = phase - np.floor(phase)
        crest = np.where(saw < 0.72, saw / 0.72, (1 - saw) / 0.28)
        field = np.clip(_grow(noise(1024, side / 4200, seed + 9 + k, 3), n) * 3.2 + 0.15, 0, 1)
        ends = np.clip(0.75 + _grow(noise(2048, side / wide / 2.2, seed + 14 + k, 2), n), 0.1, 1.4)
        out += tall * field * ends * crest ** 1.4
    return (out * flat * flat * (3 - 2 * flat)).astype(np.float32)


def _craters(n: int, cell: float, seed: int, much: float, largest: float) -> np.ndarray:
    """Impact bowls, many small and few large, in metres. None is large enough that the real map would show it."""
    rng, out = np.random.default_rng(seed), np.zeros((n, n), np.float32)
    count = int(much * 2600)
    radius = np.minimum(3.0 * cell * rng.random(count) ** (-1 / 1.9), largest * (0.6 + 0.4 * rng.random(count)))
    for (cx, cy), rad, worn in zip(rng.random((count, 2)) * n, radius, 0.35 + 0.65 * rng.random(count)):
        q = rad / cell
        x0, x1, y0, y1 = (int(np.clip(v, 0, n)) for v in (cx - 2.4 * q, cx + 2.4 * q + 1, cy - 2.4 * q, cy + 2.4 * q + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        d = np.hypot(np.arange(x0, x1)[None] - cx, np.arange(y0, y1)[:, None] - cy) / q
        bowl = np.where(d < 1, 1.25 * d * d - 1.0, 0.25 * np.maximum(d, 1) ** -3.5) * np.clip((2.4 - d) / 0.8, 0, 1)
        out[y0:y1, x0:x1] += (0.30 * worn * rad * bowl).astype(np.float32)
    return out


GROUND = Path(__file__).resolve().parent.parent / "data" / "dem" / "ground"
LANDS = {"canyon_maze": canyon_maze, "real_place": real_place}


def land(kind: str, folder: Path, **settings: Any) -> np.ndarray:
    """The carved ground, made once and kept: the same settings always give the same land."""
    code = Path(__file__).read_bytes()
    key = hashlib.sha256(code + json.dumps([kind, settings], sort_keys=True).encode()).hexdigest()[:16]
    path = folder / f"{kind}-{key}.npy"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part.npy")
        np.save(part, LANDS[kind](**settings).astype(np.float32))
        part.replace(path)
    return np.load(path)
