"""Draws a saturn_rain film: Saturn close up, thousands of fine ring lines, falling ice.

One GPU pass per picture draws the planet and the ring sheet with both shadows. Ice
near the camera, sparkle and the rain are points drawn on top.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import saturn_rain as sr
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    require_mlx,
)
from sim_core.well_grid_render import WellGridRenderer

_HEAD = _METAL_HEADER + r"""
static inline float sr_hash(float n) { return fract(sin(n * 127.1f) * 43758.5453f); }
static inline float sr_noise(float x) {
    float i = floor(x), f = fract(x);
    f = f * f * (3.0f - 2.0f * f);
    return mix(sr_hash(i), sr_hash(i + 1.0f), f) - 0.5f;
}
// Colour and cover of the rings at radius r; fw is how much radius one pixel spans.
static inline float4 sr_ring(float r, float fw, float left, const device float* ring) {
    float u = (r - 1.239f) / (2.27f - 1.239f);
    if (u <= 0.0f || u >= 1.0f) return float4(0.0f);
    float x = 110.0f + u * 1890.0f;
    int i = clamp(int(x), 0, 2046);
    float k = x - float(i);
    float4 a = float4(ring[4*i], ring[4*i+1], ring[4*i+2], ring[4*i+3]);
    float4 b = float4(ring[4*i+4], ring[4*i+5], ring[4*i+6], ring[4*i+7]);
    float4 c = mix(a, b, k);
    float fine = 0.0f, amp = 0.55f;
    for (int o = 0; o < 7; ++o) {
        float freq = 90.0f * pow(2.3f, float(o));
        fine += amp * sr_noise(r * freq + 17.0f * float(o)) * clamp(1.6f - 3.2f * freq * fw, 0.0f, 1.0f);
        amp *= 0.82f;
    }
    float cover = clamp(c.w * (1.0f + 0.95f * fine), 0.0f, 0.985f);
    // The thin inner rings run out first; the thick B ring last.
    float gone = 1.0f - left;
    float keep = smoothstep(gone - 0.10f, gone + 0.14f, 0.02f + 0.82f * c.w + 0.55f * fine);
    keep = gone > 0.001f ? mix(1.0f, keep, smoothstep(0.0f, 0.08f, gone)) * pow(left, 0.35f) : 1.0f;
    return float4(c.xyz * (1.0f + 0.7f * fine), cover * keep);
}
"""

_BODY = r"""
// p: W,H,cx,cy,f, pos3, right3, up3, back3, sun3, polar, left, spin
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4], B = p[20], left = p[21];
float3 O = float3(p[5], p[6], p[7]), X = float3(p[8], p[9], p[10]);
float3 Y = float3(p[11], p[12], p[13]), Z = float3(p[14], p[15], p[16]);
float3 S = float3(p[17], p[18], p[19]);
float3 raw = ((px.x - p[2]) / f) * X + ((p[3] - px.y) / f) * Y - Z;
float len = length(raw);
float3 D = raw / len;
float3 sq = float3(1.0f, 1.0f, 1.0f / B);
float3 o = O * sq, d = D * sq;
float a = dot(d, d), b = dot(o, d), c = dot(o, o) - 1.0f;
float h = b * b - a * c;
float tp = 1e9f;
float3 body = float3(0.0f), rim = float3(0.0f);
float cover = 0.0f;
float foot = 1.0f / (f * len);
if (h > 0.0f && -b - sqrt(h) > 0.0f) {
    tp = (-b - sqrt(h)) / a;
    float3 P = O + tp * D;
    float3 N = normalize(P * sq * sq);
    float mu = dot(N, S), mv = clamp(-dot(N, D), 0.0f, 1.0f);
    float lat = asin(clamp(P.z / B, -1.0f, 1.0f));
    float lon = fract((atan2(P.y, P.x) + p[22]) / 6.2831853f);
    float ty = clamp((0.5f - lat / 3.14159265f) * 1023.0f, 0.0f, 1022.0f), tx = lon * 2048.0f;
    int y0 = int(ty), x0 = int(tx) & 2047, x1 = (x0 + 1) & 2047;
    float ky = ty - float(y0), kx = fract(tx);
    float3 t00 = float3(map[3*(y0*2048+x0)], map[3*(y0*2048+x0)+1], map[3*(y0*2048+x0)+2]);
    float3 t01 = float3(map[3*(y0*2048+x1)], map[3*(y0*2048+x1)+1], map[3*(y0*2048+x1)+2]);
    float3 t10 = float3(map[3*((y0+1)*2048+x0)], map[3*((y0+1)*2048+x0)+1], map[3*((y0+1)*2048+x0)+2]);
    float3 t11 = float3(map[3*((y0+1)*2048+x1)], map[3*((y0+1)*2048+x1)+1], map[3*((y0+1)*2048+x1)+2]);
    float3 skin = mix(mix(t00, t01, kx), mix(t10, t11, kx), ky);
    float day = smoothstep(-0.05f, 0.30f, mu) * max(mu, 0.0f);
    float shade = 1.0f;
    if (P.z * S.z < 0.0f) {
        float ts = -P.z / S.z;
        float3 Q = P + ts * S;
        float4 rs = sr_ring(length(Q.xy), 0.002f, left, ring);
        shade = 1.0f - 0.88f * rs.w;
    }
    body = skin * float3(1.05f, 0.95f, 0.80f) * (1.45f * day * shade);
    // Light bounced off the rings keeps the night side from being empty.
    body += skin * float3(0.55f, 0.62f, 0.85f) * 0.016f * left * (0.3f + 0.7f * mv);
    float lit = smoothstep(-0.28f, 0.25f, mu);
    body += float3(1.0f, 0.80f, 0.52f) * 0.55f * lit * pow(1.0f - mv, 5.0f);
    cover = 1.0f;
}
// A thin glowing edge of air just outside the planet.
{
    float ta = -b / a;
    float miss = sqrt(max(dot(o, o) - b * b / a, 0.0f)) - 1.0f;
    if (cover < 0.5f && ta > 0.0f && miss > 0.0f) {
        float3 N = normalize((O + ta * D) * sq * sq);
        float lit = smoothstep(-0.30f, 0.25f, dot(N, S));
        float toward = 1.0f + 2.5f * pow(clamp(dot(D, S), 0.0f, 1.0f), 6.0f);
        rim = float3(1.0f, 0.78f, 0.50f) * 0.55f * lit * toward * exp(-miss / max(0.0035f, 1.2f * foot * ta));
    }
}
float3 col = body + rim;
float through = 1.0f - cover;
float tr = -O.z / (abs(D.z) > 1e-6f ? D.z : 1e-6f);
if (tr > 0.0f && tr < tp && left > 0.0005f) {
    float3 Q = O + tr * D;
    float r = length(Q.xy);
    float2 er = Q.xy / max(r, 1e-6f);
    float wide = tr * foot;
    float slant = abs(dot(D.xy, er)) / max(abs(D.z), 0.004f);
    float fw = wide * sqrt(1.0f + slant * slant);
    float4 g = sr_ring(r, fw, left, ring);
    if (g.w > 0.0f) {
        float slab = 1.0f - pow(1.0f - g.w, clamp(0.45f / max(abs(D.z), 0.05f), 1.0f, 3.0f));
        // The planet's own shadow, with a slightly soft edge.
        float along = dot(Q, S);
        float3 off = (Q - along * S) * sq;
        float dark = along < 0.0f ? smoothstep(0.985f, 1.012f, length(off)) : 1.0f;
        float same = O.z * S.z;
        float phase = 1.0f + 1.6f * pow(clamp(dot(D, S), 0.0f, 1.0f), 4.0f);
        float bright = same > 0.0f ? 1.25f : 2.4f * exp(-2.1f * g.w) * phase + 0.10f;
        float grey = dot(g.xyz, float3(0.30f, 0.55f, 0.15f));
        float3 warm = mix(g.xyz, float3(grey), 0.75f) * float3(1.45f, 1.08f, 0.70f) * 1.35f;
        // Glints: tiny cells that carry the real circling speed of the ice.
        float cells = 0.0f;
        for (int o2 = 0; o2 < 3; ++o2) {
            float sz = pow(3.0f, ceil(log2(max(wide * 5.0f, 1e-7f)) / 1.58496f) + float(o2));
            float rr = floor(r / sz);
            float ph = atan2(Q.y, Q.x) - p[23] * pow((rr + 0.5f) * sz, -1.5f);
            float n = max(floor(6.2831853f * (rr + 0.5f) * sz / sz), 1.0f);
            float cc = floor(fract(ph / 6.2831853f) * n);
            float hh = sr_hash(rr * 1.37f + cc * 0.731f + float(o2) * 9.1f);
            float2 in = float2(fract(r / sz) - 0.5f, fract(fract(ph / 6.2831853f) * n) - 0.5f);
            float tw = 0.5f + 0.5f * sin(p[24] * (2.0f + 3.0f * fract(hh * 91.0f)) + hh * 400.0f);
            cells += step(0.975f, hh) * exp(-30.0f * dot(in, in)) * tw;
        }
        float3 ice = warm * bright * dark + float3(0.35f, 0.45f, 0.70f) * 0.006f;
        ice *= 1.0f + 5.0f * cells;
        col = ice * slab + col * (1.0f - slab);
        through *= 1.0f - slab;
    }
}
out[i*4u] = col.x; out[i*4u+1u] = col.y; out[i*4u+2u] = col.z; out[i*4u+3u] = through;
"""


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class SaturnRainRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX | None = None) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        root = Path(__file__).resolve().parent.parent / "data" / "textures"
        img = np.asarray(Image.open(root / "2k_saturn.jpg").convert("RGB"), np.float32) / 255.0
        img = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
        self.map = m.array(img.astype(np.float32).reshape(-1))
        ring = np.asarray(Image.open(root / "2k_saturn_ring_alpha.png").convert("RGBA"),
                          np.float32) / 255.0
        ring = ring[ring.shape[0] // 2] ** np.array([2.2, 2.2, 2.2, 1.0])
        self.cover = ring[:, 3]
        self.ring = m.array(ring.astype(np.float32).reshape(-1))
        self.kernel = m.fast.metal_kernel(name="saturn_rain", input_names=["p", "map", "ring"],
                                          output_names=["out"], header=_HEAD, source=_BODY)
        rng = np.random.default_rng(11)
        d = rng.normal(size=(22000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.008 + 0.55 * rng.random(22000) ** 16
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((22000, 1)) * [0.2, 0.0, -0.3]
        n = int(actor.particle_count)
        # Rain: ice leaves the rings and slides along field lines, to north and south.
        lines = 900
        line = rng.integers(0, lines, n)
        self.r_l = (1.27 + 0.68 * rng.beta(1.6, 1.5, lines))[line] + rng.normal(0.0, 0.0015, n)
        self.r_phi = rng.uniform(0.0, 2.0 * math.pi, lines)[line] + rng.normal(0.0, 0.0015, n)
        self.r_way = rng.choice([-1.0, 1.0], lines)[line]
        power = 0.15 + rng.pareto(1.6, lines).clip(0.0, 6.0)
        self.r_at = rng.random(n)
        self.r_speed = rng.uniform(0.10, 0.19, n)
        self.r_grain = (0.25 + rng.pareto(2.2, n).clip(0.0, 9.0)) * power[line]
        self.r_end = np.radians(sr.landing_latitude(self.r_l))
        k = 46000                                         # ice close to the camera
        self.c_base = rng.random((k, 2))
        self.c_z = rng.normal(0.0, 1.0, k)
        self.c_grain = 0.2 + rng.pareto(1.9, k).clip(0.0, 12.0)
        self.c_beat = rng.uniform(0.0, 2.0 * math.pi, k)

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, sr.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1]}

    def hidden(self, cam, p: np.ndarray) -> np.ndarray:
        """True for points behind the planet."""
        sq = np.array([1.0, 1.0, 1.0 / sr.POLAR])
        o, d = cam["pos"] * sq, (p - cam["pos"]) * sq
        a, b = (d * d).sum(1), d @ o
        h = b * b - a * (float(o @ o) - 1.0)
        t = (-b - np.sqrt(np.maximum(h, 0.0))) / a
        return (h > 0.0) & (t > 0.0) & (t < 0.998)

    def add(self, cam, p, rgb, sigma: float):
        m = self.m
        x, y, z = self.project(cam, p)
        edge = 4.0 * sigma
        ok = (z > 0.004) & (x > -edge) & (x < self.w + edge) & (y > -edge) & (y < self.h + edge)
        ok &= ~self.hidden(cam, p)
        if not ok.any():
            return 0.0
        return self.splat(m.array(x[ok].astype(np.float32)), m.array(y[ok].astype(np.float32)),
                          m.array(rgb[ok].astype(np.float32)), sigma)

    def rain(self, cam, t: float):
        level = sr.rain_level(t)
        if level < 0.004:
            return 0.0
        s = (self.r_at + self.r_speed * t) % 1.0
        lat = self.r_end * s ** 1.4                       # speeds up as it falls
        r = self.r_l * np.cos(lat) ** 2
        phi = self.r_phi + 2.0 * math.pi * sr.HOURS_PER_SEC * t / sr.SPIN_HOURS
        p = np.stack([r * np.cos(lat) * np.cos(phi), r * np.cos(lat) * np.sin(phi),
                      r * np.sin(lat) * self.r_way], axis=1)
        glow = level * float(self.actor.rain_gain) * self.r_grain * (0.35 + 0.65 * s) \
            * _smooth((1.0 - s) / 0.05) * _smooth(s / 0.05)
        rgb = glow[:, None] * (np.array([1.0, 0.80, 0.50]) * (1.0 - s[:, None])
                               + np.array([0.45, 0.78, 1.0]) * s[:, None])
        # Fainter from far away, so the threads never pile up into a white fog.
        far = float(np.linalg.norm(cam["pos"]))
        rgb = rgb * (3.0e5 / len(p)) * min(1.0, (2.2 / far) ** 1.6) * (self.sc / 0.4) ** 0.5
        return self.add(cam, p, rgb, 0.75 * max(self.sc, 0.65)) \
            + self.add(cam, p[::60], 1.6 * rgb[::60], 1.5 * max(self.sc, 0.5))

    def chunks(self, cam, t: float):
        """Lumps of ice around the camera, drawn hugely too big."""
        height = abs(float(cam["pos"][2]))
        level = float(1.0 - _smooth((height - 0.10) / 0.22)) * sr.ring_left(t)
        if level < 0.01:
            return 0.0
        box = float(np.clip(9.0 * height, 0.22, 1.5))
        c = cam["pos"][:2]
        rad = max(float(np.hypot(*c)), 1e-3)
        speed = 2.0 * math.pi * rad / float(sr.period_hours(rad)) * sr.HOURS_PER_SEC
        drift = np.array([-c[1], c[0]]) / rad * speed * t * 0.35
        xy = (self.c_base * box + drift - c + 0.5 * box) % box - 0.5 * box + c
        r = np.hypot(xy[:, 0], xy[:, 1])
        u = (r - sr.RING_IN) / (sr.RING_OUT - sr.RING_IN)
        here = np.where((u > 0) & (u < 1),
                        self.cover[np.clip(110 + u * 1890, 0, 2047).astype(int)], 0.0)
        edge = np.max(np.abs(xy - c), axis=1) / (0.5 * box)
        p = np.column_stack([xy, self.c_z * 0.10 * height])
        along = p @ sr.SUN
        shade = np.where((along < 0) & (np.linalg.norm(p - along[:, None] * sr.SUN, axis=1) < 0.96),
                         0.06, 1.0)
        far = np.linalg.norm(p - cam["pos"], axis=1) / height
        lit = level * here * shade * self.c_grain * _smooth((1.0 - edge) / 0.3) \
            * (0.6 + 0.4 * np.sin(self.c_beat + 3.0 * t))
        gold = lit[:, None] * np.array([1.0, 0.78, 0.48])
        img = 0.0
        for lo, hi, sigma, gain in ((0.0, 1.15, 9.0, 0.045), (1.15, 1.8, 4.0, 0.09),
                                    (1.8, 3.2, 1.9, 0.20), (3.2, 99.0, 0.9, 0.34)):
            pick = (far >= lo) & (far < hi)
            if pick.any():
                img = img + self.add(cam, p[pick], gain * gold[pick],
                                     sigma * max(self.sc, 0.45))
        return img

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam = self.camera(t, jitter)
        orbit = 2.0 * math.pi * sr.HOURS_PER_SEC * t / float(sr.period_hours(1.0))
        p = [self.w, self.h, cam["cx"], cam["cy"], cam["f"], *cam["pos"], *cam["axes"].reshape(-1),
             *sr.SUN, sr.POLAR, sr.ring_left(t),
             -2.0 * math.pi * sr.HOURS_PER_SEC * t / sr.SPIN_HOURS, orbit, t]
        out = self.kernel(inputs=[m.array(np.array(p, np.float32)), self.map, self.ring],
                          grid=(self.w * self.h, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(self.w * self.h * 4,)], output_dtypes=[m.float32])[0]
        out = out.reshape(self.h, self.w, 4)
        img = out[..., :3] + self.backdrop(cam) * out[..., 3:]
        return img + self.rain(cam, t) + self.chunks(cam, t)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.actor.samples)
        t0, t1 = max(t - 0.5 * shutter_sec, 0.0), min(t + 0.5 * shutter_sec, self.duration)
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = t0 + (i + 0.5) / count * (t1 - t0)
            total = total + m.minimum(self.light(
                at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)), 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}
        # The rings are the subject of the opening: the middle of the B ring.
        x, y, z = (float(v) for v in self.project(cam, np.array([0.0, -1.74, 0.0])))
        if z > 0.02 and sr.ring_left(t) > 0.5:
            out["Rings"] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                            "r_px": round(cam["f"] * 0.21 / z, 4),
                            "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                            "label_alpha": 0.0}
        x, y, z = (float(v) for v in self.project(cam, np.zeros(3)))
        if z <= 0.05:
            return out
        return {**out, "Saturn": {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                           "r_px": round(cam["f"] / math.sqrt(max(z * z - 1.0, 0.01)), 4),
                           "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                           "label_alpha": 0.0}}


def render_rain_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                     width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = SaturnRainRenderer(spec, actor, width, height)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(r.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")), "anchors": r.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "saturn_rain", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
