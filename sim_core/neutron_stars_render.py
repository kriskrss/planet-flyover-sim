"""Draws a neutron_stars film: a rippling grid, two tiny stars, a crash and its cloud.

The grid is marched per pixel on the GPU like the well_grid sheet, with waves that
leave the pair two to a lap and carry the past turning of the stars outward. The
cloud is particles on straight paths, so any moment can be drawn on its own.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import neutron_stars as ns
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.well_grid_render import _STAR_SOURCE, WellGridRenderer

_WAVE_HEADER = _METAL_HEADER + r"""
// w: ax, ay, bx, by, well, core, left_now, wave, left_touch, touch_rate, a_scale, amp, laps_k, laps0, inner, level
static inline float2 ns_height(float2 p, const device float* w) {
    float c2 = w[5] * w[5];
    float2 da = p - float2(w[0], w[1]), db = p - float2(w[2], w[3]);
    float h = -w[4] * (1.0f / sqrt(1.0f + dot(da, da) / c2) + 1.0f / sqrt(1.0f + dot(db, db) / c2));
    float r = length(p);
    float left = w[6] + r / w[7];
    float laps, strong;
    if (left > w[8]) {
        laps = w[13] - w[12] * pow(left, 0.625f);
        strong = pow(w[8] / left, 0.25f);
    } else {
        laps = w[13] - w[12] * pow(w[8], 0.625f) + (w[8] - left) * w[9];
        strong = exp(-(w[8] - left) / 0.0016f);
    }
    float th = atan2(p.y, p.x);
    // Longer waves are drawn taller, so every slope stays gentle.
    float len = left > w[8] ? pow(left / w[8], 0.375f) : 1.0f;
    float near = smoothstep(0.55f * w[14], 1.7f * w[14] + 1.2f, r);
    float wave = cos(2.0f * (th - 6.2831853f * laps)) * strong * len * near
        / sqrt(1.0f + r / 16.0f);
    return float2(h + w[11] * wave, wave);
}
"""

_WAVE_SOURCE = r"""
// p: W,H,cx,cy,f, pos3, right3, up3, back3, reach, then 16 wave values, 2 lamps of 4
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4];
float3 O = float3(p[5], p[6], p[7]);
float3 X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]);
float3 Z = float3(p[14], p[15], p[16]);
const device float* w = p + 18;
const device float* lamp = p + 34;
float2 s = float2((px.x - p[2]) / f, (p[3] - px.y) / f);
float3 raw = s.x * X + s.y * Y - Z;
float len = length(raw);
float3 D = raw / len;
float3 col = float3(0.0f);
float top = 1.1f, low = -3.4f;
if (D.z < -1e-4f && w[15] > 0.001f) {
    float t = max((top - O.z) / D.z, 0.05f), end = (low - O.z) / D.z;
    float t0 = t, gap0 = 1e9f;
    for (int k = 0; k < 200 && t < end; ++k) {
        float3 P = O + t * D;
        float gap = P.z - ns_height(P.xy, w).x;
        if (gap <= 0.0f) {
            float u = clamp(gap0 / max(gap0 - gap, 1e-6f), 0.0f, 1.0f);
            if (k == 0) u = 1.0f;
            float th = mix(t0, t, u);
            float3 Q = O + th * D;
            float e = 0.03f + 0.002f * th;
            float2 h0 = ns_height(Q.xy, w);
            float2 g = float2(ns_height(Q.xy + float2(e, 0.0f), w).x - h0.x,
                              ns_height(Q.xy + float2(0.0f, e), w).x - h0.x) / e;
            float3 N = normalize(float3(-g.x, -g.y, 1.0f));
            float dn = min(dot(D, N), -0.04f);
            float foot = th / (f * len);
            float3 dx = foot * (X - D * dot(X, N) / dn), dy = foot * (Y - D * dot(Y, N) / dn);
            float lev = log2(max(foot * 40.0f, 1e-6f)) * 0.5f;
            float base = floor(lev), mixl = smoothstep(0.35f, 0.95f, lev - base);
            float line = 0.0f;
            for (int a = 0; a < 3; ++a) {
                float sp = pow(4.0f, base + float(a));
                float amp = a == 0 ? 0.10f * (1.0f - mixl) : a == 1 ? mix(0.60f, 0.10f, mixl)
                                                            : mix(1.0f, 0.60f, mixl);
                float2 fw = float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y)));
                float2 off = abs(fract(Q.xy / sp + 0.5f) - 0.5f) * sp;
                float half_px = (a == 0 ? 0.75f : a == 1 ? 0.95f : 1.2f) * p[0] / 1080.0f;
                float2 c = exp(-0.5f * pow(off / max(fw * half_px, 1e-6f), 2.0f));
                c *= clamp(sp / (fw * 7.0f), 0.0f, 1.0f);
                line = max(line, amp * max(c.x, c.y));
            }
            float crest = clamp(0.5f + 0.5f * h0.y, 0.0f, 1.0f);
            crest = crest * crest * crest;
            float far = exp(-pow(th / p[17], 2.0f));
            float3 cold = mix(float3(0.018f, 0.075f, 0.30f), float3(0.16f, 0.52f, 1.0f), crest);
            float3 lit = float3(0.0f);
            for (int b = 0; b < 2; ++b) {
                float2 d = Q.xy - float2(w[2 * b], w[2 * b + 1]);
                float q = 1.0f + dot(d, d) / 5.0f;
                lit += float3(0.45f, 0.68f, 1.0f) * lamp[b] / (q * q);
            }
            col = (cold * (0.75f + 1.5f * crest) + lit) * line * far;
            col += (float3(0.05f, 0.20f, 0.62f) * 0.20f * crest * crest + lit * 0.02f) * far;
            col *= w[15];
            break;
        }
        gap0 = gap; t0 = t;
        t += clamp(0.55f * gap, 0.0016f * t, 0.05f * t + 0.4f);
    }
}
out[i * 3u] = col.x; out[i * 3u + 1u] = col.y; out[i * 3u + 2u] = col.z;
"""


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class NeutronStarsRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX | None = None) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        self.wave_kernel = m.fast.metal_kernel(
            name="ns_wave", input_names=["p"], output_names=["out"],
            header=_WAVE_HEADER, source=_WAVE_SOURCE)
        self.star_kernel = m.fast.metal_kernel(
            name="ns_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        rng = np.random.default_rng(19)
        d = rng.normal(size=(26000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.006 + 0.55 * rng.random(26000) ** 18
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((26000, 1)) * [0.2, 0.0, -0.3]
        self._setup_cloud(int(actor.particle_count))

    # -- the cloud ----------------------------------------------------------
    def _setup_cloud(self, count: int) -> None:
        """Every particle flies straight out from the crash at its own speed."""
        rng = np.random.default_rng(2017)
        knots = 9000
        cos = np.empty(knots)
        kind = np.where(rng.random(knots) < 0.36, 0, 1)   # 0 polar and blue, 1 round the middle
        polar = kind == 0
        cos[polar] = rng.choice([-1.0, 1.0], polar.sum()) * rng.uniform(0.50, 1.0, polar.sum())
        cos[~polar] = np.clip(rng.normal(0.0, 0.24, (~polar).sum()), -0.62, 0.62)
        phi = rng.uniform(0.0, 2.0 * math.pi, knots)
        sin = np.sqrt(1.0 - cos ** 2)
        way = np.stack([sin * np.cos(phi), sin * np.sin(phi), cos], axis=1)
        speed = np.where(polar, rng.uniform(0.30, 0.80, knots),
                         0.28 + 0.72 * rng.random(knots) ** 0.8)
        # Two broad arms remain from the way the stars were wound up.
        arm = 0.5 + 0.5 * np.cos(2.0 * phi - 5.0 * speed)
        weight = np.where(polar, 1.0, 0.25 + arm) * rng.pareto(1.5, knots).clip(0.04, 9.0)
        pick = rng.choice(knots, count, p=weight / weight.sum())
        # Knots are drawn out along their own flight, as fingers of gas.
        size = (0.010 + 0.034 * rng.random(knots) ** 2)[pick][:, None]
        length = rng.normal(0.0, 0.17, count)
        self.v = way[pick] * (speed[pick] * np.exp(length))[:, None] \
            + rng.normal(0.0, 1.0, (count, 3)) * size * speed[pick][:, None]
        self.polar = polar[pick].astype(np.float32)
        self.grain = (0.35 + rng.pareto(2.6, count).clip(0.0, 9.0)) \
            * (0.5 + rng.random(knots)[pick])
        self.warm = rng.random(knots)[pick]
        gold = 60000
        # Gold flecks ride along the same fingers as the gas, with a soft outer edge.
        ride = rng.choice(knots, gold, p=weight / weight.sum())
        self.gold_v = way[ride] * (speed[ride] * np.exp(rng.normal(0.05, 0.22, gold)))[:, None] \
            + rng.normal(0.0, 0.030, (gold, 3))
        self.gold_level = 0.03 + 0.30 * rng.pareto(1.35, gold).clip(0.0, 34.0)
        self.gold_beat = rng.uniform(0.0, 2.0 * math.pi, gold)
        jets = 90000
        tight = np.abs(rng.normal(0.0, 0.045, jets))
        a = rng.uniform(0.0, 2.0 * math.pi, jets)
        self.jet = np.stack([tight * np.cos(a), tight * np.sin(a),
                             rng.choice([-1.0, 1.0], jets)], axis=1)
        self.jet_at = rng.random(jets)
        self.jet_grain = 0.3 + rng.pareto(2.4, jets).clip(0.0, 8.0)

    def cloud(self, t: float):
        """(positions, colours) of the gas at film time t."""
        size, days = float(ns.growth(t)), float(ns.days_after(t))
        pos = self.v * size
        cool = float(_smooth(days / 4.5))
        young = np.array([0.42, 0.68, 1.0]) * (1.0 - cool) + np.array([0.72, 0.24, 0.30]) * cool
        hot = float(_smooth(days / 1.2))
        old = np.array([1.0, 0.62, 0.42]) * (1.0 - hot) + np.array([1.0, 0.17, 0.035]) * hot
        rgb = self.polar[:, None] * young + (1.0 - self.polar[:, None]) * (
            old * (0.75 + 0.5 * self.warm[:, None] * np.array([1.0, 1.3, 0.8])))
        fade = np.where(self.polar > 0.5, 1.15 - 0.45 * cool, 0.80 + 0.55 * cool)
        return pos.astype(np.float32), (rgb * (self.grain * fade)[:, None]).astype(np.float32)

    def gas_light(self, cam, pos, rgb, share: float):
        m = self.m
        x, y, z = self.project_gpu(cam, m.array(pos))
        amp = float(self.actor.gas_gain) * share * 1.2e6 / len(pos) * self.sc ** 2
        sx, sy = np.array(x[::300]), np.array(y[::300])
        area = float(np.subtract(*np.percentile(sx, [88, 12]))
                     * np.subtract(*np.percentile(sy, [88, 12]))) / self.sc ** 2
        amp *= float(np.clip(abs(area) / 3.0e5, 0.004, 1.6))
        c = m.array(rgb) * m.where(z > 1.0, amp, 0.0)[:, None]
        fine = self.splat(x, y, c, 0.78 * max(self.sc, 0.65), reach=1)
        k = 6
        w, h = -(-self.w // k), -(-self.h // k)
        soft = self.splat(x / k, y / k, c, 1.4, w, h) / float(k * k)
        wide = self._blur(soft, 4.0)
        glow = _resize_linear(soft * 0.10 + wide * 0.07, h * k, w * k)[: self.h, : self.w]
        out = fine + glow
        return out / (1.0 + out.max(axis=-1, keepdims=True) / 1.4)

    def points(self, cam, pos, rgb, sigma: float):
        m = self.m
        x, y, z = self.project(cam, pos)
        ok = (z > 1.0) & (x > -4) & (x < self.w + 4) & (y > -4) & (y < self.h + 4)
        if not ok.any():
            return 0.0
        return self.splat(m.array(x[ok].astype(np.float32)), m.array(y[ok].astype(np.float32)),
                          m.array(rgb[ok].astype(np.float32)), sigma)

    def gold(self, cam, t: float):
        level = float(_smooth((t - ns.TOUCH_SEC - 1.6) / 5.5))
        if level < 0.005:
            return 0.0
        pos = self.gold_v * float(ns.growth(t)) * 1.05
        beat = 0.55 + 0.45 * np.sin(self.gold_beat + 2.3 * t)
        # The gold brightens as the answer appears, when the cloud is spread widest.
        level *= 1.0 + 1.3 * float(_smooth((t - 23.5) / 5.0))
        lit = 0.17 * level * self.gold_level * beat
        gold = lit[:, None] * np.array([1.0, 0.64, 0.14])
        big = self.gold_level > 2.2
        return self.points(cam, pos[~big], gold[~big], 0.72 * max(self.sc, 0.65)) \
            + self.points(cam, pos[big], 0.9 * gold[big], 1.5 * max(self.sc, 0.5))

    def jets(self, cam, t: float):
        age = t - ns.TOUCH_SEC - 0.35
        level = float(_smooth(age / 0.5) * (1.0 - _smooth((age - 1.8) / 2.2))) if age > 0 else 0.0
        if level < 0.005:
            return 0.0
        tip = 46.0 * age
        far = (self.jet_at + 0.9 * age) % 1.0 * tip
        pos = self.jet * far[:, None]
        pos[:, 2] += np.sign(self.jet[:, 2]) * 0.8
        lit = level * 0.10 * self.jet_grain * (1.0 - far / max(tip, 1e-6)) ** 0.7
        return self.points(cam, pos, lit[:, None] * np.array([0.52, 0.66, 1.0]),
                           1.0 * max(self.sc, 0.65))

    # -- layers ---------------------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, ns.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        dist = self.rig.evaluate_spherical(t)[0]
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "reach": 30.0 + 1.5 * dist, "cx": 0.5 * self.w + jitter[0],
                "cy": 0.5 * self.h + jitter[1], "dist": dist}

    def shine(self, t: float) -> float:
        """The two stars fade into the flash as they become one."""
        return float(1.0 - _smooth((t - ns.TOUCH_SEC - 0.25) / 0.6))

    def grid(self, cam, t: float):
        level = ns.sheet_level(t)
        if level < 0.002:
            return 0.0
        s = ns.stars(t)
        laps_k = float(ns.laps_left(1.0))
        wells = ns.WELL * (1.0 - 0.6 * float(_smooth((t - ns.TOUCH_SEC) / 3.0)))
        lamp = 0.9 * self.shine(t) + 2.0 * self.flash_level(t)
        return self._kernel(self.wave_kernel, [
            self.w, self.h, cam["cx"], cam["cy"], cam["f"], *cam["pos"],
            *cam["axes"].reshape(-1), cam["reach"],
            s[0, 0], s[0, 1], s[1, 0], s[1, 1], wells, ns.WELL_CORE, float(ns.left_at(t)),
            ns.WAVE, ns.LEFT_TOUCH, ns.TOUCH_RATE, 1.0, float(self.actor.ripple_height),
            laps_k, float(ns.laps_left(ns.LEFT_START)), float(ns.sep_units(t)), level,
            lamp, lamp], 3)

    def flash_level(self, t: float) -> float:
        age = t - ns.TOUCH_SEC
        if age <= 0.0:
            return 0.0
        return float(_smooth(age / 0.28)) * (math.exp(-max(age - 0.28, 0.0) / 0.55)
                                             + 0.10 * math.exp(-age / 5.0))

    def flash(self, cam, t: float):
        level = self.flash_level(t)
        if level < 0.004:
            return 0.0
        m = self.m
        x, y, z = (float(v) for v in self.project(cam, np.array([0.0, 0.0, -0.1])))
        size = max(cam["f"] * 2.6 / z, 18.0 * self.sc)
        dx, dy = (self.px - x) / size, (self.py - y) / size
        r2 = dx * dx + dy * dy
        core = 2.6 * m.exp(-1.3 * r2) + 0.55 / (1.0 + r2 / 1.6) ** 2.2
        rays = 0.40 * (m.exp(-m.abs(dx) / 3.4) * m.exp(-0.5 * (dy / 0.05) ** 2)
                      + m.exp(-m.abs(dy) / 2.2) * m.exp(-0.5 * (dx / 0.05) ** 2))
        return level * (core + rays)[..., None] * m.array([0.74, 0.86, 1.0])

    def light(self, t: float, jitter=(0.0, 0.0), gas=None):
        m = self.m
        cam = self.camera(t, jitter)
        img = self.backdrop(cam) + self.grid(cam, t)
        shine = self.shine(t)
        if shine > 0.004:
            placed = []
            for p in ns.stars(t):
                x, y, z = (float(v) for v in self.project(cam, p))
                if z > ns.STAR_R * 1.05:
                    placed.append((z, x, y, cam["f"] * ns.STAR_R
                                   / math.sqrt(z * z - ns.STAR_R ** 2)))
            for z, x, y, r in sorted(placed, reverse=True):
                glow, cover = self.star({"name": "Sirius B", "kind": "white_dwarf", "x": x,
                                         "y": y, "r_px": r}, cam, t)
                # Bluer toward the edge, so each star reads as a ball.
                d2 = ((self.px - x) ** 2 + (self.py - y) ** 2) / (r * r)
                mu = m.sqrt(m.clip(1.0 - d2, 0.0, 1.0))[..., None]
                ball = m.array([0.16, 0.36, 1.0]) * (1.0 - mu) + m.array([0.80, 0.92, 1.0]) * mu
                lum = glow.max(axis=-1, keepdims=True)
                disc = lum * ball * (0.22 + 0.62 * mu)
                halo = glow * m.array([0.55, 0.78, 1.0]) * 0.50
                img = img * (1.0 - shine * cover) + shine * (disc * cover + halo * (1.0 - cover))
        if gas is not None:
            img = img + self.gas_light(cam, *gas, float(_smooth((t - ns.TOUCH_SEC - 0.1) / 0.7)))
            img = img + self.jets(cam, t) + self.gold(cam, t)
        return img + self.flash(cam, t)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.actor.samples)
        t0, t1 = max(t - 0.5 * shutter_sec, 0.0), min(t + 0.5 * shutter_sec, self.duration)
        ends = (self.cloud(t0), self.cloud(t1)) if t1 > ns.TOUCH_SEC + 0.1 else None
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            u = (i + 0.5) / count
            gas = None
            if ends is not None:
                gas = (ends[0][0] + np.float32(u) * (ends[1][0] - ends[0][0]), ends[0][1])
            total = total + m.minimum(self.light(
                t0 + u * (t1 - t0), (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5), gas), 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}
        spots = [("Star A", ns.stars(t)[0], ns.STAR_R), ("Star B", ns.stars(t)[1], ns.STAR_R)] \
            if t <= ns.TOUCH_SEC else [("Cloud", np.zeros(3), 0.6 * float(ns.growth(t)))]
        for name, p, r in spots:
            x, y, z = (float(v) for v in self.project(cam, p))
            if z > 0.5:
                out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                             "r_px": round(cam["f"] * r / z, 4),
                             "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                             "label_alpha": 0.0}
        return out


def render_neutron_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                        width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = NeutronStarsRenderer(spec, actor, width, height)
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
    return {"renderer": "neutron_stars", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
